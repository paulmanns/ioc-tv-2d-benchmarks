import logging
import numpy as np
from pathlib import Path


class AdmissibleSet:
    def __init__(self):
        self._data = dict()

    def insert(self, k, pid, ared, pred, d):
        assert (k, pid) not in self._data
        self._data[(k, pid)] = (ared, pred, d)

    def remove(self, k, pid):
        self._data.pop((k, pid))

    def ared(self, k, pid):
        return self._data[(k, pid)][0]

    def pred(self, k, pid):
        return self._data[(k, pid)][1]
        
    def d(self, k, pid):
        return self._data[(k, pid)][2]

    def argmax_ared(self):
        return max(self._data, key=lambda k: self._data.get(k)[0])
    
    def empty(self):
        return len(self._data) == 0


class WorkingSet:
    def __init__(self, npatches):
        self._data = {(0, pid) for pid in range(npatches)}

    def insert(self, k, pid):
        self._data.add((k, pid))

    def remove(self, k, pid):
        self._data.remove((k, pid))

    def empty(self):
        return len(self._data) == 0

    def get_undiscarded_patches(self):
        return set([pid for (k, pid) in self._data])
    

class PatchSLIP:
    def __init__(
            self, 
            create_trs,
            n_default_patches,
            default_dof_subsets,            
            f,
            df,
            fdf,
            reg,
            save_w,
            norm,
            alpha,
            Delta_min,
            Delta_max,
            max_l1_differences,
            create_dof_subsets=None,
            sigma=1e-4,
            sigma_upper=1e-1,
            Delta0_scal=2**-3,
            Delta_reset_scal=2**-10,
            max_iter=4096,
            dir_prefix=".",
            log_level=logging.INFO
        ):
        self._create_subsolver = create_trs
        self._n_default_patches = n_default_patches
        self._default_dof_subsets = default_dof_subsets
        self._f = f
        self._df = df
        self._fdf = fdf
        self._reg = reg
        self._save_w = save_w
        self._norm = norm
        self._alpha = alpha
        self._Delta_min = Delta_min
        self._Delta_max = Delta_max
        self._max_l1_differences = max_l1_differences
        self._create_dof_subsets = create_dof_subsets
        self._sigma = sigma
        self._sigma_upper = sigma_upper
        self._Delta0_scal = Delta0_scal
        self._Delta_reset_scal = Delta_reset_scal
        self._max_iter = max_iter
        self._dir_prefix = dir_prefix
        self._log_level = log_level
        self._setup_logging(dir_prefix, log_level)

    def _setup_logging(self, log_dir_prefix, log_level):
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("patch_slip")
        if not len(self._logger.handlers):
            self._log_file_handler = logging.FileHandler(
                str(path / "patch_slip.log"), mode="a"
            )
            self._log_file_handler.setLevel(log_level)
            self._log_file_handler.setFormatter(
                logging.Formatter(
                    '%(asctime)s:%(name)s:%(message)s', datefmt='%Y-%m-%d %H:%M:%S'
                )
            )    
            self._logger.addHandler(self._log_file_handler)            
        self._logger.setLevel(log_level)
        self._logger.propagate = False

    def log_headlines(self, n):
            self._logger.info("")
            if n % 10 == 0:
                self._logger.info("    n            obj         ared         pred       Delta" 
                                + "    pid             f           aTV           |d|")
                self._logger.info("")

    def log_iteration(self, n, objn, ared, pred, Delta, pid, code, 
                      fn, aregn, nrmdn):
        with np.errstate(divide='ignore', invalid='ignore'):        
            if not np.isnan(fn):
                extra = "     %+.2e" % fn
            if not np.isnan(aregn):
                extra += "     %+.2e" % aregn         
            if not np.isnan(nrmdn):
                extra += "     %+.2e" % nrmdn         
            self._logger.info(("%s%4u   %+.5e   %+.3e   %+.3e   %+.2e   %4u" % (
                code, 
                n, objn, ared, pred, Delta, pid) + extra)
            )

    def create_subsolvers(self, c_vec, w_vec, Delta, n):
        if self._create_dof_subsets is not None:
            dof_indices = self._create_dof_subsets(
                c_vec=c_vec,
                w_vec=w_vec,
                Delta=Delta,
                n=n,
                dir_prefix=self._dir_prefix,
                log_level=self._log_level,
            )
            n_patches = len(dof_indices)
        else:
            n_patches = self._n_default_patches
            dof_indices = self._default_dof_subsets

        subsolvers = []
        for i in range(n_patches):
            subsolvers.append(
                self._create_subsolver(
                    c_vec=c_vec,
                    w_vec=w_vec,
                    Delta=Delta,
                    dir_prefix=self._dir_prefix,
                    log_level=self._log_level,
                    dof_indices=dof_indices[i]
            ))
        return subsolvers

    def optimize(self, w0_vec):
        self._save_w(w0_vec, "w_%04d" % 0)
        wn_vec = w0_vec.copy()

        Delta0 = self._Delta0_scal * self._Delta_max
        Delta_reset = self._Delta_reset_scal * self._Delta_max
        max_l1_difference = np.max(self._max_l1_differences)
        
        while Delta_reset / 2 >= max_l1_difference:
            Delta_reset /= 2

        max_Delta_reductions = np.rint(np.log2(Delta_reset / self._Delta_min)).astype(int) + 1

        fn, gn_vec = self._fdf(wn_vec)
        regn  = self._reg(wn_vec)
        aregn = self._alpha * regn
        objn  = fn + aregn

        self.log_headlines(0)
        self.log_iteration(
            0, objn, 0., 0., -1.,
            0, 'I', fn, aregn, 0.)

        LnablaF = np.inf

        for n in range(self._max_iter):
            self.log_headlines(n)

            c_vec = gn_vec / self._alpha
            subsolvers = self.create_subsolvers(c_vec, wn_vec, Delta0, n)
            assert len(subsolvers) >= 1

            admissible_set = AdmissibleSet()
            working_set = WorkingSet(len(subsolvers))
            
            for k in range(max_Delta_reductions):
                Deltak = Delta0 * 2**-k
                if working_set.empty() or Deltak < self._Delta_min:
                    break
                undiscarded_patches = working_set.get_undiscarded_patches()
                if k >= 1:
                    for pid in undiscarded_patches:
                        subsolvers[pid].update_radius(Deltak)
                lo_npredscal, lo_d = zip(*map(
                    lambda pid: subsolvers[pid].solve(n, k, regn),
                    undiscarded_patches)
                )               
                lo_pred = -np.array(list(lo_npredscal)) * self._alpha
                lo_ftrial = np.array(list(map(
                    lambda d: self._f(wn_vec + np.rint(d)), lo_d
                )))
                lo_regtrial = np.array(list(map(
                    lambda d: self._reg(wn_vec + np.rint(d)), lo_d
                )))
                lo_aregtrial = self._alpha * lo_regtrial
                lo_objtrial = lo_ftrial + lo_aregtrial
                lo_ared = objn - lo_objtrial

                for i, pid in enumerate(undiscarded_patches):
                    pred_positive = lo_pred[i] > 0.
                    code = 'D'        # D = Discard
                    if pred_positive and lo_ared[i] >= self._sigma * lo_pred[i]:
                        admissible_set.insert(
                            k, pid, lo_ared[i], lo_pred[i], np.rint(lo_d[i])
                        )
                        code = 'S'    # S = Sufficient decrease
                    elif pred_positive and \
                        (admissible_set.empty() or \
                        admissible_set.ared(*admissible_set.argmax_ared())) \
                        < self._sigma * lo_pred[i] + LnablaF * Deltak:
                        code = 'R'    # R = Reinsert
                        working_set.insert(k + 1, pid)
                    self.log_iteration(
                        n, lo_objtrial[i], lo_ared[i], lo_pred[i], Deltak, pid, 
                        code, fn, aregn, self._norm(np.rint(lo_d[i]))
                    )                
                    working_set.remove(k, pid)
            else:
                self._logger.info("!%4u   trust-region radius contracted." % n)
            if Deltak < self._Delta_min:
                self._logger.warning("!%4u   trust-region contraction, " \
                                     "incorrect computation of " \
                                     "max_Delta_reductions." % n)            
            if admissible_set.empty():
                self._logger.info("!%4u   set of admissible patches is empty." 
                                  % n)
                break
            
            dacc_vec = np.zeros_like(wn_vec)
            nacc = 0
            while not admissible_set.empty():
                k, pid = admissible_set.argmax_ared()
                d_vec_tmp = self.combine_update(
                    dacc_vec, admissible_set.d(k, pid)
                )
                fn_trial = self._f(wn_vec + d_vec_tmp)
                regn_trial = self._reg(wn_vec + d_vec_tmp)
                aregn_trial = self._alpha * regn_trial
                objn_trial  = fn_trial + aregn_trial
                if nacc == 0:
                    ared = admissible_set.ared(k, pid)
                    pred = admissible_set.pred(k, pid)
                    assert ared >= self._sigma * pred
                    if ared >= self._sigma_upper * pred:
                        Delta0 = 2**-(k - 1) * Delta0
                        if Delta0 / 2 >= max_l1_difference:
                            Delta0 /= 2
                    else:
                        Delta0 = 2**-k * Delta0
                if objn > objn_trial:
                    nacc += 1
                    self.log_iteration(
                        n, objn_trial, objn - objn_trial, 0., 0., pid, 'A',
                        fn, aregn, self._norm(d_vec_tmp)
                    )
                    dacc_vec = d_vec_tmp
                    objn = objn_trial
                else:
                    self.log_iteration(
                        n, objn_trial, objn - objn_trial, 0., 0., pid, 'R',
                        fn, aregn_trial, self._norm(d_vec_tmp)
                    )            
                admissible_set.remove(k, pid)
            Delta0 = np.max([Delta0, Delta_reset])
            assert nacc >= 1

            wn_vec += dacc_vec
            fn, gn_vec = self._fdf(wn_vec)
            regn = self._reg(wn_vec)
            aregn = self._alpha * regn
            objn  = fn + aregn
            self._save_w(wn_vec, "w_%04u" % (n + 1))            
        else:
            self._logger.info("Iteration limit (%04d) reached." % n)

        return wn_vec
    
    def combine_update(self, d_vec, dtrial_vec):
        # TODO: one superfluous copy involved -> can be optimized
        d_zero = d_vec == 0.       
        dboth_pos = (d_vec > 0.) & (dtrial_vec > 0.)
        dboth_neg = (d_vec < 0.) & (dtrial_vec < 0.)

        d_vec_combined = d_vec.copy()
        d_vec_combined[d_zero] += dtrial_vec[d_zero]
        d_vec_combined[dboth_pos] = np.maximum(
            d_vec[dboth_pos], dtrial_vec[dboth_pos]
        )
        d_vec_combined[dboth_neg] = np.minimum(
            d_vec[dboth_neg], dtrial_vec[dboth_neg]
        )
        return d_vec_combined





