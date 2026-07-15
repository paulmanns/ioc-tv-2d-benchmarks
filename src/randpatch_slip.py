"""@brief TODO: module documentation.

"""

from functools import cached_property
import logging
import numpy as np
from pathlib import Path


class RandomPatchSLIP:
    """@brief TODO: describe class.
    """
    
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
        """@brief TODO: describe function.

        @param self TODO.
        @param create_trs TODO.
        @param n_default_patches TODO.
        @param default_dof_subsets TODO.
        @param f TODO.
        @param df TODO.
        @param fdf TODO.
        @param reg TODO.
        @param save_w TODO.
        @param norm TODO.
        @param alpha TODO.
        @param Delta_min TODO.
        @param Delta_max TODO.
        @param max_l1_differences TODO.
        @param create_dof_subsets TODO.
        @param sigma TODO.
        @param sigma_upper TODO.
        @param Delta0_scal TODO.
        @param Delta_reset_scal TODO.
        @param max_iter TODO.
        @param dir_prefix TODO.
        @param log_level TODO.
        @return TODO.
        """
        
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
        self._patch_select_metric = "dof"
        self._setup_logging(dir_prefix, log_level)

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief TODO: describe function.

        @param self TODO.
        @param log_dir_prefix TODO.
        @param log_level TODO.
        @return TODO.
        """
        
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("randpatch_slip")
        self._log_file_handler = logging.FileHandler(
            str(path / "randpatch_slip.log"), mode="a"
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
            """@brief TODO: describe function.

            @param self TODO.
            @param n TODO.
            @return TODO.
            """
            
            self._logger.info("")
            if n % 10 == 0:
                self._logger.info("    n            obj         ared         pred       Delta" 
                                + "    pid             f           aTV           |d|")
                self._logger.info("")

    def log_iteration(self, n, objn, ared, pred, Delta, pid, code, 
                      fn, aregn, nrmdn):
        """@brief TODO: describe function.

        @param self TODO.
        @param n TODO.
        @param objn TODO.
        @param ared TODO.
        @param pred TODO.
        @param Delta TODO.
        @param pid TODO.
        @param code TODO.
        @param fn TODO.
        @param aregn TODO.
        @param nrmdn TODO.
        @return TODO.
        """
        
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
        """@brief TODO: describe function.

        @param self TODO.
        @param c_vec TODO.
        @param w_vec TODO.
        @param Delta TODO.
        @param n TODO.
        @return TODO.
        """
        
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
        """@brief TODO: describe function.

        @param self TODO.
        @param w0_vec TODO.
        @return TODO.
        """
        
        self._save_w(w0_vec, "w_%04d" % 0)
        wn_vec = w0_vec.copy()

        Delta0            = self._Delta0_scal * self._Delta_max
        Delta_reset       = self._Delta_reset_scal * self._Delta_max
        max_l1_difference = np.max(self._max_l1_differences)
        
        while Delta_reset / 2 >= max_l1_difference:
            Delta_reset /= 2
        
        fn, gn_vec = self._fdf(wn_vec)
        regn       = self._reg(wn_vec)
        aregn      = self._alpha * regn
        objn       = fn + aregn

        c_vec      = gn_vec / self._alpha
        
        self.log_headlines(0)
        self.log_iteration(
            0, objn, 0., 0., -1.,
            0, 'I', fn, aregn, 0.)

        LnablaF = np.inf
        kappa   = 1.e-4
        

        n_patches = 0
        stop_crit = np.zeros((n_patches,), dtype=bool)
        for n in range(self._max_iter):
            self.log_headlines(n)

            c_vec      = gn_vec / self._alpha
            subsolvers = self.create_subsolvers(c_vec, wn_vec, Delta0, n)
            n_patches_ = len(subsolvers)

            if n_patches_ != n_patches:
                stop_crit = np.zeros((n_patches_), dtype=bool)
                n_patches = n_patches_

            probabilities = np.zeros(n_patches,)
            assert n_patches >= 1
            for i in range(n_patches): 
                probabilities[i] = \
                    subsolvers[i].compute_patch_selection_score(
                        self._patch_select_metric
                    )
            probabilities[stop_crit] = 0.
            Dn = np.random.choice(
                n_patches, 1,
                p=(probabilities/np.sum(probabilities))
            )[0]
            
            max_Delta_reductions = np.rint(np.log2(Delta0 / self._Delta_min)).astype(int) + 1                    
            for k in range(max_Delta_reductions):
                Deltak = Delta0 * 2**-k

                if Deltak < self._Delta_min:
                    break
                
                if Deltak != Delta0:
                    subsolvers[Dn].update_radius(Deltak)
                
                (npredscal, d) = subsolvers[Dn].solve(n, k, regn)
                
                pred            = -npredscal * self._alpha
                ftrial          = self._f(wn_vec + np.rint(d))
                regtrial        = self._reg(wn_vec + np.rint(d))
                aregtrial       = self._alpha * regtrial
                objtrial        = ftrial + aregtrial
                ared            = objn - objtrial
                pred_positive   = pred > kappa

                code = 'D'        # D = Discard
                if pred_positive and ared >= self._sigma * pred:
                    wn_vec  += np.rint(d)
                    code = 'S'    # S = Sufficient decrease
                    stop_crit[:] = False
                    Delta0 = 2**-(k - 1) * Delta0                    
                    if Delta0 / 2 >= max_l1_difference:
                        Delta0 /= 2
                elif not pred_positive:
                    kappa *= 0.5
                    code = 'R'    # R = Rejected
                self.log_iteration(
                    n, objtrial, ared, pred, Deltak, Dn, 
                    code, fn, aregn, self._norm(np.rint(d))
                )                
                if code == 'S':
                    break
            else:
                stop_crit[Dn] = 1
                self._logger.info("!%4u   trust-region radius contracted." % n)
            if Deltak < self._Delta_min:
                self._logger.warning("!%4u   trust-region contraction, " \
                                     "incorrect computation of " \
                                     "max_Delta_reductions." % n)            
            
            Delta0 = np.max([Delta0, Delta_reset])
        
            if np.sum(stop_crit) == n_patches:
                self._logger.info("!%4u   trust-region radius contracted on "
                                  "all patches." % n)
                break

            fn, gn_vec = self._fdf(wn_vec)
            regn       = self._reg(wn_vec)
            aregn      = self._alpha * regn
            objn       = fn + aregn
            self._save_w(wn_vec, "w_%04u" % (n + 1))            
        else:
            self._logger.info("Iteration limit (%04d) reached." % n)

        return wn_vec
    
    def combine_update(self, d_vec, dtrial_vec):
        # TODO: one superfluous copy involved -> can be optimized
        """@brief TODO: describe function.

        @param self TODO.
        @param d_vec TODO.
        @param dtrial_vec TODO.
        @return TODO.
        """
        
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





