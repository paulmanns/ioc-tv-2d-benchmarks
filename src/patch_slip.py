"""@brief SLIP (Sequential Linear Integer Programming) algorithm for solving
integer optimization problems with total variation regularization with a
trust-region algorithm on patches.
"""

import logging
import numpy as np
from pathlib import Path


class AdmissibleSet:
    """@brief Admissible set of patches for the Patch-SLIP algorithm; see
    Baraldi and Manns 2025. It is a container for a dictionary that maps a pair
    of inner iteration k and patch-id pid to actual reduction, predicted
    reduction and the corresponding step of the control iterate
    that were achieved for (k, pid).
    """
    
    def __init__(self):
        """@brief Initializes the admissible set as empty.

        @param self Self.
        @return nothing.
        """
        
        self._data = dict()

    def insert(self, k, pid, ared, pred, d):
        """@brief Inserts a pair of inner iteration k and patch-id pid
         as key into the admissible set. The corresponding values are the actual reduction, predicted reduction,

        @param self Self.
        @param k Inner iteration.
        @param pid Patch-id.
        @param ared Actual reduction.
        @param pred Predicted reduction.
        @param d 1D np.array of values of orresponding step of the control
        iterate.
        @return nothing.
        """
        
        assert (k, pid) not in self._data
        self._data[(k, pid)] = (ared, pred, d)

    def remove(self, k, pid):
        """@brief Removes the entry for a pair of inner iteration k and
        patch-id pid from the admissible set.

        @param self Self.
        @param k Inner iteration.
        @param pid Patch-id.
        @return nothing.
        """
        
        self._data.pop((k, pid))

    def ared(self, k, pid):
        """@brief Retrieves the actual reduction for a pair of inner iteration
        k and patch-id pid.

        @param self Self.
        @param k Inner iteration.
        @param pid Patch-id.
        @return Actual reduction.
        """
        
        return self._data[(k, pid)][0]

    def pred(self, k, pid):
        """@brief Retrieves the predicted reduction for a pair of inner iteration
        k and patch-id pid.

        @param self Self.
        @param k Inner iteration.
        @param pid Patch-id.
        @return Predicted reduction.
        """
        
        return self._data[(k, pid)][1]
        
    def d(self, k, pid):
        """@brief Retrieves the values of the corresponding step of the control
        iterate for a pair of inner iteration k and patch-id pid.

        @param self Self.
        @param k Inner iteration.
        @param pid Patch-id.
        @return 1D np.array of values of the corresponding step of the control
        iterate.
        """
        
        return self._data[(k, pid)][2]

    def argmax_ared(self):
        """@brief Returns the pair of inner iteration k and patch-id pid
        for which the actual reduction is maximal within the admissible set.

        @param self Self.
        @return Pair of maximizing inner iteration k and patch-id pid.
        """
        
        return max(self._data, key=lambda k: self._data.get(k)[0])
    
    def empty(self):
        """@brief Checks if the admissible set is empty.

        @param self Self.
        @return True if the admissible set is empty, False otherwise.
        """
        
        return len(self._data) == 0


class WorkingSet:
    """@brief Working set of patches for the Patch-SLIP algorithm; see
    Baraldi and Manns 2025. Contains a set of pairs of inner iteration k
    and patch-id pid, for which the subproblems have to be solved within
    the current outer iteration of the Patch-SLIP algorithm.
    """
    
    def __init__(self, npatches):
        """@brief Initializes the working set with inner iteration 0
        and the patch-id for all patches.

        @param self Self.
        @param npatches Number of patches.
        @return nothing.
        """
        
        self._data = {(0, pid) for pid in range(npatches)}

    def insert(self, k, pid):
        """@brief Inserts a pair of inner iteration k and patch-id pid into
        the working set.

        @param self Self.
        @param k Inner iteration.
        @param pid Patch-id.
        @return nothing.
        """
        
        self._data.add((k, pid))

    def remove(self, k, pid):
        """@brief Removes a pair of inner iteration k and patch-id from
        the working set.

        @param self Self.
        @param k Inner iteration.
        @param pid Patch-id.
        @return nothing.
        """
        
        self._data.remove((k, pid))

    def empty(self):
        """@brief Checks if the working set is empty.

        @param self Self.
        @return True if the working set is empty, False otherwise.
        """
        
        return len(self._data) == 0

    def get_undiscarded_patches(self):
        """@brief Returns the patch-ids of the patches that are currently in
        the working set.

        @param self Self.
        @return Set of patch-ids.
        """
        
        return set([pid for (k, pid) in self._data])
    

class PatchSLIP:
    """@brief Class for Patch-SLIP for solving integer optimization problems
    with total variation regularization with a trust-region algorithm on
    patches (subdomains of the control domain).

    The function space convergence theory can be found in the article
    Baraldi, Robert, and Paul Manns. "Domain decomposition for integer
    optimal control with total variation regularization." 
    SIAM Journal on Control and Optimization 63.6 (2025): 3825-3855.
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
            only_use_greedy_step=False,
            dir_prefix=".",
            log_level=logging.INFO
        ):
        """@brief Constructor for the Patch-SLIP (Sequential Linear
        Integer Programming) algorithm class.

        @param self Self.
        @param create_trs handle to create the trust-region subproblem solver.
        @param n_default_patches number of patches if no function for patch
        creation is given.
        @param default_dof_subsets subsets of degrees of freedom of the DG0
        control function that define the patches if no function for patch
        creation is given.
        @param f handle to the objective function.
        @param df handle to the gradient of the objective function.
        @param fdf handle to pair of objective function and its gradient.
        @param reg handle to the regularization term.
        @param save_w handle to the function for saving the solution to disk.
        @param norm handle to the norm function.
        @param alpha scaling parameter of the total variation regularization..
        @param Delta_min Smallest allowed trust-region radius before determining
        contraction. This can be set to the volume of the smallest cell of the
        DG0 finite element mesh for the control due to the integrality
        of the control function
        @param Delta_max Largest possible trust-region radius. This can be set
        to the volume of the domain times the the difference between maximum and
        minimum possible control values.
        @param max_l1_differences Maximum L1-norm differences of the control
        function per patch between two consecutive iterations.
        @param create_dof_subsets handle to the function for creating subsets of
        degrees of freedom, which define the patches for the randomized patch
        SLIP algorithm (resorting to default_dof_subsets if None).
        @param sigma ratio of acceptance for the trust-region step.
        @param sigma_upper unused.
        @param Delta0_scal fraction of Delta_max that is used as the initial
        trust-region radius.
        @param Delta_reset_scal fraction of Delta_max that is used as the reset
        trust-region radius.
        @param max_iter maximum number of iterations.
        @param dir_prefix directory prefix for logging.
        @param log_level logging level.
        @return nothing.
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
        self._only_use_greedy_step = only_use_greedy_step
        self._dir_prefix = dir_prefix
        self._log_level = log_level
        self._setup_logging(dir_prefix, log_level)

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief Setup logging for the RandPatch_SLIP algorithm.

        @param self Self.
        @param log_dir_prefix Path prefix for the log file.
        @param log_level Logging level for the log file.
        @return nothing.
        """
        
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
            """@brief Put intermediate headlines to logfile to get output that is
            easier to read.

            @param self Self.
            @param n Outer iteration index.
            @return nothing.
            """
            
            self._logger.info("")
            if n % 10 == 0:
                self._logger.info("    n            obj         ared         pred       Delta" 
                                + "    pid             f           aTV           |d|")
                self._logger.info("")

    def log_iteration(self, n, objn, ared, pred, Delta, pid, code, 
                      fn, aregn, nrmdn):
        """@brief Log the details of each iteration to the log file.

        @param self Self.
        @param n Outer iteration index.
        @param objn Objective function value.
        @param ared Actual reduction.
        @param pred Predicted reduction.
        @param Delta Trust-region radius.
        @param pid Patch ID.
        @param code Step acceptance code.
        @param fn Value of main part of objective.
        @param aregn Value of scaled total variation regularization.
        @param nrmdn Norm of step of control iterate.
        @return nothing.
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
        """@brief Create the trust-region subsolvers for the patches using the
        provided handles to create patches / determine the degrees of freedom
        of the patches and to create the subsolver based on them. Resorts to
        default patches if there is no handle for creating the patches given.

        @param self Self.
        @param c_vec 1D np.array of coefficients for the linear objective term.
        @param w_vec 1D np.array of values for the DG0 control function.
        @param Delta Trust-region radius.
        @param n Outer iteration index.
        @return List of created trust-region subsolvers.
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
        """@brief Executes Patch-SLIP for given initial control guess
        with values stored in w0_vec.

        @param self Self.
        @param w0_vec 1D np.array of values of initial control guess.
        @return 1D np.array of values of final accepted control iterate.
        """
        
        self._save_w(w0_vec, "w_%04d" % 0)
        wn_vec = w0_vec.copy()

        Delta0 = self._Delta0_scal * self._Delta_max
        Delta_reset = self._Delta_reset_scal * self._Delta_max
        max_l1_difference = np.max(self._max_l1_differences)
        
        while Delta_reset / 2 >= max_l1_difference:
            Delta_reset /= 2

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
            
            max_Delta_reductions = np.rint(np.log2(Delta0 / self._Delta_min)).astype(int) + 1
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
            while not admissible_set.empty() \
                    and ((not self._only_use_greedy_step) or nacc == 0):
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
        """@brief Combines two updates / steps of the control iterate into one.

        @param self Self.
        @param d_vec 1D np.array of first control step.
        @param dtrial_vec 1D np.array of second control step.
        @return 1D np.array of combined control step.
        """
        
        # One superfluous copy involved that is difficult to avoid
        # in python -> may be optimized.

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





