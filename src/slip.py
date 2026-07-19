"""@brief SLIP (Sequential Linear Integer Programming) algorithm for solving
integer optimization problems with total variation regularization with a
trust-region algorithm.
"""

import logging
import numpy as np
from pathlib import Path


class SLIP:
    """@brief Class for the SLIP (Sequential Linear Integer Programming)
    algorithm for solving integer optimization problems with total variation
    regularization with a trust-region algorithm.
    The function space convergence theory can be found in
    Manns, Paul, and Annika Schiemann. "On integer optimal control with total
    variation regularization on multidimensional domains." SIAM Journal on Control
    and Optimization 61.6 (2023): 3415-3441.
    """
    
    def __init__(
            self, 
            create_trs,
            f,
            df,
            fdf,
            reg,
            save_w,
            norm,
            alpha,
            Delta_min,
            Delta_max,
            sigma=1e-4,
            sigma_upper=1e-1,
            Delta0_scal=2**-3,
            Delta_reset_scal=2**-10,
            max_iter=4096,
            dir_prefix=".",
            log_level=logging.INFO
        ):
        """@brief Constructor for the SLIP (Sequential Linear Integer
        Programming) algorithm class.

        @param self Self.
        @param create_trs handle to factory method for the trust-region
        subproblem solver.
        @param f handle to the objective function.
        @param df handle to the gradient of the objective function.
        @param fdf handle to pair of objective function and its gradient.
        @param reg handle to the regularization term.
        @param save_w handle to the function for saving the solution to disk.
        @param norm handle to the norm function.
        @param alpha scaling parameter of the total variation regularization.
        @param Delta_min Smallest allowed trust-region radius before determining
        contraction. This can be set to the volume of the smallest cell of the
        DG0 finite element mesh for the control due to the integrality
        of the control function
        @param Delta_max Largest possible trust-region radius. This can be set
        to the volume of the domain times the the difference between maximum and
        minimum possible control values.
        @param sigma ratio of acceptance for the trust-region step.
        @param sigma_upper ratio of increase of the trust-region radius for
        the trust-region step (unless the step is below the reset threshold).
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
        self._f = f
        self._df = df
        self._fdf = fdf
        self._reg = reg
        self._save_w = save_w
        self._norm = norm
        self._alpha = alpha
        self._Delta_min = Delta_min
        self._Delta_max = Delta_max
        self._sigma = sigma
        self._sigma_upper = sigma_upper
        self._Delta0_scal = Delta0_scal
        self._Delta_reset_scal = Delta_reset_scal
        self._max_iter = max_iter
        self._dir_prefix = dir_prefix
        self._log_level = log_level
        self._setup_logging(dir_prefix, log_level)

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief Setup logging for the SLIP algorithm.

        @param self Self.
        @param log_dir_prefix Path prefix for the log file.
        @param log_level Logging level for the log file.
        @return nothing.
        """
        
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("slip")
        if not len(self._logger.handlers):
            self._log_file_handler = logging.FileHandler(
                str(path / "slip.log"), mode="a"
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

    def log_iteration(self, n, objn, ared, pred, Delta, accept=False,
                      fn=np.nan, aregn=np.nan, nrmdn=np.nan):
        """@brief Log the details of each iteration to the log file.

        @param self Self.
        @param n Outer iteration number.
        @param objn Objective function value.
        @param ared Actual reduction.
        @param pred Predicted reduction.
        @param Delta Trust-region radius.
        @param accept Whether the step was accepted.
        @param fn value of main part of objective.
        @param aregn value of scaled total variation regularization.
        @param nrmdn norm of step of control iterate.
        @return nothing.
        """
        
        if n % 10 == 0:
            self._logger.info("")
            extra = ""
            if not np.isnan(fn):
                extra = "             f"
            if not np.isnan(aregn):
                extra += "           aTV"
            if not np.isnan(nrmdn):
                extra += "           |d|"
            self._logger.info("    n            obj         ared         pred       Delta" 
                              + extra)
        with np.errstate(divide='ignore', invalid='ignore'):        
            if not np.isnan(fn):
                extra = "     %+.2e" % fn
            if not np.isnan(aregn):
                extra += "     %+.2e" % aregn         
            if not np.isnan(nrmdn):
                extra += "     %+.2e" % nrmdn         
            self._logger.info(("%s%4u   %+.5e   %+.3e   %+.3e   %+.2e" % (
                'A' if accept else ' ', 
                n, objn, ared, pred, Delta) + extra)
            )

    def optimize(self, w0_vec):
        """@brief Execytes the SLIP (Sequential Linear Integer Programming)
        algorithm for given initial control guess with values stored in
        w0_vec.

        @param self Self.
        @param w0_vec 1D np.array of values of initial control guess.
        @return 1D np.array of values of final accepted control iterate.
        """
        
        self._save_w(w0_vec, "w_%04d" % 0)
        wn_vec = w0_vec.copy()
        Delta0 = self._Delta0_scal * self._Delta_max
        Delta_reset = self._Delta_reset_scal * self._Delta_max
        Deltan = Delta0

        fn, gn_vec = self._fdf(wn_vec)
        regn  = self._reg(wn_vec)
        aregn = self._alpha * regn
        objn  = fn + aregn
        self.log_iteration(0, objn, 0., 0., -1., False, fn, aregn, 0.)

        subsolver = None
        step_accepted = False
        for n in range(self._max_iter):
            if step_accepted or subsolver is None:
                c_vec = gn_vec / self._alpha
                subsolver = self._create_subsolver(
                    c_vec=c_vec,
                    w_vec=wn_vec,
                    Delta=Deltan,
                    dir_prefix=self._dir_prefix,
                    log_level=self._log_level
                )
            else:
                subsolver.update_radius(Deltan)   
            k_ = np.rint(np.log(Delta0 / Deltan)/np.log(2.))
            negpredscal, dn_vec = subsolver.solve(n, k_, regn)
            pred = -negpredscal * self._alpha
            wtrial_vec = wn_vec + np.rint(dn_vec)
            ftrial = self._f(wtrial_vec)
            regtrial = self._reg(wtrial_vec)
            aregtrial = self._alpha * regtrial
            objtrial = ftrial + aregtrial

            ared = objn - objtrial
            nrmdn = self._norm(wtrial_vec - wn_vec)
            if pred <= 0:
                self.log_iteration(n + 1, objn, ared, pred, Deltan,
                                   accept=False, fn=fn, aregn=aregn,
                                   nrmdn=nrmdn)
                self._logger.info("Predicted reduction is zero.")
                break
            if ared >= self._sigma * pred:
                wn_vec = wtrial_vec
                fn = ftrial
                regn = regtrial
                aregn = aregtrial
                objn = objtrial
                gn_vec = self._df(wn_vec)
                step_accepted = True
                self.log_iteration(n + 1, objn, ared, pred, Deltan,
                                   accept=step_accepted, fn=fn, aregn=aregn,
                                   nrmdn=nrmdn)  
                if Deltan < Delta_reset:
                    Deltan = Delta_reset
                elif ared >= self._sigma_upper * pred:
                    Deltan = np.min([2 * Deltan, self._Delta_max])
                self._save_w(wn_vec, "w_%04u" % (n + 1))            
            else:
                step_accepted = False
                self.log_iteration(n + 1, objn, ared, pred, Deltan,
                                   accept=False, fn=fn, aregn=aregn,
                                   nrmdn=nrmdn)
                Deltan /= 2.
                self._logger.debug('Reject step.')
            if Deltan < self._Delta_min:
                step_accepted = False
                self._logger.info('Trust-region radius contracted.')
                break
        else:
            self._logger.info('Iteration limit reached.')
        return wn_vec
    
