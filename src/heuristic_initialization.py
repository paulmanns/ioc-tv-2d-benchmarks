"""@brief Heuristic initialization of the control function for the SLIP
algorithm by NLP-based relaxation.
"""

import logging
import numpy as np

from pathlib import Path
from scipy.optimize import fmin_l_bfgs_b


class HeuristicInitializer:
    """@brief Heuristic initializer class that implements the solution of a
    NLP-based relaxation by the L-BFGS-B algorithm from scipy.
    """
    
    def __init__(self,
                 f,
                 df,
                 fdf,
                 alpha,
                 rsmooth,
                 drsmooth,
                 rdrsmooth,
                 wlim,
                 dir_prefix=".",
                 log_level=logging.INFO):
        """@brief Constructor of the HeuristicInitializer class

        @param self Self.
        @param f handle to the main objective function.
        @param df handle to the gradient of the main objective function.
        @param fdf handle to pair of main objective function and its gradient.
        @param alpha scaling parameter of the total variation regularization.
        @param rsmooth handle to smoothed regularizer.
        @param drsmooth handle to the gradient of the smoothed regularizer.
        @param rdrsmooth handle to pair of smoothed regularizer and its gradient.
        @param wlim 1D np.array with two entries of control function value limits.
        @param dir_prefix Directory prefix for logging.
        @param log_level Logging level.
        @return nothing.
        """
        
        self._f = f
        self._df = df
        self._fdf = fdf
        self._alpha = alpha
        self._rsmooth = rsmooth
        self._drsmooth = drsmooth
        self._rdrsmooth = rdrsmooth
        self._wlim = wlim
        self._setup_logging(dir_prefix, log_level)

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief Sets up logging for the HeuristicInitializer class.

        @param self Self.
        @param log_dir_prefix Path prefix for the log file.
        @param log_level Logging level for the log file.
        @return nothing.
        """
        
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("heuristic_initializer")
        self._log_file_handler = logging.FileHandler(
            str(path / "heuristic_initializer.log"), mode="a"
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

    def _obj(self, w_vec):
        """@brief Full objective (main + scaled regularizer) function.

        @param self Self.
        @param w 1D np.array of input control function.
        @return return pair full objective and its gradient.
        """
        
        f, df = self._fdf(w_vec)
        r, dr = self._rdrsmooth(w_vec)
        return f + self._alpha * r, df + self._alpha * dr

    def solve_smooth_relaxation(self, w0_vec):
        """@brief Solves the smooth relaxation using L-BFGS-B with the
        initial control guess values in w0_vec.
        
        @param self Self.
        @param w0_vec 1D np.array of values of initial control guess.
        @return 1D np.array of values of final accepted control iterate.
        """
        
        assert w0_vec.ndim == 1
        n_w = w0_vec.size
        self._logger.info("Begin optimizing smooth relaxation.")
        wf, ff, info = fmin_l_bfgs_b(
            func=self._obj,
            x0=w0_vec,
            fprime=None,
            bounds=[(np.min(self._wlim),np.max(self._wlim)) for i in range(n_w)],
            maxiter=1000,
            pgtol=1e-7
        )
        self._logger.info("End optimizing smooth relaxation.")
        self._logger.info("termination: %s" % info['task'])
        self._logger.info("final f: %.2e" % self._f(wf))
        self._logger.info("final r: %.2e" % self._rsmooth(wf))
        self._logger.info("final o: %.2e" % ff)
        self._logger.info("nit:         %04u" % info['nit'])
        self._logger.info("warnflag:    %u" % info['warnflag'])
        return wf