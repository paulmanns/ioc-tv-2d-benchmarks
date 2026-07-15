"""@brief TODO: module documentation.

"""

import logging
import numpy as np

from pathlib import Path
from scipy.optimize import fmin_l_bfgs_b


class HeuristicInitializer:
    """@brief TODO: describe class.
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
        """@brief TODO: describe function.

        @param self TODO.
        @param f TODO.
        @param df TODO.
        @param fdf TODO.
        @param alpha TODO.
        @param rsmooth TODO.
        @param drsmooth TODO.
        @param rdrsmooth TODO.
        @param wlim TODO.
        @param dir_prefix TODO.
        @param log_level TODO.
        @return TODO.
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
        """@brief TODO: describe function.

        @param self TODO.
        @param log_dir_prefix TODO.
        @param log_level TODO.
        @return TODO.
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

    def _obj(self, w):
        """@brief TODO: describe function.

        @param self TODO.
        @param w TODO.
        @return TODO.
        """
        
        f, df = self._fdf(w)
        r, dr = self._rdrsmooth(w)
        return f + self._alpha * r, df + self._alpha * dr

    def solve_smooth_relaxation(self, w0):
        """@brief TODO: describe function.

        @param self TODO.
        @param w0 TODO.
        @return TODO.
        """
        
        assert w0.ndim == 1
        n_w = w0.size
        self._logger.info("Begin optimizing smooth relaxation.")
        wf, ff, info = fmin_l_bfgs_b(
            func=self._obj,
            x0=w0,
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