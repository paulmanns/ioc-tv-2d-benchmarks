"""@brief TODO: module documentation.

"""

import cv2
import logging
import numpy as np
from functools import cached_property
from pathlib import Path
from scipy.sparse import eye

import ufl
from dolfinx import fem

# imports from this package
import src.ad.pde as pde
import src.tve as tve
import src.tvh as tvh
import src.utility as utility

class Opt:
    """@brief TODO: describe class.
    """
    
    def __init__(self, 
                 nx_fine=128,
                 alpha=1e-3,
                 nx_fine_per_coarse=4,
                 dir_prefix=".",
                 use_tvh=False,
                 use_bnd=False,
                 use_fd_check=False,
                 log_level=logging.INFO):
        """@brief TODO: describe function.

        @param self TODO.
        @param nx_fine TODO.
        @param alpha TODO.
        @param nx_fine_per_coarse TODO.
        @param dir_prefix TODO.
        @param use_tvh TODO.
        @param use_bnd TODO.
        @param use_fd_check TODO.
        @param log_level TODO.
        @return TODO.
        """
        
        assert nx_fine >= nx_fine_per_coarse
        assert nx_fine % nx_fine_per_coarse == 0

        self._nxtau = nx_fine
        self._alpha = alpha
        self._nxh = nx_fine // nx_fine_per_coarse
        self._dir_prefix = dir_prefix
        self._wlim = np.array([0., 1.])
        self._bnd = use_bnd
        self._fd_check = use_fd_check

        self._setup_logging(dir_prefix, log_level)

        self._xlim = np.array([0., 1.])
        self._pde = pde.PDE(
            self._xlim, self._xlim, self._nxtau, self._nxtau,
        )
        self._tve = tve.TVe(
            self._xlim, self._xlim, self._nxtau, self._nxtau, dir_prefix,
            log_level
        )
        self._tvh = tvh.TVh(
            self._tve, self._nxh, self._nxh, self._dir_prefix, log_level
        ) if use_tvh else None

        self._log_parameters()    

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief TODO: describe function.

        @param self TODO.
        @param log_dir_prefix TODO.
        @param log_level TODO.
        @return TODO.
        """
        
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("opt")
        self._log_file_handler = logging.FileHandler(
            str(path / "opt.log"), mode="a"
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

    def _log_parameters(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        self._logger.info("nxtau  = %d" % self._nxtau)
        self._logger.info("nxh    = %d" % self._nxh)
        self._logger.info("alpha  = %.4e" % self._alpha)
        self._logger.info("dir   = %s" % self._dir_prefix)        
        self._logger.info("wmin  = %+d" % self._wlim.min().astype(np.int32))
        self._logger.info("wmax  = %+d" % self._wlim.max().astype(np.int32))
        self._logger.info("bnd   = %s" % self._bnd)
        self._logger.info("fdchk = %s" % self._fd_check)
        self._logger.info("tvh   = %s" % (self._tvh is not None))

    def _save_w_normalized_as_png_img(self, w_normalized_vec, fn):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_normalized_vec TODO.
        @param fn TODO.
        @return TODO.
        """
        
        path = Path.cwd() / self._dir_prefix
        path.mkdir(parents=True, exist_ok=True) 
        path = path / ("%s.png" % fn)
        img = np.reshape(self._w_img_dof_map.dg02img @ w_normalized_vec,
                         (self._nxtau, self._nxtau)) * 255
        cv2.imwrite(str(path), np.rint(img).astype(np.uint8))

    def _compute_w_cell_volumes(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return np.ravel(np.sum(
            self._pde._MDG0DG0 @ self._pde_w_dof_map.c2f @ eye(
            self._pde_w_dof_map.c2f.shape[1]
        ), axis=0))
    
    def _ud_fun(self, x):
        """@brief TODO: describe function.

        @param self TODO.
        @param x TODO.
        @return TODO.
        """
        
        bottom_left = (x[0] <= 0.35) & (x[1] <= 0.35)
        return bottom_left * 2.5 \
            + (~bottom_left) * ( \
                -4.*(x[0] - 0.35)**3 - 6.*(x[1] - 0.35)**3
            )

    def _compute_ud(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        wd = fem.Function(self._pde._DG0)
        x = ufl.SpatialCoordinate(self._pde._mesh)
        wd.interpolate(self._ud_fun)
        c1var = fem.Function(self._pde._CG1_2D)        
        c1var.sub(0).interpolate(lambda x: -x[1])
        c1var.sub(1).interpolate(lambda x: 2.*x[0])
        c1temp = self._pde._c1
        self._pde._c1 = c1var
        ud_vec = self._pde.solve(wd.x.array)
        self._pde._c1 = c1temp
        return ud_vec

    @cached_property
    def _ud(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._compute_ud()
        
    @cached_property
    def _w_img_dof_map(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return utility.DG0OnSqrImageDofMap(self.w_space)      

    @cached_property
    def _pde_w_dof_map(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return utility.DG0DG0DofMap(self._pde._DG0, self.w_space)

    def _eval_j(self, u):
        """@brief TODO: describe function.

        @param self TODO.
        @param u TODO.
        @return TODO.
        """
        
        udiff = u - self._ud
        return .5 * udiff.T @ self._pde._MCG1CG1 @ udiff

    # BELOW: external interface, e.g. for trust-region algorithm.
    @cached_property
    def alpha_normalized(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._alpha
    
    @cached_property
    def w_max_l1_difference(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return (self._xlim.max() - self._xlim.min()) *\
            (self._xlim.max() - self._xlim.min())
    
    @cached_property
    def w_cell_volumes(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._compute_w_cell_volumes()
    
    @property
    def w_space(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._tve._DG0

    @cached_property
    def nw(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._tve._DG0.dofmap.index_map.size_global \
            * self._tve._DG0.dofmap.index_map_bs

    def save_w(self, w_vec, fn):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @param fn TODO.
        @return TODO.
        """
        
        self._save_w_normalized_as_png_img(w_vec, fn)

    def save_u4w(self, w_vec, fn):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @param fn TODO.
        @return TODO.
        """
        
        w_pde_normalized = self._pde_w_dof_map.c2f @ w_vec
        u = self._pde.solve(w_pde_normalized)
        u_as_w_vec = self._pde_w_dof_map.f2c @ utility.interpolate_vec2vec(
            u, self._pde._CG1, self._pde._DG0
        )
        self._save_w_normalized_as_png_img(u_as_w_vec, fn)

    def f(self, w_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @return TODO.
        """
        
        w_pde_normalized = self._pde_w_dof_map.c2f @ w_vec
        u = self._pde.solve(w_pde_normalized)
        return self._eval_j(u)

    def fu(self, w_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @return TODO.
        """
        
        w_pde_normalized = self._pde_w_dof_map.c2f @ w_vec
        u = self._pde.solve(w_pde_normalized)
        return self._eval_j(u), u

    def df(self, w_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @return TODO.
        """
        
        _, g_vec = self.fdf(w_vec, eval_f=False)
        return g_vec

    def fdf(self, w_vec, eval_f=True):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @param eval_f TODO.
        @return TODO.
        """
        
        w_pde_normalized = self._pde_w_dof_map.c2f @ w_vec
        u = self._pde.solve(w_pde_normalized)
        udiff = u - self._ud
        p = self._pde.solve_adjoint(w_pde_normalized, u, udiff)
        g_opt_vec = self._pde_w_dof_map.c2f.T @ p

        if self._fd_check:
            utility.fd_check(self, g_opt_vec, w_vec)

        if eval_f:
            return self._eval_j(u), g_opt_vec
        else:
            return np.nan, g_opt_vec

    def reg(self, w_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @return TODO.
        """
        
        return np.max(np.array([
            self._tve.eval_tve(w_vec, True, self._bnd),
            self._tvh.eval_tvh(w_vec, self._bnd)[0]
                if self._tvh is not None else 0.
        ]))
    
    def L1_norm(self, w_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @return TODO.
        """
        
        return np.linalg.norm(
            np.multiply(self.w_cell_volumes, np.abs(w_vec)), 1
        )