"""@brief TODO: module documentation.

"""

import cv2
import imageio.v3 as iio
import importlib_resources
import logging
import numpy as np
from functools import cached_property
from pathlib import Path
from scipy.sparse import eye

# imports from this package
import src.choupi.pde as pde
import src.tve as tve
import src.tvh as tvh
import src.utility as utility

class Opt:
    """@brief TODO: describe class.
    """
    
    def __init__(self, 
                 nx_fine=64, 
                 nu=1e-3,
                 alpha=1e-3,
                 nx_fine_per_coarse=4,                 
                 dir_prefix=".",
                 wlim = np.array([0., 5.]),
                 use_tvh=False,
                 use_bnd=False,
                 use_fd_check=False,
                 use_noise=True,
                 log_level=logging.INFO):
        """@brief TODO: describe function.

        @param self TODO.
        @param nx_fine TODO.
        @param nu TODO.
        @param alpha TODO.
        @param nx_fine_per_coarse TODO.
        @param dir_prefix TODO.
        @param wlim TODO.
        @param use_tvh TODO.
        @param use_bnd TODO.
        @param use_fd_check TODO.
        @param use_noise TODO.
        @param log_level TODO.
        @return TODO.
        """
        
        assert nx_fine >= nx_fine_per_coarse
        assert nx_fine % nx_fine_per_coarse == 0

        self._nxtau = nx_fine
        self._nu = nu
        self._alpha = alpha
        self._nxh = nx_fine // nx_fine_per_coarse
        self._dir_prefix = dir_prefix
        self._wlim = wlim
        self._bnd = use_bnd
        self._fd_check = use_fd_check
        self._noise = use_noise

        self._setup_logging(dir_prefix, log_level)

        self._xlim = np.array([0., 1.])
        self._pde = pde.PDE(
            self._xlim, self._xlim, self._nxtau, self._nxtau, self._nu
        )
        self._tve = tve.TVe(
            self._xlim, self._xlim, self._nxtau, self._nxtau, dir_prefix,
            log_level
        )
        self._tvh = tvh.TVh(
            self._tve, self._nxh, self._nxh, self._dir_prefix, log_level
        ) if use_tvh else None

        self._log_parameters()
        self._setup_img_handling()

        self._save_w_normalized_as_png_img(self._wd_normalized, "wd")
        self._save_w_normalized_as_png_img(
            self._wd_normalized_noisy, "wd_noisy"
        )
        ud_as_w_vec = self._pde_w_dof_map.f2c @ utility.interpolate_vec2vec(
            self._ud, self._pde._CG1, self._pde._DG0
        )
        self._save_w_normalized_as_png_img(ud_as_w_vec, "ud")       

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
            str(path / "opt_choupi.log"), mode="a"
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
        
        self._logger.info("nxtau = %d" % self._nxtau)
        self._logger.info("nxh   = %d" % self._nxh)
        self._logger.info("alpha = %.4e" % self._alpha)
        self._logger.info("nu    = %.4e" % self._nu)
        self._logger.info("dir   = %s" % self._dir_prefix)
        self._logger.info("wmin  = %+d" % self._wlim.min().astype(np.int32))
        self._logger.info("wmax  = %+d" % self._wlim.max().astype(np.int32))
        self._logger.info("bnd   = %s" % self._bnd)
        self._logger.info("fdchk = %s" % self._fd_check)
        self._logger.info("tvh   = %s" % (self._tvh is not None))
        self._logger.info("noise = %s" % self._noise)

    def _setup_img_handling(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        assert self._wlim.size == 2
        np.testing.assert_array_equal(self._wlim.astype(np.int32), self._wlim)
        self._w_scal = (self._wlim.max() - self._wlim.min())**-1.
    
    def _load_w_choupi(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        n_choupi_img = 4096
        assert self._nxtau <= n_choupi_img
        fn_choupi = importlib_resources.files().joinpath(
            "choupi_%dx%d.tiff" % (n_choupi_img, n_choupi_img)
        )
        img = iio.imread(fn_choupi)
        img = cv2.resize(img, (self._nxtau, self._nxtau))
        img_gray = img / 255.
        return self._w_img_dof_map.img2dg0 @ img_gray.reshape(self._nxtau**2,) 

    def _create_wd_noisy(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        wd_vec_noisy = self._wd_normalized.copy()
        if self._noise:
            std_dev = 0.05
            gaussian_noise = np.random.normal(
                0., std_dev, self._wd_normalized.shape
            )
            wd_vec_noisy += gaussian_noise
            wd_vec_noisy = np.maximum(np.minimum(wd_vec_noisy, 1.), 0.)
        return wd_vec_noisy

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
        
        return np.ravel(np.sum(self._pde._MDGDG @ self._pde_w_dof_map.c2f @ eye(
            self._pde_w_dof_map.c2f.shape[1]
        ), axis=0))

    @cached_property
    def _wd_normalized(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._load_w_choupi()

    @cached_property
    def _wd_normalized_noisy(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._create_wd_noisy()

    @cached_property
    def _ud(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._pde.solve(
            self._pde_w_dof_map.c2f @ self._wd_normalized_noisy
        )
        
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
        return .5 * udiff.T @ self._pde._MCGCG @ udiff

    # BELOW: external interface, e.g. for trust-region algorithm.
    @cached_property
    def alpha_normalized(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._alpha * self._w_scal
    
    @cached_property
    def w_max_l1_difference(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._w_scal**-1 * (self._xlim.max() - self._xlim.min()) *\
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
        
        self._save_w_normalized_as_png_img(self._w_scal * w_vec, fn)

    def save_u4w(self, w_vec, fn):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @param fn TODO.
        @return TODO.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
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
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
        u = self._pde.solve(w_pde_normalized)
        return self._eval_j(u)

    def fu(self, w_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @return TODO.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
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
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
        u = self._pde.solve(w_pde_normalized)
        udiff = u - self._ud
        p = self._pde.solve_adjoint(udiff)
        g_vec = -self._pde._MCGDG.T @ p
        g_opt_vec = self._w_scal * self._pde_w_dof_map.c2f.T @ g_vec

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