"""@brief TODO: module documentation.

"""

import cv2
import logging
import numpy as np
from functools import cached_property
from pathlib import Path
from scipy.sparse import eye

# dolfinx-related imports
import ufl
from dolfinx import fem

# imports from this package
import src.helmholtz.pde as pde
import src.tve as tve
import src.tvh as tvh
import src.utility as utility

class Opt:
    """@brief TODO: describe class.
    """
    
    def __init__(self, 
                 nx_fine=128, 
                 k0=6.*np.pi,
                 q=0.75,
                 u0_dir=np.array([0., 1.]),
                 alpha=1e-3,
                 nx_fine_per_coarse=4,                 
                 dir_prefix=".",
                 wlim = np.array([0., 2.]),
                 use_tvh=False,
                 use_bnd=True,
                 use_fd_check=False,
                 log_level=logging.INFO):
        """@brief TODO: describe function.

        @param self TODO.
        @param nx_fine TODO.
        @param k0 TODO.
        @param q TODO.
        @param u0_dir TODO.
        @param alpha TODO.
        @param nx_fine_per_coarse TODO.
        @param dir_prefix TODO.
        @param wlim TODO.
        @param use_tvh TODO.
        @param use_bnd TODO.
        @param use_fd_check TODO.
        @param log_level TODO.
        @return TODO.
        """
        
        assert nx_fine >= nx_fine_per_coarse
        assert nx_fine % nx_fine_per_coarse == 0

        self._xlim_pde = np.array([0., 2.])
        self._ylim_pde = np.array([0., 2.])
        self._xlim_scatterer = np.array([0.5,1.5])
        self._ylim_scatterer = np.array([0.5,1.5])
        self._xlim_cloakee = np.array([0.25,1.75])
        self._ylim_cloakee = np.array([1.6125,2.])

        self._nxpde = nx_fine * np.int32(
            (self._xlim_pde[1] - self._xlim_pde[0]) 
            // (self._xlim_scatterer[1] - self._xlim_scatterer[0])
        )
        self._nxtau = nx_fine
        self._k0 = k0
        self._q = q
        self._u0_dir = u0_dir
        self._alpha = alpha
        self._nxh = nx_fine // nx_fine_per_coarse
        self._dir_prefix = dir_prefix
        self._wlim = wlim
        self._bnd = use_bnd
        self._fd_check = use_fd_check

        self._xlim_pde = np.array([0., 2.])
        self._ylim_pde = np.array([0., 2.])
        self._xlim_scatterer = np.array([0.5,1.5])
        self._ylim_scatterer = np.array([0.5,1.5])
        self._xlim_cloakee = np.array([0.25,1.75])
        self._ylim_cloakee = np.array([1.6125,2.])

        self._setup_logging(dir_prefix, log_level)

        self._pde = pde.PDE(
            self._xlim_pde, self._ylim_pde, self._nxpde, self._nxpde,
            self._k0, self._q, self._u0_dir
        )

        self._tve = tve.TVe(
            self._xlim_scatterer, self._ylim_scatterer,
            self._nxtau, self._nxtau, dir_prefix,
            log_level
        )
        self._tvh = tvh.TVh(
            self._tve, self._nxh, self._nxh, self._dir_prefix, log_level
        ) if use_tvh else None

        self._log_parameters()
        self._setup_control_handling()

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
        
        self._logger.info("nxtau        =  %d" % self._nxtau)
        self._logger.info("nxh          =  %d" % self._nxh)
        self._logger.info("alpha        =  %.4e" % self._alpha)
        self._logger.info("k0           =  %.4e" % self._k0)
        self._logger.info("q            =  %.4e" % self._q)
        self._logger.info("u0 dir       =  (%.4e,%.4e)" 
                          % (self._u0_dir[0], self._u0_dir[1]))
        self._logger.info("PDE Domain x =  [%.4e,%.4e]"
                          % (self._xlim_pde[0],self._xlim_pde[1]))
        self._logger.info("PDE Domain y =  [%.4e,%.4e]"
                          % (self._ylim_pde[0],self._ylim_pde[1]))
        self._logger.info("SCT Domain x =  [%.4e,%.4e]"
                          % (self._xlim_scatterer[0],self._xlim_scatterer[1]))
        self._logger.info("SCT Domain y =  [%.4e,%.4e]"
                          % (self._ylim_scatterer[0],self._ylim_scatterer[1]))
        self._logger.info("CLK Domain x =  [%.4e,%.4e]"
                          % (self._xlim_cloakee[0],self._xlim_cloakee[1]))
        self._logger.info("CLK Domain y =  [%.4e,%.4e]"
                          % (self._ylim_cloakee[0],self._ylim_cloakee[1]))
        self._logger.info("dir          =  %s" % self._dir_prefix)
        self._logger.info("wmin         =  %+d" % self._wlim.min().astype(np.int32))
        self._logger.info("wmax         =  %+d" % self._wlim.max().astype(np.int32))
        self._logger.info("bnd          =  %s" % self._bnd)
        self._logger.info("fdchk        =  %s" % self._fd_check)
        self._logger.info("tvh          =  %s" % (self._tvh is not None))

    def _setup_control_handling(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        assert self._wlim.size == 2
        np.testing.assert_array_equal(self._wlim.astype(np.int32), self._wlim)
        self._w_scal = (self._wlim.max() - self._wlim.min())**-1.
    
    def _create_u0(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        ndof = self._pde._V_CG1.dofmap.index_map.size_global \
            * self._pde._V_CG1.dofmap.index_map_bs
        u0r = utility.project(self._pde._u0[0], self._pde._CG1r).x.array
        u0i = utility.project(self._pde._u0[1], self._pde._CG1i).x.array
        u0 = np.zeros((ndof,))
        u0[self._pde._CG1r2V_dofmap] = u0r
        u0[self._pde._CG1i2V_dofmap] = u0i
        assert ndof == (u0r.size + u0i.size)
        return u0

    def _create_cloakee_indicator(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        cloak_dofs = utility.filter_rectangle_dofs(
            self._xlim_cloakee, self._ylim_cloakee, self._pde._DG0)
        indicator = fem.Function(self._pde._DG0)
        indicator.x.array[:] = 0.
        indicator.x.array[cloak_dofs] = 1.
        return indicator

    def _create_MCGCG_cloakee(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        u = ufl.TrialFunction(self._pde._V_CG1)
        v = ufl.TestFunction(self._pde._V_CG1)
        ur, ui = ufl.split(u)
        vr, vi = ufl.split(v)
        return utility.assemble_csr(fem.form(
            ur*vr*self._cloakee_indicator*ufl.dx \
            + ui*vi*self._cloakee_indicator*ufl.dx
        ))

    @cached_property
    def _cloakee_indicator(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._create_cloakee_indicator()
    
    @cached_property
    def _u0(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._create_u0()
    
    @cached_property
    def _MCGCG_cloakee(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._create_MCGCG_cloakee()
    
    def _save_w_pde_normalized_as_png_img(self, w_pde_normalized, fn):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_pde_normalized TODO.
        @param fn TODO.
        @return TODO.
        """
        
        path = Path.cwd() / self._dir_prefix
        path.mkdir(parents=True, exist_ok=True) 
        path = path / ("%s.png" % fn)
        img = np.reshape(self._w_ext_img_dof_map.dg02img @ w_pde_normalized,
                         (self._nxpde, self._nxpde)) * 255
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
    def _w_ext_img_dof_map(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return utility.DG0ImageDofMap(
            self._pde._DG0, self._xlim_pde, self._ylim_pde,
            self._nxpde, self._nxpde)

    @cached_property
    def _pde_w_dof_map(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return utility.DG0DG0DofMap(
            self._pde._DG0, self.w_space,
                utility.filter_rectangle_dofs(
                    self._xlim_scatterer, self._ylim_scatterer, self._pde._DG0
            ))
    
    @cached_property
    def nw(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._tve._DG0.dofmap.index_map.size_global \
            * self._tve._DG0.dofmap.index_map_bs

    def _eval_j(self, u):
        """@brief TODO: describe function.

        @param self TODO.
        @param u TODO.
        @return TODO.
        """
        
        usum = u + self._u0
        return .5 * usum.T @ self._MCGCG_cloakee @ usum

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
        
        return self._w_scal**-1 \
            * (self._xlim_scatterer.max() - self._xlim_scatterer.min()) \
            * (self._ylim_scatterer.max() - self._ylim_scatterer.min())
    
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
    
    def save_w(self, w_vec, fn):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @param fn TODO.
        @return TODO.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
        self._save_w_pde_normalized_as_png_img(w_pde_normalized, fn)

    def save_u4w(self, w_vec, fn):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @param fn TODO.
        @return TODO.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
        u, _ = self._pde.solve(w_pde_normalized)
        usumr = u[self._pde._CG1r2V_dofmap] + self._u0[self._pde._CG1r2V_dofmap]
        usumi = u[self._pde._CG1i2V_dofmap] + self._u0[self._pde._CG1i2V_dofmap]
        ur_dg0 = (utility.interpolate_vec2vec(
            usumr, self._pde._CG1r, self._pde._DG0
        ) + 2.) / 4.5
        self._save_w_pde_normalized_as_png_img(ur_dg0, fn + "_r")
        ui_dg0 = (utility.interpolate_vec2vec(
            usumi, self._pde._CG1i, self._pde._DG0
        ) + 2.) / 4.5
        self._save_w_pde_normalized_as_png_img(ui_dg0, fn + "_i")        

    def f(self, w_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @return TODO.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
        u, _ = self._pde.solve(w_pde_normalized)
        return self._eval_j(u)

    def fu(self, w_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @return TODO.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
        u, _ = self._pde.solve(w_pde_normalized)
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
        u, Bw_csr = self._pde.solve(w_pde_normalized)
        usum = u + self._u0
        p_pde = self._pde.solve_adjoint(self._MCGCG_cloakee @ usum, u, Bw_csr)
        g_vec = self._w_scal * self._pde_w_dof_map.c2f.T @ p_pde

        if self._fd_check:
            utility.fd_check(self, g_vec, w_vec)

        if eval_f:
            return self._eval_j(u), g_vec
        else:
            return np.nan, g_vec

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
 