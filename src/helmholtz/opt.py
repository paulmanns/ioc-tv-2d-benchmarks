"""@brief Implements the optimization problem information for the example
Helmholtz from the paper

Baraldi, Manns, Moesezahl, and Severitt." Randomization and performance
improvement for integer optimal control with total variation regularization. (2026)
"""

import cv2
import logging
import numpy as np
from functools import cached_property
from pathlib import Path
from scipy.sparse import eye

import ufl
from dolfinx import fem

import src.helmholtz.pde as pde
import src.tve as tve
import src.tvh as tvh
import src.utility as utility

class Opt:
    """@brief Optimization problem information, implements the attributes and
    methods that are required by the algorithms. Integrates the different meshes
    for PDE, control, and TV-regularization. This class / interface
    implementation is for the example Helmholtz from Baraldi, Manns, Moesezahl,
    and Severitt 2026.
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
        """@brief Constructor of OPT object

        @param self Self.
        @param nx_fine Number of square cells in x- and y-direction for the
        fine grid (the tau-grid in terms of Schiemann and Manns 2025 is a subset
        of this grid that is obtained after restricting to the control domain).
        @param k0 Wave number for the Helmholtz equation.
        @param q Scaling for control input in (bi)linear terms in the Helmholtz
        equation.
        @param u0_dir 1D np.array with two entries that contains the direction
        vector of the incident wave for the Helmholtz equation and the desired
        state for the tracking-type term.
        @param alpha Scaling coefficient for the TV-regularization.
        @param nx_fine_per_coarse Number of square cells in x- and y-direction
        of the tau-grid that are combined into one cell of the h-grid, used
        when use_tvh = True.
        @param dir_prefix Directory prefix for logging.
        @param wlim 1D np.array with two entries that are lower and upper limit
        for the contiguous set of integers that are the admissible control
        realizations.
        @param use_tvh Flag indicating if the convergent discretization from
        Schiemann and Manns 2025 is used.
        @param use_bnd Flag indicating if a homogeneous Dirichlet boundary
        condition is used for the TV-regularization term.
        @param use_fd_check Flag indicating if finite-difference references are
        computed when the gradient of the main part of the objective is
        evaluated.
        @param log_level Logging level.
        @return Nothing.    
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
        self._setup_control_scaling()

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief Setup logging for the OPT class.

        @param self Self.
        @param log_dir_prefix Path prefix for the log file.
        @param log_level Logging level for the log file.
        @return Nothing.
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
        """@brief Write the configuration parameters of this OPT instance to
        the logfile.

        @param self Self.
        @return Nothing.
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

    def _setup_control_scaling(self):
        """@brief Checks if the bounds in wlim passed to the constructor are
        integers (stored as floats) and sets up the scaling for the control
        in the total variation term.

        @param self Self.
        @return Nothing.
        """
        
        assert self._wlim.size == 2
        np.testing.assert_array_equal(self._wlim.astype(np.int32), self._wlim)
        self._w_scal = (self._wlim.max() - self._wlim.min())**-1.
    
    def _create_u0(self):
        """@brief Creates a 1D np.array of values for dofs for the vector-valued
        (complex) CG1 ansatz for the state of the Helmholtz PDE of the incident
        wave.

        @param self Self.
        @return The computed 1D np.array.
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
        """@brief Creates a $\\{0,1\\}$-valued indicator function (DG0 ansatz on
        the PDE-mesh) for the indicator function of the cloaked region.

        @param self Self.
        @return The computed indicator function.
        """
        
        cloak_dofs = utility.filter_rectangle_dofs(
            self._xlim_cloakee, self._ylim_cloakee, self._pde._DG0)
        indicator = fem.Function(self._pde._DG0)
        indicator.x.array[:] = 0.
        indicator.x.array[cloak_dofs] = 1.
        return indicator

    def _create_MCGCG_cloakee(self):
        """@brief Creates mass matrix for an inner product of two DG0 functions
        restricted to the cloaked region.

        @param self Self.
        @return The assembled mass matrix in CSR format.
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
        """@brief Cached $\\{0,1\\}$-valued indicator function (DG0 ansatz on
        the PDE-mesh) for the indicator function of the cloaked region.

        @param self Self.
        @return The computed indicator function.
        """
        
        return self._create_cloakee_indicator()
    
    @cached_property
    def _u0(self):
        """@brief Cached 1D np.array of values for dofs for the vector-valued
        (complex) CG1 ansatz for the state of the Helmholtz PDE of the
        incident wave.

        @param self Self.
        @return The 1D np.array of dofs.
        """

        return self._create_u0()
    
    @cached_property
    def _MCGCG_cloakee(self):
        """@brief Cached mass matrix for an inner product of two DG0 functions
        restricted to the cloaked region.

        @param self Self.
        @return The assembled mass matrix in CSR format.
        """
        
        return self._create_MCGCG_cloakee()
    
    def _save_w_pde_normalized_as_png_img(self, w_pde_normalized, fn):
        """@brief Save given normalized control (to $[0,1]$) to file with given
        filename as grayscale PNG image.

        @param self Self.
        @param w_normalized_vec 1D np.array of values in [0,1] of DG0 function.
        @param fn Filename (without suffix) to save the PNG image to.
        @return Nothing.
        """        

        path = Path.cwd() / self._dir_prefix
        path.mkdir(parents=True, exist_ok=True) 
        path = path / ("%s.png" % fn)
        img = np.reshape(self._w_ext_img_dof_map.dg02img @ w_pde_normalized,
                         (self._nxpde, self._nxpde)) * 255
        cv2.imwrite(str(path), np.rint(img).astype(np.uint8))

    def _compute_w_cell_volumes(self):
        """@brief Compute the cell volumes of the cells of the DG0 control
        function w.

        @param self Self.
        @return 1D np.array of cell volumes in the same order as the values /
        dofs in the 1D arrays corresponding to DG0 functions.
        """
        
        return np.ravel(np.sum(self._pde._MDGDG @ self._pde_w_dof_map.c2f @ eye(
            self._pde_w_dof_map.c2f.shape[1]
        ), axis=0))
       
    @cached_property
    def _w_ext_img_dof_map(self):
        """@brief Computes and caches the mapping between dofs of the control
        space (self.w_space) and pixels in a square image of the same size,
        where it is taken into account that the square image has pixels for the
        full domain but w_space is only defined on a subset of the domain.

        @param self Self.
        @return The computed utility.DG0ImageDofMap object.
        """
        
        return utility.DG0ImageDofMap(
            self._pde._DG0, self._xlim_pde, self._ylim_pde,
            self._nxpde, self._nxpde)

    @cached_property
    def _pde_w_dof_map(self):
        """@brief Computes and caches the mapping between dofs of DG0 functions
        on the PDE grid and dofs of the control space (self.w_space). It is
        taken into account that DG0 functions on the PDE grid have dofs on the
        whole domain but the control acts only on a subdomain so that
        self.w_space only has dofs on a subdomain.

        @param self Self.
        @return The computed utility.DG0DG0DofMap object.
        """
        
        return utility.DG0DG0DofMap(
            self._pde._DG0, self.w_space,
                utility.filter_rectangle_dofs(
                    self._xlim_scatterer, self._ylim_scatterer, self._pde._DG0
            ))
    
    @cached_property
    def nw(self):
        """@brief Number of cells = number of degrees of freedom of the control
        functions (DG0 on the tau-grid).

        @param self Self.
        @return Number of degrees of freedom.
        """
        
        return self._tve._DG0.dofmap.index_map.size_global \
            * self._tve._DG0.dofmap.index_map_bs

    def _eval_j(self, u):
        """@brief Evaluates the main part of the objective for given state,
        that is, $\\frac{1}{2}\\|u + u_0\\|_{L^2(D_o)}^2$. This is a
        tracking-type term within $D_o$ with the tracked state $- u_0$.

        @param self Self.
        @param u 1D np.array of values for dofs of the state of the PDE.
        @return The computed objective value.
        """
        
        usum = u + self._u0
        return .5 * usum.T @ self._MCGCG_cloakee @ usum

    @cached_property
    def alpha_normalized(self):
        """@brief Normalized scaling of the total variation to make sure to
        achieve comparable results when different controls are chosen.

        @param self Self.
        @return alpha scaled by $1/(\\max\\{wlim\\} - \\min\\{wlim\\})$. 
        """
        
        return self._alpha * self._w_scal
    
    @cached_property
    def w_max_l1_difference(self):
        """@brief The maximum $L^1$-difference between two feasible points.
        This can be computed as the product of the height and width of the 2D
        control domain times $(\\max\\{wlim\\} - \\min\\{wlim\\})$

        @param self Self.
        @return The maximum $L^1$-difference between two feasible points.
        """
        
        return self._w_scal**-1 \
            * (self._xlim_scatterer.max() - self._xlim_scatterer.min()) \
            * (self._ylim_scatterer.max() - self._ylim_scatterer.min())
    
    @cached_property
    def w_cell_volumes(self):
        """@brief Cached property of volumes of the cells of control functions.

        @param self Self.
        @return 1D np.array of the cell volumes.
        """
        
        return self._compute_w_cell_volumes()
    
    @property
    def w_space(self):
        """@brief The dolfinx function space of the control function, which is
        self._tve._DG0, that is, DG0 on tau-grid.

        @param self Self.
        @return The dolfinx.fem.functionspace object.
        """
        
        return self._tve._DG0
    
    def save_w(self, w_vec, fn):
        """@brief Saves the given control function as a grayscale PNG-image with
        the given filename.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @param fn Filename (without suffix) to save the control to.
        @return Nothing.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
        self._save_w_pde_normalized_as_png_img(w_pde_normalized, fn)

    def save_u4w(self, w_vec, fn):
        """@brief Compute the state for the given control and save it to a
        grayscale PNG-image with the given filename.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @param fn Filename (without suffix) to save the state to.
        @return Nothing.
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
        """@brief Evaluate the main part of the objective for a given control.
        To do so, the PDE is solved and the the tracking-type objective is
        computed.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @return the objective value.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
        u, _ = self._pde.solve(w_pde_normalized)
        return self._eval_j(u)

    def fu(self, w_vec):
        """@brief Evaluate the main part of the objective and the state for
        a given control. To do so, the PDE is solved and the the tracking-type
        objective is ecomputedvaluated.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @return Pair of objective value and 1D np.array of values for dofs of
        the PDE state.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
        u, _ = self._pde.solve(w_pde_normalized)
        return self._eval_j(u), u

    def df(self, w_vec):
        """@brief Evaluate the gradient of the main part of the objective.
        To do so, a PDE and an adjoint PDE solve are executed.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @return 1D np.array of values for dofs of the gradient
        (same dofs as control function).
        """
        
        _, g_vec = self.fdf(w_vec, eval_f=False)
        return g_vec

    def fdf(self, w_vec, eval_f=True):
        """@brief  Evaluate gradient and (if eval_f = True) value of the main
        part of the objective. To do so, a PDE and an adjoint PDE solve 
        and an evaluation of the tracking-type term are executed.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @param eval_f Flag indicating if the objective value shall be computed.
        @return Pair of objective value (eval_f = True) or nan (eval_f = False)
        and 1D np.array of values for dofs of the gradient (same dofs as control
        function).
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
        """@brief Evaluates the convergent total variation regularization term
        $\\max\{c^{-1}\\TV(w), \\TV^h(w)\\}$ from Schiemann and Manns 2026; see
        section 3 therein; if eval_tvh = True was passed to the constructor,
        else only TV(w) is computed and returned (which has anisotropic effects
        and does not necessarily converge is evaluated.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @return The computed value of the total variation regularization term.
        """
        
        return np.max(np.array([
            self._tve.eval_tve(w_vec, True, self._bnd),
            self._tvh.eval_tvh(w_vec, self._bnd)[0]
                if self._tvh is not None else 0.
        ]))
    
    def L1_norm(self, w_vec):
        """@brief Computes and returns the $L^1$-norm of the given control
        function.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @return The computed $L^1$-norm.
        """
        
        return np.linalg.norm(
            np.multiply(self.w_cell_volumes, np.abs(w_vec)), 1
        )
 