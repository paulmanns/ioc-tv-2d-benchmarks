"""@brief Implements the optimization problem information for the example AD
from the paper

Baraldi, Manns, Moesezahl, and Severitt." Randomization and performance improvement
for integer optimal control with total variation regularization. (2026)
"""

import cv2
import logging
import numpy as np
from functools import cached_property
from pathlib import Path
from scipy.sparse import eye

import ufl
from dolfinx import fem

import src.ad.pde as pde
import src.tve as tve
import src.tvh as tvh
import src.utility as utility

class Opt:
    """@brief Optimization problem information, implements the attributes and
    methods that are required by the algorithms. Integrates the different meshes
    for PDE, control, and TV-regularization. This class / interface
    implementation is for the example Choupi from Baraldi, Manns, Moesezahl,
    and Severitt 2026.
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
        """@brief Constructor of OPT object

        @param self Self.
        @param nx_fine Number of square cells in x- and y-direction for the
        fine grid (tau-grid in terms of Schiemann and Manns 2025).
        @param alpha Scaling coefficient for the TV-regularization.
        @param nx_fine_per_coarse Number of square cells in x- and y-direction
        of the tau-grid that are combined into one cell of the h-grid, used
        when use_tvh = True.
        @param dir_prefix Directory prefix for logging.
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
        img = np.reshape(self._w_img_dof_map.dg02img @ w_normalized_vec,
                         (self._nxtau, self._nxtau)) * 255
        cv2.imwrite(str(path), np.rint(img).astype(np.uint8))

    def _compute_w_cell_volumes(self):
        """@brief Compute the cell volumes of the cells of the DG0 control
        function w.

        @param self Self.
        @return 1D np.array of cell volumes in the same order as the values /
        dofs in the 1D arrays corresponding to DG0 functions.
        """
        
        return np.ravel(np.sum(
            self._pde._MDG0DG0 @ self._pde_w_dof_map.c2f @ eye(
            self._pde_w_dof_map.c2f.shape[1]
        ), axis=0))
    
    def _wd_fun(self, x):
        """@brief Auxiliary right-hand side function to solve a modified variant
        of the advection-diffusion PDE to compute the desired state for the
        tracking-type objective; see Baraldi, Manns, Moesezahl, and Severitt
        2026 for details.
        
        @param self Self.
        @param x Input (expects 1D np.array with two entries).
        @return Real output for given x.
        """
        
        bottom_left = (x[0] <= 0.35) & (x[1] <= 0.35)
        return bottom_left * 2.5 \
            + (~bottom_left) * ( \
                -4.*(x[0] - 0.35)**3 - 6.*(x[1] - 0.35)**3
            )

    def _compute_ud(self):
        """@brief Computes the desired state for the tracking-type objective
        using the function self._wd_fun as right-hand side function of a
        modification of the PDE; see Baraldi, Manns, Moesezahl, and Severitt
        2026 for details.

        @param self Self.
        @return 1D np.array of values for dofs of state.
        """
        
        wd = fem.Function(self._pde._DG0)
        x = ufl.SpatialCoordinate(self._pde._mesh)
        wd.interpolate(self._wd_fun)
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
        """@brief Cached desired state for the tracking-type objective.

        @param self Self.
        @return 1D np.array of values for dofs of the state of the PDE.
        """
        
        return self._compute_ud()
        
    @cached_property
    def _w_img_dof_map(self):
        """@brief Computes and caches the mapping between dofs of the control
        space (self.w_space) and pixels in a square image of the same size.

        @param self Self.
        @return The computed utility.DG0OnSqrImageDofMap object.
        """
        
        return utility.DG0OnSqrImageDofMap(self.w_space)      

    @cached_property
    def _pde_w_dof_map(self):
        """@brief Computes and caches the mapping between dofs of DG0 functions
        on the PDE grid and dofs of the control space (self.w_space).

        @param self Self.
        @return The computed utility.DG0DG0DofMap object.
        """
        
        return utility.DG0DG0DofMap(self._pde._DG0, self.w_space)

    def _eval_j(self, u):
        """@brief Evaluates the main part of the objective for given state,
        that is, $\\frac{1}{2}\\|u - u_d\\|_{L^2(\\Omega)}^2$.

        @param self Self.
        @param u 1D np.array of values for dofs of the state of the PDE.
        @return The computed objective value.
        """
        
        udiff = u - self._ud
        return .5 * udiff.T @ self._pde._MCG1CG1 @ udiff

    @cached_property
    def alpha_normalized(self):
        """@brief Normalized scaling of the total variation to make sure to
        achieve comparable results when different controls are chosen. Since
        this problem is defined for binary-valued controls, alpha is just
        not scaled here.

        @param self Self.
        @return alpha.
        """
        
        return self._alpha
    
    @cached_property
    def w_max_l1_difference(self):
        """@brief The maximum $L^1$-difference between two feasible points.
        Since this problem uses binary controls, this can be computed as the
        product of the height and width of the 2D square, computational domain.

        @param self Self.
        @return The maximum $L^1$-difference between two feasible points.
        """
        
        return (self._xlim.max() - self._xlim.min()) *\
            (self._xlim.max() - self._xlim.min())
    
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
        self._tve._DG0, that is, DG0 on the fine or tau-grid.

        @param self Self.
        @return The dolfinx.fem.functionspace object.
        """
        
        return self._tve._DG0

    @cached_property
    def nw(self):
        """@brief Number of cells = number of degrees of freedom of the control
        functions (DG0 on the fine or tau-grid).

        @param self Self.
        @return Number of degrees of freedom.
        """
        
        return self._tve._DG0.dofmap.index_map.size_global \
            * self._tve._DG0.dofmap.index_map_bs

    def save_w(self, w_vec, fn):
        """@brief Saves the given control function as a grayscale PNG-image with
        the given filename.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @param fn Filename (without suffix) to save the control to.
        @return Nothing.
        """
        
        self._save_w_normalized_as_png_img(w_vec, fn)

    def save_u4w(self, w_vec, fn):
        """@brief Compute the state for the given control and save it to a
        grayscale PNG-image with the given filename.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @param fn Filename (without suffix) to save the state to.
        @return Nothing.
        """
        
        w_pde_normalized = self._pde_w_dof_map.c2f @ w_vec
        u = self._pde.solve(w_pde_normalized)
        u_as_w_vec = self._pde_w_dof_map.f2c @ utility.interpolate_vec2vec(
            u, self._pde._CG1, self._pde._DG0
        )
        self._save_w_normalized_as_png_img(u_as_w_vec, fn)

    def f(self, w_vec):
        """@brief Evaluate the main part of the objective for a given control.
        To do so, the PDE is solved and the the tracking-type objective is
        computed.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @return the objective value.
        """
        
        w_pde_normalized = self._pde_w_dof_map.c2f @ w_vec
        u = self._pde.solve(w_pde_normalized)
        return self._eval_j(u)

    def fu(self, w_vec):
        """@brief Evaluate the main part of the objective and the state for
        a given control. To do so, the PDE is solved and the the tracking-type
        objective is computed.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @return Pair of objective value and 1D np.array of values for dofs of
        the PDE state.
        """
        
        w_pde_normalized = self._pde_w_dof_map.c2f @ w_vec
        u = self._pde.solve(w_pde_normalized)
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
        """@brief Evaluates the convergent total variation regularization term
        $\\max\\{c^{-1}\\TV(w), \\TV^h(w)\\}$ from Schiemann and Manns 2026; see
        section 3 therein; if eval_tvh = True was passed to the constructor,
        else only $\\TV(w)$ is computed and returned (which has anisotropic effects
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