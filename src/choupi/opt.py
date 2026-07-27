"""@brief Implements the optimization problem information for the example
Choupi from the paper

Baraldi, Manns, Moesezahl, and Severitt." Randomization and performance improvement
for integer optimal control with total variation regularization. (2026)
"""

import cv2
import imageio.v3 as iio
import importlib_resources
import logging
import numpy as np
from functools import cached_property
from pathlib import Path
from scipy.sparse import eye

import src.choupi.pde as pde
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
        """@brief Constructor of OPT object

        @param self Self.
        @param nx_fine Number of square cells in x- and y-direction for the
        fine grid (the tau-grid in terms of Schiemann and Manns 2025).
        @param nu Scaling coefficient of the Laplacian in the PDE.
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
        @param use_noise Flag indicating of the control function used to compute
        the reference state is distorted by noise.
        @param log_level Logging level.
        @return Nothing.    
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
        self._setup_control_scaling()

        self._save_w_normalized_as_png_img(self._wd_normalized, "wd")
        self._save_w_normalized_as_png_img(
            self._wd_normalized_noisy, "wd_noisy"
        )
        ud_as_w_vec = self._pde_w_dof_map.f2c @ utility.interpolate_vec2vec(
            self._ud, self._pde._CG1, self._pde._DG0
        )
        self._save_w_normalized_as_png_img(ud_as_w_vec, "ud")       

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
        """@brief Write the configuration parameters of this OPT instance to
        the logfile.

        @param self Self.
        @return Nothing.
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
    
    def _load_w_choupi(self):
        """@brief Loads image of choupi to create the desired state in the
        tracking-type term from disk.

        @param self Self.
        @return 1D np.array of values for dofs of DG0 function containing
        the pixel values of (interpolated) grayscale image of Choupi.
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
        """@brief Adds Gaussian noise with zero mean and 0.05 standard deviation
        to the image (stored as 1D np.array of DG0 function dofs) that is used
        to compute the desired state for the tracking-type objective.

        @param self Self.
        @return The image with added noise.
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
        
        return np.ravel(np.sum(self._pde._MDGDG @ self._pde_w_dof_map.c2f @ eye(
            self._pde_w_dof_map.c2f.shape[1]
        ), axis=0))

    @cached_property
    def _wd_normalized(self):
        """@brief Cached image of Choupi to create the desired state in the
        tracking-type term.

        @param self Self.
        @return 1D np.array of values for dofs of DG0 function containing
        the pixel values of (interpolated) grayscale image of Choupi.
        """
        
        return self._load_w_choupi()

    @cached_property
    def _wd_normalized_noisy(self):
        """@brief Cached image of Choupi including Gaussian noise to create the
        desired state in the tracking-type term.

        @param self Self.
        @return 1D np.array of values for dofs of DG0 function containing
        the pixel values of (interpolated) grayscale image of Choupi.
        """
        
        return self._create_wd_noisy()

    @cached_property
    def _ud(self):
        """@brief Computes and caches the tracked / desired state in the
        tracking-type objective of the example problem Choupi.

        @param self Self.
        @return 1D np.array of the computed values of a fem.Function of space
        self._pde._CG1 (the state space of this example problem).
        """
        
        return self._pde.solve(
            self._pde_w_dof_map.c2f @ self._wd_normalized_noisy
        )
        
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
        return .5 * udiff.T @ self._pde._MCGCG @ udiff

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
        computational domain times $(\\max\\{wlim\\} - \\min\\{wlim\\})$

        @param self Self.
        @return The maximum $L^1$-difference between two feasible points.
        """
        
        return self._w_scal**-1 * (self._xlim.max() - self._xlim.min()) *\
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
        
        self._save_w_normalized_as_png_img(self._w_scal * w_vec, fn)

    def save_u4w(self, w_vec, fn):
        """@brief Compute the state for the given control and save it to a
        grayscale PNG-image with the given filename.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @param fn Filename (without suffix) to save the state to.
        @return Nothing.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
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
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
        u = self._pde.solve(w_pde_normalized)
        return self._eval_j(u)

    def fu(self, w_vec):
        """@brief Evaluate the main part of the objective and the state for
        a given control. To do so, the PDE is solved and the tracking-type
        objective is computed.

        @param self Self.
        @param w_vec 1D np.array of values for dofs of the control function.
        @return Pair of objective value and 1D np.array of values for dofs of
        the PDE state.
        """
        
        w_pde_normalized = self._w_scal * self._pde_w_dof_map.c2f @ w_vec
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