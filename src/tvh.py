"""@brief Total Variation discretization in RT0 on mesh of rectangular
quadrilaterals with mesh size h (TVh). 
"""

import logging
import numpy as np
from functools import cached_property
from pathlib import Path
from scipy.sparse import csr_matrix

# gurobi-related imports
import gurobipy as grb

# dolfinx-related imports
import ufl
import dolfinx.fem.petsc
from dolfinx import fem, mesh
from mpi4py import MPI

# imports from this package
import src.utility as utility
from src.tve import TVe


class TVh:
    """@brief TVh class handling TVh regularization in 2D. The theory is laid
    out in Schiemann, Annika, and Paul Manns. "Discretization of total variation
    in optimization with integrality constraints." SIAM Journal on Numerical
    Analysis 63.1 (2025): 437-460.
    
    This code currently supports Raviart--Thomas functions of lowest order
    on a grid of rectangular quadrilaterals that discretize a rectangular
    domain.
    
    The implementation assumes that the ordering of the dofs per
    rectangular (quadrilateral) grid cell is:
    * dofs 0 and 3 on edges that are parallel to the y axis, dof 0 left of dof 3.
    * dofs 1 and 2 on edges that are parallel to the x axis, dof 1 below of dof
    2.
    
    Visualization:
    
            A--dof 2--B 
            |         |
          dof 0     dof 3
            |         |
            C--dof 1--D

    Note that dof i = integrate function dot normal over edge i; see  
    https://defelement.org/elements/examples/quadrilateral-raviart-thomas-lagrange-0.html

    phi(A) = (f[dof 0], f[dof 2])^T
    phi(B) = (f[dof 3], f[dof 2])^T
    phi(C) = (f[dof 0], f[dof 1])^T
    phi(D) = (f[dof 3], f[dof 1])^T
    Creates rectangular axis-aligned control grid of rectangular axis-aligned 
    discretization cells.
    """
    
    def __init__(self, tve, nx, ny, dir_prefix=".", log_level=logging.INFO):
        """@brief Constructor for TVh class.

        @param self Self.
        @param tve TVe object containing information on the control grid
        (\tau-grid in Manns and Schiemann 2025).
        @param nx number of cells in x-direction of h-grid (see Manns and
        Schiemann 2025).
        @param ny number of cells in y-direction of h-grid (see Manns and
        Schiemann 2025).
        @param dir_prefix directory prefix for logging.
        @param log_level logging level.
        @return nothing.
        """
        
        assert isinstance(tve, TVe)
        self._tve = tve
        self._nx = nx
        self._ny = ny
        self._dir_prefix = dir_prefix

        self._setup_logging(dir_prefix, log_level)
        self._setup_mesh()
        self._DG0 = fem.functionspace(self._mesh, ("DG", 0))
        self._RT0 = fem.functionspace(self._mesh, ("RT", 1))

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief Setup logger for TVh class.

        @param self Self.
        @param log_dir_prefix directory prefix for logging.
        @param log_level logging level.
        @return nothing.
        """
        
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("tvh")
        self._log_file_handler = logging.FileHandler(
            str(path / "tvh.log"), mode="a"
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

    def _setup_mesh(self):
        """@brief Setup mesh (h-grid in Manns and Schiemann 2025) for TVh class.

        @param self Self.
        @return nothing.
        """
        
        assert self._tve._nx >= self._nx and self._tve._nx % self._nx == 0
        assert self._tve._ny >= self._ny and self._tve._ny % self._ny == 0
        pt_bottom_left = np.array([self._tve._xlim[0], self._tve._ylim[0]])
        pt_top_right = np.array([self._tve._xlim[1], self._tve._ylim[1]])
        self._mesh = mesh.create_rectangle(
            MPI.COMM_WORLD,
            points=((pt_bottom_left, pt_top_right)),
            n=(self._nx, self._ny),
            cell_type=mesh.CellType.quadrilateral
        )
        self._mesh.topology.create_connectivity(
            self._mesh.topology.dim, self._mesh.topology.dim
        ) 
        self._mesh.topology.create_connectivity(
            self._mesh.topology.dim - 1, self._mesh.topology.dim
        )        

    def _create_MDGRT(self):
        """@brief Creates the matrix MDGRT in CSR format that implements
        $\\int_\\Omega w \\div \\phi$ so that a np.array with the dofs of the DG0
        function on the h-grid can be multiplied from the left and a np.array
        with the dofs of the RT0 function on the h-grid can be multiplied from
        the right.

        @param self Self.
        @return the assembled CSR matrix.
        """
        
        w_test = ufl.TestFunction(self._DG0)
        phi_trial = ufl.TrialFunction(self._RT0)
        return utility.assemble_csr(
            fem.form(w_test * ufl.div(phi_trial) * ufl.dx)
        )

    def _create_qclp_model(self):
        """@brief Creates a Gurobi model for a quadratically constrained linear
        program (QCLP) to compute a TVh-maximizing dual vector field phi in RT0 for
        the given w in DG0, that is, a phi that maximizes
        $\\int_\\Omega w \\div \\phi$ subject to quadratic constraints that ensure
        $\\sup_x \\|phi(x)\\| <= 1$.

        @param self Self.
        @return the assembled Gurobi model and the decision variables for phi.
        """
        
        self._logger.info("Assembling qlcp model ...")
        facet_dim = 1
        ndof_RT0 = self._MDGRT.shape[1]
        qclp = grb.Model("qclp")
        phi = qclp.addMVar(
            ndof_RT0,
            lb=np.full((ndof_RT0,), -100000.).tolist(),
            ub=np.full((ndof_RT0,),  100000.).tolist()
        )
        bnd_facets = mesh.exterior_facet_indices(self._mesh.topology)
        bnd_facet_dofs = fem.locate_dofs_topological(
            self._RT0, facet_dim, bnd_facets
        )
        qclp.addConstr(phi[bnd_facet_dofs] == 0.)

        dof_map = utility.RT0RectangleDofMap(self._RT0)
        dofs_0 = dof_map.dof_list[:,0]
        dofs_0_h = dof_map.dof_h[dofs_0]
        dofs_1 = dof_map.dof_list[:,1]
        dofs_1_h = dof_map.dof_h[dofs_1]
        dofs_2 = dof_map.dof_list[:,2]
        dofs_2_h = dof_map.dof_h[dofs_2]
        dofs_3 = dof_map.dof_list[:,3]
        dofs_3_h = dof_map.dof_h[dofs_3]
        
        qclp.addConstr(
            dofs_0_h**-2 * phi[dofs_0]**2 + dofs_2_h**-2 * phi[dofs_2]**2
            <= np.ones(dofs_0.shape)
        )
        qclp.addConstr(
            dofs_3_h**-2 * phi[dofs_3]**2 + dofs_2_h**-2 * phi[dofs_2]**2
            <= np.ones(dofs_3.shape)
        )
        qclp.addConstr(
            dofs_0_h**-2 * phi[dofs_0]**2 + dofs_1_h**-2 * phi[dofs_1]**2
            <= np.ones(dofs_0.shape)
        )
        qclp.addConstr(
            dofs_3_h**-2 * phi[dofs_3]**2 + dofs_1_h**-2 * phi[dofs_1]**2
            <= np.ones(dofs_3.shape)
        )        
        qclp.setParam("LogToConsole", 0)
        qclp.setParam("OutputFlag", 0)

        path = Path.cwd() / self._dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        np.savetxt(str(path / "tvh_dof_list.csv"),
                   dof_map.dof_list, delimiter=",")
        np.savetxt(str(path / "tvh_dof_h.csv"), dof_map.dof_h, delimiter=",")
        np.savetxt(str(path / "tvh_cell_ctrs.csv"), 
                   self._DG0.tabulate_dof_coordinates()[:,:2], delimiter=",")        
        self._logger.info("Assembling qlcp model done.")

        return qclp, phi   

    @cached_property
    def _MDGRT(self):
        """@brief Cached property for the matrix MDGRT in CSR format created by
        self._create_MDGRT.

        @param self Self.
        @return the assembled MDGRT matrix in CSR format.
        """
        
        return self._create_MDGRT()

    @cached_property
    def _qclp_model(self):
        """@brief Cached property for the Gurobi model and decision variables
        for phi in the QCLP.

        @param self Self.
        @return the assembled Gurobi QCLP model and the decision variables for
        phi in it.
        """
        
        return self._create_qclp_model()

    @cached_property
    def _tau2h_mat(self):
        """@brief Cached property for the fine2coarse matrix that maps a vector
        of dofs of a DG0 function on the tau-grid (control grid, finer) to a
        vector of dofs of a DG0 function on the h-grid (RT0 grid, coarser).

        @param self Self.
        @return fine2coarse matrix object for the mapping.
        """
        
        return utility.DG0DG0DofMap(self._tve._DG0, self._DG0).f2c

    def eval_tvh(self, w_vec, bnd=False):
        """@brief Evaluates TVh(w), where w is in DG0 with values stored in
        w_vec. TVh is computed by solving a quadratically constrained
        optimization problem. w_vec is expected to be an array whose size
        matches the number of DG0 dofs in the object tve of class TV that is
        passed to the constructor. bnd = True indicates that TV of the boundary
        is computed and added to the TVh term assuming homogeneous Dirichlet
        boundary data.

        @param self Self.
        @param w_vec 1D np.array for the DG0 dof values for w.
        @param bnd flag indicating whether to include a Dirichlet boundary
        condition.
        @return the evaluated TVh(w) value and the corresponding Mdivphi to
        which w_vec can be multiplied from the left to obtain TVh(w) (excluding
        the boundary term).
        """
        
        tvh_int = 0.

        qclp, phi = self._qclp_model
        w_vec_red = self._tau2h_mat @ w_vec
        qclp.setObjective(
            np.transpose(w_vec_red @ self._MDGRT) @ phi,
            sense=grb.GRB.MAXIMIZE
        )        
        qclp.optimize()
        assert qclp.Status == grb.GRB.OPTIMAL
        tvh_int = qclp.getObjective().getValue()
        Mdivphi = self._tau2h_mat.T @ self._MDGRT @ phi.x

        tv_bnd = 0.
        if bnd:
            # Possible future improvement: Handle Dirichlet boundary
            # conditions for non-rectangular domains by extendending the coarse
            # RT0 grid with cells outside of Omega, on which w is extended by
            # zero.
            tv_bnd = np.linalg.norm(
                self._tve._eval_boundary_differences(w_vec), 1
            )
        return tvh_int + tv_bnd, Mdivphi
