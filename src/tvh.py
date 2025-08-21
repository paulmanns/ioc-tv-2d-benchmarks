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


# TVh class handling TVh regularization in 2D. The theory is laid out in
# Schiemann, Annika, and Paul Manns. "Discretization of total variation in
# optimization with integrality constraints." SIAM Journal on Numerical Analysis 
# 63.1 (2025): 437-460.
#
# This code currently only supports Raviart--Thomas functions of lowest order on
# a grid of rectangular quadrilaterals that discretize a rectangular domain.
#
# In the implementation, it is assumed that the ordering of the dofs per
# rectangular (quadrilateral) grid cell is:
# * dofs 0 and 3 on edges that are parallel to the y axis, dof 0 left of dof 3.
# * dofs 1 and 2 on edges that are parallel to the x axis, dof 1 below of dof 2.
# Visualization:
# 
#            A--dof 2--B 
#            |         |
#          dof 0     dof 3
#            |         |
#            C--dof 1--D
#
# Note that dof i = integrate function dot normal over edge i; see
# https://defelement.org/elements/examples/quadrilateral-raviart-thomas-lagrange-0.html
#
# phi(A) = (f[dof 0], f[dof 2])^T
# phi(B) = (f[dof 3], f[dof 2])^T
# phi(C) = (f[dof 0], f[dof 1])^T
# phi(D) = (f[dof 3], f[dof 1])^T
class TVh:
    # Creates rectangular axis-aligned control grid of rectangular axis-aligned 
    # discretization cells.
    def __init__(self, tve, nx, ny, dir_prefix=".", log_level=logging.INFO):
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
        w_test = ufl.TestFunction(self._DG0)
        phi_trial = ufl.TrialFunction(self._RT0)
        return utility.assemble_csr(
            fem.form(w_test * ufl.div(phi_trial) * ufl.dx)
        )

    def _create_qclp_model(self):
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
    
    def _create_ctrl2mesh_mat(self):
        dg0_coarse = self._DG0.tabulate_dof_coordinates()[:,:2]
        hx = (self._tve._xlim.max() - self._tve._xlim.min()) / self._nx
        hy = (self._tve._ylim.max() - self._tve._ylim.min()) / self._ny        

        n_fine = self._tve._nx * self._tve._ny
        n_coarse = self._nx * self._ny
        n_fine_per_coarse = (self._tve._nx // self._nx) \
            * (self._tve._ny // self._ny)
        
        TC_row_idx = np.zeros((n_fine,), dtype=np.int32)
        TC_col_idx = np.zeros((n_fine,), dtype=np.int32)
        TC_vals = np.zeros((n_fine,))
        c = 0
        TOL = 1e-9
        for coarse_dof in range(n_coarse):
            ctr = dg0_coarse[coarse_dof]
            ctrl_cells = mesh.locate_entities(
                self._tve._mesh,
                self._tve._mesh.topology.dim,
                lambda x: np.logical_and(
                    np.abs(x[0] - ctr[0]) <= .5 * hx + TOL,
                    np.abs(x[1] - ctr[1]) <= .5 * hy + TOL
                )
            )
            ctrl_dofs = fem.locate_dofs_topological(
                self._tve._DG0,
                self._tve._mesh.topology.dim,
                ctrl_cells
            )
            TC_row_idx[c:c + ctrl_dofs.size] = coarse_dof
            TC_col_idx[c:c + ctrl_dofs.size] = ctrl_dofs
            TC_vals[c:c + ctrl_dofs.size] = n_fine_per_coarse**-1
            c += ctrl_dofs.size
            assert ctrl_dofs.size == n_fine_per_coarse

        ctrl2mesh_mat = csr_matrix(
            (TC_vals, (TC_row_idx, TC_col_idx)),
            shape=(n_coarse, n_fine)
        )

        assert np.allclose(np.sum(ctrl2mesh_mat, 1), np.ones((n_coarse,)))
        assert np.allclose(
            np.sum(ctrl2mesh_mat, 0),
            np.full((n_fine,), n_fine_per_coarse**-1))

        return ctrl2mesh_mat

    @cached_property
    def _MDGRT(self):
        return self._create_MDGRT()

    @cached_property
    def _qclp_model(self):
        return self._create_qclp_model()

    @cached_property
    def _ctrl2mesh_mat(self):
        return self._create_ctrl2mesh_mat()

    # w_vec is expected to be an array whose size matches the number of DG0 dofs
    #     in the object tve of class TV that is passed to the constructor.
    # bnd = True indicates that TV of the boundary is computed and added to the
    #     TVh term assuming homogeneous Dirichlet boundary data.
    def eval_tvh(self, w_vec, bnd=False):
        tvh_int = 0. # TODO: CALL OPTIMIZATION PROBLEM!

        qclp, phi = self._qclp_model
        w_vec_red = self._ctrl2mesh_mat @ w_vec
        qclp.setObjective(
            np.transpose(w_vec_red @ self._MDGRT) @ phi,
            sense=grb.GRB.MAXIMIZE
        )        
        qclp.optimize()
        assert qclp.Status == grb.GRB.OPTIMAL
        tvh_int = qclp.getObjective().getValue()
        Mdivphi = self._ctrl2mesh_mat.T @ self._MDGRT @ phi.x

        tv_bnd = 0.
        if bnd:
            # TODO: Possible future improvement: Handle Dirichlet boundary
            #       conditions by extendending the coarse RT0 grid with cells
            #       outside of Omega, on which w is extended by zero.
            tv_bnd = np.linalg.norm(
                self._tve._eval_boundary_differences(w_vec), 1
            )
        return tvh_int + tv_bnd, Mdivphi
