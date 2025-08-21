import numpy as np
from functools import cached_property
from scipy.sparse.linalg import factorized, spsolve

# dolfinx-related imports
import dolfinx.fem.petsc
import ufl
from dolfinx import mesh, fem
from mpi4py import MPI

# imports from this package
import src.utility as utility


class PDE:
    def __init__(self, xlim, ylim, nx, ny, nu):
        self._xlim = xlim
        self._ylim = ylim
        self._nx = nx
        self._ny = ny
        self._nu = nu
        self.create_mesh_and_spaces()
        self.create_fem_model()

    def create_mesh_and_spaces(self):
        pt_bottom_left = np.array([self._xlim[0], self._ylim[0]])
        pt_top_right = np.array([self._xlim[1], self._ylim[1]])
        self._mesh = mesh.create_rectangle(
            MPI.COMM_WORLD,
            points=((pt_bottom_left, pt_top_right)),
            n=(self._nx, self._ny),
            cell_type=mesh.CellType.triangle,
            diagonal=mesh.DiagonalType.crossed
        )
        self._mesh.topology.create_connectivity(
            self._mesh.topology.dim, self._mesh.topology.dim
        )
        self._DG0 = fem.functionspace(self._mesh, ("DG", 0))
        self._CG1 = fem.functionspace(self._mesh, ("Lagrange", 1))

    def create_fem_model(self):
        u = ufl.TrialFunction(self._CG1)
        v = ufl.TestFunction(self._CG1)
        w = ufl.TrialFunction(self._DG0)
        v_dg0 = ufl.TestFunction(self._DG0)
        self._A = utility.assemble_csr(fem.form(
            (self._nu * ufl.inner(ufl.grad(u), ufl.grad(v)) + u*v)*ufl.dx
        ))
        self._MCGCG = utility.assemble_csr(fem.form(u*v*ufl.dx))
        self._MCGDG = utility.assemble_csr(fem.form(w*v*ufl.dx))
        self._MDGDG = utility.assemble_csr(fem.form(v_dg0*w*ufl.dx))

    @cached_property
    def _Afac(self):
        return factorized(self._A)

    @cached_property
    def _ATfac(self):
        return factorized(self._A.T)

    def solve(self, w_dg0_vec):
        return self._Afac(self._MCGDG @ w_dg0_vec)

    def solve_adjoint(self, djdu_cg1_vec):
        return self._ATfac(-self._MCGCG @ djdu_cg1_vec)
    