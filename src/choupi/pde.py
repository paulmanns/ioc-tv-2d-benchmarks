"""@brief Implements the PDE for the example Choupi from the paper

Baraldi, Manns, Moesezahl, and Severitt." Randomization and performance improvement
for integer optimal control with total variation regularization. (2026)
"""

import numpy as np
from functools import cached_property
from scipy.sparse.linalg import factorized

# dolfinx-related imports
import dolfinx.fem.petsc
import ufl
from dolfinx import mesh, fem
from mpi4py import MPI

# imports from this package
import src.utility as utility

class PDE:
    """@brief PDE class for the example Choupi from Baraldi, Manns,
    Moesezahl, and Severitt 2026.
    """
    
    def __init__(self, xlim, ylim, nx, ny, nu):
        """@brief TODO: describe function.

        @param self TODO.
        @param xlim TODO.
        @param ylim TODO.
        @param nx TODO.
        @param ny TODO.
        @param nu TODO.
        @return TODO.
        """
        
        self._xlim = xlim
        self._ylim = ylim
        self._nx = nx
        self._ny = ny
        self._nu = nu
        self._create_mesh_and_spaces()
        self._create_fem_model()

    def _create_mesh_and_spaces(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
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

    def _create_fem_model(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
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
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return factorized(self._A)

    @cached_property
    def _ATfac(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return factorized(self._A.T)

    def solve(self, w_dg0_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_dg0_vec TODO.
        @return TODO.
        """
        
        return self._Afac(self._MCGDG @ w_dg0_vec)

    def solve_adjoint(self, djdu_cg1_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param djdu_cg1_vec TODO.
        @return TODO.
        """
        
        return self._ATfac(-self._MCGCG @ djdu_cg1_vec)
    