"""@brief Implements the PDE for the example Choupi from the paper

Baraldi, Manns, Moesezahl, and Severitt." Randomization and performance improvement
for integer optimal control with total variation regularization. (2026)
"""

import numpy as np
from functools import cached_property
from scipy.sparse.linalg import factorized

import dolfinx.fem.petsc
import ufl
from dolfinx import mesh, fem
from mpi4py import MPI

import src.utility as utility

class PDE:
    """@brief PDE class for the example Choupi from Baraldi, Manns,
    Moesezahl, and Severitt 2026. Elliptic PDE with scaled Laplacian 
    identity on the left-hand side, control input on the right-hand side,
    and homogeneous Neumann boundary conditions.
    """
    
    def __init__(self, xlim, ylim, nx, ny, nu):
        """@brief Constructor of the PDE class.

        @param self Self.
        @param xlim 1D np.array with two entries containing lower and upper
        bound of the PDE domain along the x-axis.
        @param ylim 1D np.array with two entries containing lower and upper
        bound of the PDE domain along the y-axis.
        @param nx number of rectangular cells along the x-axis.
        @param ny number of rectangular cells along the y-axis.
        @param nu Parameter to scale the Laplacian in the PDE.
        @return Nothing.
        """
        
        self._xlim = xlim
        self._ylim = ylim
        self._nx = nx
        self._ny = ny
        self._nu = nu
        self._create_mesh_and_spaces()
        self._create_fem_model()

    def _create_mesh_and_spaces(self):
        """@brief Creates finite-element mesh und function spaces for the
        handling of state and control input.

        @param self Self.
        @return Nothing. 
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
        """@brief Creates mass matrices for the inner products of two CG1
        functions, one CG1 and one DG0 function, and two DG0 functions on the
        PDE mesh.

        @param self Self.
        @return Nothing.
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
        """@brief Cached property of factorized left-hand side of the PDE.

        @param self Self.
        @return The matrix factorization.
        """
        
        return factorized(self._A)

    @cached_property
    def _ATfac(self):
        """@brief Cached property of the transpose of the factorized left-hand
        side of the PDE.

        @param self Self.
        @return The transpose matrix factorization.
        """
        
        return factorized(self._A.T)

    def solve(self, w_dg0_vec):
        """@brief Solves the PDE / BVP for a given control input.

        @param self Self.
        @param w_dg0_vec 1D np.array of values of control input DG0 function.
        @return 1D np.array of values of CG1 function solving the PDE.
        """
        
        return self._Afac(self._MCGDG @ w_dg0_vec)

    def solve_adjoint(self, djdu_cg1_vec):
        """@brief Solves the adjoint PDE / BVP for a given derivative of the
        objective with respect to u.

        @param self Self.
        @param djdu_cg1_vec 1D np.array of values of the derivative of the
        objective with respect to u as CG1 function.
        @return 1D np.array of values of CG1 function solving the adjoint PDE.
        """
        
        return self._ATfac(-self._MCGCG @ djdu_cg1_vec)
    