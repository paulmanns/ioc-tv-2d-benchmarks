"""@brief Implements the PDE for the example Exact from the paper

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
from petsc4py import PETSc

import src.utility as utility

class PDE:
    """@brief PDE class for the example Exact from Baraldi, Manns,
    Moesezahl, and Severitt 2026. This is an elliptic PDE (left-hand side is
    scaled Laplacian plus identity, right-hand side is control plus fixed
    source term) with homogeneous Dirichlet boundary conditions.
    """
    
    def __init__(self, xlim, ylim, nx, ny, nu, f_fun):
        """@brief Constructor of the PDE class.

        @param self Self.
        @param xlim 1D np.array with two entries containing lower and upper
        bound of the PDE domain along the x-axis.
        @param ylim 1D np.array with two entries containing lower and upper
        bound of the PDE domain along the y-axis.
        @param nx number of rectangular cells along the x-axis.
        @param ny number of rectangular cells along the y-axis.
        @param nu Parameter to scale the Laplacian in the PDE.
        @param f_fun Function that takes two real inputs to compute a real
        output that provides the values for the source term.
        @return nothing.
        """
        
        self._xlim = xlim
        self._ylim = ylim
        self._nx = nx
        self._ny = ny
        self._nu = nu
        self._f_fun = f_fun
        self._create_mesh_and_spaces()
        self._create_fem_model()
        self._setup_boundary_condition()
        self._setup_f()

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
        functions, one CG1 and one DG0 functions, and two DG0 functions on the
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

    def _setup_boundary_condition(self):
        """@brief Setup auxiliary variables for homogeneous Dirichlet boundary
        condition, in particular a lifting approach.

        @param self Self.
        @return Nothing.
        """
        
        self._bc0_facets = mesh.locate_entities_boundary(
            self._mesh, dim=(self._mesh.topology.dim - 1),
            marker=lambda x:
                np.logical_or(
                    np.logical_or(
                        np.isclose(x[0], self._xlim.min()),
                        np.isclose(x[0], self._xlim.max()),
                    ),
                    np.logical_or(
                        np.isclose(x[1], self._ylim.min()),
                        np.isclose(x[1], self._ylim.max()),
                    )
                )
        )
        self._bc0_dofs = fem.locate_dofs_topological(
            V=self._CG1, entity_dim=1, entities=self._bc0_facets
        )
        self._bc0_val = 0.
        self._bc0 = fem.dirichletbc(
            value=PETSc.ScalarType(self._bc0_val),
            dofs=self._bc0_dofs,
            V=self._CG1
        )

        ndof_CG1 = self._CG1.dofmap.index_map.size_global \
            * self._CG1.dofmap.index_map_bs
        diag = np.ones((ndof_CG1,))
        diag[self._bc0_dofs] = 0.
        self._bc0_P = np.diag(diag)
        self._bc0_vec = np.zeros((ndof_CG1,))
        self._bc0_vec[self._bc0_dofs] = self._bc0_val    

        bc0_dof_mask = np.full((ndof_CG1,), False)
        bc0_dof_mask[self._bc0_dofs] = True

        # Setup a lifting approach for the Dirichlet boundary conditions
        self._bc0_A = self._A.copy()
        self._bc0_A_rhs_vec = self._bc0_A[:,bc0_dof_mask] \
            @ self._bc0_vec[bc0_dof_mask]
        self._bc0_A_rhs_vec[bc0_dof_mask] = 0.
        self._bc0_A[self._bc0_dofs,:] = 0.
        self._bc0_A[:,self._bc0_dofs] = 0.
        for dof in self._bc0_dofs:
            self._bc0_A[dof, dof] = 1.

        assert np.allclose(self._bc0_A_rhs_vec, 
                           np.zeros_like(self._bc0_A_rhs_vec))
        
    def _setup_f(self):
        """@brief Setup a source term 1D np.array of values of an fem.Function
        of space DG0 by interpolating values using the function handle f_fun
        passed to the constructor.

        @param self Self.
        @return Nothing.
        """
        
        f = fem.Function(self._DG0)
        f.interpolate(lambda x: self._f_fun(x[0], x[1]))
        self._f_vec = f.x.array        
        
    @cached_property
    def _PbcMCGDG(self):
        """@brief Cached property of a modified mass matrix of an inner product
        of a CG1 and DG0 function. The dofs corresponding to the Dirichlet
        boundary condition are set to zero

        @param self Self.
        @return The modified mass matrix.
        """
        
        return self._bc0_P @ self._MCGDG

    @cached_property
    def _Abc_fac(self):
        """@brief Cached property of factorized left-hand side of the PDE
        after applying the lifting preparation for the Dirichlet boundary
        condition.

        @param self Self.
        @return The matrix factorization.
        """
        
        return factorized(self._bc0_A)

    @cached_property
    def _AbcT_fac(self):
        """@brief Cached property of the transpose of the factorized left-hand
        side of the PDE after applying the lifting preparation for the Dirichlet
        boundary condition.

        @param self Self.
        @return The transpose matrix factorization.
        """
        
        return factorized(self._bc0_A.T)

    def solve(self, w_dg0_vec):
        """@brief Solves the PDE / BVP for a given control input.

        @param self Self.
        @param w_dg0_vec 1D np.array of values of control input DG0 function.
        @return 1D np.array of values of CG1 function solving the PDE.
        """
        
        rhs_vec = self._PbcMCGDG @ (w_dg0_vec + self._f_vec) \
            + self._bc0_vec - self._bc0_A_rhs_vec
        u_vec = self._Abc_fac(rhs_vec)
        assert np.allclose(u_vec[self._bc0_dofs], 
                           self._bc0_vec[self._bc0_dofs])
        return u_vec

    def solve_adjoint(self, djdu_cg1_vec):
        """@brief Solves the adjoint PDE / BVP for a given derivative of the
        objective with respect to u.

        @param self Self.
        @param djdu_cg1_vec 1D np.array of values of the derivative of the
        objective with respect to u as CG1 function.
        @return 1D np.array of values of CG1 function solving the adjoint PDE.
        """
        
        return self._AbcT_fac(-self._MCGCG @ djdu_cg1_vec)
    