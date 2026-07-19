"""@brief Implements the PDE for the example AD from the paper

Baraldi, Manns, Moesezahl, and Severitt." Randomization and performance improvement
for integer optimal control with total variation regularization. (2026)
"""

import numpy as np
from functools import cached_property
from scipy.sparse.linalg import factorized, spsolve

import dolfinx.fem.petsc
from dolfinx.fem import petsc
import ufl
from basix.ufl import element
from dolfinx import mesh, fem
from mpi4py import MPI
from petsc4py import PETSc

import src.utility as utility

class PDE:
    """@brief PDE class for the example AD from Baraldi, Manns,
    Moesezahl, and Severitt 2026. Advection-diffusion PDE with bilinear
    term and Dirichlet boundary condition on three sides (homogeneous at left,
    right and left and right part of bottom side and inflow in the center of the
    bottom side) and free outflow on the top side.
    """
    
    def __init__(self, xlim, ylim, nx, ny, 
                 nu=0.04,
                 xlim_inflow=np.array([0.25, 0.75]),
                 inflow_fun=lambda x: np.sin(2. * np.pi * (x[0] - 0.25)),
                 f_fun=lambda x: np.sin(2.*np.pi*x[0] + 2.*np.pi*x[1]) + 3.,
                 c11_fun=lambda x: np.sin(np.pi*x[0]),
                 c12_fun=lambda x: np.cos(2.*np.pi*x[1]),
                 c2=2.
        ):
        """@brief Constructor of the PDE class.

        @param self Self.
        @param xlim 1D np.array with two entries containing lower and upper
        bound of the PDE domain along the x-axis.
        @param ylim 1D np.array with two entries containing lower and upper
        bound of the PDE domain along the y-axis.
        @param nx number of rectangular cells along the x-axis.
        @param ny number of rectangular cells along the y-axis.
        @param nu Parameter to scale the Laplacian in the PDE.
        @param xlim_inflow 1D np.array with two entries containing lower and
        upper bound of the inflow part along the bottom boundary
        @param inflow_fun Function that takes a real input to compute a real
        output that provides the values for the inflow Dirichlet boundary.
        @param f_fun Function that takes two real inputs to compute a real
        output that provides the values for the source term.
        @param c11_fun Function that takes two real inputs to compute a real
        output that provides the values for the first component of the
        coefficient function c1.
        @param c12_fun Function that takes two real inputs to compute a real
        output that provides the values for the second component of the
        coefficient function c1.
        @param c2 Scalar coefficient.
        @return Nothing.
        """
        
        self._xlim = xlim
        self._ylim = ylim
        self._nx = nx
        self._ny = ny
        self._nu = nu
        self._xlim_inflow = xlim_inflow
        self._inflow_fun = inflow_fun
        self._f_fun = f_fun
        self._c2 = c2
        self._c11_fun = c11_fun
        self._c12_fun = c12_fun
        self._create_mesh_and_spaces()
        self._create_fem_model()
        self._setup_boundary_condition()
        self._setup_solve()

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
        self._CG1 = fem.functionspace(self._mesh, ("CG", 1))
        self._DG0 = fem.functionspace(self._mesh, ("DG", 0))
        self._P1_2D = element(
            "Lagrange", self._mesh.basix_cell(), 
            degree=1,
            shape=(self._mesh.geometry.dim,)
        )       
        self._CG1_2D = fem.functionspace(self._mesh, self._P1_2D)
   

    def _create_fem_model(self):
        """@brief Creates mass matrices for the inner products of two CG1
        functions, one CG1 and one DG0 functions, one DG0 and one CG1 functions,
        and two DG0 functions on the PDE mesh.

        @param self Self.
        @return Nothing.
        """
        
        u_cg1 = ufl.TrialFunction(self._CG1)
        u_dg0 = ufl.TrialFunction(self._DG0)
        v_cg1 = ufl.TestFunction(self._CG1)        
        v_dg0 = ufl.TestFunction(self._DG0)
        self._MCG1CG1 = utility.assemble_csr(fem.form(u_cg1*v_cg1*ufl.dx))
        self._MCG1DG0 = utility.assemble_csr(fem.form(u_dg0*v_cg1*ufl.dx))
        self._MDG0DG0 = utility.assemble_csr(fem.form(u_dg0*v_dg0*ufl.dx))
        self._MDG0CG1 = utility.assemble_csr(fem.form(u_cg1*v_dg0*ufl.dx))

    def _setup_boundary_condition(self):
        """@brief Setup auxiliary variables for Dirichlet boundary conditions
        (homogeneous and inflow), in particular a lifting approach.

        @param self Self.
        @return Nothing.
        """
        
        ndof_CG1 = self._CG1.dofmap.index_map.size_global \
            * self._CG1.dofmap.index_map_bs
        
        # Homogeneous Dirichlet boundary conditions
        self._bc0_facets = mesh.locate_entities_boundary(
            self._mesh, dim=(self._mesh.topology.dim - 1),
            marker=lambda x:
                np.logical_or(
                    np.logical_or(
                        np.isclose(x[0], self._xlim.min()),
                        np.isclose(x[0], self._xlim.max()),
                    ),
                    np.logical_and(
                        np.logical_or(x[0] < self._xlim_inflow.min(),
                                      self._xlim_inflow.max() < x[0]),
                        np.isclose(x[1], self._ylim.min())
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
        self._bc0_vec = np.zeros((ndof_CG1,))
        self._bc0_vec[self._bc0_dofs] = self._bc0_val    
        bc0_dof_mask = np.full((ndof_CG1,), False)
        bc0_dof_mask[self._bc0_dofs] = True

        # Inflow Dirichlet boundary conditions
        self._bci_facets = dolfinx.mesh.locate_entities_boundary(
            self._mesh, dim=(self._mesh.topology.dim - 1),
            marker=lambda x:
                np.logical_and(
                    np.isclose(x[1], self._ylim.min()),
                    np.logical_and(x[0] >= self._xlim_inflow.min(), 
                                   self._xlim_inflow.max() >= x[0])
                )
        )
        self._bci_dofs = fem.locate_dofs_topological(
            V=self._CG1, entity_dim=1, entities=self._bci_facets
        )
        bci_fun = fem.Function(self._CG1)
        bci_fun.interpolate(self._inflow_fun)
        self._bci = fem.dirichletbc(
            value=bci_fun,
            dofs=self._bci_dofs)

        # Combined Dirichlet boundary conditions
        self._bc_vec = np.zeros((ndof_CG1,))
        self._bc_vec[self._bc0_dofs] = self._bc0_val
        self._bc_vec[self._bci_dofs] = bci_fun.x.array[self._bci_dofs]

        self._bc_dof_mask = np.full((ndof_CG1,), False)
        self._bc_dofs = np.concatenate((
            self._bc0_dofs, self._bci_dofs
        ))
        self._bc_dof_mask[self._bc_dofs] = True
        assert self._bc_dofs.size == self._bc0_dofs.size + self._bci_dofs.size
        assert self._bc_dofs.ndim == 1

        diag = np.ones((ndof_CG1,))
        diag[self._bc_dofs] = 0.
        self._bc_P = np.diag(diag)  

    def _setup_solve(self):
        """@brief Setup of auxiliary dolfinx variables for the PDE solve.

        @param self Self.
        @return Nothing.
        """
        
        self._w = fem.Function(self._DG0)
        self._dw = ufl.TrialFunction(self._DG0)
        self._A_bclifting = None
        self._A_bclifting_fac = None
        self._A_bclifting_rhs_vec = None
        self._u = ufl.TrialFunction(self._CG1)
        self._v = ufl.TestFunction(self._CG1)        
        self._f = fem.Function(self._CG1)
        self._f.interpolate(self._f_fun)
        self._f_vec = self._f.x.array
        self._c1 = fem.Function(self._CG1_2D)        
        self._c1.sub(0).interpolate(self._c11_fun)
        self._c1.sub(1).interpolate(self._c12_fun)

    @cached_property
    def _PbcMCG1CG1(self):
        """@brief Cached property of a modified mass matrix of an inner product
        of two CG1 functions. The dofs corresponding to the Dirichlet
        boundary condition are set to zero.

        @param self Self.
        @return The modified mass matrix.
        """        
        
        return self._bc_P @ self._MCG1CG1

    def A_bclifting_fac(self, w_vec):
        """@brief Left-hand side and factorization and right-hand side part of
        the Dirichlet boundary condition lifting of the PDE.

        @param self Self.
        @param w_vec 1D np.array of values of control input DG0 function.
        @return Tuple of assembled left-hand side (CSR), its factorization,
        and right-hand side vector for the boundary condition lifting.
        """
        
        if self._A_bclifting_fac is None \
        or not np.allclose(self._w.x.array, w_vec):
            self._w.x.array[:] = w_vec
            linpart_with_w = fem.form(
                ufl.inner(ufl.grad(self._u),ufl.grad(self._v))*self._nu*ufl.dx \
                + ufl.inner(self._c1, ufl.grad(self._u))*self._v*ufl.dx \
                + self._c2 * self._u * self._w * self._v * ufl.dx
            )
            self._A_bclifting = utility.assemble_csr(linpart_with_w)
            self._A_bclifting_rhs_vec = self._A_bclifting[:,self._bc_dof_mask] \
                @ self._bc_vec[self._bc_dof_mask]
            self._A_bclifting_rhs_vec[self._bc_dof_mask] = 0.
            self._A_bclifting[self._bc_dof_mask,:] = 0.
            self._A_bclifting[:,self._bc_dof_mask] = 0.
            for dof in self._bc_dofs:
                self._A_bclifting[dof, dof] = 1.
            self._A_bclifting_fac = factorized(self._A_bclifting)
        return self._A_bclifting, \
               self._A_bclifting_fac, \
               self._A_bclifting_rhs_vec

    def solve(self, w_dg0_vec):
        """@brief Solves the PDE / BVP for a given control input.

        @param self Self.
        @param w_dg0_vec 1D np.array of values of control input DG0 function.
        @return 1D np.array of values of CG1 function solving the PDE.
        """
        
        _, A_bc_fac, A_bc_rhs_vec = self.A_bclifting_fac(w_dg0_vec)
        rhs_vec = self._PbcMCG1CG1 @ self._f_vec \
            + self._bc_vec - A_bc_rhs_vec
        u_vec = A_bc_fac(rhs_vec)
        assert np.allclose(u_vec[self._bc_dofs], self._bc_vec[self._bc_dofs])
        return u_vec

    def solve_adjoint(self, w_dg0_vec, u_cg1_vec, djdu_cg1_vec):
        """@brief Solves the adjoint PDE / BVP for a given derivative of the
        objective with respect to u and given control.

        @param self Self.
        @param w_dg0_vec 1D np.array of values of control input DG0 function.
        @param u_cg1_vec 1D np.array of values of state CG1 function.
        @param djdu_cg1_vec 1D np.array of values of the derivative of the
        objective with respect to u as CG1 function.
        @return 1D np.array of values of CG1 function solving the adjoint PDE.
        """
        
        A_bc, _, _ = self.A_bclifting_fac(w_dg0_vec)
        u_ = fem.Function(self._CG1)
        u_.x.array[:] = u_cg1_vec
        Mudw = utility.assemble_csr(
            fem.form(self._c2 * self._v * u_* self._dw * ufl.dx)
        )
        p_vec = spsolve(
            A_bc.T,
            self._bc_P.T @ (-self._MCG1CG1 @ djdu_cg1_vec))
        return Mudw.T @ p_vec
