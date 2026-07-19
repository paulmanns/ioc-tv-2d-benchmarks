"""@brief Implements the PDE for the example Helmholtz from the paper

Baraldi, Manns, Moesezahl, and Severitt." Randomization and performance improvement
for integer optimal control with total variation regularization. (2026)
"""

import hashlib
import numpy as np
from functools import lru_cache, wraps
from functools import cached_property
from scipy.sparse.linalg import factorized, norm, spsolve
from scipy.sparse import diags

import dolfinx.fem.petsc
import ufl
from basix.ufl import element
from dolfinx import mesh, fem
from mpi4py import MPI
from petsc4py import PETSc

import src.utility as utility

    
class PDESolveWrapper:
    """@brief Wrapper to cache the (nonlinear) PDE solution to save compute
    time because the solution for the same input is often accessed multiple
    times.
    """
    
    def __init__(self, x: np.array) -> None:
        """@brief Constructor of PDESolveWrapper class.

        @param self Self.
        @param x Input for which the PDE is to be solved.
        @return Nothing.
        """
        
        self.values = x
        self.h = hashlib.sha224(x.view()).hexdigest()

    def __hash__(self) -> int:
        """@brief Hash of self.h

        @param self Self.
        @return The hash of self.h.
        """
        
        return hash(self.h)
    
    def __eq__(self, __value: object) -> bool:
        """@brief Determines equality based on the hases of the inputs to the
        PDE solves.

        @param self Self.
        @param __value PDESolveWrapper to compare to.
        @return True if equal, False otherwise.
        """
        
        return __value.h == self.h
    
    
def memoizer(expensive_function):
    """@brief Wrapper to cache a computationally expensive function evaluation
    results for several inputs.

    @param expensive_function Handle to the expensive function.
    @return The callable that wraps and caches expensive_function.
    """

    @lru_cache(maxsize=16)
    def cached_wrapper(shell):
        """@brief Used to cache expensive_function over 16 calls.

        @param shell Input forwarding for the expensive_function call.
        @return The result of the expensive_function call.
        """
        
        return expensive_function(shell.values)

    @wraps(expensive_function)
    def wrapper(x: np.array):
        """@brief Wraps the expensive_function and passes the input through
        PDESolveWrapper, which does hashing for fast comparison of the input
        array x.

        @param x 1D np.array for the solve to wrap.
        @return The result of the expensive_function call with input x.
        """
        
        shell = PDESolveWrapper(x)
        return cached_wrapper(shell)
    
    return wrapper


class PDE:
    """@brief PDE class for the example Helmholtz from Baraldi, Manns,
    Moesezahl, and Severitt 2026. This is a Helmholtz PDE over the field of
    complex numbers with Robin boundary conditions on a rectangular domain.
    The domain is discretized into nx times ny rectangular cells that are
    decomposed into four triangles each. Please see the indicated paper for
    details and mathematical properties of the PDE.
    """
    
    def __init__(self, xlim, ylim, nx, ny,
                 k0_scalar=6.*np.pi, q_scalar=1.5, u0_dir=np.array([0., 1.])):
        """@brief Constructor of Helmholtz PDE class.

        @param self Self.
        @param xlim 1D np.array with two entries containing lower and upper
        bound of the PDE domain along the x-axis.
        @param ylim 1D np.array with two entries containing lower and upper
        bound of the PDE domain along the y-axis.
        @param nx Number of rectangular cells along the x-axis.
        @param ny Number of rectangular cells along the y-axis.
        @param k0_scalar Wave number.
        @param q_scalar Scaling for control input in (bi)linear terms.
        @param u0_dir 1D np.array with two entries that contains the direction
        vector of the incident wave.
        @return Nothing.
        """
        
        self._xlim = xlim
        self._ylim = ylim
        self._nx = nx
        self._ny = ny
        self._k0_scalar = k0_scalar
        self._q_scalar = q_scalar
        self._u0_dir = u0_dir
        self._create_mesh_and_spaces()
        self._create_fem_model()
        self.solve = memoizer(self._solve)

    def _create_mesh_and_spaces(self):
        """@brief Creates finite-element mesh und (vector) function spaces for
        the handling of state, control input as well as the components (real and
        imaginary part) of the state.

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
        self._elem_V_CG1 = element("CG", self._mesh.basix_cell(), 1, shape=(2,))
        self._V_CG1 = fem.functionspace(self._mesh, self._elem_V_CG1)
        self._x = ufl.SpatialCoordinate(self._mesh)
        self._CG1r, self._CG1r2V_dofmap = self._V_CG1.sub(0).collapse()
        self._CG1i, self._CG1i2V_dofmap = self._V_CG1.sub(1).collapse()            

    def _create_fem_model(self):
        """@brief Creates a mass matrix for the inner product of two DG0
        functions on the PDE mesh.

        @param self Self.
        @return Nothing.
        """
        
        w = ufl.TrialFunction(self._DG0)
        v_dg0 = ufl.TestFunction(self._DG0)
        self._MDGDG = utility.assemble_csr(fem.form(v_dg0*w*ufl.dx))

    def _create_u0(self):
        """@brief Creates the real and imaginary part of the incident wave u0
        using the direction vector passed to the constructor.

        @param self Self.
        @return Pair of real and imaginary part as ufl expressions.
        """
        
        u0r = ufl.cos(
            self._k0_scalar
            * (self._u0_dir[0] * self._x[0] + self._u0_dir[1] * self._x[1])
        )
        u0i = ufl.sin(
            self._k0_scalar
            * (self._u0_dir[0] * self._x[0] + self._u0_dir[1] * self._x[1])
        )
        return u0r, u0i
    
    def _assemble_K(self):
        """@brief Assembles the matrix of the linear part of the PDE involving
        the state, that is, the variational formulation of the Laplacian minus
        nominal term scaled with the squared wave number plus Robin boundary
        condition.

        @param self Self.
        @return The assembled matrix in CSR format.
        """
        
        u = ufl.TrialFunction(self._V_CG1)
        v = ufl.TestFunction(self._V_CG1)
        ur, ui = ufl.split(u)
        vr, vi = ufl.split(v)
        K_lin = fem.form(
            ufl.inner(ufl.grad(ur), ufl.grad(vr)) * ufl.dx \
            + ufl.inner(ufl.grad(ui), ufl.grad(vi)) * ufl.dx \
            - vr * self._k02 * ur * ufl.dx \
            - vi * self._k02 * ui * ufl.dx \
            + self._k0 * ui * vr * ufl.ds \
            - self._k0 * ur * vi * ufl.ds
        )         
        return utility.assemble_csr(K_lin)

    @cached_property
    def _k0(self):
        """@brief Cached property of wave number as fem.Constant object.

        @param self Self.
        @return Wave number as fem.Constant object.
        """
        
        return fem.Constant(self._mesh, PETSc.ScalarType(self._k0_scalar))
    
    @cached_property
    def _k02(self):
        """@brief Cached property of the squared wave number as fem.Constant
        object.

        @param self Self.
        @return Squared wave number as fem.Constant object.
        """
        
        return fem.Constant(self._mesh, PETSc.ScalarType(self._k0_scalar**2))

    @cached_property
    def _q(self):
        """@brief Cached property of scaling for control input in (bi)linear
        terms as fem.Constant object.

        @param self Self.
        @return Scaling for control input in (bi)linear terms as fem.Constant
        object.
        """
        
        return fem.Constant(self._mesh, PETSc.ScalarType(self._q_scalar))

    @cached_property
    def _u0(self):
        """@brief Cached property of pair of real and imaginary part of the
        incident wave as ufl expressions.

        @param self Self.
        @return Pair of real and imaginary part of the incident wave as ufl
        expressions.
        """
        
        return self._create_u0()

    @cached_property
    def _K(self):
        """@brief Cached property of the matrix of the linear part of the PDE
        involving the state, that is, the variational formulation of the
        Laplacian minus nominal term scaled with the squared wave number plus
        Robin boundary condition.

        @param self Self.
        @return The matrix of the linear part in CSR format.
        """
        
        return self._assemble_K()

    def _assemble_bilinear_term(self, w):
        """@brief Assembles the matrix of the bilinear part of the PDE involving
        state and control for the given control w.

        @param self Self.
        @param w Given control as dolfinx.fem.Function of space DG0.
        @return The assembled matrix in CSR format.
        """
        
        u = ufl.TrialFunction(self._V_CG1)
        v = ufl.TestFunction(self._V_CG1)
        ur, ui = ufl.split(u)
        vr, vi = ufl.split(v)
        bilinear_term = fem.form(
            - vr * self._k02 * self._q * w * ur * ufl.dx \
            - vi * self._k02 * self._q * w * ui * ufl.dx
        )    
        return utility.assemble_csr(bilinear_term)    
    
    def _assemble_rhs(self, w):
        """@brief Assembles the vector of the right-hand side of the PDE
        involving the control and constants only for the given control w.

        @param self Self.
        @param w Given control as dolfinx.fem.Function of space DG0.
        @return The assembled matrix in CSR format.
        """
        
        v = ufl.TestFunction(self._V_CG1)
        vr, vi = ufl.split(v)
        u0r, u0i = self._u0
        rhs = fem.form(
              vr * self._k02 * self._q * w * u0r * ufl.dx \
            + vi * self._k02 * self._q * w * u0i * ufl.dx
        )
        return utility.assemble_vec(rhs)

    def _solve(self, w_dg0_vec):
        """@brief Solves the Helmholtz equation for the given control input with
        values given in w_dg0_vec.

        @param self Self.
        @param w_dg0_vec 1D np.array containing the values of a
        dolfinx.fem.Function of space DG0.
        @return Pair of the resulting state vector and the assembled bilinear
        term (with w fixed to the given values in w_dg0_vec) as CSR matrix.
        """
        
        w = fem.Function(self._DG0)
        w.x.array[:] = w_dg0_vec
        K_csr = self._K
        Bw_csr = self._assemble_bilinear_term(w)
        cw_csr = self._assemble_rhs(w)
        u_vec = spsolve(K_csr + Bw_csr, cw_csr)
        return u_vec, Bw_csr

    def solve_adjoint(self, djdu_cg1, u_vcg1, Bw_csr):
        """@brief Solves the adjoint equation of Helmholtz equation for the
        given values of the objective differentiated with respect to u 
        in djdu_cg1 of dolfinx.fem.Function of space V_CG1, the solution to
        the state equation with values in u_vcg1 of dolfinx.fem.Function of
        space V_CG1, and the corresponding assembled bilinear form matrix with
        fixed control w.

        @param self Self.
        @param djdu_cg1 1D np.array of values of objective differentiated with
        respect to u in djdu_cg1 of dolfinx.fem.Function of space V_CG1.
        @param u_vcg1 1D np.array of values of the solution to the state
        equation with values in u_vcg1 of dolfinx.fem.Function of space V_CG1.
        @param Bw_csr Assembled bilinear form matrix with fixed control w.
        @return 1D np.array of the values of dolfinx.fem.Function of
        space V_CG1 of the solution to the adjoint equation.
        """
        
        v = ufl.TestFunction(self._V_CG1)
        vr, vi = ufl.split(v)

        u = fem.Function(self._V_CG1)
        u.x.array[:] = u_vcg1
        ur, ui = u.split()

        u0r, u0i = self._u0

        wtrial = ufl.TrialFunction(self._DG0)
        dBwucwdw = fem.form(
            - vr * self._k02 * self._q * wtrial * ur * ufl.dx \
            - vi * self._k02 * self._q * wtrial * ui * ufl.dx \
            - vr * self._k02 * self._q * wtrial * u0r * ufl.dx \
            - vi * self._k02 * self._q * wtrial * u0i * ufl.dx
        )
        dBwucwdw_csr = utility.assemble_csr(dBwucwdw)
        p_vec = dBwucwdw_csr.T @ spsolve(
            (self._K + Bw_csr).T, -djdu_cg1
        )
        return p_vec
    

