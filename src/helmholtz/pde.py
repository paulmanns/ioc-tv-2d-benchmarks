"""@brief TODO: module documentation.

"""

import hashlib
import numpy as np
from functools import lru_cache, wraps
from functools import cached_property
from scipy.sparse.linalg import factorized, norm, spsolve
from scipy.sparse import diags

# dolfinx-related imports
import dolfinx.fem.petsc
import ufl
from basix.ufl import element
from dolfinx import mesh, fem
from mpi4py import MPI
from petsc4py import PETSc

# imports from this package
import src.utility as utility

    
class PDESolveWrapper:
    """@brief TODO: describe class.
    """
    
    def __init__(self, x: np.array) -> None:
        """@brief TODO: describe function.

        @param self TODO.
        @param x TODO.
        @return TODO.
        """
        
        self.values = x
        self.h = hashlib.sha224(x.view()).hexdigest()

    def __hash__(self) -> int:
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return hash(self.h)
    
    def __eq__(self, __value: object) -> bool:
        """@brief TODO: describe function.

        @param self TODO.
        @param __value TODO.
        @return TODO.
        """
        
        return __value.h == self.h
    
    
def memoizer(expensive_function):
    """@brief TODO: describe function.

    @param expensive_function TODO.
    @return TODO.
    """

    @lru_cache(maxsize=16)
    def cached_wrapper(shell):
        """@brief TODO: describe function.

        @param shell TODO.
        @return TODO.
        """
        
        return expensive_function(shell.values)

    @wraps(expensive_function)
    def wrapper(x: np.array):
        """@brief TODO: describe function.

        @param x TODO.
        @return TODO.
        """
        
        shell = PDESolveWrapper(x)
        return cached_wrapper(shell)
    
    return wrapper


class PDE:
    """@brief TODO: describe class.
    """
    
    def __init__(self, xlim, ylim, nx, ny,
                 k0_scalar=6.*np.pi, q_scalar=1.5, u0_dir=np.array([0., 1.])):
        """@brief TODO: describe function.

        @param self TODO.
        @param xlim TODO.
        @param ylim TODO.
        @param nx TODO.
        @param ny TODO.
        @param k0_scalar TODO.
        @param q_scalar TODO.
        @param u0_dir TODO.
        @return TODO.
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
        self._elem_V_CG1 = element("CG", self._mesh.basix_cell(), 1, shape=(2,))
        self._V_CG1 = fem.functionspace(self._mesh, self._elem_V_CG1)
        self._x = ufl.SpatialCoordinate(self._mesh)
        self._CG1r, self._CG1r2V_dofmap = self._V_CG1.sub(0).collapse()
        self._CG1i, self._CG1i2V_dofmap = self._V_CG1.sub(1).collapse()            

    def _create_fem_model(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        w = ufl.TrialFunction(self._DG0)
        v_dg0 = ufl.TestFunction(self._DG0)
        self._MDGDG = utility.assemble_csr(fem.form(v_dg0*w*ufl.dx))

    def _create_u0(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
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
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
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
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return fem.Constant(self._mesh, PETSc.ScalarType(self._k0_scalar))
    
    @cached_property
    def _k02(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return fem.Constant(self._mesh, PETSc.ScalarType(self._k0_scalar**2))

    @cached_property
    def _q(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return fem.Constant(self._mesh, PETSc.ScalarType(self._q_scalar))

    @cached_property
    def _u0(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._create_u0()

    @cached_property
    def _K(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._assemble_K()

    def _assemble_bilinear_term(self, w):
        """@brief TODO: describe function.

        @param self TODO.
        @param w TODO.
        @return TODO.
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
        """@brief TODO: describe function.

        @param self TODO.
        @param w TODO.
        @return TODO.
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
        """@brief TODO: describe function.

        @param self TODO.
        @param w_dg0_vec TODO.
        @return TODO.
        """
        
        w = fem.Function(self._DG0)
        w.x.array[:] = w_dg0_vec
        K_csr = self._K
        Bw_csr = self._assemble_bilinear_term(w)
        cw_csr = self._assemble_rhs(w)
        u_vec = spsolve(K_csr + Bw_csr, cw_csr)
        return u_vec, Bw_csr

    def solve_adjoint(self, djdu_cg1, u_vcg1, Bw_csr):
        """@brief TODO: describe function.

        @param self TODO.
        @param djdu_cg1 TODO.
        @param u_vcg1 TODO.
        @param Bw_csr TODO.
        @return TODO.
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
    

