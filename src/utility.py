"""@brief TODO: module documentation.

"""

import logging
import numpy as np
import scipy as sp

import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from pathlib import Path

from petsc4py import PETSc


def make_w_integer_in_limits(w, wlim):
    """@brief Computes max(min(round(w), max(wlim)), min(wlim)).

    @param w input control (assumed to be integer).
    @param wlim control limits (assumed to be integer).
    @return max(min(round(w), max(wlim)), min(wlim))
    """
    
    return np.minimum(np.maximum(np.rint(w), np.min(wlim)), np.max(wlim))


def save_wu(w_vec, fn, opt_, dir_prefix_, save_ctrls_):
    """@brief Saves images of the the control vector and the corresponding
    state vector to disk and. Saves the control vector as npy-file to disk if
    the flag save_ctrls_ is True.

    @param w_vec input control (np.array of floats).
    @param fn filename.
    @param opt_ optimization object.
    @param dir_prefix_ directory prefix.
    @param save_ctrls_ flag to save controls as npy-file to disk.
    @return nothing
    """
    
    if save_ctrls_:
        path = Path.cwd() / dir_prefix_
        path.mkdir(parents=True, exist_ok=True)    
        np.save(path / (fn + ".npy"), w_vec)
    opt_.save_w(w_vec, fn)
    opt_.save_u4w(w_vec, "u4" + fn)


def indices_to_mask(indices, shape):
    """@brief TODO: describe function.

    @param indices TODO.
    @param shape TODO.
    @return TODO.
    """
    
    mask = np.zeros(shape, dtype=bool)
    mask[indices] = True
    return mask


def assemble_vec(a):
    """@brief TODO: describe function.

    @param a TODO.
    @return TODO.
    """
    
    V = fem.petsc.create_vector(a)
    fem.petsc.assemble_vector(V, a)
    V.assemble()
    return V.getArray()


def assemble_csr(a, bcs=[]):
    """@brief TODO: describe function.

    @param a TODO.
    @param bcs TODO.
    @return TODO.
    """
    
    A = fem.petsc.create_matrix(a)
    fem.petsc.assemble_matrix(A, a, bcs=bcs)
    A.assemble()
    return csr_matrix(A.getValuesCSR()[::-1], shape=A.size)


def project(uu, V):
    """@brief TODO: describe function.

    @param uu TODO.
    @param V TODO.
    @return TODO.
    """
    
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    L = u*v*ufl.dx
    rhs = uu*v*ufl.dx
    problem = fem.petsc.LinearProblem(
        L, rhs, bcs=[],
        petsc_options={"ksp_type":"preonly", "pc_type":"lu"}
    )
    u = problem.solve()
    return u


def filter_rectangle_dofs(xlim, ylim, V):
    """@brief TODO: describe function.

    @param xlim TODO.
    @param ylim TODO.
    @param V TODO.
    @return TODO.
    """
    
    coors = V.tabulate_dof_coordinates()[:,:2]
    mask = (xlim[0] <= coors[:,0]) & (coors[:,0] <= xlim[1]) \
         & (ylim[0] <= coors[:,1]) & (coors[:,1] <= ylim[1])
    return np.where(mask)[0]


# only works correctly if the meshes underlying the function spaces coincide
def interpolate_vec2vec(vec, V_src, V_dst):
    """@brief TODO: describe function.

    @param vec TODO.
    @param V_src TODO.
    @param V_dst TODO.
    @return TODO.
    """
    
    f_V1 = fem.Function(V_src)
    f_V1.x.array[:] = vec
    f_V2 = fem.Function(V_dst)
    f_V2.interpolate(f_V1)
    return f_V2.x.array


class RT0RectangleDofMap:
    # It is assumed that the passed RT0 function space is created on a
    # rectangular mesh (created with dolfinx.mesh.create_rectangle).
    """@brief TODO: describe class.
    """
    
    def __init__(self, RT0):
        """@brief TODO: describe function.

        @param self TODO.
        @param RT0 TODO.
        @return TODO.
        """
        
        facet_dim = 1
        facets = mesh.locate_entities(
            RT0.mesh, facet_dim, lambda x: np.full((x.shape[1],), True)
        )
        n_facets = facets.size
        h_facets = RT0.mesh.h(facet_dim, np.arange(n_facets))

        dofs = np.zeros((n_facets,), dtype=np.int32)
        facets = np.arange(n_facets, dtype=np.int32)
        for i in range(n_facets):
            dofs[i] = fem.locate_dofs_topological(
                RT0, facet_dim, entities=np.array([i])
            )
        facet2dof_mat = csr_matrix(
            (np.ones((n_facets,), dtype=np.int32), (dofs, facets))
        )
        self.dof_list = RT0.dofmap.list
        self.dof_h = facet2dof_mat @ h_facets


class DG0OnSqrImageDofMap:
    """@brief TODO: describe class.
    """
    
    def __init__(self, DG0):
        """@brief TODO: describe function.

        @param self TODO.
        @param DG0 TODO.
        @return TODO.
        """
        
        ctrs = DG0.tabulate_dof_coordinates()[:,:2]
        n_pixel = ctrs.shape[0]
        midpoints_m10 = np.zeros((n_pixel, 2))
        midpoints_m10[:,0] = -ctrs[:,1]
        midpoints_m10[:,1] =  ctrs[:,0]
        permutation = np.lexsort(np.rot90(midpoints_m10))
        self.dg02img = csr_matrix(
            (np.ones(n_pixel), (np.arange(n_pixel), permutation))
        )
        self.img2dg0 = np.transpose(self.dg02img)


class DG0ImageDofMap:
    """@brief TODO: describe class.
    """
    
    def __init__(self, DG0, xlim, ylim, nx, ny):
        """@brief TODO: describe function.

        @param self TODO.
        @param DG0 TODO.
        @param xlim TODO.
        @param ylim TODO.
        @param nx TODO.
        @param ny TODO.
        @return TODO.
        """
        
        pt_bottom_left = np.array([xlim[0], ylim[0]])
        pt_top_right = np.array([xlim[1], ylim[1]])
        mesh_ = mesh.create_rectangle(
            MPI.COMM_WORLD,
            points=((pt_bottom_left, pt_top_right)),
            n=(nx, ny),
            cell_type=mesh.CellType.quadrilateral
        )
        mesh_.topology.create_connectivity(
            mesh_.topology.dim, mesh_.topology.dim
        )        
        DG0_sqr = fem.functionspace(mesh_, ("DG", 0))
        self.dg0sqr2dg0_map = DG0DG0DofMap(DG0, DG0_sqr)
        self.img2dg0sqr_map = DG0OnSqrImageDofMap(DG0_sqr)
        
        self.dg02img = self.img2dg0sqr_map.dg02img @ self.dg0sqr2dg0_map.f2c
        self.img2dg0 = np.transpose(self.dg02img)


# Maps dofs (grid cell centers) of DG0 function space on fine mesh to dofs (grid
# cell centers) of DG0 function space on coarse mesh. It is assumed that every
# grid cell of the coarse mesh consists of the same number grid cells of the
# fine mesh.
class DG0DG0DofMap:
    """@brief TODO: describe class.
    """
    
    def __init__(self, DG0_fine, DG0_coarse, filter_fine=None):
        """@brief TODO: describe function.

        @param self TODO.
        @param DG0_fine TODO.
        @param DG0_coarse TODO.
        @param filter_fine TODO.
        @return TODO.
        """
        
        ctrs_coarse = DG0_coarse.tabulate_dof_coordinates()[:,:2]
        ctrs_fine = DG0_fine.tabulate_dof_coordinates()[:,:2]
        n_dofs_coarse = ctrs_coarse.shape[0]
        n_dofs_fine = ctrs_fine.shape[0]

        if filter_fine is None:
            ctrs_fine_filtered = ctrs_fine
            n_dofs_fine_filtered = n_dofs_fine
            c2f_row_idx = np.arange(n_dofs_fine)
        else:
            ctrs_fine_filtered = ctrs_fine[filter_fine,:]
            n_dofs_fine_filtered = filter_fine.size
            c2f_row_idx = filter_fine

        assert n_dofs_fine_filtered % n_dofs_coarse == 0
        n_fine_per_coarse = n_dofs_fine_filtered // n_dofs_coarse

        c2f_col_idx = np.empty(n_dofs_fine_filtered, dtype=np.int32)  
        c2f_vals = np.ones(n_dofs_fine_filtered)

        # The command
        #   c2f_col_idx = np.argmin(cdist(ctrs_fine, ctrs_coarse), axis=1)
        # may allocate too much memory at once.
        for i in range(n_dofs_coarse):
            si = i * n_fine_per_coarse
            ei = (i + 1) * n_fine_per_coarse
            c2f_col_idx[si:ei] = np.argmin(
                cdist(ctrs_fine_filtered[si:ei,:], ctrs_coarse),
                axis=1
            )
        assert (c2f_col_idx < n_dofs_coarse).all()
        assert (c2f_col_idx >= 0).all()

        # coarse to fine map
        self.c2f = csr_matrix(
            (c2f_vals, (c2f_row_idx, c2f_col_idx)),
            shape=(n_dofs_fine, n_dofs_coarse)
        )
        
        # fine to coarse map
        self.f2c = csr_matrix(
            (c2f_vals / n_fine_per_coarse, (c2f_col_idx, c2f_row_idx)),
            shape=(n_dofs_coarse, n_dofs_fine)
        )

        if filter_fine is None:
            one_in_fine = np.ones((n_dofs_fine,))
        else:
            one_in_fine = np.zeros((n_dofs_fine,))
            one_in_fine[filter_fine] = 1.

        assert np.isclose(
            np.linalg.norm(one_in_fine - self.c2f.sum(axis=1).flatten()), 0.)
        assert np.isclose(
            np.linalg.norm(np.ones(n_dofs_coarse) - self.f2c.sum(axis=1).flatten()), 0.)

       
def fd_check(opt, g_vec, w_vec):
    """@brief TODO: describe function.

    @param opt TODO.
    @param g_vec TODO.
    @param w_vec TODO.
    @return TODO.
    """
    
    loh = [1e-1,1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10]
    log = np.zeros((g_vec.size, len(loh)))
    assert g_vec.shape == w_vec.shape
    jn, un = opt.fu(w_vec)
    wh_vec = w_vec.copy()
    for i, h in enumerate(loh):
        print("FD check, h = %.2e" % h)
        for j in range(g_vec.size):
            if j % 10000 == 0:
                print("%8u of %8u" % (j, g_vec.size))
            tmp = wh_vec[j]
            wh_vec[j] += h
            jh, uh = opt.fu(wh_vec)
            log[j, i] = (jh - jn) / h
            wh_vec[j] = tmp

    for i in range(len(loh)):
        print("%2u   %.4e   %.4e   %.4e" % (
            i,
            np.linalg.norm(log[:, i] - g_vec),
            np.linalg.norm(g_vec), 
            np.linalg.norm(log[:, i]))
        )

    assert np.isclose(sp.sparse.linalg.norm(
        sp.sparse.identity(w_vec.size, format="csr") \
            - opt._pde_w_dof_map.f2c @ opt._pde_w_dof_map.c2f
    ), 0.)


def remove_handler_from_logger(logger, handler):
      """@brief TODO: describe function.

      @param logger TODO.
      @param handler TODO.
      @return TODO.
      """
      
      logger.removeHandler(handler)
      handler.close()

# TODO: the clear_loggers function relies on a unique identification of the
# output subdirectory name for the experiments. This should be improved
# at some point in the future.
def clear_loggers(dir_prefix):
    """@brief TODO: describe function.

    @param dir_prefix TODO.
    @return TODO.
    """
    
    loggers = filter(
        lambda lg: isinstance(lg, logging.Logger),
        list(logging.Logger.manager.loggerDict.values()))
    for logger in loggers:
        lo_handlers = filter(
            lambda h: isinstance(h, logging.FileHandler) 
            and dir_prefix in h.baseFilename, 
            logger.handlers)
        for handler in lo_handlers:
            remove_handler_from_logger(logger, handler)