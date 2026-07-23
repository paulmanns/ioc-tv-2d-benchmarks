"""@brief Auxiliary functions and classes used by the other modules.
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


def make_w_integer_in_limits(w_vec, wlim):
    """@brief Computes max(min(round(w), max(wlim)), min(wlim)).

    @param w_vec input control (1D np.array of integers stored as floats).
    @param wlim control limits (assumed to be integer).
    @return max(min(round(w), max(wlim)), min(wlim))
    """
    
    return np.minimum(np.maximum(np.rint(w_vec), np.min(wlim)), np.max(wlim))


def save_wu(w_vec, fn, opt_, dir_prefix_, save_ctrls_):
    """@brief Saves images of the the control vector and the corresponding
    state vector to disk and. Saves the control vector as npy-file to disk if
    the flag save_ctrls_ is True.

    @param w_vec input control (1D np.array of floats).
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
    """@brief returns a boolean mask of given shape with True at the specified
        indices and False elsewhere.

    @param indices list or array of indices to be set to True in the mask.
    @param shape shape of the output boolean mask.
    @return boolean mask of given shape with True at the specified indices and False
    """
    
    mask = np.zeros(shape, dtype=bool)
    mask[indices] = True
    return mask


def assemble_vec(form):
    """@brief converts a dolfinx.fem form to a vector (1D np.array).

    @param form dolfinx.fem form to be converted to a vector.
    @return 1D np.array containing the assembled vector.
    """
    
    V = fem.petsc.create_vector(form)
    fem.petsc.assemble_vector(V, form)
    V.assemble()
    return V.getArray()


def assemble_csr(form, bcs=[]):
    """@brief converts a dolfinx.fem form with boundary conditions bcs to a
    sparse matrix in Compressed Sparse Row (CSR) format.

    @param form dolfinx.fem form to be converted to a sparse matrix.
    @param bcs boundary conditions.
    @return sparse matrix in CSR format.
    """
    
    A = fem.petsc.create_matrix(form)
    fem.petsc.assemble_matrix(A, form, bcs=bcs)
    A.assemble()
    return csr_matrix(A.getValuesCSR()[::-1], shape=A.size)


def project(fun, V):
    """@brief projects a dolfinx.fem function fun onto a function space V.

    @param fun dolfinx.fem function to be projected.
    @param V function space onto which to project.
    @return projected function.
    """
    
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    L = u*v*ufl.dx
    rhs = fun*v*ufl.dx
    problem = fem.petsc.LinearProblem(
        L, rhs, bcs=[],
        petsc_options={"ksp_type":"preonly", "pc_type":"lu"}
    )
    u = problem.solve()
    return u


def filter_rectangle_dofs(xlim, ylim, V):
    """@brief computes the indices of the dofs of a function space V that are
    located within a rectangle defined by xlim and ylim.

    @param xlim np.array of [min, max] x-coordinates.
    @param ylim np.array of [min, max] y-coordinates.
    @param V function space.
    @return np.array of indices of dofs within the rectangle.
    """
    
    coors = V.tabulate_dof_coordinates()[:,:2]
    mask = (xlim[0] <= coors[:,0]) & (coors[:,0] <= xlim[1]) \
         & (ylim[0] <= coors[:,1]) & (coors[:,1] <= ylim[1])
    return np.where(mask)[0]


# only works correctly if the meshes underlying the function spaces coincide
def interpolate_vec2vec(vec, V_src, V_dst):
    """@brief interpolates a the vector data vec of a function of a function
    space V_src to a vector defined on a function space V_dst. It is assumed
    that the meshes underlying the function spaces coincide.

    @param vec 1D np.array of vector data.
    @param V_src source function space.
    @param V_dst destination function space.
    @return 1D np.array of interpolated vector data.
    """
    
    f_V1 = fem.Function(V_src)
    f_V1.x.array[:] = vec
    f_V2 = fem.Function(V_dst)
    f_V2.interpolate(f_V1)
    return f_V2.x.array


class RT0RectangleDofMap:
    """@brief Container class for the facet-to-dof and the facet-to-h (= facet
    width) map of an RT0 function space defined on a rectangular mesh. It is
    assumed that the passed RT0 function space is created on a rectangular mesh
    (created with dolfinx.mesh.create_rectangle).
    """
    
    def __init__(self, RT0):
        """@brief Constructor of the RT0RectangleDofMap class.

        @param self Self.
        @param RT0 RT0 function space defined on a rectangular mesh.
        @return nothing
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
            print(fem.locate_dofs_topological(
                RT0, facet_dim, entities=np.array([i])
            ))
            dofs[i] = fem.locate_dofs_topological(
                RT0, facet_dim, entities=np.array([i])
            )
        facet2dof_mat = csr_matrix(
            (np.ones((n_facets,), dtype=np.int32), (dofs, facets))
        )
        self.dof_list = RT0.dofmap.list
        self.dof_h = facet2dof_mat @ h_facets


class DG0OnSqrImageDofMap:
    """@brief Container class for the mapping between the dofs of a DG0 function
    space and the pixels of a square image when the DG0 function space is
    defined on a square with the same number of grid cells in the x- and
    y-direction as the square image
    """
    
    def __init__(self, DG0):
        """@brief Constructor of the DG0OnSqrImageDofMap class.

        @param self Self.
        @param DG0 DG0 function space defined on a square image.
        @return nothing.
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
    """@brief Container class for the mapping between the dofs of a DG0 function
    space and the pixels of a square image.
    """
    
    def __init__(self, DG0, xlim, ylim, nx, ny):
        """@brief Constructor of the DG0ImageDofMap class.

        @param self Self.
        @param DG0 DG0 function space defined on a square image.
        @param xlim Limits of the image in the x-direction.
        @param ylim Limits of the image in the y-direction.
        @param nx Number of grid cells of the image in the x-direction.
        @param ny Number of grid cells of the image in the y-direction.
        @return nothing.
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


class DG0DG0DofMap:
    """@brief Container class for the mapping between the dofs of two DG0
    function spaces. Maps dofs (grid cell centers) of DG0 function space on
    fine mesh to dofs (grid cell centers) of DG0 function space on coarse mesh.
    It is assumed that every grid cell of the coarse mesh consists of the same
    number grid cells of the fine mesh. Allows to filter the dofs of the fine
    mesh by a boolean mask.
    """
    
    def __init__(self, DG0_fine, DG0_coarse, filter_fine=None):
        """@brief Constructor of the DG0DG0DofMap class.

        @param self Self.
        @param DG0_fine DG0 function space defined on the fine mesh.
        @param DG0_coarse DG0 function space defined on the coarse mesh.
        @param filter_fine Optional filter for the dofs of the fine mesh
        to be considered in the map.
        @return nothing.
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
    """@brief Finite difference check of the gradient g_vec of the objective
    function of an opt object at the point w_vec. The function computes the
    finite difference approximation of the gradient and compares it to g_vec.
    The result is outputed to the console for different values of the step size
    h. The function also checks that the mapping from fine to coarse dofs is consistent.

    @param opt Optimization object that contains functions to compute the
    objective function fu.
    @param g_vec 1D np.array containing the gradient of the objective function
    at the point w_vec to be checked.
    @param w_vec Point at which to check the gradient.
    @return nothing.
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
      """@brief Removes a handler from a logger and closes the handler.

      @param logger Logger from which to remove the handler.
      @param handler Handler to be removed from the logger.
      @return nothing.
      """
      
      logger.removeHandler(handler)
      handler.close()


def clear_loggers(dir_prefix):
    """@brief Clears all loggers that have a file handler with a filename
    containing the specified directory prefix. This is useful for cleaning up
    loggers before running tests or reinitializing logging. Note that the
    clear_loggers function relies on a unique identification of the
    output subdirectory name for the experiments. This may be improved
    at some point in the future.

    @param dir_prefix Directory prefix to identify log files.
    @return nothing.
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