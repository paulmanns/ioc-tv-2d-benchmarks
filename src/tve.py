"""@brief Exact TV regularization (TVe) on the control grid in 2D using
rectangular grid cells.
"""

import logging
import numpy as np
from functools import cached_property
from pathlib import Path
from scipy.sparse import csr_matrix, save_npz

# dolfinx-related imports
from dolfinx import fem, mesh
from mpi4py import MPI


class TVe:
    """@brief TVe class handling exact TV regularization in 2D using rectangular
    grid cells. Exact TV regularization has anisotropic effects due to the
    geometry of the discretization cells. Handles rectangular axis-aligned
    control grid of rectangular axis-aligned discretization cells.
    """
    
    def __init__(self, xlim, ylim, nx, ny, dir_prefix=".",
                 log_level=logging.INFO):
        """@brief Constructor for TVe class.

        @param self Self.
        @param xlim 1D np.array with two entries of the x-limits of the control
        domain.
        @param ylim 1D np.array with two entries of the y-limits of the control
        domain.
        @param nx Number of cells in the x-direction.
        @param ny Number of cells in the y-direction.
        @param dir_prefix Directory prefix for logging.
        @param log_level Logging level.
        @return nothing.
        """
        
        assert xlim.size == 2
        assert ylim.size == 2
        self._xlim = xlim
        self._ylim = ylim
        self._nx = nx
        self._ny = ny
        self._c_tv_tvh = np.sqrt(2.)
        self._dir_prefix = dir_prefix

        self._setup_logging(dir_prefix, log_level)
        self._setup_mesh()
        self._DG0 = fem.functionspace(self._mesh, ("DG", 0))

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief Setup logging for TVe class.

        @param self Self.
        @param log_dir_prefix directory prefix for logging.
        @param log_level logging level.
        @return nothing.
        """
        
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("tve")
        self._log_file_handler = logging.FileHandler(
            str(path / "tve.log"), mode="a"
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
        """@brief Setup mesh (control grid / tau-grid in Manns and Schiemann 2025)
        for TVe class.

        @param self Self.
        @return nothing.
        """
        
        pt_bottom_left = np.array([self._xlim[0], self._ylim[0]])
        pt_top_right = np.array([self._xlim[1], self._ylim[1]])
        self._mesh = mesh.create_rectangle(
            MPI.COMM_WORLD,
            points=((pt_bottom_left, pt_top_right)),
            n=(self._nx, self._ny),
            cell_type=mesh.CellType.quadrilateral
        )
        self._mesh.topology.create_connectivity(
            self._mesh.topology.dim, self._mesh.topology.dim
        )

    def _create_f2r(self):
        """@brief Creates a connectivity map from facets (edges) to rectangles
        (cells).

        @param self Self.
        @return The connectivity map from facets to rectangles.
        """
        
        self._mesh.topology.create_connectivity(
            self._mesh.topology.dim - 1, self._mesh.topology.dim
        )
        return self._mesh.topology.connectivity(
            self._mesh.topology.dim - 1, self._mesh.topology.dim
        )

    def _create_r2f(self):
        """@brief Creates a connectivity map from rectangles (cells) to
        facets (edges).

        @param self Self.
        @return The connectivity map from rectangles to facets.
        """
        
        self._mesh.topology.create_connectivity(
            self._mesh.topology.dim, self._mesh.topology.dim - 1
        )
        return self._mesh.topology.connectivity(
            self._mesh.topology.dim, self._mesh.topology.dim - 1
        )
   
    def _create_ido_csr(self):
        """@brief Creates difference operator / stencil over the interior facets
        in CSR format.
        
        @param self Self.
        @return The interior differences operator in CSR format.
        """
        
        self._logger.info("Assembling interior differences operator ...")
        facet_dim = 1
        sqr_dim = 2
        facets = mesh.locate_entities(
            self._mesh, facet_dim, lambda x: np.full((x.shape[1],), True)
        )
        num_facets = facets.size
        bnd_facets = mesh.locate_entities_boundary(
            self._mesh, facet_dim, lambda x: np.full((x.shape[1],), True)
        )
        int_facets = np.delete(np.arange(num_facets), bnd_facets)
        num_int_facets = int_facets.size        
        ido_h = self._mesh.h(facet_dim, int_facets)
        ido_row_idx = np.repeat(np.arange(num_int_facets), 2).astype(np.int32)
        ido_col_idx = np.zeros((2*num_int_facets,), dtype=np.int32)
        ido_val = np.tile(np.array([1.,-1.]), num_int_facets) \
            * np.repeat(ido_h, 2)
        for i, f in enumerate(int_facets):
            sqr_dofs = fem.locate_dofs_topological(
                self._DG0, sqr_dim, np.array(self._f2r.links(f).tolist())
            )
            ido_col_idx[2*i:2*i+2] = sqr_dofs[:]
            assert sqr_dofs.size == 2
        ido_csr = csr_matrix((ido_val, (ido_row_idx, ido_col_idx)))

        path = Path.cwd() / self._dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        save_npz(str(path / "tve_ido_csr.npz"), ido_csr)
        np.savetxt(str(path / "tve_cell_ctrs.csv"), 
                   self._DG0.tabulate_dof_coordinates()[:,:2], delimiter=",")        
        self._logger.info("Assembling interior differences operator done.")
        return ido_csr

    def _create_bdo_csr(self):
        """@brief Creates difference operator / stencil over the boundary facets
        in CSR format.

        @param self Self.
        @return The boundary differences operator in CSR format.
        """
        
        self._logger.info("Assembling boundary differences operator ...")
        facet_dim = 1
        sqr_dim = 2
        bnd_facets = mesh.locate_entities_boundary(
            self._mesh, facet_dim, lambda x: np.full((x.shape[1],), True)
        )
        bdo_h = self._mesh.h(facet_dim, bnd_facets)
        num_bnd_facets = bnd_facets.size
        bdo_row_idx = np.arange(num_bnd_facets).astype(np.int32)
        bdo_col_idx = np.zeros((num_bnd_facets,), dtype=np.int32)
        bdo_val = bdo_h
        for i, f in enumerate(bnd_facets):
            sqr_dofs = fem.locate_dofs_topological(
                self._DG0, sqr_dim, np.array(self._f2r.links(f).tolist())
            )
            assert sqr_dofs.size == 1
            bdo_col_idx[i] = sqr_dofs[:]
        bdo_csr = csr_matrix((bdo_val, (bdo_row_idx, bdo_col_idx)))

        path = Path.cwd() / self._dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        save_npz(str(path / "tve_bnd_csr.npz"), bdo_csr)
        self._logger.info("Assembling boundary differences operator done.")
        return bdo_csr
    
    def _create_dof2ctr(self):
        """@brief Creates mapping from degrees of freedom to coordinates of the
        cell centers.

        @param self Self.
        @return Matrix of the mapping.
        """
        
        return self._DG0.tabulate_dof_coordinates()[:,:2]

    @cached_property
    def _dof2ctr(self):
        """@brief Cached property of the mapping from degrees of freedom to
        coordinates of the cell centers.

        @param self Self.
        @return Matrix of the mapping.
        """
        
        return self._create_dof2ctr()

    @cached_property
    def _f2r(self):
        """@brief Cached property of the connectivity map from facets to
        rectangles.

        @param self Self.
        @return The connectivity map from facets to rectangles.
        """
        
        return self._create_f2r()

    @cached_property
    def _r2f(self):
        """@brief Cached property of the connectivity map from rectangles to
        facets.

        @param self Self.
        @return The connectivity map from rectangles to facets.
        """
        
        return self._create_r2f()

    @cached_property
    def _ido_csr(self):
        """@brief Cached property of difference operator / stencil over the
        interior facets in CSR format.

        @param self Self.
        @return the interior differences operator in CSR format.
        """
        
        return self._create_ido_csr()
    
    @cached_property
    def _bdo_csr(self):
        """@brief Cached property of difference operator / stencil over the
        boundary facets in CSR format.

        @param self Self.
        @return the boundary differences operator in CSR format.
        """
        
        return self._create_bdo_csr()    

    def _eval_interior_differences(self, w_vec):
        """@brief applies the interior differences operator to a DG0 control
        function with values stored in w_vec.

        @param self Self.
        @param w_vec The vector of control values.
        @return The result of applying the interior differences operator.
        """
        
        return self._ido_csr @ w_vec

    def _eval_boundary_differences(self, w_vec):
        """@brief applies the boundary differences operator to a DG0 control
        function with values stored in w_vec.

        @param self Self.
        @param w_vec The vector of control values.
        @return The result of applying the boundary differences operator.
        """
        
        return self._bdo_csr @ w_vec
    
    def eval_tve(self, w_vec, scale_tv_int=False, bnd=False):
        """@brief Computes the exact TV regularization term for a DG0 control
        function with values stored in w_vec. scale_tv_int = True indicates that
        the interior facets are scaled by one over c_tv_tvh. This makes sense
        when using TVh to approximate the true value of TV for fine enough grids
        to make the exact TV contribution vanish for fine enough grids; see
        Manns and Schiemann 2025. This also makes sense when the values need
        to be compared to the TVh term for the same control function.
        bnd = True indicates that TV of the boundary is computed and added to
        the TV term assuming homogeneous Dirichlet boundary data.

        @param self Self.
        @param w_vec The vector of control values.
        @param scale_tv_int Flag indicating if the interior TV term is scaled.
        @param bnd Flag indicating if the boundary TV term is computed and
        added.
        @return The exact TV regularization term.
        """
        
        tv_int = np.linalg.norm(self._eval_interior_differences(w_vec), 1)
        tv_bnd = 0.
        if bnd:
            tv_bnd = np.linalg.norm(self._eval_boundary_differences(w_vec), 1)
        scale_int = self._c_tv_tvh**-1 if scale_tv_int else 1.
        return scale_int * tv_int + tv_bnd