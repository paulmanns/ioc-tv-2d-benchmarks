"""@brief Total Variation smoothing (TVs) Module that implements a Huber
smoothing of the Euclidean norm in $\\int_{\\Omega} \\|\\nabla f\\|$ for DG0
functions.
"""

from functools import cached_property
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse import diags, eye, vstack

# dolfinx-related imports
from dolfinx import fem, mesh
from mpi4py import MPI

class TVs:
    """@brief Implements a Huber smoothing of the Euclidean norm in 
    $\\int_{\\Omega} \\|\\nabla f\\|$; see appendix of Chambolle, Tan, and
    Vaiter 2017. Accelerated alternating descent methods for Dykstra-like problems.
    Journal of Mathematical Imaging and Vision, 59:481–497, 2017.
    
    Adjustments are necessary here to be able to use a piecewise constant f.
    Thus the integration over \nabla f is substituted by summing scaled with h
    over a central difference stencil as in Lai, Lucier, and Wang 2009. The
    convergence of a central-difference discretization of Rudin–Osher–Fatemi
    model for image denoising. Proceedings of Scale Space and Variational
    Methods in Computer Vision (SSVM) 2009, Norway.

    Currently, square cells are assumed; see the assertion in
    _create_centered_fd_stencil. This may be adjusted in the future if
    needed. 
    """
    
    def __init__(self, 
                 tve,
                 epsilon,
                 bnd):
        """@brief Constructor of the TVs class.

        @param self Self.
        @param tve TVe object that contains the mesh and function space
        information for the control variable for which the TV regularization
        is applied.
        @param epsilon Smoothing parameter for Huber regularization.
        @param bnd Flag indicating if TV is computed with a homogeneous
        Dirichlet boundary condition or not
        @return nothing.
        """
        
        self._tve = tve
        self._epsilon = epsilon
        self._bnd = bnd

    def _create_centered_fd_stencil(self):
        """@brief creates a centered finite difference stencil for the gradient
        in the (Huber-regularized) TV regularization when written as
        $\\int_{\\Omega} huber_{\varepsilon}(\\nabla f)$, where
        $huber_{\\varepsilon}$ is the Huber regularization of the Euclidean norm
        with smoothing parameter $\\varepsilon$.

        @param self Self.
        @return the centered finite difference stencil, the mesh size h, and
        the number of cells.
        """
        
        dof_cells = self._tve._DG0.tabulate_dof_coordinates()[:,:2]
        ncells = dof_cells.shape[0]

        facet_dim = 1
        cell_dim = 2

        facets = mesh.locate_entities(
            self._tve._mesh, facet_dim, lambda x: np.full((x.shape[1],), True)
        )
        num_facets = facets.size
        bnd_facets = mesh.locate_entities_boundary(
            self._tve._mesh, facet_dim, lambda x: np.full((x.shape[1],), True)
        )
        int_facets = np.delete(np.arange(num_facets), bnd_facets)
        num_int_facets = int_facets.size        

        int_h = self._tve._mesh.h(facet_dim, int_facets)
        assert np.allclose(int_h, int_h[0])
       
        stencil_y_row = np.full((2*ncells,), 2*ncells + 1)
        stencil_y_col = np.zeros((2*ncells,))
        stencil_y_val = np.zeros((2*ncells,))

        stencil_x_row = np.full((2*ncells,), 2*ncells + 1)
        stencil_x_col = np.zeros((2*ncells,))
        stencil_x_val = np.zeros((2*ncells,))

        niy = 0
        nix = 0

        for i, f in enumerate(int_facets):
            cell_dofs = fem.locate_dofs_topological(
                self._tve._DG0,
                cell_dim,
                np.array(self._tve._f2r.links(f).tolist())
            )
            
            # dy of stencil
            if np.isclose(dof_cells[cell_dofs[0],0], dof_cells[cell_dofs[1],0]):
                stencil_y_row[niy] = cell_dofs[0]
                stencil_y_col[niy] = cell_dofs[1]
                stencil_y_val[niy] = 1. - 2. * (dof_cells[cell_dofs[0],1] > dof_cells[cell_dofs[1],1])
                stencil_y_row[niy + 1] = cell_dofs[1]
                stencil_y_col[niy + 1] = cell_dofs[0]
                stencil_y_val[niy + 1] = -stencil_y_val[niy]
                niy += 2

            # dx of stencil
            if np.isclose(dof_cells[cell_dofs[0],1], dof_cells[cell_dofs[1],1]):
                stencil_x_row[nix] = cell_dofs[0]
                stencil_x_col[nix] = cell_dofs[1]
                stencil_x_val[nix] = 1. - 2. * (dof_cells[cell_dofs[0],0] > dof_cells[cell_dofs[1],0])
                stencil_x_row[nix + 1] = cell_dofs[1]
                stencil_x_col[nix + 1] = cell_dofs[0]
                stencil_x_val[nix + 1] = -stencil_x_val[nix]
                nix += 2

        idx_y = np.argsort(stencil_y_row)
        stencil_y_row = stencil_y_row[idx_y]
        stencil_y_col = stencil_y_col[idx_y]
        stencil_y_val = stencil_y_val[idx_y]

        idx_x = np.argsort(stencil_x_row)
        stencil_x_row = stencil_x_row[idx_x]
        stencil_x_col = stencil_x_col[idx_x]
        stencil_x_val = stencil_x_val[idx_x]

        stencil_y_val /= 2.
        stencil_x_val /= 2.

        assert niy + nix == 2*num_int_facets

        assert stencil_y_row[niy - 1] < ncells
        assert stencil_y_row[niy] == 2*ncells + 1

        assert stencil_x_row[nix - 1] < ncells
        assert stencil_x_row[nix] == 2*ncells + 1

        if self._bnd:
            # all other entries are zero and we can just set scaling factor to
            # 1/2 in the denominator after compressing the arrays
            stencil_y_row = stencil_y_row[:niy]
            stencil_y_col = stencil_y_col[:niy]
            stencil_y_val = stencil_y_val[:niy]
            stencil_x_row = stencil_x_row[:nix]
            stencil_x_col = stencil_x_col[:nix]
            stencil_x_val = stencil_x_val[:nix]
        else:
            cy = 0
            iy = niy
            cx = 0
            ix = nix
            for i in range(ncells):
                if stencil_y_row[cy] == i and stencil_y_row[cy + 1] == i:
                    cy += 2
                else:
                    assert stencil_y_row[cy] == i
                    stencil_y_val[cy] *= 2.
                    stencil_y_row[iy] = i
                    stencil_y_col[iy] = i
                    stencil_y_val[iy] = -stencil_y_val[cy]
                    cy += 1
                    iy += 1

                if stencil_x_row[cx] == i and stencil_x_row[cx + 1] == i:
                    cx += 2
                else:
                    assert stencil_x_row[cx] == i
                    stencil_x_val[cx] *= 2.
                    stencil_x_row[ix] = i
                    stencil_x_col[ix] = i
                    stencil_x_val[ix] = -stencil_x_val[cx]
                    cx += 1
                    ix += 1

            assert iy == 2*ncells
            assert ix == 2*ncells
        
        stencil_y_csr = csr_matrix(
            (stencil_y_val, (stencil_y_row, stencil_y_col)),
            shape=(ncells, ncells))
        stencil_x_csr = csr_matrix(
            (stencil_x_val, (stencil_x_row, stencil_x_col)),
            shape=(ncells, ncells))
        stencil_csr = vstack((stencil_x_csr, stencil_y_csr))

        # the operator stencil_csr has the form
        # ( \partial_x^{CD}  \partial_y^{CD) )^T
        # and is thus a 2*ncells-x-ncells matrix.
        return stencil_csr, int_h[0], ncells

    @cached_property
    def centered_fd_stencil(self):
        """@brief Cached property for a centered finite difference stencil
        created with self._create_centered_fd_stencil().

        @param self Self.
        @return the centered finite difference stencil.
        """
        
        return self._create_centered_fd_stencil()

    def _huber(self, f_vec, epsilon):
        """@brief computes huber_\varepsilon(f), where
        huber_\varepsilon is the Huber regularization of the absolute value with
        smoothing parameter \varepsilon and f is a piecewise constant
        function. Computation is done elementwise.

        @param self Self.
        @param f_vec 1D np.array of values for the function f.
        @param epsilon smoothing parameter.
        @return huber_\varepsilon(f).
        """
        
        rv, _ = self._hdh(f_vec, epsilon, True, False)
        return rv

    def _dhuber(self, f_vec, epsilon):
        """@brief Computes the derivative of $huber_{\\varepsilon}(f)$ with
        respect to f / vec, where $huber_{\\varepsilon}$ is the Huber
        regularization of the absolute value with smoothing parameter
        $\\varepsilon$ and f is a piecewise constant function. Computation is
        done elementwise.

        @param self Self.
        @param f_vec 1D np.array of values for the function f.
        @param epsilon smoothing parameter.
        @return the derivative of $\\int_{\\Omega} huber_{\\varepsilon}(f)$
        with respect to f / vec.
        """
        
        _, rv = self._hdh(f_vec, epsilon, False, True)
        return rv
    
    def _hdh(self, vec, epsilon, compute_nom=True, compute_der=True):
        """@brief Computes huber_\varepsilon(f) and its derivative with respect
        to f / vec, where huber_\varepsilon is the Huber regularization of the
        absolute value with smoothing parameter \varepsilon and f is a piecewise
        constant function with values stored in vec, depending on the flags
        compute_nom and compute_der. Computation is done elementwise.

        @param self Self.
        @param vec np.array of values for the function f.
        @param epsilon smoothing parameter.
        @param compute_nom flag indicating whether to compute the nominal value.
        @param compute_der flag indicating whether to compute the derivative.
        @return Tuple of the nominal value and the derivative, None if
        corresponding flag is False.
        """
        
        mask_1norm = np.abs(vec) > epsilon
        mask_smooth = np.logical_not(mask_1norm)

        h_vec = None
        if compute_nom:
            h_vec = np.empty_like(vec)
            h_vec[mask_1norm] = np.abs(vec[mask_1norm]) - 0.5 * epsilon
            h_vec[mask_smooth] = vec[mask_smooth]**2 / (2. * epsilon)

        dh_diag = None
        if compute_der:
            dh_diag = np.empty_like(vec)
            dh_diag[mask_1norm] = np.sign(vec[mask_1norm])
            dh_diag[mask_smooth] = vec[mask_smooth] / epsilon

        return h_vec, dh_diag

    def rsmooth(self, w_vec):
        """@brief Computes the smoothed regularizer
        $\\int_{\\Omega} huber_{\\varepsilon}(\\nabla_{FD} w)$, where
        $\\nabla_{FD} w$ is the central finite difference approximation of the
        gradient of w stored in w_vec and $huber_{\\varepsilon}$ is the Huber
        regularization of the Euclidean norm with smoothing parameter
        $\\varepsilon$.

        @param self Self.
        @param w_vec 1D np.array of values for the function w.
        @return the smoothed regularizer.
        """
        
        r, _ = self.rdrsmooth(w_vec, True, False)
        return r

    def drsmooth(self, w_vec):
        """@brief Computes the derivative of the smoothed regularizer
        $\\int_{\\Omega} huber_{\\varepsilon}(\\nabla_{FD} w)$, where
        $\\nabla_{FD} w$ is the central finite difference approximation of the
        gradient of w stored in w_vec and $huber_{\\varepsilon}$ is the Huber
        regularization of the Euclidean norm with smoothing parameter
        $\\varepsilon$.

        @param self Self.
        @param w_vec 1D np.array of values for the function w.
        @return the derivative of the smoothed regularizer.
        """
        
        _, dr = self.rdrsmooth(w_vec, False, True)
        return dr
    
    def rdrsmooth(self, w_vec, compute_nom=True, compute_der=True):
        """@brief Computes nominal value and derivative of the smoothed
        regularizer $\\int_{\\Omega} huber_{\\varepsilon}(\\nabla_{FD} w)$,
        where $\\nabla_{FD} w$ is the central finite difference approximation
        of the gradient of w stored in w_vec and $huber_{\\varepsilon}$ is the
        Huber regularization of the Euclidean norm with smoothing parameter
        $\\varepsilon$.
        
        @param self Self.
        @param w_vec 1D np.array of values for the function w.
        @param compute_nom Flag to compute the smoothed regularizer.
        @param compute_der Flag to compute the derivative of the smoothed
        regularizer.
        @return Tuple of the smoothed regularizer and its derivative.
        """
        
        stencil_csr, h, ncells = self.centered_fd_stencil
        assert ncells == w_vec.size and ncells == w_vec.shape[0]
        norm_of_grad_per_cell = np.sqrt(np.reshape(
            (stencil_csr @ w_vec)**2, (ncells, 2), 'F'
        ).sum(axis=1))
        assert ncells == norm_of_grad_per_cell.size and ncells == norm_of_grad_per_cell.shape[0]

        Dx = stencil_csr @ w_vec
        D1x2_plus_D2x2 = np.reshape(Dx**2, (ncells, 2), 'F').sum(axis=1)
        nrm_Dx1_Dx2 = np.sqrt(D1x2_plus_D2x2)
        h_vec, dh_diag = self._hdh(
            nrm_Dx1_Dx2, self._epsilon, compute_nom, compute_der
        )
        r = None
        if compute_nom:
            r = h * np.sum(h_vec)
        dr = None
        if compute_der:
            stencil_csr
            dr = h * stencil_csr.T \
                @ diags([2. * Dx], [0]) \
                @ vstack((eye(ncells), eye(ncells))) \
                @ diags([(2. * nrm_Dx1_Dx2)**-1 * dh_diag], [0]) \
                @ np.ones((ncells,))
        return r, dr

        