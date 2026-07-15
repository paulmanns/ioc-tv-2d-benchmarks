"""@brief TODO: module documentation.

"""

from functools import cached_property
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse import diags, eye, vstack

# dolfinx-related imports
from dolfinx import fem, mesh
from mpi4py import MPI

# Implements a Huber smoothing of the Euclidean norm in
# \int_{\Omega} \|\nabla f\| ; see appendix of
# 
# Chambolle, Tan, and Vaiter 2017. Accelerated alternating descent methods for
# Dykstra-like problems. Journal of Mathematical Imaging and Vision, 59:481–497,
# 2017.
# 
# Adjustments are necessary here to be able to use a piecewise constant f.
# Thus the integration over \nabla f is substituted by summing scaled with h
# over a central difference stencil as in
#
# Lai, Lucier, and Wang 2009. The Convergence of a central-difference
# discretization of Rudin–Osher–Fatemi model for image denoising. Proceedings
# of Scale Space and Variational Methods in Computer Vision (SSVM) 2009, Norway.

class TVs:
    """@brief TODO: describe class.
    """
    
    def __init__(self, 
                 tve,
                 epsilon,
                 bnd):
        """@brief TODO: describe function.

        @param self TODO.
        @param tve TODO.
        @param epsilon TODO.
        @param bnd TODO.
        @return TODO.
        """
        
        self._tve = tve
        self._epsilon = epsilon
        self._bnd = bnd

    def _create_centered_fd_stencil(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        dof_ctrs = self._tve._DG0.tabulate_dof_coordinates()[:,:2]
        nsqr = dof_ctrs.shape[0]

        facet_dim = 1
        sqr_dim = 2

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
       
        stencil_y_row = np.full((2*nsqr,), 2*nsqr + 1)
        stencil_y_col = np.zeros((2*nsqr,))
        stencil_y_val = np.zeros((2*nsqr,))

        stencil_x_row = np.full((2*nsqr,), 2*nsqr + 1)
        stencil_x_col = np.zeros((2*nsqr,))
        stencil_x_val = np.zeros((2*nsqr,))

        niy = 0
        nix = 0

        for i, f in enumerate(int_facets):
            sqr_dofs = fem.locate_dofs_topological(
                self._tve._DG0,
                sqr_dim,
                np.array(self._tve._f2s.links(f).tolist())
            )
            
            # dy of stencil
            if np.isclose(dof_ctrs[sqr_dofs[0],0], dof_ctrs[sqr_dofs[1],0]):
                stencil_y_row[niy] = sqr_dofs[0]
                stencil_y_col[niy] = sqr_dofs[1]
                stencil_y_val[niy] = 1. - 2. * (dof_ctrs[sqr_dofs[0],1] > dof_ctrs[sqr_dofs[1],1])
                stencil_y_row[niy + 1] = sqr_dofs[1]
                stencil_y_col[niy + 1] = sqr_dofs[0]
                stencil_y_val[niy + 1] = -stencil_y_val[niy]
                niy += 2

            # dx of stencil
            if np.isclose(dof_ctrs[sqr_dofs[0],1], dof_ctrs[sqr_dofs[1],1]):
                stencil_x_row[nix] = sqr_dofs[0]
                stencil_x_col[nix] = sqr_dofs[1]
                stencil_x_val[nix] = 1. - 2. * (dof_ctrs[sqr_dofs[0],0] > dof_ctrs[sqr_dofs[1],0])
                stencil_x_row[nix + 1] = sqr_dofs[1]
                stencil_x_col[nix + 1] = sqr_dofs[0]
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

        assert stencil_y_row[niy - 1] < nsqr
        assert stencil_y_row[niy] == 2*nsqr + 1

        assert stencil_x_row[nix - 1] < nsqr
        assert stencil_x_row[nix] == 2*nsqr + 1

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
            for i in range(nsqr):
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

            assert iy == 2*nsqr
            assert ix == 2*nsqr
        
        stencil_y_csr = csr_matrix(
            (stencil_y_val, (stencil_y_row, stencil_y_col)),
            shape=(nsqr, nsqr))
        stencil_x_csr = csr_matrix(
            (stencil_x_val, (stencil_x_row, stencil_x_col)),
            shape=(nsqr, nsqr))
        stencil_csr = vstack((stencil_x_csr, stencil_y_csr))

        # the operator stencil_csr has the form
        # ( \partial_x^{CD}  \partial_y^{CD) )^T
        # and is thus a 2*nsqr-x-nsqr matrix.
        return stencil_csr, int_h[0], nsqr

    @cached_property
    def centered_fd_stencil(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        return self._create_centered_fd_stencil()

    def _huber(self, vec, epsilon):
        """@brief TODO: describe function.

        @param self TODO.
        @param vec TODO.
        @param epsilon TODO.
        @return TODO.
        """
        
        rv, _ = self._hdh(vec, epsilon, True, False)
        return rv

    def _dhuber(self, vec, epsilon):
        """@brief TODO: describe function.

        @param self TODO.
        @param vec TODO.
        @param epsilon TODO.
        @return TODO.
        """
        
        _, rv = self._hdh(vec, epsilon, False, True)
        return rv
    
    def _hdh(self, vec, epsilon, compute_nom=True, compute_der=True):
        """@brief TODO: describe function.

        @param self TODO.
        @param vec TODO.
        @param epsilon TODO.
        @param compute_nom TODO.
        @param compute_der TODO.
        @return TODO.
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
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @return TODO.
        """
        
        r, _ = self.rdrsmooth(w_vec, True, False)
        return r

    def drsmooth(self, w_vec):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @return TODO.
        """
        
        _, dr = self.rdrsmooth(w_vec, False, True)
        return dr
    
    def rdrsmooth(self, w_vec, compute_nom=True, compute_der=True):
        """@brief TODO: describe function.

        @param self TODO.
        @param w_vec TODO.
        @param compute_nom TODO.
        @param compute_der TODO.
        @return TODO.
        """
        
        stencil_csr, h, nsqr = self.centered_fd_stencil
        assert nsqr == w_vec.size and nsqr == w_vec.shape[0]
        norm_of_grad_per_sqr = np.sqrt(np.reshape(
            (stencil_csr @ w_vec)**2, (nsqr, 2), 'F'
        ).sum(axis=1))
        assert nsqr == norm_of_grad_per_sqr.size and nsqr == norm_of_grad_per_sqr.shape[0]

        Dx = stencil_csr @ w_vec
        D1x2_plus_D2x2 = np.reshape(Dx**2, (nsqr, 2), 'F').sum(axis=1)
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
                @ vstack((eye(nsqr), eye(nsqr))) \
                @ diags([(2. * nrm_Dx1_Dx2)**-1 * dh_diag], [0]) \
                @ np.ones((nsqr,))
        return r, dr

        