"""@brief Classes for creating patches for Patch-SLIP and Randomized-Patch-SLIP.
Currently, only rectangular patches are implemented.
"""

from functools import cached_property
import logging
import numpy as np
from pathlib import Path

from dolfinx import fem

import src.utility as utility


class RectanglePatchHandler:   
    """@brief Class for creating rectangular patch layouts for Patch-SLIP and
    Randomized-Patch-SLIP. Provides npx x npy rectangular patches with specified
    overlap in x- and y-direction for a given dolfinx function space V. The
    patches are stored as a matrix of subsets of the degrees of freedom
    of V.
    """
    
    def __init__(self,
                 V,
                 npx,
                 npy, 
                 overlapx, 
                 overlapy, 
                 dir_prefix, 
                 log_level=logging.INFO):
        """@brief Constructor for the RectanglePatchHandler class.

        @param self Self.
        @param V dolfinx function space for creating / assigning
        the dofs for the patches.
        @param npx Number of patches in the x-direction.
        @param npy Number of patches in the y-direction.
        @param overlapx Overlap in the x-direction.
        @param overlapy Overlap in the y-direction.
        @param dir_prefix Directory prefix for logging.
        @param log_level Logging level.
        @return nothing.
        """
        
        self._V = V
        self._npx = npx
        self._npy = npy
        self._overlapx = overlapx
        self._overlapy = overlapy
        self._dir_prefix = dir_prefix
        self._log_level = log_level

        self._x_min = np.min(self._V._mesh.geometry.x[:, 0])
        self._x_max = np.max(self._V._mesh.geometry.x[:, 0])
        self._y_min = np.min(self._V._mesh.geometry.x[:, 1])
        self._y_max = np.max(self._V._mesh.geometry.x[:, 1])   

        self._setup_logging(dir_prefix, log_level)        

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief Sets up logging for the RectanglePatchHandler class.

        @param self Self.
        @param log_dir_prefix Path prefix for the log file.
        @param log_level Logging level for the log file.
        @return nothing.
        """
        
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("rectangle_patch_creator")
        self._log_file_handler = logging.FileHandler(
            str(path / "rectangle_patch_creator.log"), mode="a"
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

    def _create_dof_subset_mat(self):
        """@brief Creates a matrix of dof subsets for the rectangular patches.
        This implementation differs from the patch generation used for the
        computational experiments in Baraldi and Manns 2025 in which the overlap
        is created.

        @param self Self.
        @return list of list of 1D np.array of dof subsets.
        """
        
        assert self._npx == 1 or (0 < self._overlapx and self._overlapx < 1)
        assert self._npy == 1 or (0 < self._overlapy and self._overlapy < 1)

        hx = (self._x_max - self._x_min) / self._npx
        hy = (self._y_max - self._y_min) / self._npy
        ctrsx = self._x_min + (.5 + np.arange(self._npx)) * hx
        ctrsy = self._y_min + (.5 + np.arange(self._npy)) * hy

        xl = ctrsx - .5 * hx * (1. + self._overlapx)
        xu = ctrsx + .5 * hx * (1. + self._overlapx)
        yl = ctrsy - .5 * hy * (1. + self._overlapy)
        yu = ctrsy + .5 * hy * (1. + self._overlapy)        

        dof_subset_mat = []
        for ix in range(self._npx):
            dof_subset_arr = []
            for iy in range(self._npy):
                dof_subset_arr.append(fem.locate_dofs_geometrical(self._V,
                    lambda x: (xl[ix] <= x[0]) & (x[0] <= xu[ix]) \
                            & (yl[iy] <= x[1]) & (x[1] <= yu[iy])
                ))
            dof_subset_mat.append(dof_subset_arr)
        return dof_subset_mat
    
    @cached_property
    def dof_subset_mat(self):
        """@brief Cached property for the matrix of dof subsets for the
        rectangular patches.

        @param self Self.
        @return list of list of 1D np.array of dof subsets.
        """
        
        return self._create_dof_subset_mat()
    
    @cached_property
    def npatches(self):
        """@brief Cached property for the number of patches.

        @param self Self.
        @return The number of patches.
        """
        
        return self._npx * self._npy

    def w_max_l1_differences(self, wlim, w_cell_volumes):
        """@brief s Maximum L1-norm differences of the control
        function per grid cell between two consecutive iterations.
        This method currently only supports  for DG0 ansatz functions.

        @param self Self.
        @param wlim 1D np.array with two entries of control function value limits.
        @param w_cell_volumes 1D np.array of cell volumes.
        @return np.array of maximum L1-norm differences for each patch.
        """
        
        w_max_l1_differences_ = np.zeros((self._npx, self._npy))
        for ix in range(self._npx):
            for iy in range(self._npy):
                w_max_l1_differences_[ix, iy] = np.sum(
                    (np.max(wlim) - np.min(wlim)) \
                    * w_cell_volumes[self.dof_subset_mat[ix][iy]])
        return w_max_l1_differences_
    

