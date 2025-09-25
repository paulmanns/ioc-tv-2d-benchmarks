from functools import cached_property
import logging
import numpy as np
from pathlib import Path

from dolfinx import fem

import src.utility as utility


class RectanglePatchHandler:   
    def __init__(self,
                 V,
                 npx,
                 npy, 
                 overlapx, 
                 overlapy, 
                 dir_prefix, 
                 log_level=logging.INFO):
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
        # this implementation differs from the patch generation in
        # Baraldi & Manns 2025, Domain decomposition for integer optimal control
        # with total variation regularization.

        assert self._npx == 1 or (0 < self._overlapx and self._overlapx < 1)
        assert self._npy == 1 or (0 < self._overlapy and self._overlapy < 1)

        hx = (self._x_max - self._x_min) / self._npx
        hy = (self._y_max - self._y_min) / self._npy
        ctrsx = (.5 + np.arange(self._npx)) * hx
        ctrsy = (.5 + np.arange(self._npy)) * hy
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
        return self._create_dof_subset_mat()
    
    def w_max_l1_differences(self, wlim, w_cell_volumes):
        # This method only works for DG0 ansatz functions.
        w_max_l1_differences_ = np.zeros((self._npx, self._npy))
        for ix in range(self._npx):
            for iy in range(self._npx):
                w_max_l1_differences_[ix, iy] = np.sum(
                    (np.max(wlim) - np.min(wlim)) \
                    * w_cell_volumes[self.dof_subset_mat[ix][iy]])
        return w_max_l1_differences_
    

class LPRelaxPatchHandler:   
    def __init__(self,
                 dof_subsets_fine,
                 wmin,
                 wmax,
                 d_lp_relax,
                 dir_prefix, 
                 log_level=logging.INFO):
        self._dof_subsets_fine = dof_subsets_fine
        self._wmin = wmin
        self._wmax = wmax
        self._d_lp_relax = d_lp_relax
        self._dir_prefix = dir_prefix
        self._log_level = log_level   
        self._setup_logging(dir_prefix, log_level)        

    def _setup_logging(self, log_dir_prefix, log_level):
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("lprelaxation_patch_creator")
        self._log_file_handler = logging.FileHandler(
            str(path / "lprelaxation_patch_creator.log"), mode="a"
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

    def _create_dof_subsets(self):
        wrange = np.arange(self._wmin, self._wmax + 1)
        fractional_component_mask = \
            ~np.isclose(self._d_lp_relax[:, None], wrange[None, :]).any(axis=1)
        shape_ = fractional_component_mask.shape
        indices = range(len(self._dof_subsets_fine))

        # print()
        # print()
        # print()
        # print()

        masks = np.array([
            utility.indices_to_mask(self._dof_subsets_fine[i], shape_)
            for i in indices])

        intersects = lambda i: (masks[i] & fractional_component_mask).any()
        intersecting = [i for i in indices if intersects(i)]
        nonintersecting = [i for i in indices if not intersects(i)]

        # print(masks)
        # print(intersecting)
        # print(nonintersecting)
        # print()

        nonintersecting_mask = np.logical_or.reduce(
            masks[nonintersecting]
        )
        # print()

        dof_subsets = [self._dof_subsets_fine[i] for i in intersecting]
        if len(nonintersecting) > 0:
            dof_subsets.append(
                np.where(nonintersecting_mask)[0].astype(np.int32)
            )

        # print(dof_subsets)

        # if len(intersecting) == 2 and len(nonintersecting) == 2:
        #     exit(1)

        # # print(self._d_lp_relax)
        # # print(fractional_component_mask)
        # #dofs_fractional = np.empty()

        return dof_subsets
    
    @cached_property
    def dof_subsets(self):
        return self._create_dof_subsets()
 