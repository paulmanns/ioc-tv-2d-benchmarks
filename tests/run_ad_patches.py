"""@brief TODO: module documentation.

"""

import itertools
import numpy as np
from functools import partial

import src.ad.opt as opt
import src.ad.create_trs as trs
import src.utility as utility
import src.patch_slip as slip
import src.patch_dofs as pd
import src.tvs as tvs
import src.heuristic_initialization as heuristic_ini
import src.utility as utility


def run_ad_patches(cuts_=False, 
                   npx=4, npy=4, overlapx=0.125, overlapy=0.125,
                   early_termination=False,
                   heuristic_ini_=False, #add
                   save_ctrls_=False):
    """@brief TODO: describe function.

    @param cuts_ TODO.
    @param npx TODO.
    @param npy TODO.
    @param overlapx TODO.
    @param overlapy TODO.
    @param early_termination TODO.
    @param heuristic_ini_ TODO.
    @param save_ctrls_ TODO.
    @return TODO.
    """
    
    for use_tvh in [False, True]:
        np.random.seed(25092025)
        dir_prefix = "ad_%d_%d_patches_%d_%d" \
            % (np.int32(use_tvh), cuts_, npx, npy)
        opt_ = opt.Opt(dir_prefix=dir_prefix, use_tvh=use_tvh)
        rpc = pd.RectanglePatchHandler(
            opt_.w_space, 
            npx,
            npy,
            overlapx,
            overlapy,
            dir_prefix)
        
        npatches = npx * npy
        dof_subsets = list(itertools.chain(*rpc.dof_subset_mat))
        w_max_l1_differences = np.ravel(
            rpc.w_max_l1_differences(opt_._wlim, opt_.w_cell_volumes))
        
        assert npatches == len(dof_subsets)
        assert npatches == w_max_l1_differences.size

        create_trs_ = partial(trs.create_trs,
            opt_=opt_,
            cuts_=cuts_,
            early_termination=early_termination)
        slip_ = slip.PatchSLIP(
            create_trs_,
            npatches,
            dof_subsets,
            opt_.f,
            opt_.df,
            opt_.fdf,
            opt_.reg,
            partial(utility.save_wu,
                opt_=opt_,
                dir_prefix_=dir_prefix,
                save_ctrls_=save_ctrls_),
            opt_.L1_norm,           
            opt_.alpha_normalized,
            opt_.w_cell_volumes.min(),
            opt_.w_max_l1_difference,
            w_max_l1_differences,
            dir_prefix=dir_prefix
        )
        slip_.optimize(np.zeros((opt_.nw,)))
        utility.clear_loggers(dir_prefix)
