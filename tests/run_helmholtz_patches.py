import itertools
import numpy as np
from functools import partial

import src.helmholtz.opt as opt
import src.helmholtz.create_trs as trs
import src.utility as utility
import src.patch_slip as slip
import src.patch_dofs as pd


def save_wu(w_vec, fn, opt_):
    opt_.save_w(w_vec, fn)
    opt_.save_u4w(w_vec, "u4" + fn)


def run_helmholtz_patches(
        cuts_=False, npx=2, npy=2, overlapx=0.2, overlapy=0.2):
    for use_tvh in [False, True]:
        dir_prefix = "helmholtz_%d_%d_patches_%d_%d" \
            % (np.int32(use_tvh), cuts_, npx, npy)     
        opt_ = opt.Opt(dir_prefix=dir_prefix, use_tvh=use_tvh, nx_fine=128)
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
                
        create_trs_ = partial(trs.helmholtz_create_trs, opt_=opt_, cuts_=cuts_)
        slip_ = slip.PatchSLIP(
            create_trs_,
            npatches,
            dof_subsets,
            opt_.f,
            opt_.df,
            opt_.fdf,
            opt_.reg,
            partial(save_wu, opt_=opt_),
            opt_.L1_norm,           
            opt_.alpha_normalized,
            opt_.w_cell_volumes.min(),
            opt_.w_max_l1_difference,
            w_max_l1_differences,
            dir_prefix=dir_prefix
        )
        n_w = opt_.w_cell_volumes.size
        slip_.optimize(np.zeros((n_w,)))
        utility.clear_loggers(dir_prefix)


if __name__=="__main__":
    run_helmholtz_patches()