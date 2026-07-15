"""@brief TODO: module documentation.

"""

import itertools
import numpy as np
from functools import partial

import src.choupi.opt as opt
import src.choupi.create_trs as trs
import src.choupi.create_lprelax as lprelax
import src.utility as utility
import src.patch_slip as slip
import src.patch_dofs as pd
import src.tvs as tvs
import src.heuristic_initialization as heuristic_ini
import src.utility as utility


def run_choupi_patches(cuts_=False,
    npx=4, npy=4, overlapx=0.125, overlapy=0.125,
    early_termination_=False,
    heuristic_ini_=False, #add
    save_ctrls_=False):
    """@brief TODO: describe function.

    @param cuts_ TODO.
    @param npx TODO.
    @param npy TODO.
    @param overlapx TODO.
    @param overlapy TODO.
    @param early_termination_ TODO.
    @param heuristic_ini_ TODO.
    @param save_ctrls_ TODO.
    @return TODO.
    """
    
    for use_tvh in [False, True]:
        np.random.seed(25092025)
        dir_prefix = "choupi_%d_%d_patches_%d_%d" \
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
            early_termination_=early_termination_)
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
        n_w = opt_._wd_normalized.size
        slip_.optimize(np.zeros((n_w,)))

        utility.clear_loggers(dir_prefix)


def create_dof_subsets_lp_relax(
    c_vec,
    w_vec,
    Delta,
    n,
    opt_,
    cuts_,
    dof_subsets_fine,    
    dir_prefix,
    log_level,
    ):
    """@brief TODO: describe function.

    @param c_vec TODO.
    @param w_vec TODO.
    @param Delta TODO.
    @param n TODO.
    @param opt_ TODO.
    @param cuts_ TODO.
    @param dof_subsets_fine TODO.
    @param dir_prefix TODO.
    @param log_level TODO.
    @return TODO.
    """
    
    lprelax_ = lprelax.choupi_create_lprelax(
        c_vec, w_vec, Delta, dir_prefix, log_level, opt_, cuts_
    )
    _, d = lprelax_.solve(n, 0.)
    lprelax_patch_handler = pd.LPRelaxPatchHandler(
        dof_subsets_fine=dof_subsets_fine,
        wmin=opt_._wlim.min(),
        wmax=opt_._wlim.max(),
        d_lp_relax=d,
        dir_prefix=dir_prefix,
        log_level=log_level
    )
    return lprelax_patch_handler.dof_subsets


def run_choupi_patches_lprelax(
        cuts_=False, npx=4, npy=4, overlapx=0.125, overlapy=0.125, use_heuristic_ini=False, #implement heuristic init
    ):
    """@brief TODO: describe function.

    @param cuts_ TODO.
    @param npx TODO.
    @param npy TODO.
    @param overlapx TODO.
    @param overlapy TODO.
    @param use_heuristic_ini TODO.
    @return TODO.
    """
    
    for use_tvh in [False, True]:
        np.random.seed(25092025)
        dir_prefix = "choupi_%d_%d_patches_%d_%d_lprelax" \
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

        create_trs_ = partial(trs.create_trs, opt_=opt_, cuts_=cuts_)
        create_dof_subsets_ = partial(create_dof_subsets_lp_relax,
            opt_=opt_,
            cuts_=cuts_,
            dof_subsets_fine=dof_subsets,
        )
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
            create_dof_subsets=create_dof_subsets_,
            dir_prefix=dir_prefix
        )
        n_w = opt_._wd_normalized.size
        slip_.optimize(np.zeros((n_w,)))
        utility.clear_loggers(dir_prefix)  


if __name__=="__main__":
  run_choupi_patches()
