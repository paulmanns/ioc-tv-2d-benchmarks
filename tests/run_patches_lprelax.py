"""@brief TODO: module documentation.

"""

import importlib
import itertools
import numpy as np
import sys

from functools import partial

import src.utility as utility
import src.patch_slip as slip
import src.patch_dofs as pd
import src.create_hi as create_hi
import src.create_trs as create_trs
import src.create_lprelax as create_lprelax


def get_optlib(name):
    """@brief TODO: describe function.

    @param name TODO.
    @return TODO.
    """
    
    return importlib.import_module("src.%s.opt" % name)


def create_dof_subsets_lp_relax(
    c_vec,
    w_vec,
    Delta,
    n,
    opt,
    cuts,
    dof_subsets_fine,    
    dir_prefix,
    log_level,
    ):
    """@brief TODO: describe function.

    @param c_vec TODO.
    @param w_vec TODO.
    @param Delta TODO.
    @param n TODO.
    @param opt TODO.
    @param cuts TODO.
    @param dof_subsets_fine TODO.
    @param dir_prefix TODO.
    @param log_level TODO.
    @return TODO.
    """
    
    lprelax_ = create_lprelax.create_lprelax(
        c_vec, w_vec, Delta, dir_prefix, log_level, opt, cuts
    )
    _, d = lprelax_.solve(n, 0.)
    lprelax_patch_handler = pd.LPRelaxPatchHandler(
        dof_subsets_fine=dof_subsets_fine,
        wmin=opt._wlim.min(),
        wmax=opt._wlim.max(),
        d_lp_relax=d,
        dir_prefix=dir_prefix,
        log_level=log_level
    )
    return lprelax_patch_handler.dof_subsets


def run_patches_lprelax(
        name,
        npx=2,
        npy=2,
        overlapx=2e-1,
        overlapy=2e-1,
        use_tvh=True,
        tvh_lazy=True,
        cuts=True,
        early_termination=True,
        heuristic_ini=False,
        heuristic_ini_reg=1e-2,
        save_ctrls=False,
        max_iter=20,
    ):
    """@brief TODO: describe function.

    @param name TODO.
    @param npx TODO.
    @param npy TODO.
    @param overlapx TODO.
    @param overlapy TODO.
    @param use_tvh TODO.
    @param tvh_lazy TODO.
    @param cuts TODO.
    @param early_termination TODO.
    @param heuristic_ini TODO.
    @param heuristic_ini_reg TODO.
    @param save_ctrls TODO.
    @param max_iter TODO.
    @return TODO.
    """
    
    np.random.seed(25092025)
    dir_prefix = "%s__lprelax_%d_%d__%d_%d_%d_%d_%d" % (
        name,
        np.int32(npx),
        np.int32(npy),
        np.int32(use_tvh), 
        np.int32(tvh_lazy),
        np.int32(cuts),
        np.int32(early_termination),
        np.int32(heuristic_ini)
    )
    opt = get_optlib(name).Opt(dir_prefix=dir_prefix, use_tvh=use_tvh)
    rpc = pd.RectanglePatchHandler(
        opt.w_space, 
        npx,
        npy,
        overlapx,
        overlapy,
        dir_prefix
    )   
    dof_subsets = list(itertools.chain(*rpc.dof_subset_mat))
    w0 = np.zeros((opt.nw,))
    create_trs_ = partial(create_trs.create_trs,
        opt=opt,
        cuts=cuts,
        early_termination=early_termination,
        tvh_lazy=tvh_lazy
    )
    create_dof_subsets_ = partial(create_dof_subsets_lp_relax,
        opt=opt,
        cuts=cuts,
        dof_subsets_fine=dof_subsets,
    )    
    w_max_l1_differences = np.ravel(
            rpc.w_max_l1_differences(opt._wlim, opt.w_cell_volumes))     
    slip_ = slip.PatchSLIP(
        create_trs_,
        rpc.npatches,
        dof_subsets,
        opt.f,
        opt.df,
        opt.fdf,
        opt.reg,
        partial(utility.save_wu,
            opt_=opt,
            dir_prefix_=dir_prefix,
            save_ctrls_=save_ctrls),
        opt.L1_norm,
        opt.alpha_normalized,
        opt.w_cell_volumes.min(),
        opt.w_max_l1_difference,
        w_max_l1_differences,
        create_dof_subsets=create_dof_subsets_,        
        max_iter=max_iter,
        dir_prefix=dir_prefix
    )

    w0_heuristic = None
    if heuristic_ini:
        w0_heuristic = create_hi.compute_w0_heuristic(
            opt, heuristic_ini_reg, w0, dir_prefix
        )
    if w0_heuristic is not None:
        w0[:] = utility.make_w_integer_in_limits(w0_heuristic, opt._wlim)

    slip_.optimize(w0)
    utility.clear_loggers(dir_prefix)


if __name__=="__main__":
    print(sys.argv)
    name = sys.argv[1] if len(sys.argv) > 1 else "helmholtz"
    npx = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    npy = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    overlapx = float(sys.argv[4]) if len(sys.argv) > 4 else 1.125e-1
    overlapy = float(sys.argv[5]) if len(sys.argv) > 5 else 1.125e-1
    use_tvh = bool(int(sys.argv[6])) if len(sys.argv) > 6 else True
    tvh_lazy = bool(int(sys.argv[7])) if len(sys.argv) > 7 else True
    cuts = bool(int(sys.argv[8])) if len(sys.argv) > 8 else True
    early_termination = bool(int(sys.argv[9])) if len(sys.argv) > 9 else False
    heuristic_ini = bool(int(sys.argv[10])) if len(sys.argv) > 10 else False
    heuristic_ini_reg = float(sys.argv[11]) if len(sys.argv) > 11 else 1e-2
    save_ctrls = bool(int(sys.argv[12])) if len(sys.argv) > 12 else False
    max_iter = int(sys.argv[13]) if len(sys.argv) > 13 else 20
    run_patches_lprelax(
        name=name,
        npx=npx,
        npy=npy,
        overlapx=overlapx,
        overlapy=overlapy,
        use_tvh=use_tvh,
        tvh_lazy=tvh_lazy,
        cuts=cuts,
        early_termination=early_termination,
        heuristic_ini=heuristic_ini,
        heuristic_ini_reg=heuristic_ini_reg,
        save_ctrls=save_ctrls,
        max_iter=max_iter
    )

    
