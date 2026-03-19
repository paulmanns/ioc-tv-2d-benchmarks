import importlib
import numpy as np
import sys

from functools import partial

import src.utility as utility
import src.slip as slip
import src.create_hi as create_hi


def get_optlib(name):
    return importlib.import_module("src.%s.opt" % name)


def get_createtrslib(name):
    return importlib.import_module("src.%s.create_trs" % name)


def run_holistic(
        name,
        use_tvh=True,
        tvh_lazy=True,
        cuts=True,
        early_termination=True,
        heuristic_ini=False,
        heuristic_ini_reg=1e-2,
        save_ctrls=False
    ):
    np.random.seed(25092025)
    dir_prefix = "%s_%d_%d_%d_%d_%d" % (
        name,
        np.int32(use_tvh), 
        np.int32(tvh_lazy),
        np.int32(cuts),
        np.int32(early_termination),
        np.int32(heuristic_ini)
    )

    opt = get_optlib(name).Opt(dir_prefix=dir_prefix, use_tvh=use_tvh)
    w0 = np.zeros((opt.nw,))
    create_trs_ = partial(get_createtrslib(name).create_trs,
        opt_=opt,
        cuts_=cuts,
        early_termination_=early_termination,
        tvh_lazy=tvh_lazy
    )
    slip_ = slip.SLIP(
        create_trs_,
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
        max_iter=10,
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
    name = "helmholtz"
    if len(sys.argv) > 1:
        name = sys.argv[1]
    run_holistic(name)

    
