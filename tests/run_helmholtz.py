import numpy as np
from functools import partial

import src.helmholtz.opt as opt
import src.helmholtz.create_trs as trs
import src.utility as utility
import src.slip as slip
import src.utility as utility
import src.create_hi as create_hi


def run_helmholtz(
        use_tvh_=True,
        cuts_=True,
        early_termination_=False,
        heuristic_ini_=False,
        heuristic_ini_reg_=1e-2,
        save_ctrls_=False
    ):   
    np.random.seed(25092025)     
    dir_prefix = "helmholtz_%d_%d_%d_%d" % (
        np.int32(use_tvh_), 
        np.int32(cuts_),
        np.int32(early_termination_),
        np.int32(heuristic_ini_)
    )
    opt_ = opt.Opt(dir_prefix=dir_prefix, use_tvh=use_tvh_)
    w0 = np.zeros((opt_.w_cell_volumes.size,))    
    create_trs_ = partial(trs.helmholtz_create_trs,
        opt_=opt_,
        cuts_=cuts_,
        early_termination_=early_termination_
    )
    slip_ = slip.SLIP(
        create_trs_,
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
        dir_prefix=dir_prefix
    )

    w0_heuristic = None
    if heuristic_ini_:
        w0_heuristic = create_hi.compute_w0_heuristic(
            opt_, heuristic_ini_reg_, w0, dir_prefix
        )
    if w0_heuristic is not None:
        w0[:] = utility.make_w_integer_in_limits(w0_heuristic, opt_._wlim)

    slip_.optimize(w0)
    utility.clear_loggers(dir_prefix)

if __name__=="__main__":
    run_helmholtz()
