import numpy as np
from functools import partial

import src.choupi.opt as opt
import src.choupi.create_trs as trs
import src.utility as utility
import src.slip as slip
import src.utility as utility
import src.create_hi as create_hi


def run_choupi(
        use_tvh_=True,
        cuts_=False,
        early_termination_=False,
        heuristic_ini_=False,
        heuristic_ini_reg_=1e-2,
        save_ctrls_=False
    ):
    
    np.random.seed(25092025)
    dir_prefix = "choupi_%d_%d_%d_%d" % (
        np.int32(use_tvh_), 
        np.int32(cuts_),
        np.int32(early_termination_),
        np.int32(heuristic_ini_)
    )
    
    opt_ = opt.Opt(dir_prefix=dir_prefix, use_tvh=use_tvh_)
    n_w = opt_._wd_normalized.size       
    w0 = np.zeros((n_w,))
    create_trs_ = partial(trs.choupi_create_trs,
            opt_=opt_,
            cuts_=cuts_,
            early_termination_=early_termination_
    )

    w0_heuristic = None
    if heuristic_ini_:
        w0_heuristic = create_hi.compute_w0_heuristic(
            opt_, heuristic_ini_reg_, w0, dir_prefix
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
        dir_prefix=dir_prefix,
        max_iter=1000
    )

    if w0_heuristic is not None:
        w0[:] = utility.make_w_integer_in_limits(w0_heuristic, opt_._wlim)

    slip_.optimize(w0)
    utility.clear_loggers(dir_prefix)     

if __name__=="__main__":
  run_choupi()
