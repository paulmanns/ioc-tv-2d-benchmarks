import numpy as np
from functools import partial

import src.helmholtz.opt as opt
import src.helmholtz.create_trs as trs
import src.utility as utility
import src.slip as slip
import src.tvs as tvs
import src.heuristic_initialization as heuristic_ini
import src.utility as utility


def run_helmholtz(
        cuts_=False,
        early_termination_=False,
        heuristic_ini_=False, #add
        save_ctrls_=False):
    for use_tvh in [True]:
        dir_prefix = "helmholtz_%d" % np.int32(use_tvh)        
        opt_ = opt.Opt(dir_prefix=dir_prefix, use_tvh=use_tvh)
        create_trs_ = partial(trs.helmholtz_create_trs,
            opt_=opt_,
            cuts_=cuts_,
            early_termination_=early_termination_)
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
        )
        n_w = opt_.w_cell_volumes.size
        slip_.optimize(np.zeros((n_w,)))
        utility.clear_loggers(dir_prefix)


if __name__=="__main__":
    run_helmholtz()