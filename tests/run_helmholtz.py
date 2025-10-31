import numpy as np
from functools import partial

import src.helmholtz.opt as opt
import src.helmholtz.create_trs as trs
import src.utility as utility
import src.slip as slip


def save_wu(w_vec, fn, opt_):
    opt_.save_w(w_vec, fn)
    opt_.save_u4w(w_vec, "u4" + fn)


def run_helmholtz(cuts_=False):
    for use_tvh in [False, True]:
        dir_prefix = "helmholtz_%d" % np.int32(use_tvh)        
        opt_ = opt.Opt(dir_prefix=dir_prefix, use_tvh=use_tvh)
        create_trs_ = partial(trs.helmholtz_create_trs, opt_=opt_, cuts_=cuts_)
        slip_ = slip.SLIP(
            create_trs_,
            opt_.f,
            opt_.df,
            opt_.fdf,
            opt_.reg,
            partial(save_wu, opt_=opt_),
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