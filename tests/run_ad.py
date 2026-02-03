import numpy as np
from functools import partial

import src.ad.opt as opt
import src.ad.create_trs as trs
import src.utility as utility
import src.slip as slip


def save_wu(w_vec, fn, opt_):
    opt_.save_w(w_vec, fn)
    opt_.save_u4w(w_vec, "u4" + fn)


def run_ad(cuts_=False,
           use_heuristic_ini=False): #add heuristic init
    for use_tvh in [True]:
        np.random.seed(25092025)
        dir_prefix = "ad_%d_%d" % (np.int32(use_tvh), cuts_)
        opt_ = opt.Opt(dir_prefix=dir_prefix, use_tvh=use_tvh, nx_fine=64)
        create_trs_ = partial(trs.ad_create_trs, opt_=opt_, cuts_=cuts_)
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
            dir_prefix=dir_prefix
        )
        slip_.optimize(np.zeros((opt_.nw,)))
        utility.clear_loggers(dir_prefix)
        
