import logging
import numpy as np
from functools import partial


import src.choupi.opt as opt
import src.choupi.create_trs as trs
import src.slip as slip


def remove_handler_from_logger(logger, handler):
      logger.removeHandler(handler)
      handler.close()

def clear_loggers(dir_prefix):
    loggers = list(logging.Logger.manager.loggerDict.values())
    for logger in loggers:
        if isinstance(logger, logging.Logger):
            fn_h_pairs = [(h.baseFilename, h)
                         for h in logger.handlers
                         if isinstance(h, logging.FileHandler)]
            map(lambda fn, h: remove_handler_from_logger(logger, h),                
                filter(lambda fn, h: dir_prefix in fn, fn_h_pairs))
            

def save_wu(w_vec, fn, opt_):
    opt_.save_w(w_vec, fn)
    opt_.save_u4w(w_vec, "u4" + fn)


def run_choupi(cuts_=False):
    for use_tvh in [False, True]:
        dir_prefix = "choupi_%d" % np.int32(use_tvh)        
        opt_ = opt.Opt(dir_prefix=dir_prefix, use_tvh=use_tvh)
        create_trs_ = partial(trs.choupi_create_trs, opt_=opt_, cuts_=cuts_)
        slip_ = slip.SLIP(
            create_trs_,
            opt_.f,
            opt_.df,
            opt_.fdf,
            opt_.reg,
            partial(save_wu, opt_=opt_),
            opt_.alpha_normalized,
            opt_.w_cell_volumes.min(),
            opt_.w_max_l1_difference,
            max_iter=4,
            dir_prefix=dir_prefix
        )
        n_w = opt_._wd_normalized.size
        slip_.optimize(np.zeros((n_w,)))
        clear_loggers()
