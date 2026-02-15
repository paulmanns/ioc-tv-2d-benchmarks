import numpy as np
from functools import partial

import src.choupi.opt as opt
import src.choupi.create_trs as trs
import src.utility as utility
import src.slip as slip
import src.tvs as tvs
import src.heuristic_initialization as heuristic_ini
import src.utility as utility


def run_choupi(
        cuts_=False,
        early_termination_=False,
        heuristic_ini_=False,
        save_ctrls_=False):
    
    w0_heuristic = None    
    for use_tvh in [False, True]:
        np.random.seed(25092025)
        dir_prefix = "choupi_%d_%d_%d" % (
            np.int32(use_tvh), 
            np.int32(cuts_),
            np.int32(early_termination_),
            np.int32(heuristic_ini_)
        )
        opt_ = opt.Opt(
            dir_prefix=dir_prefix,
            use_tvh=use_tvh)
        n_w = opt_._wd_normalized.size       
        w0 = np.zeros((n_w,))
        create_trs_ = partial(trs.choupi_create_trs,
                opt_=opt_, cuts_=cuts_, early_termination_=early_termination_
        )

        if heuristic_ini_ and w0_heuristic is None:
            tvs_ = tvs.TVs(opt_._tve, 1e-2, opt_._bnd)
            hi = heuristic_ini.HeuristicInitializer(
                dir_prefix=dir_prefix,
                f=opt_.f,
                df=opt_.df,
                fdf=opt_.fdf,
                alpha=opt_.alpha_normalized,
                rsmooth=tvs_.rsmooth,
                drsmooth=tvs_.drsmooth,
                rdrsmooth=tvs_.rdrsmooth,
                wlim=opt_._wlim,
            )
            w0_heuristic = hi.solve_smooth_relaxation(w0)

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
            w0[:] = np.minimum(
                    np.maximum(
                        np.rint(w0_heuristic),
                        np.min(opt_._wlim)
                    ),
                    np.max(opt_._wlim)
                )
        slip_.optimize(w0)
        utility.clear_loggers(dir_prefix)     

if __name__=="__main__":
  run_choupi()
