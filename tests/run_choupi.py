import numpy as np
from functools import partial

import src.choupi.opt as opt
import src.choupi.create_trs as trs
import src.utility as utility
import src.slip as slip
import src.tvs as tvs
import src.heuristic_initialization as heuristic_ini

def save_wu(w_vec, fn, opt_):
    opt_.save_w(w_vec, fn)
    opt_.save_u4w(w_vec, "u4" + fn)


def run_choupi(
        cuts_=False,
        use_heuristic_ini_=True):
    # w_vec_test = 0.000275 * np.arange(n_w, dtype=float)
    # rr = tvs_.rsmooth(w_vec_test)
    # drr = tvs_.drsmooth(w_vec_test)
    # rdrr_r, rdrr_dr = tvs_.rdrsmooth(w_vec_test)

    # loh = [1e-1,1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11,1e-12]
    # log = np.zeros((n_w, len(loh)))
    # for i, h in enumerate(loh):
    #     for j in range(n_w):
    #         tmp = w_vec_test[j]
    #         w_vec_test[j] += h
    #         rh = tvs_.rsmooth(w_vec_test)
    #         log[j, i] = (rh - rr) / h
    #         w_vec_test[j] = tmp
    # for i in range(len(loh)):
    #     print("%2u   %.4e   %.4e   %.4e" % (
    #         i,
    #         np.linalg.norm(log[:, i] - drr),
    #         np.linalg.norm(drr), 
    #         np.linalg.norm(log[:, i]))
    #     )
    
    w0_heuristic = None    
    for use_tvh in [False, True]:
        np.random.seed(25092025)
        dir_prefix = "choupi_%d_%d_%d" % (
            np.int32(use_tvh), 
            np.int32(cuts_),
            np.int32(use_heuristic_ini_)
        )
        opt_ = opt.Opt(
            dir_prefix=dir_prefix,
            use_tvh=use_tvh)
        n_w = opt_._wd_normalized.size       
        w0 = np.zeros((n_w,))
        create_trs_ = partial(trs.choupi_create_trs, opt_=opt_, cuts_=cuts_)

        if use_heuristic_ini_ and w0_heuristic is None:
            tvs_ = tvs.TVs(opt_._tve, 1e-3, opt_._bnd)
            hi = heuristic_ini.HeuristicInitializer(
                dir_prefix=dir_prefix,
                f=opt_.f,
                df=opt_.df,
                fdf=opt_.fdf,
                alpha=opt_._alpha,
                rsmooth=tvs_.rsmooth,
                drsmooth=tvs_.drsmooth,
                rdrsmooth=tvs_.rdrsmooth,
                wlim=opt_._wlim
            )
            w0_heuristic = hi.solve_smooth_relaxation(w0)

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

        if w0_heuristic is not None:
            w0[:] = np.minimum(
                    np.maximum(
                        np.rint(w0_heuristic),
                        np.min(opt_._wlim)
                    ),
                    np.max(opt_._wlim)
                )
            print(w0)
        slip_.optimize(w0)
        utility.clear_loggers(dir_prefix)
       

if __name__=="__main__":
  run_choupi()
