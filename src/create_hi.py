"""@brief TODO: module documentation.

"""

import src.tvs as tvs
import src.heuristic_initialization as heuristic_ini

def compute_w0_heuristic(opt_, heuristic_ini_reg_, w0_, dir_prefix_):
    """@brief TODO: describe function.

    @param opt_ TODO.
    @param heuristic_ini_reg_ TODO.
    @param w0_ TODO.
    @param dir_prefix_ TODO.
    @return TODO.
    """
    
    tvs_ = tvs.TVs(opt_._tve, heuristic_ini_reg_, opt_._bnd)
    hi = heuristic_ini.HeuristicInitializer(
        dir_prefix=dir_prefix_,
        f=opt_.f,
        df=opt_.df,
        fdf=opt_.fdf,
        alpha=opt_.alpha_normalized,
        rsmooth=tvs_.rsmooth,
        drsmooth=tvs_.drsmooth,
        rdrsmooth=tvs_.rdrsmooth,
        wlim=opt_._wlim,
    )
    return hi.solve_smooth_relaxation(w0_)