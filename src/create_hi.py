"""@brief Provides a factory function create_trs to instantiate the heuristic
initializer for experiment execution without the experiment handler
having to know the class HeuristicInitializer (this file) or alternatives.
"""


import src.tvs as tvs
import src.heuristic_initialization as hi

def compute_w0_heuristic(opt, hi_reg_param, w0_vec, dir_prefix_):
    """@brief Executes the NLP-based heuristic initializer with initial guess
    values in w0_vec.

    @param opt Optimization object containing the information on the specific
    optimization problem to be solved.
    Must have attributes _tve, _bnd, alpha_normalized. Must provide function
    handles f, df, fdf,
    @param hi_reg_param Regularization / smoothing parameter for the TV
    regularization for the heuristic initalization.
    @param w0_vec 1D np.array of values of initial control guess.
    @param dir_prefix directory prefix for logging.
    @return 1D np.array of values of final accepted control iterate. Result
    needs not be integer-valued.
    """
    
    tvs_ = tvs.TVs(opt._tve, hi_reg_param, opt._bnd)
    hi_ = hi.HeuristicInitializer(
        dir_prefix=dir_prefix_,
        f=opt.f,
        df=opt.df,
        fdf=opt.fdf,
        alpha=opt.alpha_normalized,
        rsmooth=tvs_.rsmooth,
        drsmooth=tvs_.drsmooth,
        rdrsmooth=tvs_.rdrsmooth,
        wlim=opt._wlim,
    )
    return hi_.solve_smooth_relaxation(w0_vec)