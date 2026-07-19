"""@brief Provides a factory function create_trs to instantiate the trust-region
subproblem solver for SLIP, Patch-SLIP, Randomized-Patch-SLIP without
the algorithm having to know the class TRS (this file) or alternatives.
"""

import src.trs as trs


def create_trs(
        c_vec, 
        w_vec, 
        Delta,
        dir_prefix,
        log_level,
        opt,
        cuts,
        early_termination,
        tvh_lazy=True,
        dof_indices=None):
    """@brief Factory function create_trs to instantiate the trust-region
    subproblem solver TRS from src.trs for SLIP, Patch-SLIP,
    Randomized-Patch-SLIP.

    @param c_vec 1D np.array of coefficients for the linear objective term.
    @param w_vec 1D np.array of values for the DG0 control function.
    @param Delta Trust-region radius.
    @param dir_prefix Path prefix for the log file.
    @param log_level Logging level for the log file.
    @param opt Optimization object containing the information on the specific
    optimization problem to be solved.
    Must have attributes w_cell_volumes, _wlim, _tve, _tvh, _bnd.
    @param cuts Flag indicating if cutting planes are used to improve the LP
    relaxation of the subproblem.
    @param early_termination Flag indicating if the subproblem solver may
    terminate early when a the predicted reduction is positive and
    (relatively) large enough and compute time limits are met.    
    @param tvh_lazy Flag indicating if the TVH term is computed using a lazy
    constraint callback mechanism. If False, the TVH term is computed using
    an outer approximation loop over subproblem solves with one constraint
    added per solve.
    @param dof_indices 1D np.array of indices for the degrees of freedom of
    that define the subproblem domain. If None, all degrees of freedom are
    used.    
    @return nothing.
    """
    
    return trs.TRS(
        c_vec,
        opt.w_cell_volumes,
        w_vec, 
        Delta,
        opt._wlim.min(), 
        opt._wlim.max(),
        opt._tve,
        opt._tvh,
        tvh_lazy,
        opt._bnd,
        cuts,
        early_termination,
        dof_indices,
        dir_prefix,
        log_level)
