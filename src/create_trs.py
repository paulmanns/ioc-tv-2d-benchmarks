"""@brief TODO: module documentation.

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
    """@brief TODO: describe function.

    @param c_vec TODO.
    @param w_vec TODO.
    @param Delta TODO.
    @param dir_prefix TODO.
    @param log_level TODO.
    @param opt TODO.
    @param cuts TODO.
    @param early_termination TODO.
    @param tvh_lazy TODO.
    @param dof_indices TODO.
    @return TODO.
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
