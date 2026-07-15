"""@brief TODO: module documentation.

"""

import src.lprelax as lprelax


def create_lprelax(
        c_vec, 
        w_vec, 
        Delta,
        dir_prefix,
        log_level,
        opt,
        cuts,
        dof_indices=None):
    """@brief TODO: describe function.

    @param c_vec TODO.
    @param w_vec TODO.
    @param Delta TODO.
    @param dir_prefix TODO.
    @param log_level TODO.
    @param opt TODO.
    @param cuts TODO.
    @param dof_indices TODO.
    @return TODO.
    """
    
    return lprelax.LPRelax(
        c_vec,
        opt.w_cell_volumes,
        w_vec,
        Delta,
        opt._wlim.min(), 
        opt._wlim.max(),
        opt._tve,
        opt._bnd,
        cuts,
        dof_indices,
        dir_prefix,
        log_level)