"""@brief TODO: module documentation.

"""

import src.choupi.opt as opt
import src.lprelax as lprelax


def choupi_create_lprelax(
        c_vec, 
        w_vec, 
        Delta,
        dir_prefix,
        log_level,
        opt_,
        cuts_,
        dof_indices=None):
    """@brief TODO: describe function.

    @param c_vec TODO.
    @param w_vec TODO.
    @param Delta TODO.
    @param dir_prefix TODO.
    @param log_level TODO.
    @param opt_ TODO.
    @param cuts_ TODO.
    @param dof_indices TODO.
    @return TODO.
    """
    
    assert isinstance(opt_, opt.Opt)
    return lprelax.LPRelax(
        c_vec,
        opt_.w_cell_volumes,
        w_vec,
        Delta,
        opt_._wlim.min(), 
        opt_._wlim.max(),
        opt_._tve,
        opt_._bnd,
        cuts_,
        dof_indices,
        dir_prefix,
        log_level)