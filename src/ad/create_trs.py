import src.ad.opt as opt
import src.trs as trs


def ad_create_trs(
        c_vec, 
        w_vec, 
        Delta,
        dir_prefix,
        log_level,
        opt_,
        cuts_,
        early_termination_,
        dof_indices=None):
    assert isinstance(opt_, opt.Opt)
    return trs.TRS(
        c_vec,
        opt_.w_cell_volumes,
        w_vec, 
        Delta,
        opt_._wlim.min(), 
        opt_._wlim.max(),
        opt_._tve,
        opt_._tvh,
        opt_._bnd,
        cuts_,
        early_termination_,
        dof_indices,
        dir_prefix,
        log_level)

# TODO: unify -> create_trs for all opt 
#       (opt must provide interface for create_trs to work)