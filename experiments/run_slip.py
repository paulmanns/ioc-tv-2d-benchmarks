"""@brief Run SLIP experiment with passed command line parameters.

Order of command line parameters is:
* name of example problem in sys.argv[1]
* flag use_tvh indicating if the convergent discretization from Schiemann and
Manns 2025 is used in sys.argv[2]
* flag tvh_lazy indicating if the TVH term is computed using a lazy constraint
callback mechanism in sys.argv[3]
* flag cuts indicating if cutting planes are used to improve the LP relaxations
of the subproblems in sys.argv[4]
* flag early_termination indicating if the subproblem solver may terminate
early in sys.argv[5]
* flag heuristic_ini indicating if an NLP-&-rounding-based heuristic is used
to provide an initial guess for SLIP in sys.argv[6]
* flag heuristic_ini_reg smoothing parameter for the TV-term in the
NLP-&-rounding-based heuristic in sys.argv[7] (unused if the previous param is
False)
* flag save_ctrls indicating if the dof values of accepted control function
iterates shall be saved to the disk in npy-files sys.argv[8]
* max_iter containing the maximum number of outer iterations in sys.argv[9]
"""

import importlib
import numpy as np
import sys

from functools import partial

import src.utility as utility
import src.slip as slip
import src.create_hi as create_hi
import src.create_trs as create_trs


def get_optlib(name):
    """@brief Import the module containing the OPT class containing the
    optimization problem information for the example problem
    specified by the parameter name. The class muss be present in
    src/name/opt.py

    @param name Name of the example problem.
    @return The imported module.
    """
    
    return importlib.import_module("src.%s.opt" % name)


def run_slip(
        name,
        use_tvh=True,
        tvh_lazy=True,
        cuts=True,
        early_termination=True,
        heuristic_ini=False,
        heuristic_ini_reg=1e-2,
        save_ctrls=False,
        max_iter=20,
    ):
    """@brief Prepares and runs the execution of SLIP with the specified
    parameters.

    @param name Name of the example problem.
    @param use_tvh Flag indicating if the convergent discretization from
    Schiemann and Manns 2025 is to discretize the total variation term.
    @param tvh_lazy Flag indicating if the TVH term is computed using a lazy
    constraint callback mechanism in the subproblem solver.
    @param cuts Flag indicating if cutting planes are used to improve the LP
    relaxations of the subproblems.
    @param early_termination Flag indicating if the subproblem solver may
    terminate early.
    @param heuristic_ini Flag indicating if an NLP-&-rounding-based heuristic is
    used to provide an initial guess for SLIP.
    @param heuristic_ini_reg Smoothing parameter for the TV-term in the
    NLP-&-rounding-based heuristic.
    @param save_ctrls Flag indicating if the dof values of accepted control
    function iterates shall be saved to the disk in npy-files.
    @param max_iter The maximum number of outer iterations for SLIP.
    @return Nothing.
    """
    
    np.random.seed(25092025)
    dir_prefix = "%s_%d_%d_%d_%d_%d" % (
        name,
        np.int32(use_tvh), 
        np.int32(tvh_lazy),
        np.int32(cuts),
        np.int32(early_termination),
        np.int32(heuristic_ini)
    )

    opt = get_optlib(name).Opt(dir_prefix=dir_prefix, use_tvh=use_tvh)
    w0 = np.zeros((opt.nw,))
    create_trs_ = partial(create_trs.create_trs,
        opt=opt,
        cuts=cuts,
        early_termination=early_termination,
        tvh_lazy=tvh_lazy
    )
    slip_ = slip.SLIP(
        create_trs_,
        opt.f,
        opt.df,
        opt.fdf,
        opt.reg,
        partial(utility.save_wu,
            opt_=opt,
            dir_prefix_=dir_prefix,
            save_ctrls_=save_ctrls),
        opt.L1_norm,
        opt.alpha_normalized,
        opt.w_cell_volumes.min(),
        opt.w_max_l1_difference,
        max_iter=max_iter,
        dir_prefix=dir_prefix
    )

    w0_heuristic = None
    if heuristic_ini:
        w0_heuristic = create_hi.compute_w0_heuristic(
            opt, heuristic_ini_reg, w0, dir_prefix
        )
    if w0_heuristic is not None:
        w0[:] = utility.make_w_integer_in_limits(w0_heuristic, opt._wlim)

    slip_.optimize(w0)
    utility.clear_loggers(dir_prefix)


if __name__=="__main__":
    print(sys.argv)
    name = sys.argv[1] if len(sys.argv) > 1 else "helmholtz"
    use_tvh = bool(int(sys.argv[2])) if len(sys.argv) > 2 else True
    tvh_lazy = bool(int(sys.argv[3])) if len(sys.argv) > 3 else True
    cuts = bool(int(sys.argv[4])) if len(sys.argv) > 4 else True
    early_termination = bool(int(sys.argv[5])) if len(sys.argv) > 5 else False
    heuristic_ini = bool(int(sys.argv[6])) if len(sys.argv) > 6 else False
    heuristic_ini_reg = float(sys.argv[7]) if len(sys.argv) > 7 else 1e-2
    save_ctrls = bool(int(sys.argv[8])) if len(sys.argv) > 8 else False
    max_iter = int(sys.argv[9]) if len(sys.argv) > 9 else 20
    run_slip(
        name=name,
        use_tvh=use_tvh,
        tvh_lazy=tvh_lazy,
        cuts=cuts,
        early_termination=early_termination,
        heuristic_ini=heuristic_ini,
        heuristic_ini_reg=heuristic_ini_reg,
        save_ctrls=save_ctrls,
        max_iter=max_iter
    )

    
