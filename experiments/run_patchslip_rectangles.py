"""@brief Run Patch-SLIP experiment with passed command line parameters using
a rectangular npx-by-npy patch layout.

Order of command line parameters is:
* name of example problem in sys.argv[1]
* number of patch rectangles in x-direction in sys.argv[2]
* number of patch rectangles in y-direction in sys.argv[3]
* overlap of patches in x-direction in sys.argv[4]
* overlap of patches in y-direction in sys.argv[5]
* flag indicating if only the greedy step in the admissible set shall be used in
Patch-SLIP in sys.argv[6]
* flag indicating if the convergent discretization from Schiemann and Manns 2025
is used in sys.argv[7]
* flag indicating if the TVH term is computed using a lazy constrain callback
mechanism in sys.argv[8]
* flag indicating if cutting planes are used to improve the LP relaxations of
the subproblems in sys.argv[9]
* flag indicating if the subproblem solver may terminate early in sys.argv[10]
* flag heuristic_ini indicating if an NLP-&-rounding-based heuristic is used
to provide an initial guess for SLIP in sys.argv[11]
* smoothing parameter for the TV-term in the NLP-&-rounding-based heuristic in
sys.argv[12] (unused if the previous param is False)
* flag save_ctrls indicating if the dof values of accepted control function
iterates shall be saved to the disk in npy-files sys.argv[13]
* the maximum number of outer iterations in sys.argv[14]
"""

import importlib
import itertools
import numpy as np
import sys

from functools import partial

import src.utility as utility
import src.patch_slip as slip
import src.patch_dofs as pd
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


def run_patches_rectangular(
        name,
        npx=2,
        npy=2,
        overlapx=2e-1,
        overlapy=2e-1,
        only_use_greedy_step=False,
        use_tvh=True,
        tvh_lazy=True,
        cuts=True,
        early_termination=True,
        heuristic_ini=False,
        heuristic_ini_reg=1e-2,
        save_ctrls=False,
        max_iter=20,
    ):
    """@brief Prepares and runs the execution of Patch-SLIP with the specified
    parameters.

    @param name Name of the example problem.
    @param npx Number of patch rectangles in x-direction.
    @param npy Number of patch rectangles in y-direction.
    @param overlapx Overlap of patches in x-direction.
    @param overlapy Overlap of patches in y-direction.
    @param only_use_greedy_step Flag indicating if only the greedy step in the
    admissible set shall be used in Patch-SLIP and the information from the
    other computations for this linearization point shall be discarded.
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
    dir_prefix = "%s__%d_%d__%d__%d_%d_%d_%d_%d" % (
        name,
        np.int32(npx),
        np.int32(npy),
        np.int32(only_use_greedy_step),
        np.int32(use_tvh), 
        np.int32(tvh_lazy),
        np.int32(cuts),
        np.int32(early_termination),
        np.int32(heuristic_ini)
    )
    opt = get_optlib(name).Opt(dir_prefix=dir_prefix, use_tvh=use_tvh)
    rpc = pd.RectanglePatchHandler(
        opt.w_space, 
        npx,
        npy,
        overlapx,
        overlapy,
        dir_prefix
    )   
    w0 = np.zeros((opt.nw,))
    create_trs_ = partial(create_trs.create_trs,
        opt=opt,
        cuts=cuts,
        early_termination=early_termination,
        tvh_lazy=tvh_lazy
    )
    w_max_l1_differences = np.ravel(
            rpc.w_max_l1_differences(opt._wlim, opt.w_cell_volumes))     
    patchslip_ = slip.PatchSLIP(
        create_trs_,
        rpc.npatches,
        list(itertools.chain(*rpc.dof_subset_mat)),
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
        w_max_l1_differences,
        max_iter=max_iter,
        only_use_greedy_step=only_use_greedy_step,
        dir_prefix=dir_prefix
    )

    w0_heuristic = None
    if heuristic_ini:
        w0_heuristic = create_hi.compute_w0_heuristic(
            opt, heuristic_ini_reg, w0, dir_prefix
        )
    if w0_heuristic is not None:
        w0[:] = utility.make_w_integer_in_limits(w0_heuristic, opt._wlim)

    patchslip_.optimize(w0)
    utility.clear_loggers(dir_prefix)


if __name__=="__main__":
    print(sys.argv)
    name = sys.argv[1] if len(sys.argv) > 1 else "helmholtz"
    npx = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    npy = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    overlapx = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-1
    overlapy = float(sys.argv[5]) if len(sys.argv) > 5 else 2e-1
    only_use_greedy_step = bool(int(sys.argv[6])) if len(sys.argv) > 6 else False
    use_tvh = bool(int(sys.argv[7])) if len(sys.argv) > 7 else True
    tvh_lazy = bool(int(sys.argv[8])) if len(sys.argv) > 8 else True
    cuts = bool(int(sys.argv[9])) if len(sys.argv) > 9 else True
    early_termination = bool(int(sys.argv[10])) if len(sys.argv) > 10 else False
    heuristic_ini = bool(int(sys.argv[11])) if len(sys.argv) > 11 else False
    heuristic_ini_reg = float(sys.argv[12]) if len(sys.argv) > 12 else 1e-2
    save_ctrls = bool(int(sys.argv[13])) if len(sys.argv) > 13 else False
    max_iter = int(sys.argv[14]) if len(sys.argv) > 14 else 20
    run_patches_rectangular(
        name=name,
        npx=npx,
        npy=npy,
        overlapx=overlapx,
        overlapy=overlapy,
        only_use_greedy_step=only_use_greedy_step,
        use_tvh=use_tvh,
        tvh_lazy=tvh_lazy,
        cuts=cuts,
        early_termination=early_termination,
        heuristic_ini=heuristic_ini,
        heuristic_ini_reg=heuristic_ini_reg,
        save_ctrls=save_ctrls,
        max_iter=max_iter
    )

    
