import logging
import numpy as np
import gurobipy as grb
import time
from pathlib import Path

# Solver for trust-region subproblem.
class TRS:
    def __init__(
            self,
            c_vec,
            vol_vec,
            w_vec,
            Delta,
            wmin,
            wmax,
            tve,
            tvh=None,
            bnd=False,            
            cuts=False,
            dof_indices=None,
            dir_prefix=".",
            log_level=logging.INFO,                        
            ):
        # Input data for optimization problem.
        self._c_vec = c_vec
        self._vol_vec = vol_vec
        self._vol_scal = vol_vec.min()**-1
        self._w_vec = w_vec
        self._Delta = Delta
        self._wmin = wmin
        self._wmax = wmax
        self._tve = tve
        self._tvh = tvh
        self._bnd = bnd
        self._cuts = cuts
        self._dir_prefix = dir_prefix
        self._dof_indices = np.arange(w_vec.size, dtype=np.intp) \
            if dof_indices is None else dof_indices
        
        assert ((wmin <= w_vec) & (w_vec <= wmax)).all()

        # Setup logging.
        self._setup_logging(dir_prefix, log_level)

        # Constants for control flow of subproblem solver.
        self.TVH_VIOLATION_TOL = 1e-10
        self.SMALL_DELTA_THRESHOLD = 8 * vol_vec.min()        
        self.MIN_TIME = 10
        self.MAX_TIME_FOR_LARGE_DELTA = 1200

        # Create subproblem Gurobi model.
        self.setup_ilp()

    def _setup_logging(self, log_dir_prefix, log_level):
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("trs")
        if not len(self._logger.handlers):
            self._log_file_handler = logging.FileHandler(
                str(path / "trs.log"), mode="a"
            )
            self._log_file_handler.setLevel(log_level)
            self._log_file_handler.setFormatter(
                logging.Formatter(
                    '%(asctime)s:%(name)s:%(message)s', datefmt='%Y-%m-%d %H:%M:%S'
                )
            )            
            self._logger.addHandler(self._log_file_handler)            
        self._logger.setLevel(log_level)
        self._logger.propagate = False

    def setup_ilp(self):
        self._ilp = grb.Model("ilp")
        # create d
        #     variables, 
        #     objective coefficients, 
        # c.T @ d = (g, d)_{L^2}
        # => linear coefficient for w from main part is c / g
        # wmin <= w + d <= wmax, d must be integer
        self._d = self._ilp.addMVar(
            self._dof_indices.size,
            lb=(-self._w_vec[self._dof_indices] + self._wmin).tolist(),
            ub=(-self._w_vec[self._dof_indices] + self._wmax).tolist(),
            obj=self._c_vec[self._dof_indices].tolist(),
            vtype=grb.GRB.INTEGER
        )

        # create trust-region constraint
        self._d_slack = self._ilp.addMVar(
            self._dof_indices.size, vtype=grb.GRB.CONTINUOUS
        )
        self._ilp.addConstr( self._d <= self._d_slack)
        self._ilp.addConstr(-self._d <= self._d_slack)
        self._ilp.addConstr(
            self._vol_scal * self._vol_vec[self._dof_indices] @ self._d_slack 
            <= self._vol_scal * self._Delta
        )

        dof_invmask = np.full(self._w_vec.shape, True)
        dof_invmask[self._dof_indices] = False

        # TV contribution in the interior of the domain
        self._V_int = self._ilp.addVar(obj=1., lb=0., vtype=grb.GRB.CONTINUOUS)
        n_tv_int_slack = self._tve._ido_csr.shape[0]
        self._tv_int_slack = self._ilp.addMVar(
            n_tv_int_slack,
            obj=np.zeros((n_tv_int_slack,)).tolist(),
            vtype=grb.GRB.CONTINUOUS
        )        

        self._ilp.addConstr(
            self._tve._ido_csr[:, self._dof_indices] \
                @ (self._d + self._w_vec[self._dof_indices]) \
            + self._tve._ido_csr[:, dof_invmask] \
                @ self._w_vec[dof_invmask] \
            <= self._tv_int_slack
        )
        self._ilp.addConstr(
            -self._tve._ido_csr[:, self._dof_indices] \
                @ (self._d + self._w_vec[self._dof_indices]) \
            - self._tve._ido_csr[:, dof_invmask] \
                @ self._w_vec[dof_invmask] \
            <= self._tv_int_slack
        )
        self._ilp.addConstr(
            grb.quicksum(self._tv_int_slack) <= self._tve._c_tv_tvh * self._V_int
        )        

        # TV contribution on the boundary of the domain for Dirichlet boundary
        self._V_bnd = self._ilp.addVar(
            obj=1., lb=0., vtype=grb.GRB.CONTINUOUS
        )        
        if self._bnd:
            n_tv_bnd_slack = self._tve._bdo_csr.shape[0]

            self._tv_bnd_slack = self._ilp.addMVar(
                n_tv_bnd_slack,
                obj=np.zeros((n_tv_bnd_slack,)).tolist(),
                vtype=grb.GRB.CONTINUOUS
            )        

            self._ilp.addConstr(
                self._tve._bdo_csr[:, self._dof_indices] \
                    @ (self._d + self._w_vec[self._dof_indices])
                + self._tve._bdo_csr[:, dof_invmask] \
                    @ self._w_vec[dof_invmask] \
                <= self._tv_bnd_slack
            )
            self._ilp.addConstr(
                -self._tve._bdo_csr[:, self._dof_indices] \
                    @ (self._d + self._w_vec[self._dof_indices])
                - self._tve._bdo_csr[:, dof_invmask] \
                    @ self._w_vec[dof_invmask] \
                <= self._tv_bnd_slack
            )
            self._ilp.addConstr(
                grb.quicksum(self._tv_bnd_slack) <= self._V_bnd
            )

        if self._cuts:
            self._logger.info("_cuts==True but feature not implemented yet.")
            pass
    
    def update_radius(self, Delta):
        self._Delta = Delta
        self._ilp.addConstr(
            self._vol_scal * self._vol_vec[self._dof_indices] @ self._d_slack 
            <= self._vol_scal * self._Delta
        )
    
    def incb_early_termination_handler(self, model, where):
        if where == grb.GRB.Callback.MIP \
            and time.time() - self.start_time >= self.MIN_TIME:
            if self._Delta > self.SMALL_DELTA_THRESHOLD:
                objbst = model.cbGet(grb.GRB.Callback.MIP_OBJBST)
                objbnd = model.cbGet(grb.GRB.Callback.MIP_OBJBND)
                pred_bst = -(objbst - self._reg_offset)
                pred_bnd = -(objbnd - self._reg_offset)   
                if pred_bst < 0:
                    self._logger.info("Delta large: %.4e >= 0.5 * %.4e ?" 
                                    % (pred_bst, pred_bnd))
                if pred_bst >= 0.5*pred_bnd and pred_bnd > 1e-7:
                    model.terminate()   
                elif time.time() - self.start_time \
                    >= self.MAX_TIME_FOR_LARGE_DELTA:
                    if pred_bst > 1e-7:
                        model.terminate()
            else:
                objbst = model.cbGet(grb.GRB.Callback.MIP_OBJBST)
                objbnd = model.cbGet(grb.GRB.Callback.MIP_OBJBND)     
                pred_bst = -(objbst - self._reg_offset)
                pred_bnd = -(objbnd - self._reg_offset)
                if pred_bst < 0:                
                    self._logger.info("Delta small: %.4e >= 0.5 * %.4e ?" 
                                    % (pred_bst, pred_bnd))
                if pred_bst >= 0.5*pred_bnd and pred_bnd > 1e-7:
                    model.terminate()

    def incb_rounded_solution(self, model, where):
        if self._compute_rounded_initialization \
            and where == grb.GRB.Callback.MIPNODE \
            and model.cbGet(grb.GRB.Callback.MIPNODE_STATUS) == grb.GRB.OPTIMAL:
            
            d_rel = model.cbGetNodeRel(self._d)
            d_floor = np.floor(self._w_vec[self._dof_indices] + d_rel) \
                - self._w_vec[self._dof_indices]
            d_ceil = np.ceil(self._w_vec[self._dof_indices] + d_rel) \
                - self._w_vec[self._dof_indices]
            d_slack_floor = np.abs(d_floor)
            d_slack_ceil = np.abs(d_ceil)
            capacity_floor = self._vol_scal * \
                self._vol_vec[self._dof_indices] @ d_slack_floor
            capacity_ceil = self._vol_scal * \
                self._vol_vec[self._dof_indices] @ d_slack_ceil

            if capacity_floor <= self._Delta:
                print("FLOOR")
                wtrial_floor_vec = self._w_vec.copy()
                wtrial_floor_vec[self._dof_indices] += d_floor
                tv_int_slack_floor = np.abs(self._tve._ido_csr @ wtrial_floor_vec)
                V_int_floor = np.sum(tv_int_slack_floor) / self._tve._c_tv_tvh
                model.cbSetSolution(self._d, d_floor)
                model.cbSetSolution(self._d_slack, d_slack_floor)
                model.cbSetSolution(self._tv_int_slack, tv_int_slack_floor)
                model.cbSetSolution(self._V_int, V_int_floor)
                if self._bnd:
                    tv_bnd_slack_floor = np.abs(self._tve._bdo_csr @ wtrial_floor_vec)
                    V_bnd_floor = np.sum(tv_bnd_slack_floor)
                    model.cbSetSolution(self._tv_bnd_slack, tv_bnd_slack_floor)
                    model.cbSetSolution(self._V_bnd, V_bnd_floor)
                model.cbUseSolution()

            if capacity_ceil <= self._Delta:
                print("CEIL")
                wtrial_ceil_vec = self._w_vec.copy()
                wtrial_ceil_vec[self._dof_indices] += d_ceil
                tv_int_slack_ceil = np.abs(self._tve._ido_csr @ wtrial_ceil_vec)
                V_int_ceil = np.sum(tv_int_slack_ceil) / self._tve._c_tv_tvh
                model.cbSetSolution(self._d, d_ceil)
                model.cbSetSolution(self._d_slack, d_slack_ceil)
                model.cbSetSolution(self._tv_int_slack, tv_int_slack_ceil)
                model.cbSetSolution(self._V_int, V_int_ceil)
                if self._bnd:                
                    tv_bnd_slack_ceil = np.abs(self._tve._bdo_csr @ wtrial_ceil_vec)
                    V_bnd_ceil = np.sum(tv_bnd_slack_ceil)
                    model.cbSetSolution(self._tv_bnd_slack, tv_bnd_slack_ceil)
                    model.cbSetSolution(self._V_bnd, V_bnd_ceil)                    
                model.cbUseSolution()

            self._compute_rounded_initialization = False
            print("HERE")



        # create trust-region constraint
        self._d_slack = self._ilp.addMVar(
            self._dof_indices.size, vtype=grb.GRB.CONTINUOUS
        )
        self._ilp.addConstr( self._d <= self._d_slack)
        self._ilp.addConstr(-self._d <= self._d_slack)
        self._ilp.addConstr(
            self._vol_scal * self._vol_vec[self._dof_indices] @ self._d_slack 
            <= self._vol_scal * self._Delta
        )

        dof_invmask = np.full(self._w_vec.shape, True)
        dof_invmask[self._dof_indices] = False

        # TV contribution in the interior of the domain
        self._V_int = self._ilp.addVar(obj=1., lb=0., vtype=grb.GRB.CONTINUOUS)
        n_tv_int_slack = self._tve._ido_csr.shape[0]
        self._tv_int_slack = self._ilp.addMVar(
            n_tv_int_slack,
            obj=np.zeros((n_tv_int_slack,)).tolist(),
            vtype=grb.GRB.CONTINUOUS
        )        

        self._ilp.addConstr(
            self._tve._ido_csr[:, self._dof_indices] \
                @ (self._d + self._w_vec[self._dof_indices]) \
            + self._tve._ido_csr[:, dof_invmask] \
                @ self._w_vec[dof_invmask] \
            <= self._tv_int_slack
        )
        self._ilp.addConstr(
            -self._tve._ido_csr[:, self._dof_indices] \
                @ (self._d + self._w_vec[self._dof_indices]) \
            - self._tve._ido_csr[:, dof_invmask] \
                @ self._w_vec[dof_invmask] \
            <= self._tv_int_slack
        )
        self._ilp.addConstr(
            grb.quicksum(self._tv_int_slack) <= self._tve._c_tv_tvh * self._V_int
        )        

        # TV contribution on the boundary of the domain for Dirichlet boundary
        self._V_bnd = self._ilp.addVar(
            obj=1., lb=0., vtype=grb.GRB.CONTINUOUS
        )        
        if self._bnd:
            n_tv_bnd_slack = self._tve._bdo_csr.shape[0]

            self._tv_bnd_slack = self._ilp.addMVar(
                n_tv_bnd_slack,
                obj=np.zeros((n_tv_bnd_slack,)).tolist(),
                vtype=grb.GRB.CONTINUOUS
            )        

            self._ilp.addConstr(
                self._tve._bdo_csr[:, self._dof_indices] \
                    @ (self._d + self._w_vec[self._dof_indices])
                + self._tve._bdo_csr[:, dof_invmask] \
                    @ self._w_vec[dof_invmask] \
                <= self._tv_bnd_slack
            )
            self._ilp.addConstr(
                -self._tve._bdo_csr[:, self._dof_indices] \
                    @ (self._d + self._w_vec[self._dof_indices])
                - self._tve._bdo_csr[:, dof_invmask] \
                    @ self._w_vec[dof_invmask] \
                <= self._tv_bnd_slack
            )
            self._ilp.addConstr(
                grb.quicksum(self._tv_bnd_slack) <= self._V_bnd
            )






    def tve_cb(self, model, where):
        self.incb_fullyconnected_cuttingplanes(model, where)
        self.incb_early_termination_handler(model, where)

    def tvh_cb(self, model, where):
        self.incb_fullyconnected_cuttingplanes(model, where)
        self.incb_tvh_lazyconstraints(model, where)
        self.incb_early_termination_handler(model, where)

    def incb_fullyconnected_cuttingplanes(self, model, where):
        self._logger.info("_cuts==True but feature not implemented yet.")
        pass

    def incb_tvh_lazyconstraints(self, model, where):
        if where == grb.GRB.Callback.MIPSOL:
            d_vec = model.cbGetSolution(self._d)
            V_int_sca = model.cbGetSolution(self._V_int)
            V_bnd_sca = model.cbGetSolution(self._V_bnd)
            wtrial_vec = self._w_vec.copy()
            wtrial_vec[self._dof_indices] += d_vec
            tvh_, Mdivphi = self._tvh.eval_tvh(wtrial_vec, self._bnd)
            V_trial_int_sca = Mdivphi @ wtrial_vec
            if not np.isclose(tvh_, V_trial_int_sca + V_bnd_sca):
                V_bnd_sca_alt = np.linalg.norm(
                    self._tve._eval_boundary_differences(wtrial_vec), 1
                )
                self._logger.warning("tvh comp. mismatch  %.4e != %.4e"
                                  % (tvh_, V_trial_int_sca + V_bnd_sca))
                self._logger.warning("tvh/tve comp.       %.4e ?? %.4e"
                                  % (tvh_, V_trial_int_sca + V_bnd_sca_alt))                
                self._logger.warning(
                    "Positive difference in right hand side "
                    "from 1st to second comp. means that slack is not sharp "
                    "and improvement could be added here.")

            if (V_int_sca > 0. 
                and (V_trial_int_sca - V_int_sca) / V_int_sca > self.TVH_VIOLATION_TOL) \
                or (V_int_sca == 0. and V_trial_int_sca > 0.):
                model.cbLazy(
                    Mdivphi[self._dof_indices] @ self._d 
                    <= self._V_int - Mdivphi @ self._w_vec
                )
                model.cbSetSolution(self._d, d_vec)
                model.cbSetSolution(self._d_slack, np.abs(d_vec))
                model.cbSetSolution(
                    self._tv_int_slack,
                    np.abs(self._tve._ido_csr @ wtrial_vec)
                )
                model.cbSetSolution(self._V_int, V_trial_int_sca)
                if self._bnd:
                    model.cbSetSolution(
                        self._tv_bnd_slack,
                        np.abs(self._tve._bdo_csr @ wtrial_vec)
                    )
                    model.cbSetSolution(self._V_bnd, V_bnd_sca)
                model.cbUseSolution()
                self._logger.info("tvh constraint added at  %d" 
                                  % self._tvh_ctr)
                self._logger.info("tvh constraint violated  %.5e <= %.5e" 
                    % (V_trial_int_sca, V_int_sca))
                self._logger.info("tvh constraint violation %.5e"
                    % (V_trial_int_sca - V_int_sca))
            self._tvh_ctr += 1

    def set_zero(self):
        self._logger.info("Providing d = 0.")
        self._d.Start = np.zeros((self._dof_indices.size)).tolist()
        self._d_slack.Start = np.zeros((self._dof_indices.size)).tolist()
        tv_int_slack = np.abs(self._tve._ido_csr @ self._w_vec)
        self._tv_int_slack.Start = tv_int_slack.tolist()
        
        if self._tvh is not None:
            V_int_tvh, _ = self._tvh.eval_tvh(self._w_vec, False)
        else:
            V_int_tvh = 0.
        self._V_int.Start = \
            np.max([np.sum(tv_int_slack) / self._tve._c_tv_tvh , V_int_tvh])
        
        if self._bnd:
            tv_bnd_slack = np.abs(self._tve._bdo_csr @ self._w_vec)
            self._tv_bnd_slack.Start = tv_bnd_slack.tolist()
            self._V_bnd.Start = np.sum(tv_bnd_slack)

    def solve(self, n, k, reg_offset):
        path = Path.cwd() / self._dir_prefix / "grb_trs"
        path.mkdir(parents=True, exist_ok=True)

        self.set_zero()

        self._ilp.setParam('OutputFlag', 0)
        self._ilp.setParam('LogToConsole', 0)
        self._ilp.setParam('OutputFlag', 1)
        self._ilp.setParam('LogToConsole', 0)
        self._ilp.setParam('MIPGap', 1e-4)
        self._ilp.setParam('LogFile', str(path / str("%04u_%02u.log" % (n, k))))
        self._ilp.setParam('PreCrush', 1)
        
        if self._cuts:
            self._logger.info("_cuts==True but feature not implemented yet.")

        self._tvh_ctr = 0
        self._reg_offset = reg_offset
        self._compute_rounded_initialization = True

        if self._tvh is not None:
            self.start_time = time.time()
            self._ilp.Params.LazyConstraints = 1
            self._ilp.optimize(self.tvh_cb)
            self.end_time = time.time()
        else:
            self.start_time = time.time()            
            self._ilp.optimize(self.tve_cb)
            self.end_time = time.time()   

        if self._tvh is not None:
            self._logger.info(
                "%04u,%02u:TV/c   =  %.2e" % (n, k, self._V_int.x + self._V_bnd.x)
            )
            wtrial_vec = np.rint(self._w_vec)
            wtrial_vec[self._dof_indices] += self._d.x
            self._logger.info(
                "%04u,%02u:TVh    =  %.2e" % (n, k, 
                self._tvh.eval_tvh(wtrial_vec, self._bnd)[0])
            )
        obj = self._ilp.getObjective().getValue() - self._reg_offset
        d = np.zeros_like(self._w_vec)
        d[self._dof_indices] = self._d.x       
        return obj, d
   
    def compute_patch_selection_score(self, select_crit):
        if select_crit == "dof":
            return len(self._dof_indices)
        elif select_crit == "uniform":
            return 1
        
#TODO: scaling
#TODO: add cuts
#TODO: add primal heuristic
#TODO: pass tv and tvh through opt?

