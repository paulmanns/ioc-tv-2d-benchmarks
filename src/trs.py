import logging
import numpy as np
import gurobipy as grb
import math
import time
from pathlib import Path

import tv
import tvh

# Solver for trust-region subproblem.
class TRS:
    def __init__(
            self,
            c_vec,
            w_vec,
            Delta,
            wmin,
            wmax,
            tve,
            tvh=None,
            bnd=False,            
            cuts=False,
            dir_prefix=".",
            log_level=logging.INFO,                        
            ):
        # Input data for optimization problem.
        self._c_vec = c_vec
        self._w_vec = w_vec
        self._Delta = Delta
        self._wmin = wmin
        self._wmax = wmax
        self._tve = tve
        self._tvh = tvh
        self._bnd = bnd
        self._cuts = cuts
        self._dir_prefix = dir_prefix

        # Setup logging.
        self._setup_logging(dir_prefix, log_level)

        # Constants for control flow of subproblem solver.
        self.MIN_ACCEPTABLE_TIME = 180
        self.LARGE_DELTA_MAX_ACCEPTABLE_TIME = 240
        self.SMALL_DELTA_ACCEPTABLE_TIME = 3600

        # Create subproblem Gurobi model.
        self.setup_ilp()

    def _setup_logging(self, log_dir_prefix, log_level):
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("trs")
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
            self._w_vec.size,
            lb=(-self._w_vec + self._wmin).tolist(),
            ub=(-self._w_vec + self._wmax).tolist(),
            obj=self._c_vec.tolist(),
            vtype=grb.GRB.INTEGER
        )
        
        # create trust-region constraint
        self._d_slack = self._ilp.addMVar(
            self._w_vec.size, vtype=grb.GRB.CONTINUOUS
        )
        self._ilp.addConstr( self._d <= self._d_slack)
        self._ilp.addConstr(-self._d <= self._d_slack)
        self._ilp.addConstr(grb.quicksum(self._d_slack) <= self._Delta)

        # TV contribution in the interior of the domain
        self.V_int = self._ilp.addVar(obj=1., lb=0., vtype=grb.GRB.CONTINUOUS)
        n_tv_int_slack = self._tve._ido_csr.shape[0]
        self._tv_int_slack = self._ilp.addMVar(
            n_tv_int_slack,
            obj=np.zeros((n_tv_int_slack,)).tolist(),
            vtype=grb.GRB.INTEGER
        )        
        self._ilp.addConstr(
             self._tve._ido_csr @ (self._d + self._w_vec) <= self._tv_int_slack
        )
        self._ilp.addConstr(
            -self._tve._ido_csr @ (self._d + self._w_vec) <= self._tv_int_slack
        )
        self._ilp.addConstr(
            grb.quicksum(self._tv_int_slack) <= self._tve._c_tv_tvh * self.V_int
        )        

        # TV contribution on the boundary of the domain for Dirichlet boundary
        if self._bnd:
            self.V_bnd = self._ilp.addVar(
                obj=1., lb=0., vtype=grb.GRB.CONTINUOUS
            )
            n_tv_bnd_slack = self._tve._bdo_csr.shape[0]
            self.tv_bnd_slack = self._ilp.addMVar(
                n_tv_bnd_slack,
                obj=np.zeros((n_tv_bnd_slack,)).tolist(),
                vtype=grb.GRB.INTEGER
            )        
            self._ilp.addConstr(
                 self._tve._bdo_csr @ (self._d + self._w_vec)
                    <= self.tv_bnd_slack
            )
            self._ilp.addConstr(
                -self._tve._bdo_csr @ (self._d + self._w_vec)
                    <= self.tv_bnd_slack
            )
            self._ilp.addConstr(
                grb.quicksum(self.tv_bnd_slack) <= self.V_bnd
            )

        if self._cuts:
            self._logger.info("_cuts==True but feature not implemented yet.")
    
    def update_radius(self, Delta):
        self._Delta = Delta
        self._ilp.addConstr(grb.quicksum(self._d_slack) <= self._Delta)
    
    def incb_early_termination_handler(self, model, where):
        if where == grb.GRB.Callback.MIP \
            and time.time() - self.start_time >= self.MIN_ACCEPTABLE_TIME:
            if self._Delta > 16:
                if time.time() - self.start_time >= self.LARGE_DELTA_MAX_ACCEPTABLE_TIME:
                    objbst = model.cbGet(grb.GRB.Callback.MIP_OBJBST)
                    objbnd = model.cbGet(grb.GRB.Callback.MIP_OBJBND)
                    pred_bst = -(objbst - self.reg_offset)
                    pred_bnd = -(objbnd - self.reg_offset)           
                    if np.abs(objbst - objbnd) / np.abs(objbst) <= 1. and pred_bnd > 1e-7 and pred_bst > 1e-7:
                        model.terminate()
            elif time.time() - self.start_time >= self.SMALL_DELTA_ACCEPTABLE_TIME:
                objbst = model.cbGet(grb.GRB.Callback.MIP_OBJBST)
                objbnd = model.cbGet(grb.GRB.Callback.MIP_OBJBND)     
                pred_bst = -(objbst - self.reg_offset)
                pred_bnd = -(objbnd - self.reg_offset)           
                if pred_bst >= 0.5*pred_bnd and pred_bnd > 1e-7:
                    model.terminate()

    def tve_cb(self, model, where):
        self.incb_early_termination_handler(model, where)

    def tvh_cb(self, model, where):
        if where == grb.GRB.Callback.MIPSOL:
            d_vec = model.cbGetSolution(self.d)
            V_int_sca = model.cbGetSolution(self.V_int)
            wtrial_vec = self._w_vec + d_vec
            tvh_, Mdivphi = self.opt.regh_full(wtrial_vec, 0, 0, self.tvh_ctr)
            assert np.isclose(tvh_, Mdivphi @ wtrial_vec)

            if (tvh_ - V_int_sca) / V_int_sca >= 0.:
                model.cbLazy(Mdivphi @ self.d <= self.V_int - Mdivphi @ self.w_vec)
                model.cbSetSolution(self.d, d_vec)
                model.cbSetSolution(self.dslack, np.abs(d_vec))
                model.cbSetSolution(
                    self._tv_int_slack, np.abs(self.opt.D_csr @ wtrial_vec)
                )
                model.cbSetSolution(self.V_int, tvh_)
                model.cbSetSolution(self.V_bnd, 0.)
                model.cbUseSolution()
                self.opt.logger.debug(
                    "Subsolver:added tvh constraint at ctr %d." % self.tvh_ctr
                )
                self.opt.logger.debug("Subsolver:tvh constraint   %.5e  <=  %.5e ; %.5e" 
                      % (Mdivphi @ self.w_vec + Mdivphi @ d_vec, V_int_sca,
                         V_int_sca - (Mdivphi @ self.w_vec + Mdivphi @ d_vec)))
            self.obj_ = self.c_vec @ d_vec + np.max([V_int_sca, tvh_]) - self.reg_offset
            self.tvh_ctr += 1
        self.incb_early_termination_handler(model, where)

    def solve(self, n, k, reg_offset):
        path = Path.cwd() / self._dir_prefix / "grb_trs"
        path.mkdir(parents=True, exist_ok=True)

        self._ilp.setParam('OutputFlag', 0)
        self._ilp.setParam('LogToConsole', 1)
        self._ilp.setParam('OutputFlag', 1)
        self._ilp.setParam('MIPGap', 1e-4)
        self._ilp.setParam('LogFile', str(path / str("%04u_%02u.log" % (n, k))))
        self._ilp.setParam('PreCrush', 1)
        
        if self._cuts:
            self._logger.info("_cuts==True but feature not implemented yet.")

        if self._tvh is not None:
            self.start_time = time.time()
            self._ilp.Params.LazyConstraints = 1
            self._ilp.optimize(self.tvh_cb)
            self.end_time = time.time()
        else:
            self.start_time = time.time()            
            self._ilp.optimize(self.tve_cb)
            self.end_time = time.time()   

        self.reg_offset = reg_offset
        self.tvh_ctr = 1
        self.obj_ = 0

        if self._tvh is not None:
            self._logger.info(
                "TV/c   =  %.2e" % (self.V_int.x + self.V_bnd.x)
            )
            wtrial_vec = np.rint(self._w_vec + self.d.x)
            self._logger.info(
                "TVh    =  %.2e" % (self._tvh.eval_tvh(wtrial_vec, self._bnd))
            )
        obj = self._ilp.getObjective().getValue() - self.reg_offset           
        return obj, self.d.x
    
#TODO: scaling



from dolfinx import fem

tve = tv.TV(np.array([0., 1.]), np.array([-1., 1.]), 24, 32, ".")
tvh = tvh.TVh(tve, 6, 8, ".")
fun = fem.Function(tve._DG0)
c = np.ones(fun.x.array.shape)
w = np.random.random(fun.x.array.shape)
trs_ = TRS(c, w, 4, 0, 2, tve, tvh)