"""@brief TODO: module documentation.

"""

import logging
import numpy as np
import gurobipy as grb
import time
from pathlib import Path

# Solver for LP relaxation of trust-region subproblem without TVh.
class LPRelax:
    """@brief TODO: describe class.
    """
    
    def __init__(
            self,
            c_vec,
            vol_vec,
            w_vec,
            Delta,
            wmin,
            wmax,
            tve,
            bnd,
            cuts=False,
            dof_indices=None,
            dir_prefix=".",
            log_level=logging.INFO,                        
            ):
        # Input data for optimization problem.
        """@brief TODO: describe function.

        @param self TODO.
        @param c_vec TODO.
        @param vol_vec TODO.
        @param w_vec TODO.
        @param Delta TODO.
        @param wmin TODO.
        @param wmax TODO.
        @param tve TODO.
        @param bnd TODO.
        @param cuts TODO.
        @param dof_indices TODO.
        @param dir_prefix TODO.
        @param log_level TODO.
        @return TODO.
        """
        
        self._c_vec = c_vec
        self._vol_vec = vol_vec
        self._vol_scal = vol_vec.min()**-1
        self._w_vec = w_vec
        self._Delta = Delta
        self._wmin = wmin
        self._wmax = wmax
        self._tve = tve
        self._bnd = bnd
        self._cuts = cuts
        self._dir_prefix = dir_prefix
        self._dof_indices = np.arange(w_vec.size, dtype=np.intp) \
            if dof_indices is None else dof_indices
        
        assert ((wmin <= w_vec) & (w_vec <= wmax)).all()

        # Setup logging.
        self._setup_logging(dir_prefix, log_level)

        # Create subproblem Gurobi model.
        self.setup_lp()

        self._logger.info("Flag cuts (set to %d) not used so far but passed for future compatibility." % cuts)

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief TODO: describe function.

        @param self TODO.
        @param log_dir_prefix TODO.
        @param log_level TODO.
        @return TODO.
        """
        
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("lprelax")
        if not len(self._logger.handlers):
            self._log_file_handler = logging.FileHandler(
                str(path / "lprelax.log"), mode="a"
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

    def setup_lp(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        self._lp = grb.Model("lprelax")
        # create d
        #     variables, 
        #     objective coefficients, 
        # c.T @ d = (g, d)_{L^2}
        # => linear coefficient for w from main part is c / g
        # wmin <= w + d <= wmax, d must be continuous
        self._d = self._lp.addMVar(
            self._dof_indices.size,
            lb=(-self._w_vec[self._dof_indices] + self._wmin).tolist(),
            ub=(-self._w_vec[self._dof_indices] + self._wmax).tolist(),
            obj=self._c_vec[self._dof_indices].tolist(),
            vtype=grb.GRB.CONTINUOUS
        )
        
        # create trust-region constraint
        self._d_slack = self._lp.addMVar(
            self._dof_indices.size, vtype=grb.GRB.CONTINUOUS
        )
        self._lp.addConstr( self._d <= self._d_slack)
        self._lp.addConstr(-self._d <= self._d_slack)
        self._lp.addConstr(
            self._vol_scal * self._vol_vec[self._dof_indices] @ self._d_slack 
            <= self._vol_scal * self._Delta
        )

        dof_invmask = np.full(self._w_vec.shape, True)
        dof_invmask[self._dof_indices] = False        

        # TV contribution in the interior of the domain
        self.V_int = self._lp.addVar(obj=1., lb=0., vtype=grb.GRB.CONTINUOUS)
        n_tv_int_slack = self._tve._ido_csr.shape[0]
        self._tv_int_slack = self._lp.addMVar(
            n_tv_int_slack,
            obj=np.zeros((n_tv_int_slack,)).tolist(),
            vtype=grb.GRB.CONTINUOUS
        )        
        self._lp.addConstr(
            self._tve._ido_csr[:, self._dof_indices] \
                @ (self._d + self._w_vec[self._dof_indices]) \
            + self._tve._ido_csr[:, dof_invmask] \
                @ self._w_vec[dof_invmask] \
            <= self._tv_int_slack
        )
        self._lp.addConstr(
            -self._tve._ido_csr[:, self._dof_indices] \
                @ (self._d + self._w_vec[self._dof_indices]) \
            - self._tve._ido_csr[:, dof_invmask] \
                @ self._w_vec[dof_invmask] \
            <= self._tv_int_slack
        )
        self._lp.addConstr(
            grb.quicksum(self._tv_int_slack) <= self._tve._c_tv_tvh * self.V_int
        )        

        # TV contribution on the boundary of the domain for Dirichlet boundary
        self.V_bnd = self._lp.addVar(
            obj=1., lb=0., vtype=grb.GRB.CONTINUOUS
        )        
        if self._bnd:
            n_tv_bnd_slack = self._tve._bdo_csr.shape[0]
            self._tv_bnd_slack = self._lp.addMVar(
                n_tv_bnd_slack,
                obj=np.zeros((n_tv_bnd_slack,)).tolist(),
                vtype=grb.GRB.CONTINUOUS
            )        
            self._lp.addConstr(
                self._tve._bdo_csr[:, self._dof_indices] \
                    @ (self._d + self._w_vec[self._dof_indices])
                + self._tve._bdo_csr[:, dof_invmask] \
                    @ self._w_vec[dof_invmask] \
                <= self._tv_bnd_slack
            )
            self._lp.addConstr(
                -self._tve._bdo_csr[:, self._dof_indices] \
                    @ (self._d + self._w_vec[self._dof_indices])
                - self._tve._bdo_csr[:, dof_invmask] \
                    @ self._w_vec[dof_invmask] \
                <= self._tv_bnd_slack
            )
            self._lp.addConstr(
                grb.quicksum(self._tv_bnd_slack) <= self.V_bnd
            )
    
    def update_radius(self, Delta):
        """@brief TODO: describe function.

        @param self TODO.
        @param Delta TODO.
        @return TODO.
        """
        
        self._Delta = Delta
        self._lp.addConstr(
            self._vol_scal * self._vol_vec[self._dof_indices] @ self._d_slack 
            <= self._vol_scal * self._Delta
        )
    
    def solve(self, n, reg_offset):
        """@brief TODO: describe function.

        @param self TODO.
        @param n TODO.
        @param reg_offset TODO.
        @return TODO.
        """
        
        path = Path.cwd() / self._dir_prefix / "grb_lprelax"
        path.mkdir(parents=True, exist_ok=True)

        self._lp.setParam('OutputFlag', 0)
        self._lp.setParam('LogToConsole', 0)
        self._lp.setParam('OutputFlag', 1)
        self._lp.setParam('LogToConsole', 0)
        self._lp.setParam('LogFile', str(path / str("%04u.log" % n)))
        self._lp.setParam('PreCrush', 1)
        
        if self._cuts:
            self._logger.info("_cuts==True but feature not implemented yet.")

        self.reg_offset = reg_offset

        self.start_time = time.time()            
        self._lp.optimize()
        self.end_time = time.time()   

        obj = self._lp.getObjective().getValue() - self.reg_offset
        d = np.zeros_like(self._w_vec)
        d[self._dof_indices] = self._d.x
        return obj, d
    

