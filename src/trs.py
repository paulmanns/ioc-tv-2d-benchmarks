"""@brief TODO: module documentation.

"""

import logging
import numpy as np
import gurobipy as grb
import time
from pathlib import Path
import calc_weights
import math

# Solver for trust-region subproblem.
class TRS:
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
            tvh=None,
            tvh_lazy=True,
            bnd=False,            
            cuts=False,
            early_termination=False,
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
        @param tvh TODO.
        @param tvh_lazy TODO.
        @param bnd TODO.
        @param cuts TODO.
        @param early_termination TODO.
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
        self._tvh = tvh
        self._tvh_lazy = tvh_lazy
        self._bnd = bnd
        self._cuts = cuts
        self._early_termination = early_termination
        self._dir_prefix = dir_prefix
        self._dof_indices = np.arange(w_vec.size, dtype=np.intp) \
            if dof_indices is None else dof_indices
        self._compute_rounded_initialization = True
        self._scaled_Delta = self._Delta *self._vol_scal        

        assert ((wmin <= w_vec) & (w_vec <= wmax)).all()
        assert (np.rint(self._w_vec) == self._w_vec).all()

        # Setup logging.
        self._setup_logging(dir_prefix, log_level)

        # Constants for control flow of subproblem solver.
        self.TVH_VIOLATION_TOL = 1e-5
        self.ET_EPS_NUM = 1e-7
        self.ET_DELTA_THRESHOLD = 8 * vol_vec.min()        
        self.ET_MIN_TIME = 10
        self.ET_MAX_TIME_FOR_LARGE_DELTA = 1200
        self.MIP_GAP = 1e-4
        self.FCCB_MAX_CALLS = 500
        self.FCCB_MAX_CUTS_APPLIED = 10
        self.BBCB_MAX_CALLS = 500
        self.BBCB_MAX_CUTS_APPLIED = 10

        # Create subproblem Gurobi model.
        self.setup_ilp()

    def _setup_logging(self, log_dir_prefix, log_level):
        """@brief TODO: describe function.

        @param self TODO.
        @param log_dir_prefix TODO.
        @param log_level TODO.
        @return TODO.
        """
        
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
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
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
            hx = (np.max(self._tve._xlim) - np.min(self._tve._xlim)) / self._tve._nx
            hy = (np.max(self._tve._ylim) - np.min(self._tve._ylim)) / self._tve._ny
            
            xmin = np.min(self._tve._dof2ctr[self._dof_indices, 0])
            xmax = np.max(self._tve._dof2ctr[self._dof_indices, 0])

            ymin = np.min(self._tve._dof2ctr[self._dof_indices, 1])
            ymax = np.max(self._tve._dof2ctr[self._dof_indices, 1])

            nx = np.rint(1 + (xmax - xmin) / hx).astype(np.int32)
            ny = np.rint(1 + (ymax - ymin) / hy).astype(np.int32)

            bnd_rect_mask = \
                (xmin <= self._tve._dof2ctr[:, 0]) \
                & (self._tve._dof2ctr[:, 0] <= xmax) \
                & (ymin <= self._tve._dof2ctr[:, 1]) \
                & (self._tve._dof2ctr[:, 1] <= ymax)

            bnd_rect_ctrs = self._tve._dof2ctr[bnd_rect_mask, :]
            bnd_rect_dofidx22didx = \
                ny * np.rint((bnd_rect_ctrs[:, 0] - xmin) / hx) \
                + np.rint((bnd_rect_ctrs[:, 1] - ymin) / hy)

            bnd_rect_2didx2dofidx = np.argsort(bnd_rect_dofidx22didx)

            myzetadic={}
            zetafactor={}
            index = self._tve._ido_csr[:, self._dof_indices].nonzero()
            coord = 0
            csrmatrix = self._tve._ido_csr[:, self._dof_indices]
            for i in range(csrmatrix.shape[0]):
                counter = 0
                while coord < len(index[0]) and index[0][coord] <= i:
                    coord +=1
                    counter +=1
                if counter == 2:
                    entry1 = index[1][coord-2]
                    entry2 = index[1][coord-1] 
                    val1 = bnd_rect_dofidx22didx[entry1]
                    val2 = bnd_rect_dofidx22didx[entry2]

                    key = (np.min(val1,val2), np.max(val1,val2))
                    myzetadic[key] = self._tv_int_slack[i]
                    zetafactor[key] = abs(csrmatrix.data[coord-2])
            
            self._cuts_d = [self._d[i].item() for i in bnd_rect_2didx2dofidx]
            self._cuts_dslack = [self._d_slack[i].item() for i in bnd_rect_2didx2dofidx]
            self._cuts_w_float = self._w_vec[bnd_rect_mask][bnd_rect_2didx2dofidx]

            self._cuts_zeta_var_dict = myzetadic
            self._ilp._zetafactor = zetafactor
            self._cuts_ny = ny
            self._cuts_nx = nx
            self._cuts_full_applied_ctr = 0
            self._cuts_box_applied_ctr = 0
            self._cuts_full_call_ctr = 0
            self._cuts_box_call_ctr = 0

    def update_radius(self, Delta):
        """@brief TODO: describe function.

        @param self TODO.
        @param Delta TODO.
        @return TODO.
        """
        
        self._Delta = Delta
        self._scaled_Delta = self._Delta * self._vol_scal
        self._ilp.addConstr(
            self._vol_scal * self._vol_vec[self._dof_indices] @ self._d_slack 
            <= self._vol_scal * self._Delta
        )
    
    def incb_early_termination_handler(self, model, where):
        """@brief TODO: describe function.

        @param self TODO.
        @param model TODO.
        @param where TODO.
        @return TODO.
        """
        
        if where == grb.GRB.Callback.MIP \
            and time.time() - self.start_time >= self.ET_MIN_TIME:
            objbst = model.cbGet(grb.GRB.Callback.MIP_OBJBST)
            objbnd = model.cbGet(grb.GRB.Callback.MIP_OBJBND)
            pred_bst = -(objbst - self._reg_offset)
            pred_bnd = -(objbnd - self._reg_offset)   
            if self._Delta > self.ET_DELTA_THRESHOLD:
                if pred_bst < 0:
                    self._logger.info("Delta large: %.4e >= 0.5 * %.4e ?" 
                                    % (pred_bst, pred_bnd))
                if pred_bst >= 0.5*pred_bnd and pred_bnd > self.ET_EPS_NUM:
                    model.terminate()   
                elif time.time() - self.start_time \
                    >= self.ET_MAX_TIME_FOR_LARGE_DELTA:
                    if pred_bst > self.ET_EPS_NUM:
                        model.terminate()
            else:
                if pred_bst < 0:                
                    self._logger.info("Delta small: %.4e >= 0.5 * %.4e ?" 
                                    % (pred_bst, pred_bnd))
                if pred_bst >= 0.5*pred_bnd and pred_bnd > self.ET_EPS_NUM:
                    model.terminate()

    def incb_rounded_solution(self, model, where):
        """@brief TODO: describe function.

        @param self TODO.
        @param model TODO.
        @param where TODO.
        @return TODO.
        """
        
        if self._compute_rounded_initialization \
            and where == grb.GRB.Callback.MIPNODE \
            and model.cbGet(grb.GRB.Callback.MIPNODE_STATUS) == grb.GRB.OPTIMAL:
            
            d_rel = model.cbGetNodeRel(self._d)
            int_mask = np.abs(d_rel - np.rint(d_rel)) < 1e-3
            d_rel[int_mask] = np.rint(d_rel[int_mask])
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

            if capacity_floor <= self._vol_scal * self._Delta:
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

            if capacity_ceil <= self._vol_scal * self._Delta:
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

    def tve_cb(self, model, where):
        """@brief TODO: describe function.

        @param self TODO.
        @param model TODO.
        @param where TODO.
        @return TODO.
        """
        
        if self._cuts:
            self.incb_fullyconnected_cuttingplanes(model, where)
            self.incb_boxcuttingplanes(model, where)
        if self._early_termination:
            self.incb_early_termination_handler(model, where)

    def tvh_outer_cb(self, model, where):
        """@brief TODO: describe function.

        @param self TODO.
        @param model TODO.
        @param where TODO.
        @return TODO.
        """
        
        if self._cuts:
            self.incb_fullyconnected_cuttingplanes(model, where)
            self.incb_boxcuttingplanes(model, where)

    def tvh_lazy_cb(self, model, where):
        """@brief TODO: describe function.

        @param self TODO.
        @param model TODO.
        @param where TODO.
        @return TODO.
        """
        
        if self._cuts:
            self.incb_fullyconnected_cuttingplanes(model, where)
            self.incb_boxcuttingplanes(model, where)
        self.incb_tvh_lazyconstraints(model, where)
        if self._early_termination:
            self.incb_early_termination_handler(model, where)

    def incb_fullyconnected_cuttingplanes(self, model, where):
        """@brief TODO: describe function.

        @param self TODO.
        @param model TODO.
        @param where TODO.
        @return TODO.
        """
        
        if where == grb.GRB.Callback.MIPNODE \
                and model.cbGet(grb.GRB.Callback.MIPNODE_STATUS) == grb.GRB.OPTIMAL:
            self._cuts_full_call_ctr+=1

        if where == grb.GRB.Callback.MIPNODE \
                and model.cbGet(grb.GRB.Callback.MIPNODE_STATUS) == grb.GRB.OPTIMAL \
                and self._cuts_full_applied_ctr < self.FCCB_MAX_CUTS_APPLIED \
                and self._cuts_full_call_ctr % (10 + 5*self._cuts_full_applied_ctr) == 1 \
                and self._cuts_full_call_ctr < self.FCCB_MAX_CALLS:
            ny = self._cuts_ny
            nx = self._cuts_nx
            
            zetafactor= model._zetafactor
            wmin = round(self._wmin)
            wmax = round(self._wmax)
            Delta = round(self._scaled_Delta)
            
            #get LP relaxation sol
            drel = np.array(model.cbGetNodeRel(self._cuts_d))

            nodes = [] #nodes in frac component
            remcap = Delta 
            lo_usescap = [] #nodes outside of frac component using capacity to the fullest (if not to bound then capacity is assumed to be used inside frac component)
            wjnodes = [[] for i in range(wmax - wmin + 1)] #nodes with value j in frac comp

            allmask = np.full_like(drel, False, np.bool)
            maxdist = np.maximum(
                self._cuts_w_float - self._wmin,
                self._wmax - self._cuts_w_float
            )
            for j in np.arange(self._wmin, self._wmax + 1):
                mask_j = np.isclose(self._cuts_w_float + drel, j)
                mask = mask_j & np.isclose(np.abs(drel), maxdist)
                lo_usescap.append(np.nonzero(mask)[0])
                remcap -= np.linalg.norm(drel[mask], 1)
                allmask |= mask_j
            allmask = ~allmask

            # nodes in fractional component
            nodes = np.nonzero(allmask)[0]
            for j in range(0, wmax - wmin + 1):
                wjnodes[j] = nodes[self._cuts_w_float[nodes] == wmin + j].tolist()

            # Determine which previous entry we choose -> the one of the
            # largest component / most nodes with the same previous value 
            # in the fractional component
            length_of_largest = 0        
            wjnodes_largest=[]   
            for i in range(0, wmax - wmin + 1):
                if len(wjnodes[i]) > length_of_largest:
                    length_of_largest = len(wjnodes[i])
                    wjnodes_largest = wjnodes[i]   
            
            # It can happen that the capacity is larger than the whole 
            # fractional component, but we have capacity consumption of
            # more than 1 in some entries. To use a linear underestimation,
            # we offset it in such a way, that setting all nodes to the same
            # integer value which still adheres to the capacity constraint has 
            # a value of 0 for the cut.
            actualcap = remcap
            if len(wjnodes_largest) < actualcap and len(wjnodes_largest) > 0:
                actualcap = remcap % len(wjnodes_largest)
            capoffset = remcap - actualcap

            # we only want to add a cut if the capacity is not to small or large compared to the component
            if 0.1*len(wjnodes_largest) >= actualcap or actualcap >= 0.9*len(wjnodes_largest):
                return
            
            G_added_costs = calc_weights.calc_weights(
                len(wjnodes_largest),
                wjnodes_largest,
                ny,
                ny*nx,
                actualcap,
                Delta
            )
            G_added_costs = {k: v for k, v in G_added_costs.items() if k[0] >= 0}

            G = np.unique(
                [x for key in G_added_costs.keys() for x in key])             
            
            actualcap = remcap
            if len(G) < actualcap and len(G) > 0:
                actualcap = remcap % len(G)
            capoffset = remcap - actualcap

            
            if 0.1*len(G) >= actualcap or actualcap >= 0.9*len(G):
                return
            
            a1 = max(0,actualcap * (len(G)-actualcap))
            ell = min(len(G),Delta-capoffset) 
            rho = a1/actualcap
            if ell-actualcap>0:
                a2 = max(0, ell *(len(G)-ell))
                bigM = (a1-a2)/(ell-actualcap) + rho
            else:
                bigM = 0
        
            # by construction usescap is unique
            uses_cap = np.unique(np.concatenate(lo_usescap, axis=0).astype(np.intp))

            dsign = np.ones(self._cuts_w_float.shape)
            max_mask = self._cuts_w_float == self._wmax
            maxmin_mask = (self._cuts_w_float == self._wmin) | max_mask
            
            isin_G = np.isin(np.arange(nx*ny), G, assume_unique=True)
            isin_uses_cap = np.isin(np.arange(nx*ny), uses_cap, assume_unique=True)

            dset_G = np.nonzero(maxmin_mask & isin_G)[0]
            dset_uses_cap = np.nonzero(maxmin_mask & isin_uses_cap)[0]
            dslackset_G = np.nonzero(~maxmin_mask & isin_G)[0]
            dslackset_uses_cap = np.nonzero(~maxmin_mask & isin_uses_cap)[0]

            dsign[max_mask & (isin_G | isin_uses_cap)] = -1.

            # lhs: first term is the amount of jumps created if a given amount of capacity is spent  (once if we can apply it only to delta and once if we can apply it on d), second term is the offset to tackle changes larger than a given integer (e.g change is 2.5 everywhere, then then capoffset is the size of the component (only parts with w[i]==takenval) times the integer 2)
            # rhs: first term are the jumps (factor before is due to the definition of the zeta and the weights from the shortest paths (weights double thats why 0.5 factor)), second and third term are the big M terms which ensure that no integer point is cut off if less capacity is spend on nodes in usescap
            model.cbCut(
                grb.quicksum(rho * self._cuts_dslack[i] for i in dslackset_G) \
                + grb.quicksum(rho * dsign[i]*self._cuts_d[i] for i in dset_G) \
                - rho * capoffset \
                <= grb.quicksum(0.5* addcost_value *(1.0/zetafactor[key])* self._cuts_zeta_var_dict[key] 
                                for key, addcost_value in G_added_costs.items()) \
                - grb.quicksum(bigM * self._cuts_dslack[i] for i in dslackset_uses_cap) \
                - grb.quicksum(bigM * dsign[i]*self._cuts_d[i] for i in dset_uses_cap) \
                + bigM * (Delta - remcap)
            )
            self._cuts_full_applied_ctr += 1
   
        
    def incb_boxcuttingplanes(self, model, where):
        """@brief TODO: describe function.

        @param self TODO.
        @param model TODO.
        @param where TODO.
        @return TODO.
        """
        
        if where == grb.GRB.Callback.MIPNODE \
                and model.cbGet(grb.GRB.Callback.MIPNODE_STATUS) == grb.GRB.OPTIMAL:
            self._cuts_box_call_ctr+=1
        if where == grb.GRB.Callback.MIPNODE \
                and model.cbGet(grb.GRB.Callback.MIPNODE_STATUS) == grb.GRB.OPTIMAL \
                and self._cuts_box_applied_ctr < self.BBCB_MAX_CUTS_APPLIED \
                and self._cuts_box_call_ctr % (10 + 5*self._cuts_box_applied_ctr) == 1 \
                and self._cuts_box_call_ctr < self.BBCB_MAX_CALLS:
            ny = self._cuts_ny
            nx = self._cuts_nx
            zetafactor= model._zetafactor
            wmin = round(self._wmin)
            wmax = round(self._wmax)

            Delta = round(self._scaled_Delta)
                        
            drel = np.array(model.cbGetNodeRel(self._cuts_d))

            nodes = []

            remcap = Delta 
            lo_usescap = []

            allmask = np.full_like(drel, False, np.bool)
            maxdist = np.maximum(
                self._cuts_w_float - self._wmin,
                self._wmax - self._cuts_w_float
            )
            mask_close2maxdist = np.isclose(np.abs(drel), maxdist)
            for j in np.arange(self._wmin, self._wmax + 1):
                mask_j = np.isclose(self._cuts_w_float + drel, j)
                mask = mask_j & mask_close2maxdist
                lo_usescap.append(np.nonzero(mask)[0])
                allmask |= mask_j
            allmask = ~allmask
            nodes = np.nonzero(allmask)[0]
            
            if nodes.size <= 1:
                return

            left = np.min(nodes % ny)
            right = np.max(nodes % ny)
            bot = np.min(nodes // ny)
            top = np.max(nodes // ny)


            #idea: Nodes with a different previous value always take the ideal value to minimize the number of jumps
            top = top + 1
            right = right + 1
            gridnodes = ny * np.repeat(np.arange(bot, top, dtype=np.intp), right - left) \
                            + np.tile(np.arange(left, right, dtype=np.intp), top - bot)
            
            # if fractional component is small compared to grid, do not add cut
            if len(nodes) <= 0.25 * len(gridnodes) or len(nodes) <= 1: 
                return

            counterlist = np.bincount(
                self._cuts_w_float[gridnodes].astype(np.int64) - wmin,
                minlength = wmax - wmin + 1
            )

            # get control value corresponding to smallest complement
            idx = np.argmin(len(gridnodes) - counterlist)
            complementcount = len(gridnodes) - counterlist[idx]
            takenval = idx + self._wmin

            # remove capacity spent outside fractional component bounding box
            # from remcap if x[i] + d[i] has minimal or maximal control value

            ucgc = ~np.isin(np.arange(nx*ny), gridnodes, assume_unique=True) \
                & mask_close2maxdist

            lo_usescap.append(np.nonzero(ucgc)[0])
            remcap -= int(np.linalg.norm(drel[ucgc], 1))
            
            actualcap = remcap
            if actualcap > len(gridnodes) - complementcount:
                actualcap = remcap % (len(gridnodes) - complementcount)
            capoffset = remcap - actualcap

            if actualcap == 0:
                return

                # Vectorized construction of horizontal and vertical edge pairs
            h_i = np.repeat(np.arange(bot, top), right - left - 1)
            h_j = np.tile(np.arange(left, right - 1), top - bot)
            h_node1 = h_j + ny * h_i
            h_node2 = h_j + 1 + ny * h_i           
            v_i = np.repeat(np.arange(bot, top - 1), right - left)
            v_j = np.tile(np.arange(left, right), top - bot - 1)
            v_node1 = v_j + ny * v_i
            v_node2 = v_j + ny * (v_i + 1)
            mykeys = list(zip(h_node1, h_node2)) + list(zip(v_node1, v_node2))
            
            lowerdel = math.floor(math.sqrt(actualcap))**2 #starting K
  
            
            kappa_rho = min(top-bot,right-left, (math.ceil(math.sqrt(lowerdel)) + round(math.sqrt(lowerdel))), 2*(math.sqrt(max(0, (top-bot) * (right-left) - lowerdel-complementcount))))/lowerdel
            for i in range(lowerdel+1,actualcap+1):
                kappa_rho = min(kappa_rho, min(top-bot,right-left, (math.ceil(math.sqrt(i)) + round(math.sqrt(i))), 2*(math.sqrt(max(0, (top-bot) * (right-left) - i-complementcount))))/i)

            usescap = np.unique(np.concatenate(lo_usescap, axis=0).astype(np.intp))
            dsign = np.ones(self._cuts_w_float.shape)
            max_mask = self._cuts_w_float == self._wmax
            maxmin_mask = (self._cuts_w_float == self._wmin) | max_mask
            
            isin_tmp = np.isin(np.arange(nx*ny), 
                               np.concatenate([gridnodes, usescap]))

            dset = np.nonzero(maxmin_mask & isin_tmp)[0]
            dslackset = np.nonzero(~maxmin_mask & isin_tmp)[0]
            dsign[max_mask & isin_tmp] = -1.

            bigM = kappa_rho + 2

            # lhs: first term is the amount of jumps created if a given amount of capacity is spent (once if we can apply it only to delta and once if we can apply it on d), second term is the offset to tackle changes larger than a given integer (e.g change is 2.5 everywhere, then then capoffset is the size of the component (only parts with w[i]==takenval) times the integer 2)
            # rhs: first term are the jumps (factor before is due to the definition of the zeta), second and third term are the big M terms which ensure that no integer point is cut off if less capacity is spend on nodes in usescap
            model.cbCut(
                grb.quicksum( \
                    kappa_rho * self._cuts_dslack[i] \
                    for i in gridnodes \
                    if self._cuts_w_float[i] == takenval and i in dslackset) \
                + grb.quicksum( \
                    kappa_rho * dsign[i]*self._cuts_d[i] \
                    for i in gridnodes \
                    if self._cuts_w_float[i] == takenval and i in dset) \
                - kappa_rho* capoffset \
                <= grb.quicksum((1.0/zetafactor[key])* self._cuts_zeta_var_dict[key] for key in mykeys) \
                + bigM * (Delta-remcap) \
                - bigM *  grb.quicksum( self._cuts_dslack[i] for i in usescap if i in dslackset) \
                - bigM *  grb.quicksum( dsign[i]* self._cuts_d[i] for i in usescap if i in dset)
            )
            self._cuts_box_applied_ctr += 1
                

    def incb_tvh_lazyconstraints(self, model, where):
        """@brief TODO: describe function.

        @param self TODO.
        @param model TODO.
        @param where TODO.
        @return TODO.
        """
        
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
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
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
        """@brief TODO: describe function.

        @param self TODO.
        @param n TODO.
        @param k TODO.
        @param reg_offset TODO.
        @return TODO.
        """
        
        path = Path.cwd() / self._dir_prefix / "grb_trs"
        path.mkdir(parents=True, exist_ok=True)

        self.set_zero()

        self._ilp.setParam('OutputFlag', 0)
        self._ilp.setParam('LogToConsole', 0)
        self._ilp.setParam('OutputFlag', 1)
        self._ilp.setParam('LogToConsole', 0)
        self._ilp.setParam('MIPGap', self.MIP_GAP)
        self._ilp.setParam('LogFile', str(path / str("%04u_%02u.log" % (n, k))))
        self._ilp.setParam('PreCrush', 1)
        
        self._tvh_ctr = 0
        self._reg_offset = reg_offset
        
        if self._cuts:
            self._cuts_full_applied_ctr = 0
            self._cuts_box_applied_ctr = 0
            self._cuts_full_call_ctr = 0
            self._cuts_box_call_ctr = 0
        if self._tvh is not None:
            if self._tvh_lazy:
                self.start_time = time.time()
                self._ilp.Params.LazyConstraints = 1
                self._ilp.optimize(self.tvh_lazy_cb)
                self.end_time = time.time()
            else:
                self.start_time = time.time()
                gap = np.inf
                Mdivphi = None
                tvh_ctr_ = 0
                while gap > self.TVH_VIOLATION_TOL:
                    if Mdivphi is not None:
                        self._ilp.addConstr(
                            Mdivphi[self._dof_indices] @ self._d \
                            <= self._V_int - Mdivphi @ self._w_vec
                        )
                    self._ilp.optimize(self.tvh_outer_cb)
                    wtrial_vec = np.rint(self._w_vec)
                    wtrial_vec[self._dof_indices] += self._d.x
                    T_ = self._V_int.x + self._V_bnd.x

                    tvh_, Mdivphi = self._tvh.eval_tvh(wtrial_vec, self._bnd)                    
                    self._logger.info(
                        "%04u,%02u:no phi = %4d" % (n, k, tvh_ctr_)
                    )
                    self._logger.info(
                        "%04u,%02u:TV/c   =  %.2e" % (n, k, T_)
                    )                
                    self._logger.info(
                        "%04u,%02u:TVh    =  %.2e" % (n, k, tvh_)
                    )                        
                    gap = tvh_ - T_
                    if T_ > 0:
                        gap /= T_
                    tvh_ctr_ += 1

                    if time.time() - self.start_time >= self.ET_MIN_TIME \
                        and gap > self.TVH_VIOLATION_TOL \
                        and self._early_termination:
                        pred_bst = -(self._c_vec @ (wtrial_vec - self._w_vec) + tvh_ - self._reg_offset)
                        pred_bnd = -(self._ilp.ObjBound - self._reg_offset)
                        if pred_bst < 0:
                            self._logger.info("Delta large: %.4e >= 0.5 * %.4e ?" 
                                            % (pred_bst, pred_bnd))
                        if self._Delta > self.ET_DELTA_THRESHOLD:
                            if (pred_bst >= 0.5*pred_bnd and pred_bnd > self.ET_EPS_NUM) \
                                or (time.time() - self.start_time >= self.ET_MAX_TIME_FOR_LARGE_DELTA \
                                    and pred_bst > self.ET_EPS_NUM):
                                break
                        elif pred_bst >= 0.5*pred_bnd and pred_bnd > self.ET_EPS_NUM:
                            break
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
        """@brief TODO: describe function.

        @param self TODO.
        @param select_crit TODO.
        @return TODO.
        """
        
        if select_crit == "dof":
            return len(self._dof_indices)
        elif select_crit == "uniform":
            return 1

