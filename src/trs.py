import logging
import numpy as np
import gurobipy as grb
import time
from pathlib import Path
import calc_weights
import math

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
            tvh_lazy=True,
            bnd=False,            
            cuts=False,
            early_termination=False,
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
        self._tvh_lazy = tvh_lazy
        self._bnd = bnd
        self._cuts = cuts
        self._early_termination = early_termination
        self._dir_prefix = dir_prefix
        self._dof_indices = np.arange(w_vec.size, dtype=np.intp) \
            if dof_indices is None else dof_indices
        self._compute_rounded_initialization = True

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
            # The following assumes an underlying uniform, rectangular grid
            # provided by tve. self._cuts = True is only compatible with
            # rectangular patches so far.
            
            assert np.isclose(
                self._Delta * self._vol_scal, 
                np.rint(self._Delta * self._vol_scal)
            )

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
            
            bnd_rect_dofs = np.where(bnd_rect_mask)[0]
            bnd_rect_ctrs = self._tve._dof2ctr[bnd_rect_dofs, :]
            bnd_rect_dofidx22didx = \
                ny * np.rint((bnd_rect_ctrs[:, 0] - xmin) / hx) \
                + np.rint((bnd_rect_ctrs[:, 1] - ymin) / hy)
            
            bnd_rect_2didx2dofidx = np.argsort(bnd_rect_dofidx22didx)
            bnd_rect_2didx2dof = bnd_rect_dofs[bnd_rect_2didx2dofidx]
            
            assert (
                bnd_rect_2didx2dof == self._dof_indices[bnd_rect_2didx2dofidx]
            ).all()

            
            myzetadic={}
            zetafactor={}
            index = self._tve._ido_csr[:, self._dof_indices].nonzero()
            coord = 0
            csrmatrix = self._tve._ido_csr[:, self._dof_indices]
            for i in range(csrmatrix.shape[0]):
                counter = 0
                while coord< len(index[0]) and index[0][coord] <= i:
                    coord +=1
                    counter +=1
                if (counter ==2):
                    entry1= index[1][coord-2]
                    entry2 = index[1][coord-1] 
                    val1 = bnd_rect_dofidx22didx[entry1]
                    val2 = bnd_rect_dofidx22didx[entry2]
                    if val1< val2:
                        myzetadic[(val1,val2)] = self._tv_int_slack[i]
                        zetafactor[(val1,val2)] = abs(csrmatrix.data[coord-2])
                    else:
                        myzetadic[(val2,val1)] = self._tv_int_slack[i]
                        zetafactor[(val2,val1)] = abs(csrmatrix.data[coord-2])
           
            self._cuts_myzetadic = myzetadic
            self._cuts_zetafactor = zetafactor

            self._cuts_w = self._w_vec[bnd_rect_2didx2dof]
            self._cuts_2didx2dofidx = bnd_rect_2didx2dofidx
            self._cuts_nx = nx
            self._cuts_ny = ny
            self._ctr_fccb_cuts_applied = 0
            self._ctr_bbcb_cuts_applied = 0
            self._ctr_fccb_calls = 0
            self._ctr_bbcb_calls = 0

                            
    def update_radius(self, Delta):
        self._Delta = Delta
        self._ilp.addConstr(
            self._vol_scal * self._vol_vec[self._dof_indices] @ self._d_slack 
            <= self._vol_scal * self._Delta
        )
    
    def incb_early_termination_handler(self, model, where):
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
        if self._cuts:
            self.incb_fullyconnected_cuttingplanes(model, where)
            self.incb_boxcuttingplanes(model, where)
        if self._early_termination:
            self.incb_early_termination_handler(model, where)

    def tvh_outer_cb(self, model, where):
        if self._cuts:
            self.incb_fullyconnected_cuttingplanes(model, where)
            self.incb_boxcuttingplanes(model, where)

    def tvh_lazy_cb(self, model, where):
        if self._cuts:
            self.incb_fullyconnected_cuttingplanes(model, where)
            self.incb_boxcuttingplanes(model, where)
        self.incb_tvh_lazyconstraints(model, where)
        if self._early_termination:
            self.incb_early_termination_handler(model, where)

    def incb_fullyconnected_cuttingplanes(self, model, where):
        if where == grb.GRB.Callback.MIPNODE \
                and model.cbGet(grb.GRB.Callback.MIPNODE_STATUS) == grb.GRB.OPTIMAL:
            self._ctr_fccb_calls += 1

        if where == grb.GRB.Callback.MIPNODE \
                and model.cbGet(grb.GRB.Callback.MIPNODE_STATUS) == grb.GRB.OPTIMAL \
                and self._ctr_fccb_cuts_applied < self.FCCB_MAX_CUTS_APPLIED \
                and self._ctr_fccb_calls % (10+5*self._ctr_fccb_cuts_applied) == 1 \
                and self._ctr_fccb_calls < self.FCCB_MAX_CALLS:
            nx = self._cuts_nx
            ny = self._cuts_ny
            w = self._cuts_w

            zetafactor = self._cuts_zetafactor
            Delta_scaled = np.rint(self._Delta * self._vol_scal).astype(np.int32)
            myzetadic = self._cuts_myzetadic
                       
            # get LP relaxation
            drel = model.cbGetNodeRel(self._d)[self._cuts_2didx2dofidx]            

            w_values = np.arange(self._wmin, self._wmax + 1).astype(np.int32)

            remaining_capacity = Delta_scaled
            usescap = [] # nodes outside of frac component using maximally possible capacity (if not to bound then capacity is assumed to be used inside frac component)

            allmask = np.full_like(drel, False, np.bool)

            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! #
            # Q 4 Marvin
            # Shouldn't the line below read
            # maxdist = np.maximum(w - self._wmin, self._wmax - w)
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! #
            maxdist = np.maximum(w, self._wmax - w)
            for j in np.arange(self._wmin, self._wmax + 1):
                mask_j = np.isclose(w + drel, j)
                mask = mask_j & np.isclose(np.abs(drel), maxdist)
                usescap.extend(np.where(mask)[0].tolist())
                remaining_capacity -= np.linalg.norm(drel[mask], 1)
                allmask |= mask_j
            allmask = ~allmask

            # nodes in fractional component
            nodes = np.where(allmask)[0].astype(np.int32)

            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! #
            # Q 4 Marvin
            # where is connectedness of the component ever checked or ensured or
            # used. It doesn't necessarily hold after the first cut has been
            # added, right?
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! #
            # determine which previous entry we choose, only work on the largest connected component of this value         
            max_w_value_idx = np.argmax([np.sum(w[nodes] == wj) for wj in w_values])
            max_w_value = w_values[max_w_value_idx]
            max_w_value_nodes = nodes[w[nodes] == max_w_value]
           


            # it may be the case that the capacity is larger than the whole
            # fractional component, but we might have capacity consumption of
            # more than 1 now. To use a linear underestimation we offset it 
            # such that setting all nodes to the same integer value which still
            # adheres to the capacity constraint has a value of 0 for the cut.
            adjusted_remaining_capacity = remaining_capacity
            while max_w_value_nodes.size > 0 and max_w_value_nodes.size < adjusted_remaining_capacity:
                adjusted_remaining_capacity -= max_w_value_nodes.size

            capacity_offset = remaining_capacity - adjusted_remaining_capacity

            # we only want to add a cut if the capacity is not to small or large compared to the component
            if 0.1 * max_w_value_nodes.size < adjusted_remaining_capacity \
                and adjusted_remaining_capacity < 0.9*max_w_value_nodes.size:
                addcost = calc_weights.calc_weights(
                    max_w_value_nodes.size,
                    max_w_value_nodes.tolist(),
                    ny,
                    ny*nx,
                    adjusted_remaining_capacity,
                    Delta_scaled
                )
                newset = set()
                for key in addcost.keys():     
                    if key[0]>-1:
                        newset.add(key[0])
                        newset.add(key[1])
               
                capacity_offset = 0
                adjusted_remaining_capacity = remaining_capacity

                while len(newset) > 0 and len(newset) < adjusted_remaining_capacity:
                    adjusted_remaining_capacity -= len(newset)
                    capacity_offset += len(newset)
                
                if 0.1*len(newset)< adjusted_remaining_capacity and adjusted_remaining_capacity<0.9*len(newset):
                    a1 = max(0,adjusted_remaining_capacity * (len(newset)-adjusted_remaining_capacity))
                    ell = min(len(newset), Delta_scaled - capacity_offset)
                    factor = a1/adjusted_remaining_capacity
                    if ell-adjusted_remaining_capacity>0:
                        a2 = max(0, ell *(len(newset)-ell))
                        factor2 = (a1-a2)/(ell-adjusted_remaining_capacity) + factor
                    else:
                        factor2=0
                    
                    dset = set()
                    dslackset = set()
                    dsign = [1 for i in range(len(w))]
                    for i in newset:
                        if w[i] == self._wmin or w[i] == self._wmax:
                            dset.add(i)
                            if w[i] == self._wmax:
                                dsign[i] = -1
                        else:
                            dslackset.add(i)
                    for i in usescap:
                        if w[i] == self._wmin or w[i] == self._wmax:
                            dset.add(i)
                            if w[i] == self._wmax:
                                dsign[i] = -1
                        else:
                            dslackset.add(i)


                    # lhs: first term is the amount of jumps created if a given amount of capacity is spent  (once if we can apply it only to delta and once if we can apply it on d), second term is the offset to tackle changes larger than a given integer (e.g change is 2.5 everywhere, then then capoffset is the size of the component (only parts with w[i]==takenval) times the integer 2)
                    # rhs: first term are the jumps (factor before is due to the definition of the zeta and the weights from the shortest paths (weights double thats why 0.5 factor)), second and third term are the big M terms which ensure that no integer point is cut off if less capacity is spend on nodes in usescap
                    model.cbCut(
                        grb.quicksum(factor * self._d_slack[self._cuts_2didx2dofidx[i]] for i in newset if i in dslackset)
                        + grb.quicksum(factor * dsign[i] * self._d[self._cuts_2didx2dofidx[i]] for i in newset if i in dset)
                        - factor * capacity_offset 
                        <= grb.quicksum(0.5* addcost[key] *(1.0/zetafactor[key])* myzetadic[key] for key in addcost.keys() if key[0]>-1) 
                        - grb.quicksum(factor2 * self._d_slack[self._cuts_2didx2dofidx[i]] for i in usescap if i in dslackset) 
                        - grb.quicksum(factor2 * dsign[i] * self._d[self._cuts_2didx2dofidx[i]] for i in usescap if i in dset) 
                        + factor2*(Delta_scaled - remaining_capacity))
                    self._ctr_fccb_cuts_applied+=1
   
        
    def incb_boxcuttingplanes(self, model, where):
        if where == grb.GRB.Callback.MIPNODE \
                and model.cbGet(grb.GRB.Callback.MIPNODE_STATUS) == grb.GRB.OPTIMAL:
            self._ctr_bbcb_calls += 1

        if where == grb.GRB.Callback.MIPNODE \
                and model.cbGet(grb.GRB.Callback.MIPNODE_STATUS) == grb.GRB.OPTIMAL \
                and self._ctr_bbcb_cuts_applied < self.BBCB_MAX_CUTS_APPLIED \
                and self._ctr_bbcb_calls % (10+5*self._ctr_bbcb_cuts_applied) == 1 \
                and self._ctr_bbcb_calls < self.BBCB_MAX_CALLS:
            nx = self._cuts_nx
            ny = self._cuts_ny
            w = self._cuts_w

            zetafactor = self._cuts_zetafactor
            Delta_scaled = np.rint(self._Delta * self._vol_scal).astype(np.int32)
            myzetadic = self._cuts_myzetadic
            
            myd = np.array([model.cbGetNodeRel(self._d[self._cuts_2didx2dofidx[i]]) for i in range(ny*nx)])
            nodes = []

            remcap = Delta_scaled
            usescap = []
            wjnodes = [[] for i in np.arange(self._wmax - self._wmin + 1)]
            for i in range(ny*nx):
                conti =True
                for j in np.arange(self._wmin, self._wmax + 1):
                    if np.isclose(w[i] + myd[i], j):
                        conti = False
                        maxdist = max(w[i], self._wmax - w[i])
                if conti:
                    nodes.append(i)
                    wjnodes[np.int32(w[i])].append(i)
            left=ny
            right=0
            bot=nx
            top=0
            for i in nodes:
                left = min(left, i %ny)
                right = max(right, i%ny)
                top= max(top, math.floor(i/ny))
                bot = min(bot, math.floor(i/ny))

            #idea: Nodes with a different previous value always take the ideal value to minimize the number of jumps
            gridnodes=[]
            top=top+1
            right=right+1
            counterlist = [0 for i in np.arange(self._wmax - self._wmin + 1)]
            for i in range(bot,top):
                for j in range(left,right):
                    gridnodes.append(i*ny+j)
                    for k in np.arange(self._wmin, self._wmax + 1):
                        if w[i*ny+j] == k:
                            counterlist[np.int32(k - self._wmin)] +=1

            if len(nodes) > 0.25*len(gridnodes) \
                and len(nodes) > 1: # if fractional component is too small compared to grid, do not add cut
                complementcount=len(gridnodes)
                for k in np.arange(self._wmin, self._wmax + 1):
                    if complementcount> len(gridnodes) - counterlist[np.int32(k - self._wmin)]:
                        complementcount = len(gridnodes) - counterlist[np.int32(k - self._wmin)]
                        takenval = k

                #remove capacity spend outside fractional component from remcap if x[i] has minimal or maximal control value
                for i in range(ny*nx):
                    if i not in gridnodes:
                        maxdist = max(w[i] - self._wmin, self._wmax - w[i])
                        if round(abs(myd[i]) -maxdist) == 0:
                            usescap.append(i)
                            remcap-= round(abs(myd[i]))
                
                capoffset = 0
                actualcap = remcap
                while actualcap > len(gridnodes) - complementcount:
                    actualcap = actualcap - (len(gridnodes) -complementcount)
                    capoffset+= len(gridnodes) - complementcount
                

                mykeys=[]
                for i in range(bot,top):
                    for j in range(left,right-1):
                        mykeys.append( (j+ny*i, j+ny*i+1) )
                for i in range(bot,top-1):
                    for j in range(left,right):
                        mykeys.append( (j+ny*i, j+ny*i+ny))
                
                
        
                lowerdel = math.floor(math.sqrt(actualcap))*math.floor(math.sqrt(actualcap)) #starting K
        
                
                factor = min(top-bot,right-left, (math.ceil(math.sqrt(lowerdel)) + round(math.sqrt(lowerdel))), 2*(math.sqrt(max(0, (top-bot) * (right-left) - lowerdel-complementcount))))/lowerdel
                for i in range(lowerdel+1, actualcap+1):
                    factor = min(factor, min(top-bot,right-left, (math.ceil(math.sqrt(i)) + round(math.sqrt(i))), 2*(math.sqrt(max(0, (top-bot) * (right-left) - i-complementcount))))/i)


                #better to use d instead of delta but only possible if wmin or wmax previously
                dset = set()
                dslackset = set()
                dsign = [1 for i in range(len(w))]
                for i in gridnodes:
                    if w[i] == self._wmin or w[i] == self._wmax:
                        dset.add(i)
                        if w[i] == self._wmax:
                            dsign[i] = -1
                    else:
                        dslackset.add(i)
                for i in usescap:
                    if w[i] == self._wmin or w[i] == self._wmax:
                        dset.add(i)
                        if w[i] == self._wmax:
                            dsign[i] = -1
                    else:
                        dslackset.add(i)




                # lhs: first term is the amount of jumps created if a given amount of capacity is spent (once if we can apply it only to delta and once if we can apply it on d), second term is the offset to tackle changes larger than a given integer (e.g change is 2.5 everywhere, then then capoffset is the size of the component (only parts with w[i]==takenval) times the integer 2)
                # rhs: first term are the jumps (factor before is due to the definition of the zeta), second and third term are the big M terms which ensure that no integer point is cut off if less capacity is spend on nodes in usescap
                model.cbCut(
                    grb.quicksum(factor * self._d_slack[self._cuts_2didx2dofidx[i]] for i in gridnodes if w[i] == takenval and i in dslackset) 
                    + grb.quicksum(factor * dsign[i] * self._d[self._cuts_2didx2dofidx[i]] for i in gridnodes if w[i] == takenval and i in dset) 
                    - factor* capoffset 
                    <= grb.quicksum((1.0/zetafactor[key]) * myzetadic[key] for key in mykeys)
                    + (factor+2) * (Delta_scaled - remcap) 
                    - (factor+2) * grb.quicksum(self._d_slack[self._cuts_2didx2dofidx[i]] for i in usescap if i in dslackset) 
                    - (factor+2) * grb.quicksum(dsign[i] * self._d[self._cuts_2didx2dofidx[i]] for i in usescap if i in dset))
                self._ctr_bbcb_cuts_applied += 1
                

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
        self._ilp.setParam('MIPGap', self.MIP_GAP)
        self._ilp.setParam('LogFile', str(path / str("%04u_%02u.log" % (n, k))))
        self._ilp.setParam('PreCrush', 1)
        
        self._tvh_ctr = 0
        self._reg_offset = reg_offset
        
        if self._cuts:
            self._ctr_fccb_cuts_applied = 0
            self._ctr_bbcb_cuts_applied = 0
            self._ctr_bbcb_calls = 0
            self._ctr_fccb_calls = 0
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
        if select_crit == "dof":
            return len(self._dof_indices)
        elif select_crit == "uniform":
            return 1
        
#TODO: scaling
#TODO: add cuts
#TODO: add primal heuristic
#TODO: pass tv and tvh through opt?

