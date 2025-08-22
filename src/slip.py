import logging
import numpy as np
from pathlib import Path

#import plotting

class SLIP:
    def __init__(
            self, 
            create_trs,
            f,
            df,
            fdf,
            reg,
            save_w,
            alpha,
            Delta_min,
            Delta_max,
            sigma=1e-4,
            Delta0_scal=2**-3,
            max_iter=2048,
            dir_prefix=".",
            log_level=logging.INFO
        ):

        self._create_subsolver = create_trs
        self._f = f
        self._df = df
        self._fdf = fdf
        self._reg = reg
        self._save_w = save_w
        self._alpha = alpha
        self._Delta_min = Delta_min
        self._Delta_max = Delta_max
        self._sigma = sigma
        self._Delta0_scal = Delta0_scal
        self._max_iter = max_iter
        self._dir_prefix = dir_prefix
        self._log_level = log_level
        self._setup_logging(dir_prefix, log_level)

    def _setup_logging(self, log_dir_prefix, log_level):
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("slip")
        self._log_file_handler = logging.FileHandler(
            str(path / "slip.log"), mode="a"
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

    def log_iteration(self, n, objn, ared, pred, Delta, accept=False,
                      fn=np.nan, aregn=np.nan, nrmdn=np.nan):
        if n % 10 == 0:
            self._logger.info("")
            extra = ""
            if not np.isnan(fn):
                extra = "             f"
            if not np.isnan(aregn):
                extra += "           aTV"
            if not np.isnan(nrmdn):
                extra += "           |d|"
            self._logger.info("    n            obj         ared         pred       Delta" + extra)
        with np.errstate(divide='ignore', invalid='ignore'):        
            if not np.isnan(fn):
                extra = "     %+.2e" % fn
            if not np.isnan(aregn):
                extra += "     %+.2e" % aregn         
            if not np.isnan(nrmdn):
                extra += "     %+.2e" % nrmdn         
            self._logger.info(("%s%4u   %+.5e   %+.3e   %+.3e   %+.2e" % (
                'A' if accept else ' ', 
                n, objn, ared, pred, Delta) + extra)
            )

    def optimize(self, w0_vec):
        self._save_w(w0_vec, "w_%04d" % 0)
        # plotting.plot_sqr_contour(
        #     self.opt.ud_vec, self.opt.bvp.CG1,
        #     self.opt.pt_bottom_left, self.opt.pt_top_right,
        #     self.opt.nx, self.opt.ny, 0., 1.,
        #     fn=str(path / str("ud.png"))
        # )
        wn_vec = w0_vec.copy()
        Delta0 = self._Delta0_scal * self._Delta_max
        Deltan = Delta0

        fn, gn_vec = self._fdf(wn_vec)
        regn  = self._reg(wn_vec)
        aregn = self._alpha * regn
        objn  = fn + aregn
        self.log_iteration(0, objn, 0., 0., -1., False, fn, aregn, 0.)
    
        subsolver = None
        for n in range(self._max_iter):
            if Deltan == Delta0 or subsolver is None:
                c_vec = gn_vec / self._alpha
                subsolver = self._create_subsolver(
                    c_vec=c_vec,
                    w_vec=wn_vec,
                    Delta=Deltan,
                    dir_prefix=self._dir_prefix,
                    log_level=self._log_level
                )
            else:
                subsolver.update_radius(Deltan)   
            k_ = np.rint(np.log(Delta0 / Deltan)/np.log(2.))
            negpredscal, dn_vec = subsolver.solve(n, k_, regn)
            pred = -negpredscal * self._alpha
            wtrial_vec = wn_vec + np.rint(dn_vec)
            ftrial = self._f(wtrial_vec)
            regtrial = self._reg(wtrial_vec)
            aregtrial = self._alpha * regtrial
            objtrial = ftrial + aregtrial

            ared = objn - objtrial
            nrmdn = np.linalg.norm(wtrial_vec - wn_vec, 1)
            if pred <= 0:
                self.log_iteration(n + 1, objn, ared, pred, Deltan,
                                   accept=False, fn=fn, aregn=aregn,
                                   nrmdn=nrmdn)
                self.logger.info("Predicted reduction is zero.")
                break
            if ared >= self._sigma * pred:
                wn_vec = wtrial_vec
                fn = ftrial
                regn = regtrial
                aregn = aregtrial
                objn = objtrial
                gn_vec = self._df(wn_vec)
                self.log_iteration(n + 1, objn, ared, pred, Deltan,
                                   accept=True, fn=fn, aregn=aregn,
                                   nrmdn=nrmdn)
                Deltan = Delta0
                self._save_w(wn_vec, "w_%04u" % (n + 1))
                # plotting.plot_sqr_contour(
                #     utrial_vec, self.opt.bvp.CG1,
                #     self.opt.pt_bottom_left, self.opt.pt_top_right,
                #     self.opt.nx, self.opt.ny, 0., 1.,
                #     fn=str(path / str("u_%04u.png" % (n + 1)))
                # )                
            else:
                self.log_iteration(n + 1, objn, ared, pred, Deltan,
                                   accept=False, fn=fn, aregn=aregn,
                                   nrmdn=nrmdn)
                Deltan /= 2.
                self._logger.debug('Reject step.')
            if Deltan < self._Delta_min:
                self._logger.info('Trust-region radius contracted.')
                break
        else:
            self._logger.info('Iteration limit reached.')
        return wn_vec
    
# TODO: add plotting functionality

import src.choupi.opt as opt
import src.choupi.create_trs as trs
from functools import partial

opt_ = opt.Opt()
cuts_ = False    

create_trs_ = partial(trs.choupi_create_trs, opt_=opt_, cuts_=cuts_)
slip_ = SLIP(
    create_trs_,
    opt_.f,
    opt_.df,
    opt_.fdf,
    opt_.reg,
    opt_.save_w,
    opt_.alpha_normalized,
    opt_.w_cell_volumes.min(),
    opt_.w_max_l1_difference
)

n_w = opt_._wd_normalized.size
slip_.optimize(np.zeros((n_w,)))
