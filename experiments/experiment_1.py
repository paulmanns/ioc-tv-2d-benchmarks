"""@brief TODO: module documentation.

"""

import sys, argparse 
import pandas as pd
import numpy as np
import src.slip as slip
import src.patch_slip as pslip
import src.randpatch_slip as rpslip
import tests.run_choupi as rc
import tests.run_choupi_patches as rcp
import tests.run_ad as ra
import tests.run_ad_patches as rap

def main(args):
    """@brief TODO: describe function.

    @param args TODO.
    @return TODO.
    """
    
    print("Running Experiment 1\n") #print here or add to logger?
    print("Problem size: 128,32 x 128,32        Algorithm: ", args['algorithm'],"           Example: ", args['example']) 
    print(f"Options: Cutting planes {args['cuttingplanes']} | Lazy Constraint {args['lazyconstraint']} | Branching {args['branching']} | Domain Decomp {args['domaindecomp']} | Heuristic Update {args['heuristic']} | Termination {args['early_term']} \n")
    
    if args['example']=='ad'       and args['algorithm']=='slip':
        prob = ra.run_ad
    elif args['example']=='ad'     and args['algorithm']=='pslip' and args['domaindecomp']=='normal':
        prob = rap.run_ad_patches
    elif args['example']=='ad'     and args['algorithm']=='pslip' and args['domaindecomp']=='relax':
        prob = rap.run_ad_patches_lprelax #to implement? 
    elif args['example']=='choupi' and args['algorithm']=='slip':
        prob = rc.run_choupi
    elif args['example']=='choupi' and args['algorithm']=='pslip' and args['domaindecomp']=='normal':
        prob = rcp.run_choupi_patches
    elif args['example']=='choupi' and args['algorithm']=='pslip' and args['domaindecomp']=='relax':
        prob = rcp.run_choupi_patches_lprelax
    else:
        print('Option combination not recognized\n')

    if args['algorithm']=='pslip':
      prob(cuts_             = (args['cuttingplanes']=='True'), 
           npx               = int(args['nx']),
           npy               = int(args['ny']),
           use_heuristic_ini = (args['heuristic']=='True'),
           )
    elif args['algorithm']=='slip':
      prob(cuts_             = (args['cuttingplanes']=='True'), 
           use_heuristic_ini = (args['heuristic']=='True'),
           ) 

    #to implement? 
    #lazy constraint handling option - b
    #branching rules option - c
    #early termination option - f


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                                    prog='Experiment 1: Subproblem Solver',
                                    description='Tests various subproblem speedups/routines',
                                    usage='python -m experiments.experiments_1 [options]',
                                    )
    parser.add_argument('-cp', '--cuttingplanes',  default=False)
    parser.add_argument('-lc', '--lazyconstraint', default=False)
    parser.add_argument('-bc', '--branching',      default=False)
    parser.add_argument('-dd', '--domaindecomp',   default='normal')
    parser.add_argument('-nx', '--nx',             default=4)
    parser.add_argument('-ny', '--ny',             default=4)
    parser.add_argument('-he', '--heuristic',      default=False)
    parser.add_argument('-f', '--early-term',      default=False)
    parser.add_argument('-e', '--example',         default='ad')
    parser.add_argument('-alg','--algorithm',      default='slip')
    args = parser.parse_args()
    main(vars(args))
