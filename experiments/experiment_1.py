import sys, argparse 
import pandas as pd
import numpy as np
import src.slip as slip
import src.patch_slip as pslip
import src.randpatch_slip as rpslip
import tests.run_choupi as rc
import tests.run_ad as ra

def main(args):
    print("Running Experiment: ", args['type']) #print here or add to logger?
    print("Problem size: 128,32 x 128,32        Algorithm: ", args['algorithm'],"           Example: ", args['example']) 

    if args['example']=='ad' and args['algorithm']=='slip':
        prob = ra.run_ad
    if args['example']=='ad' and args['algorithm']=='pslip':
        prob = ra.run_ad_patches
    elif args['example']=='choupi' and args['algorithm']=='slip':
        prob = rc.run_choupi
    elif args['example']=='choupi' and args['algorithm']=='pslip':
        prob = rc.run_choupi_patches

    #do these return anything or we will look at logs?
    #hopefully logs are named differently
    #cutting planes - a
    if args['type']=='a':
        prob(cuts_=False)
        prob(cuts_=True)

    #lazy constraint handling - b
    elif args['type']=='b':
        print('lazy constraint: to fill in')

    #branching rules - c
    elif args['type']=='c':
        print('branching: to fill in')

    #different DD choices - d
    elif args['type']=='d':
        assert args['algorithm'] == 'pslip'
        prob(npx = 4, npy = 4)
        prob(npx = 5, npy = 5)
        prob(npx = 6, npy = 6)

    #heuristic init - e
    elif args['type']=='e':
        print('heuristic: to fill in')

    #early termination - f
    elif args['type']=='f':
        print('early term: to fill in'))

    else:
        print("Option not recognized.\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                                    prog='Experiment 1: Subproblem Solver',
                                    description='Tests various subproblem speedups/routines',
                                    usage='python experiment_1.py [options]',
                                    )
    parser.add_argument('-t', '--type', default='a')
    parser.add_argument('-e', '--example', default='exact')
    parser.add_argument('-alg','--algorithm', default='slip')
    args = parser.parse_args()
    main(vars(args))
