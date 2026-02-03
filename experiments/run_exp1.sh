#options
#cp  - cutting planes (True/False)
#lc  - lazy constraints (True/False)
#bc  - branching conditions (not complete?)
#dd  - domain decomposition (normal / relax)
#nx  - number of blocks in x (int)
#ny  - number of blocks in y (int)
#he  - heuristic update (True/False)
#f   - early termination
#e   - example (ad/choupi)
#alg - algorithm (slip/pslip/rpslip) Note: rslip not in yet
python -m experiments.experiment_1 -cp=False -lc=False -bc=False -dd=normal -nx=4 -ny=4 -he=False -f=False -e=ad -alg=slip
#python -m experiments.experiment_1 -cp=False -lc=False -bc=False -dd=normal -nx=4 -ny=4 -he=False -f=False -e=ad -alg=pslip
#python -m experiments.experiment_1 -cp=False -lc=False -bc=False -dd=relax -nx=7 -ny=7 -he=False -f=False -e=choupi -alg=pslip
