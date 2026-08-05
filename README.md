# ioc-tv-2d-benchmarks
Benchmark problems and the algorithms SLIP, Patch-SLIP, and Randomized-Patch-
SLIP algorithms for integer optimal control in 2D with TV-regularization from 

[1] Baraldi, Manns, Moesezahl, and Severitt. "Randomization and performance
improvement for integer optimal control with total variation regularization."
(2026)

# Requirements / working configuration

**Software**

* python 3.12
* Gurobi 11.0.0 with gurobipy
* dolfinx 0.9

**Python packages**

* pybind11
* imageio
* importlib-resources
* numpy <= 2.4

# Installation with Conda 

```
conda create -n ioc-tv
conda activate ioc-tv

conda install numpy=2.4
conda install -c conda-forge python=3.12 fenics-dolfinx=0.9.0
pip install -e .

python -m pip install gurobipy==11.0.0
```

# Bash commands to run experiments for section 4 in [1]

## Test configuration 1

```
for name in ad choupi exact helmholtz; do
    python -m experiments.run_slip "$name" 1 1 1 1 0 0.01 0 20
    python -m experiments.run_slip "$name" 1 1 1 0 0 0.01 0 20
    python -m experiments.run_slip "$name" 1 1 0 1 0 0.01 0 20
    python -m experiments.run_slip "$name" 1 1 0 0 0 0.01 0 20
    python -m experiments.run_slip "$name" 1 0 1 1 0 0.01 0 20
    python -m experiments.run_slip "$name" 1 0 1 0 0 0.01 0 20
    python -m experiments.run_slip "$name" 1 0 0 1 0 0.01 0 20
    python -m experiments.run_slip "$name" 1 0 0 0 0 0.01 0 20
done
```


## Test configuration 2

```
for gs in 0 1; do
    for name in ad choupi exact helmholtz; do
        python -m experiments.run_slip "$name" 1 1 1 1 1 0.01 0 1000
        python -m experiments.run_slip "$name" 1 1 1 1 0 0.01 0 1000
        python -m experiments.run_slip "$name" 1 1 0 1 1 0.01 0 1000
        python -m experiments.run_slip "$name" 1 1 0 1 0 0.01 0 1000
        python -m experiments.run_slip "$name" 1 0 1 1 1 0.01 0 1000
        python -m experiments.run_slip "$name" 1 0 1 1 0 0.01 0 1000
        python -m experiments.run_slip "$name" 1 0 0 1 1 0.01 0 1000
        python -m experiments.run_slip "$name" 1 0 0 1 0 0.01 0 1000
    done
done
```


# Bash commands to run the additional experiments for section 5 in [1]

```
for gs in 0 1; do
    for name in ad choupi helmholtz; do
        python -m experiments.run_patchslip_rectangles "$name" 1 4 0.1 0.1 "$gs" 1 1 1 1 1 0.01 0 1000
        python -m experiments.run_patchslip_rectangles "$name" 2 2 0.1 0.1 "$gs" 1 1 1 1 1 0.01 0 1000
        python -m experiments.run_patchslip_rectangles "$name" 3 3 0.1 0.1 "$gs" 1 1 1 1 1 0.01 0 1000
        python -m experiments.run_patchslip_rectangles "$name" 4 1 0.1 0.1 "$gs" 1 1 1 1 1 0.01 0 1000
        python -m experiments.run_patchslip_rectangles "$name" 4 4 0.1 0.1 "$gs" 1 1 1 1 1 0.01 0 1000
    done
    python -m experiments.run_patchslip_rectangles exact 1 4 0.2 0.2 "$gs" 1 1 1 1 0 0.01 0 1000
    python -m experiments.run_patchslip_rectangles exact 2 2 0.2 0.2 "$gs" 1 1 1 1 0 0.01 0 1000
    python -m experiments.run_patchslip_rectangles exact 3 3 0.2 0.2 "$gs" 1 1 1 1 0 0.01 0 1000
    python -m experiments.run_patchslip_rectangles exact 4 1 0.2 0.2 "$gs" 1 1 1 1 0 0.01 0 1000
    python -m experiments.run_patchslip_rectangles exact 4 4 0.2 0.2 "$gs" 1 1 1 1 0 0.01 0 1000
done
```


# Bash code to run the additional  experiments for section 6 in [1]

```
python -m experiments.run_randomizedpatchslip_rectangles ad 1 4 0.1 0.1 1 1 1 1 1 0.01 0 1000
python -m experiments.run_randomizedpatchslip_rectangles exact 3 3 0.2 0.2 1 1 1 1 0 0.01 0 1000
python -m experiments.run_randomizedpatchslip_rectangles choupi 4 1 0.1 0.1 1 1 1 1 1 0.01 0 1000
python -m experiments.run_randomizedpatchslip_rectangles helmholtz 4 1 0.1 0.1 1 1 1 1 1 0.01 0 1000
```
