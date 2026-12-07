# ioc-tv-2d-benchmarks
Benchmark problems and the algorithms SLIP, Patch-SLIP, and Randomized-Patch-
SLIP algorithms for integer optimal control in 2D with TV-regularization from 

[1] Baraldi, Manns, Moesezahl, and Severitt. "Randomization and performance
improvement for integer optimal control with total variation regularization."
[arxiv Preprint 2608.10624](http://arxiv.org/abs/2608.10624) (under review) (2026)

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


# Licensing of 3rd party content

This repository contains the grayscale test image **Choupi** in resolution 4096x4096 in the subdirectory src/choupi, which shows the cat Choupi and was shot by Annika Schiemann. It has first been used in the article [1] below. The image is licensed under a [Creative Commons Attribution 4.0 International License][cc-by].

[![CC BY 4.0][cc-by-sh]][cc-by]

[![CC BY 4.0][cc-by-img]][cc-by]

[cc-by]: http://creativecommons.org/licenses/by/4.0/
[cc-by-img]: https://i.creativecommons.org/l/by/4.0/88x31.png
[cc-by-sh]: https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg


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
