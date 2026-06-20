# Parallel Disease Spread Simulation on a 2D Grid

This repository contains a parallel programming project for simulating disease spread on a two-dimensional grid. The simulation is based on SIR/SEIR-type state transitions, where each grid cell represents an individual that can be susceptible, infected, or recovered.

The project includes sequential validation and parallel implementations using:

- OpenMP with C++
- MPI using mpi4py in Python

## Project Overview

The disease spread evolves over time according to infection, recovery, and temporary immunity rules. The implementation was tested using different grid sizes, processor counts, and thread counts to evaluate strong and weak scaling performance.

## Main Features

- 2D grid-based disease spread simulation
- SIR/SEIR-style state transitions
- Sequential implementation for validation
- OpenMP parallelization in C++
- MPI parallelization using mpi4py in Python
- Strong scaling tests
- Weak scaling tests
- HPC job execution using PBS scripts

## Repository Structure

```text
report/       Project report
OpenMP_CPP/   C++ OpenMP implementation
MPI_Python/   Python MPI implementation using mpi4py
scripts/      PBS execution scripts
results/      Selected plots and simulation results
