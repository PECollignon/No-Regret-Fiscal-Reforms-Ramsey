# Optimal Fiscal Policy with Persistent Shocks

This repository contains Python code to solve and simulate a macroeconomic model of optimal fiscal policy with persistent shocks to the usefulness of public spending.
The model features capital accumulation, government spending, labor, and debt dynamics, and compares No Regret versus Contingent fiscal plans.

The code performs two main tasks:
- Solve dynamic programming problems via value function iteration (Bellman loops) under different policy regimes.
- Simulate and plot trajectories of key macro variables and tax instruments along specified shock paths.

### Repository structure

- A_main.py  
  High-level driver script.  
  - Builds grids for capital (K), macro state (A), consumption (C), labor (L), government spending (G), and the variable (A_Change_Toward_Low).  
  - Calls load_or_create_initial_solutions to load or initialize value and policy functions for:
    - ContingentOrNoRegret = "No Regret" or "Contingent"
  - Runs Bellman_loops to update policies and values.  
  - Plots:
    - Solution objects (plot_graphs_of_solutions) i.e. value functions and optimal decisions
    - Simulated trajectories (plot_trajectories) for a given shock sequence.
  - Computes and prints consumption-equivalent gains of each regime relative to the deterministic steady state.

- B_functions.py  
  Core model functions (production, utility, transition of the macro state, interpolation, etc.).

- C_econparameters.py  
  Calibration and economic parameters.  
  - Preferences: beta, sigma, psi, xi.  
  - Technology: alpha, delta.  
  - Steady-state targets: RatioKY_SS, ShareGovSpending_SS, RatioDebtGDP_SS.  
  - Shock process: AverageTimeLow, AverageTimeHigh, coefficient_of_variation_of_the_shocks.  
  - Computes steady state objects (K_SS, C_SS, G_SS, A_SS, B_SS, V_SS, tax rates, shock probabilities, and shock realizations).

- D_load_or_create_initial_solutions.py  
  Either load previously saved value/policy function arrays from *.npy files or create initial guesses on the grids.

- E_update_functions.py  
  Bellman iteration code.  
  - update_policies_and_values (Numba JIT-compiled, parallelized) performs one step of value and policy updating on the grid.  
  - Bellman_loops coordinates iterations, checks for policy convergence, and saves final solutions in:
    - No Regret Solutions/
    - Contingent Solutions/

- F_plot_solutions.py  
  Functions to plot value functions and policy rules across grids.

- G_plot_trajectories.py  
  Functions to compute and plot time paths of:
  - K, A, C, L, G, A_Change_Toward_Low, Value_of_debt  tax rates.

### Installation

This project uses Python 3 (tested with CPython 3.13 via __pycache__ files) and relies on scientific libraries such as NumPy, SciPy, Numba, and Matplotlib.

