import numpy as np
import B_econparameters as p
import matplotlib.pyplot as plt
from C_functions import interp_bilinear
import C_functions as f

# Persistent figure and axes for plot_trajectories (reused across calls)
_trajectory_fig = None
_trajectory_axes = None



def compute_trajectories(
    K_initial,
    A_initial,
    Shock_trajectory,

    n_K_grid,
    n_A_grid,
    n_C_grid,
    n_L_grid,
    n_G_grid,
    n_A_Change_Toward_Low_grid,

    K_grid,
    A_grid,
    C_grid,
    L_grid,
    G_grid,
    A_Change_Toward_Low_grid,

    V_grid_L,
    best_i_C_L,
    best_i_L_L,
    best_i_G_L,
    best_i_A_Change_Toward_Low_L,

    V_grid_H,
    best_i_C_H,
    best_i_L_H,
    best_i_G_H,
    best_i_A_Change_Toward_Low_H

) -> None:

    T_max = len(Shock_trajectory)

    K_trajectory = np.zeros(T_max)
    A_trajectory = np.zeros(T_max)
    K_trajectory[0] = K_initial
    A_trajectory[0] = A_initial

    C_trajectory = np.zeros(T_max)
    L_trajectory = np.zeros(T_max)
    G_trajectory = np.zeros(T_max)
    A_Change_Toward_Low_trajectory = np.zeros(T_max)

    Value_of_debt_trajectory = np.zeros(T_max)
    tax_labor_trajectory = np.zeros(T_max)

    for t in range(T_max):
        if Shock_trajectory[t] == "Low":
            i_C_trajectory = float(interp_bilinear(K_trajectory[t], A_trajectory[t], K_grid, A_grid, best_i_C_L))
            i_L_trajectory = float(interp_bilinear(K_trajectory[t], A_trajectory[t], K_grid, A_grid, best_i_L_L))
            i_G_trajectory = float(interp_bilinear(K_trajectory[t], A_trajectory[t], K_grid, A_grid, best_i_G_L))
            i_A_Change_Toward_Low_trajectory = float(interp_bilinear(K_trajectory[t], A_trajectory[t], K_grid, A_grid, best_i_A_Change_Toward_Low_L))

        elif Shock_trajectory[t] == "High":
            i_C_trajectory = float(interp_bilinear(K_trajectory[t], A_trajectory[t], K_grid, A_grid, best_i_C_H))
            i_L_trajectory = float(interp_bilinear(K_trajectory[t], A_trajectory[t], K_grid, A_grid, best_i_L_H))
            i_G_trajectory = float(interp_bilinear(K_trajectory[t], A_trajectory[t], K_grid, A_grid, best_i_G_H))
            i_A_Change_Toward_Low_trajectory = float(interp_bilinear(K_trajectory[t], A_trajectory[t], K_grid, A_grid, best_i_A_Change_Toward_Low_H))

        i_C_trajectory_floor = int(max(0, np.floor(i_C_trajectory)))
        i_C_trajectory_ceil = min(i_C_trajectory_floor + 1, n_C_grid - 1)
   
        # print(t, i_C_trajectory_floor, i_C_trajectory_ceil)

        C_trajectory[t] = C_grid[i_C_trajectory_floor] * (i_C_trajectory_ceil - i_C_trajectory) + C_grid[i_C_trajectory_ceil] * (i_C_trajectory - i_C_trajectory_floor)

        i_L_trajectory_floor = int(max(0, np.floor(i_L_trajectory)))
        i_L_trajectory_ceil = min(i_L_trajectory_floor + 1, n_L_grid - 1)
        L_trajectory[t] = L_grid[i_L_trajectory_floor] * (i_L_trajectory_ceil - i_L_trajectory) + L_grid[i_L_trajectory_ceil] * (i_L_trajectory - i_L_trajectory_floor)

        i_G_trajectory_floor = int(max(0, np.floor(i_G_trajectory)))
        i_G_trajectory_ceil = min(i_G_trajectory_floor + 1, n_G_grid - 1)
        G_trajectory[t] = G_grid[i_G_trajectory_floor] * (i_G_trajectory_ceil - i_G_trajectory) + G_grid[i_G_trajectory_ceil] * (i_G_trajectory - i_G_trajectory_floor)

        i_A_Change_Toward_Low_trajectory_floor = int(max(0, np.floor(i_A_Change_Toward_Low_trajectory)))
        i_A_Change_Toward_Low_trajectory_ceil = min(i_A_Change_Toward_Low_trajectory_floor + 1, n_A_Change_Toward_Low_grid - 1)
        A_Change_Toward_Low_trajectory[t] = A_Change_Toward_Low_grid[i_A_Change_Toward_Low_trajectory_floor]*(i_A_Change_Toward_Low_trajectory_ceil - i_A_Change_Toward_Low_trajectory) \
            + A_Change_Toward_Low_grid[i_A_Change_Toward_Low_trajectory_ceil]*(i_A_Change_Toward_Low_trajectory - i_A_Change_Toward_Low_trajectory_floor)
        
        tax_labor_trajectory[t] = f.tax_rate_labour_income(K_trajectory[t], C_trajectory[t], L_trajectory[t], p.alpha, p.sigma, p.kappa, p.psi)
        Value_of_debt_trajectory[t] = f.Value_of_debt(A_trajectory[t], K_trajectory[t], C_trajectory[t], L_trajectory[t], p.sigma, p.alpha, p.delta)

        if t < T_max-1:
            K_trajectory[t+1] = f.production(K_trajectory[t], L_trajectory[t], p.alpha, p.delta) - C_trajectory[t] - G_trajectory[t]

            if Shock_trajectory[t] == "Low" and Shock_trajectory[t+1] == "Low":
                A_trajectory[t+1] = f.A_plus(A_trajectory[t], C_trajectory[t], L_trajectory[t], p.sigma, p.kappa, p.psi, p.beta) \
                    + A_Change_Toward_Low_trajectory[t]/p.p_LL
            elif Shock_trajectory[t] == "Low" and Shock_trajectory[t+1] == "High":
                A_trajectory[t+1] = f.A_plus(A_trajectory[t], C_trajectory[t], L_trajectory[t], p.sigma, p.kappa, p.psi, p.beta) \
                     - A_Change_Toward_Low_trajectory[t]/p.p_LH
            elif Shock_trajectory[t] == "High" and Shock_trajectory[t+1] == "Low":
                A_trajectory[t+1] = f.A_plus(A_trajectory[t], C_trajectory[t], L_trajectory[t], p.sigma, p.kappa, p.psi, p.beta) \
                     + A_Change_Toward_Low_trajectory[t]/p.p_HL
            elif Shock_trajectory[t] == "High" and Shock_trajectory[t+1] == "High":
                A_trajectory[t+1] = f.A_plus(A_trajectory[t], C_trajectory[t], L_trajectory[t], p.sigma, p.kappa, p.psi, p.beta) \
                     - A_Change_Toward_Low_trajectory[t]/p.p_HH
         


    return K_trajectory, A_trajectory, C_trajectory, L_trajectory, G_trajectory, A_Change_Toward_Low_trajectory,Value_of_debt_trajectory, tax_labor_trajectory


def plot_trajectories(
    ContingentOrNoRegret,

    K_SS,
    B_SS,
    C_SS,
    L_SS,
    G_SS,
    tax_labor_SS,

    Shock_trajectory,
    K_trajectory,
    A_trajectory,
    C_trajectory,
    L_trajectory,
    G_trajectory,
    A_Change_Toward_Low_trajectory,
    Value_of_debt_trajectory,
    tax_labor_trajectory
) -> None:


    global _trajectory_fig, _trajectory_axes

    T_max = len(K_trajectory)
    T = np.arange(T_max)

    # Create figure and axes only on first call (or if figure was closed)
    if _trajectory_fig is None or not plt.fignum_exists(_trajectory_fig.number):
        _trajectory_fig = plt.figure(5, figsize=(8, 10))
        _trajectory_axes = _trajectory_fig.subplots(3, 2, sharex=True)

        # Set labels and titles once
        _trajectory_axes[0, 0].set_ylabel("K")
        _trajectory_axes[0, 0].set_xlabel("Time")
        _trajectory_axes[0, 0].set_title("Capital")

        _trajectory_axes[0, 1].set_ylabel("Value of debt")
        _trajectory_axes[0, 1].set_xlabel("Time")
        _trajectory_axes[0, 1].set_title("Value of debt")

        _trajectory_axes[1, 0].set_ylabel("Level")
        _trajectory_axes[1, 0].set_xlabel("Time")
        _trajectory_axes[1, 0].set_title("Consumption")

        _trajectory_axes[1, 1].set_ylabel("Level")
        _trajectory_axes[1, 1].set_xlabel("Time")
        _trajectory_axes[1, 1].set_title("Labor")

        _trajectory_axes[2, 0].set_ylabel("Level")
        _trajectory_axes[2, 0].set_xlabel("Time")
        _trajectory_axes[2, 0].set_title("Government")

        _trajectory_axes[2, 1].set_ylabel("Level")
        _trajectory_axes[2, 1].set_xlabel("Time")
        _trajectory_axes[2, 1].set_title("Tax rate on labor income")

    fig = _trajectory_fig
    axes = _trajectory_axes

    # Plot steady-state reference lines only on first call (no axes children yet)
    if len(axes[0, 0].get_lines()) == 0:
        axes[0, 0].plot(T, K_SS * np.ones(T_max), linestyle="--", label="K_SS", linewidth=0.8, alpha=0.7, color="black")
        axes[0, 1].plot(T, B_SS * np.ones(T_max), linestyle="--", label="B_SS", linewidth=0.8, alpha=0.7, color="black")
        axes[1, 0].plot(T, C_SS * np.ones(T_max), linestyle="--", label="C_SS", linewidth=0.8, alpha=0.7, color="red")
        axes[1, 1].plot(T, L_SS * np.ones(T_max), linestyle="--", label="L_SS", linewidth=0.8, alpha=0.7, color="blue")
        axes[2, 0].plot(T, G_SS * np.ones(T_max), linestyle="--", label="G_SS", linewidth=0.8, alpha=0.7, color="green")
        axes[2, 1].plot(T, tax_labor_SS * np.ones(T_max), linestyle="--", label="tax_labor_SS", linewidth=0.8, alpha=0.7, color="black")

    # Add new trajectory curves (every call)

    # Plot trajectory curves (every call)



    
    print(ContingentOrNoRegret)
    if ContingentOrNoRegret == "Contingent":
        axes[0, 0].plot(T, K_trajectory, label="K Contingent", marker="s", markersize=6, fillstyle="none", color="black", linestyle="None")
        axes[0, 1].plot(T, Value_of_debt_trajectory, label="B Contingent", color="black", marker="s", markersize=6, fillstyle="none", linestyle="None")
        axes[1, 0].plot(T, C_trajectory, label="C Contingent", color="red", marker="s", markersize=6, fillstyle="none", linestyle="None")
        axes[1, 1].plot(T, L_trajectory, label="L Contingent", color="blue", marker="s", markersize=6, fillstyle="none", linestyle="None")
        axes[2, 0].plot(T, G_trajectory, label="G Contingent", color="green", marker="s", markersize=6, fillstyle="none", linestyle="None")
        axes[2, 1].plot(T, tax_labor_trajectory, label="tax_labor Contingent", color="black", marker="s", markersize=6, fillstyle="none", linestyle="None")
    if ContingentOrNoRegret == "No Regret":
        axes[0, 0].plot(T, K_trajectory, label="K No Regret", marker="x", markersize=6, color="black", linestyle="None")
        axes[0, 1].plot(T, Value_of_debt_trajectory, label="B No Regret", color="black", marker="x", markersize=6, linestyle="None")
        axes[1, 0].plot(T, C_trajectory, label="C No Regret", color="red", marker="x", markersize=6, linestyle="None")
        axes[1, 1].plot(T, L_trajectory, label="L No Regret", color="blue", marker="x", markersize=6, linestyle="None")
        axes[2, 0].plot(T, G_trajectory, label="G No Regret", color="green", marker="x", markersize=6, linestyle="None")
        axes[2, 1].plot(T, tax_labor_trajectory, label="tax_labor No Regret", color="black", marker="x", markersize=6, linestyle="None")



    for i in range(3):
        for j in range(2):
            ax_k = axes[i, j]
    # Uniform grey bands for "High" periods, 0.5 wider on both sides ([t-0.5, t+0.5])
            for t in range(T_max):
                if Shock_trajectory[t] == "High":
                    ax_k.axvspan(t - 0.5, t + 0.5, facecolor='gray', alpha=0.3)

   

    
    axes[0, 0].legend()
    axes[0, 1].legend()
    axes[1, 0].legend()
    axes[1, 1].legend()
    axes[2, 0].legend()
    axes[2, 1].legend()

    plt.tight_layout()
