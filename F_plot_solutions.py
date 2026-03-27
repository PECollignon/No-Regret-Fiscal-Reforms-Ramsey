import numpy as np
import matplotlib.pyplot as plt

import B_functions as f
import C_econparameters as p



def plot_graphs_of_solutions(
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

    # Y_grid,
    # A_plus_grid,
    # utility_grid_L,
    # utility_grid_H,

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
    """
    Plot value function and policy functions as a function of K (at A = A_SS)
    and as a function of A (at K = K_SS), in two 2x2 figures.
    """


    # Slice at A = A_SS
    # i_A_SS = (n_A_grid-1) // 2
    
    # Find cell index for A: largest i such that A_grid[i] <= A
    i_A_SS = int(np.argmin(np.abs(A_grid - p.A_SS)))


    print("A_grid[i_A_SS]:", A_grid[i_A_SS])

    C_policy_L = np.array(
        [C_grid[best_i_C_L[i_K, i_A_SS]] for i_K in range(n_K_grid)]
    )
    C_policy_H = np.array(
        [C_grid[best_i_C_H[i_K, i_A_SS]] for i_K in range(n_K_grid)]
    )
    L_policy_L = np.array(
        [L_grid[best_i_L_L[i_K, i_A_SS]] for i_K in range(n_K_grid)]
    )
    L_policy_H = np.array(
        [L_grid[best_i_L_H[i_K, i_A_SS]] for i_K in range(n_K_grid)]
    )
    G_policy_L = np.array(
        [G_grid[best_i_G_L[i_K, i_A_SS]] for i_K in range(n_K_grid)]
    )
    G_policy_H = np.array(
        [G_grid[best_i_G_H[i_K, i_A_SS]] for i_K in range(n_K_grid)]
    )
    Y_policy_L = np.array(
        [f.production(K_grid[i_K], L_grid[best_i_L_L[i_K, i_A_SS]], p.alpha, p.delta) \
            for i_K in range(n_K_grid)]
    )
    Y_policy_H = np.array(
        [f.production(K_grid[i_K], L_grid[best_i_L_H[i_K, i_A_SS]], p.alpha, p.delta) \
             for i_K in range(n_K_grid)]
    )
    A_plus_policy_L = np.array(
        [f.A_plus(A_grid[i_A_SS], C_grid[best_i_C_L[i_K, i_A_SS]], L_grid[best_i_L_L[i_K, i_A_SS]], p.sigma, p.kappa, p.psi, p.beta) \
            for i_K in range(n_K_grid)]
    )
    A_plus_policy_H = np.array(
        [f.A_plus(A_grid[i_A_SS], C_grid[best_i_C_H[i_K, i_A_SS]], L_grid[best_i_L_H[i_K, i_A_SS]], p.sigma, p.kappa, p.psi, p.beta) \
            for i_K in range(n_K_grid)]
    )

    K_plus_L = Y_policy_L - C_policy_L - G_policy_L
    K_plus_H = Y_policy_H - C_policy_H - G_policy_H
    A_Change_Toward_Low_policy_L = np.array(
        [A_Change_Toward_Low_grid[best_i_A_Change_Toward_Low_L[i_K, i_A_SS]] for i_K in range(n_K_grid)]
    )
    A_Change_Toward_Low_policy_H = np.array(
        [A_Change_Toward_Low_grid[best_i_A_Change_Toward_Low_H[i_K, i_A_SS]] for i_K in range(n_K_grid)]
    )
    tax_rate_L = np.array(
        [f.tax_rate_labour_income(K_grid[i_K], C_policy_L[i_K], L_policy_L[i_K], p.alpha, p.sigma, p.kappa, p.psi)
         for i_K in range(n_K_grid)]
    )
    tax_rate_H = np.array(
        [f.tax_rate_labour_income(K_grid[i_K], C_policy_H[i_K], L_policy_H[i_K], p.alpha, p.sigma, p.kappa, p.psi)
         for i_K in range(n_K_grid)]
    )
    # First: functions of K (holding A at A_SS)
    fig_K, axs_K = plt.subplots(2, 3, figsize=(14, 8))

    # Value function
    axs_K[0, 0].plot(K_grid, V_grid_L[:, i_A_SS], marker="v", linestyle="None")
    axs_K[0, 0].plot(K_grid, V_grid_H[:, i_A_SS], marker="^", linestyle="None")
    axs_K[0, 0].scatter(p.K_SS, p.V_SS, color="red")
    axs_K[0, 0].set_title("Value function")
    axs_K[0, 0].set_xlabel("K")
    axs_K[0, 0].set_ylabel("V(K,A_SS)")


    # Saving policy
    axs_K[0, 1].plot(K_grid, K_plus_L - K_grid, marker="v", linestyle="None")
    axs_K[0, 1].plot(K_grid, K_plus_H - K_grid, marker="^", linestyle="None")
    axs_K[0, 1].scatter(p.K_SS, 0.0, color="red")
    axs_K[0, 1].set_title("Saving policy")
    axs_K[0, 1].set_xlabel("K")
    axs_K[0, 1].set_ylabel("K_plus - K")

    axs_K[1, 0].plot(K_grid, A_plus_policy_L - p.A_SS, marker="v", linestyle="None")
    axs_K[1, 0].plot(K_grid, A_plus_policy_H - p.A_SS, marker="^", linestyle="None")
    axs_K[1, 0].scatter(p.K_SS, 0.0, color="red")
    axs_K[1, 0].set_title("Reward delay policy")
    axs_K[1, 0].set_xlabel("K")
    axs_K[1, 0].set_ylabel("A_plus - A_SS")

    # A_Change_Toward_Low policy
    axs_K[0, 2].plot(K_grid, A_Change_Toward_Low_policy_L, marker="v", linestyle="None", label="A_Change_Toward_Low_low")
    axs_K[0, 2].plot(K_grid, A_Change_Toward_Low_policy_H, marker="^", linestyle="None", label="A_Change_Toward_Low_high")
    axs_K[0, 2].set_title("A_Change_Toward_Low policy")
    axs_K[0, 2].set_xlabel("K")
    axs_K[0, 2].set_ylabel("A_Change_Toward_Low")
    axs_K[0, 2].legend()

    # Consumption and work policy
    axs_K[1, 1].plot(K_grid, C_policy_L, marker="v", linestyle="None", label="C_low",color="red")
    axs_K[1, 1].plot(K_grid, C_policy_H, marker="^", linestyle="None", label="C_high",color="red")
    axs_K[1, 1].plot(K_grid, L_policy_L, marker="v", linestyle="None", label="L_low",color="blue")
    axs_K[1, 1].plot(K_grid, L_policy_H, marker="^", linestyle="None", label="L_high",color="blue")
    axs_K[1, 1].plot(K_grid, G_policy_L, marker="v", linestyle="None", label="G_low",color="green")
    axs_K[1, 1].plot(K_grid, G_policy_H, marker="^", linestyle="None", label="G_high",color="green")
    axs_K[1, 1].scatter(p.K_SS, p.C_SS, color="red")
    axs_K[1, 1].scatter(p.K_SS, p.L_SS, color="red")
    axs_K[1, 1].scatter(p.K_SS, p.G_SS, color="red")
    axs_K[1, 1].set_title("Consumption, Work and Public spending policies")
    axs_K[1, 1].set_xlabel("K")
    axs_K[1, 1].set_ylabel("C, L, G")
    axs_K[1, 1].legend()

    # Labour income tax rate (from policy C, L at A = A_SS)
    tax_rate_SS_K = f.tax_rate_labour_income(p.K_SS, p.C_SS, p.L_SS, p.alpha, p.sigma, p.kappa, p.psi)
    axs_K[1, 2].plot(K_grid, tax_rate_L, marker="v", linestyle="None", label="tax_rate_low")
    axs_K[1, 2].plot(K_grid, tax_rate_H, marker="^", linestyle="None", label="tax_rate_high")
    axs_K[1, 2].scatter(p.K_SS, tax_rate_SS_K, color="red")
    axs_K[1, 2].set_title("Labour income tax rate")
    axs_K[1, 2].set_xlabel("K")
    axs_K[1, 2].set_ylabel("tax_rate_labour_income")
    axs_K[1, 2].legend()

    plt.tight_layout()

    # Slice at K = K_SS
    # i_K_SS = (n_K_grid - 1) // 2

    i_K_SS = int(np.argmin(np.abs(K_grid - p.K_SS)))


    C_policy_L_A = np.array(
        [C_grid[best_i_C_L[i_K_SS, i_A]] for i_A in range(n_A_grid)]
    )
    C_policy_H_A = np.array(
        [C_grid[best_i_C_H[i_K_SS, i_A]] for i_A in range(n_A_grid)]
    )
    L_policy_L_A = np.array(
        [L_grid[best_i_L_L[i_K_SS, i_A]] for i_A in range(n_A_grid)]
    )
    L_policy_H_A = np.array(
        [L_grid[best_i_L_H[i_K_SS, i_A]] for i_A in range(n_A_grid)]
    )
    G_policy_L_A = np.array(
        [G_grid[best_i_G_L[i_K_SS, i_A]] for i_A in range(n_A_grid)]
    )
    G_policy_H_A = np.array(
        [G_grid[best_i_G_H[i_K_SS, i_A]] for i_A in range(n_A_grid)]
    )
    Y_policy_L_A = np.array(
        [f.production(K_grid[i_K_SS], L_grid[best_i_L_L[i_K_SS, i_A]], p.alpha, p.delta) \
            for i_A in range(n_A_grid)]
    )
    Y_policy_H_A = np.array(
        [f.production(K_grid[i_K_SS], L_grid[best_i_L_H[i_K_SS, i_A]], p.alpha, p.delta) \
            for i_A in range(n_A_grid)]
    )
    A_plus_policy_L_A   = np.array(
        [f.A_plus(A_grid[i_A], C_grid[best_i_C_L[i_K_SS, i_A]], L_grid[best_i_L_L[i_K_SS, i_A]], p.sigma, p.kappa, p.psi, p.beta) \
            for i_A in range(n_A_grid)]
    )
    A_plus_policy_H_A = np.array(
        [f.A_plus(A_grid[i_A], C_grid[best_i_C_H[i_K_SS, i_A]], L_grid[best_i_L_H[i_K_SS, i_A]], p.sigma, p.kappa, p.psi, p.beta) \
            for i_A in range(n_A_grid)]
    )

    K_plus_L_A = Y_policy_L_A - C_policy_L_A - G_policy_L_A
    K_plus_H_A = Y_policy_H_A - C_policy_H_A - G_policy_H_A
    A_Change_Toward_Low_policy_L_A = np.array(
        [A_Change_Toward_Low_grid[best_i_A_Change_Toward_Low_L[i_K_SS, i_A]] for i_A in range(n_A_grid)]
    )
    A_Change_Toward_Low_policy_H_A = np.array(
        [A_Change_Toward_Low_grid[best_i_A_Change_Toward_Low_H[i_K_SS, i_A]] for i_A in range(n_A_grid)]
    )
    K_SS_slice = K_grid[i_K_SS]
    tax_rate_L_A = np.array(
        [f.tax_rate_labour_income(K_SS_slice, C_policy_L_A[i_A], L_policy_L_A[i_A], p.alpha, p.sigma, p.kappa, p.psi)
         for i_A in range(n_A_grid)]
    )
    tax_rate_H_A = np.array(
        [f.tax_rate_labour_income(K_SS_slice, C_policy_H_A[i_A], L_policy_H_A[i_A], p.alpha, p.sigma, p.kappa, p.psi)
         for i_A in range(n_A_grid)]
    )
    # Second: functions of A (holding K at K_SS)
    fig_A, axs_A = plt.subplots(2, 3, figsize=(14, 8))

    # Value function
    axs_A[0, 0].plot(A_grid, V_grid_L[i_K_SS, :], marker="v", linestyle="None")
    axs_A[0, 0].plot(A_grid, V_grid_H[i_K_SS, :], marker="^", linestyle="None")
    axs_A[0, 0].scatter(p.A_SS, p.V_SS, color="red")
    axs_A[0, 0].set_title("Value function")
    axs_A[0, 0].set_xlabel("A")
    axs_A[0, 0].set_ylabel("V(K_SS,A)")

    # Saving policy
    axs_A[0, 1].plot(A_grid, K_plus_L_A - p.K_SS, marker="v", linestyle="None")
    axs_A[0, 1].plot(A_grid, K_plus_H_A - p.K_SS, marker="^", linestyle="None")
    axs_A[0, 1].scatter(p.A_SS, 0.0, color="red")
    axs_A[0, 1].set_title("Saving policy")
    axs_A[0, 1].set_xlabel("A")
    axs_A[0, 1].set_ylabel("K_plus - K_SS")

    axs_A[1, 0].plot(A_grid, A_plus_policy_L_A - A_grid, marker="v", linestyle="None")
    axs_A[1, 0].plot(A_grid, A_plus_policy_H_A - A_grid, marker="^", linestyle="None")
    axs_A[1, 0].scatter(p.A_SS, 0.0, color="red")
    axs_A[1, 0].set_title("Reward delay policy")
    axs_A[1, 0].set_xlabel("A")
    axs_A[1, 0].set_ylabel("A_plus - A")

    # A_Change_Toward_Low policy
    axs_A[0, 2].plot(A_grid, A_Change_Toward_Low_policy_L_A, marker="v", linestyle="None", label="A_Change_Toward_Low_low")
    axs_A[0, 2].plot(A_grid, A_Change_Toward_Low_policy_H_A, marker="^", linestyle="None", label="A_Change_Toward_Low_high")
    axs_A[0, 2].set_title("A_Change_Toward_Low policy")
    axs_A[0, 2].set_xlabel("A")
    axs_A[0, 2].set_ylabel("A_Change_Toward_Low")
    axs_A[0, 2].legend()

    # Consumption and work policy
    axs_A[1, 1].plot(A_grid, C_policy_L_A, marker="v", linestyle="None", label="C_low",color="red")
    axs_A[1, 1].plot(A_grid, C_policy_H_A, marker="^", linestyle="None", label="C_high",color="red")
    axs_A[1, 1].plot(A_grid, L_policy_L_A, marker="v", linestyle="None", label="L_low",color="blue")
    axs_A[1, 1].plot(A_grid, L_policy_H_A, marker="^", linestyle="None", label="L_high",color="blue")
    axs_A[1, 1].plot(A_grid, G_policy_L_A, marker="v", linestyle="None", label="G_low",color="green")
    axs_A[1, 1].plot(A_grid, G_policy_H_A, marker="^", linestyle="None", label="G_high",color="green")
    axs_A[1, 1].scatter(p.A_SS, p.C_SS, color="red")
    axs_A[1, 1].scatter(p.A_SS, p.L_SS, color="red")
    axs_A[1, 1].scatter(p.A_SS, p.G_SS, color="red")
    axs_A[1, 1].set_title("Consumption, Work and Public spending policies")
    axs_A[1, 1].set_xlabel("A")
    axs_A[1, 1].set_ylabel("C, L, G")
    axs_A[1, 1].legend()

    # Labour income tax rate (from policy C, L at K = K_SS)
    tax_rate_SS = f.tax_rate_labour_income(p.K_SS, p.C_SS, p.L_SS, p.alpha, p.sigma, p.kappa, p.psi)
    axs_A[1, 2].plot(A_grid, tax_rate_L_A, marker="v", linestyle="None", label="tax_rate_low")
    axs_A[1, 2].plot(A_grid, tax_rate_H_A, marker="^", linestyle="None", label="tax_rate_high")
    axs_A[1, 2].scatter(p.A_SS, tax_rate_SS, color="red")
    axs_A[1, 2].set_title("Labour income tax rate")
    axs_A[1, 2].set_xlabel("A")
    axs_A[1, 2].set_ylabel("tax_rate_labour_income")
    axs_A[1, 2].legend()

    plt.tight_layout()

    # print("difference avec V_SS", p.V_SS - V_grid_L[i_K_SS, i_A_SS])   
    # print("difference avec A_plus_SS", p.A_SS - A_plus_policy_L_A[i_K_SS])
    