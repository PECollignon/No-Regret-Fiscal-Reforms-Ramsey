import numba

import numpy as np
import matplotlib.pyplot as plt

import B_econparameters as p
import C_functions as f
from D_load_or_create_initial_solutions import load_or_create_initial_solutions
from E_update_functions import Bellman_loops
from F_plot_solutions import plot_graphs_of_solutions
from G_plot_trajectories import compute_trajectories, plot_trajectories

plt.close()

# Grid sizes
n_K_grid = 55
n_A_grid = 1057

n_C_grid = 2001
n_L_grid = 2001         
n_G_grid = 2001   
n_A_Change_Toward_Low_grid = 20001   

# Iterations
n_it = 10000
n_it_V = 1000


Shock_trajectory = np.concatenate([np.full(6, "Low"), np.full(4, "High"), np.full(21, "Low")])
# Shock_trajectory = np.full(20, "Low")
K_initial = p.K_SS
A_initial = p.A_SS

DoBellmanloops = True
# DoBellmanloops = False    

DoGraphSolutions = True
# DoGraphSolutions = False

DoGraphTrajectories = True
# GraphTrajectories = False


K_grid = np.linspace(0.5 * p.K_SS, 1.5 * p.K_SS, n_K_grid)
A_grid = np.linspace(-1.0 * p.A_SS, 1.5 * p.A_SS, n_A_grid)

C_grid = np.linspace(0.1 * p.C_SS, 1.9 * p.C_SS, n_C_grid)
L_grid = np.linspace(0.1 * p.L_SS, 1.9 * p.L_SS, n_L_grid)
G_grid = np.linspace(0.1 * p.G_SS, 3.9 * p.G_SS, n_G_grid)
A_Change_Toward_Low_grid = np.linspace(-0.1, 0.1 , n_A_Change_Toward_Low_grid) 

# # Precomputation on the full grid
# if DoPrecomputations:
#     Y_grid, A_plus_grid, utility_grid_L, utility_grid_H = pre.precompute_grids(
#         K_grid, A_grid, C_grid, L_grid, G_grid, f.utility, f.production
#     )

# Initial value function and policies (or load from disk)




# print(A_Change_Toward_Low_grid)

# print(A_Change_Toward_Low_grid[best_i_A_Change_Toward_Low_H]) 
# print(best_i_C_L)

plt.figure(1)
plt.scatter(p.K_SS, p.V_SS, color="red")
# Outer loop: update policies and values

# for ContingentOrNoRegret in ["No Regret"]:
for ContingentOrNoRegret in ["No Regret","Contingent"]:
    (
        V_grid_L,
        best_i_C_L,
        best_i_L_L,
        best_i_G_L,
        best_i_A_Change_Toward_Low_L,
        V_grid_H,
        best_i_C_H,
        best_i_L_H,
        best_i_G_H,
        best_i_A_Change_Toward_Low_H,
    ) = load_or_create_initial_solutions(
        ContingentOrNoRegret,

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
    )


    if DoBellmanloops:
        V_grid_L, best_i_C_L, best_i_L_L, best_i_G_L, best_i_A_Change_Toward_Low_L, \
        V_grid_H, best_i_C_H, best_i_L_H, best_i_G_H, best_i_A_Change_Toward_Low_H = Bellman_loops(
            
            n_it,
            n_it_V,
            ContingentOrNoRegret,

            p.p_LL,
            p.p_LH,
            p.p_HH,
            p.p_HL,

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
        )
    print("After Bellman_loops for", ContingentOrNoRegret)


    i_K_SS = int(np.argmin(np.abs(K_grid - p.K_SS)))
    i_A_SS = int(np.argmin(np.abs(A_grid - p.A_SS)))




    if DoGraphSolutions:
        # Plot solution graphs (value and policies)
        plot_graphs_of_solutions(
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
        )

    if DoGraphTrajectories:
        K_trajectory, A_trajectory, C_trajectory, L_trajectory, G_trajectory, A_Change_Toward_Low_trajectory,Value_of_debt_trajectory, tax_labor_trajectory \
        = compute_trajectories(K_initial, A_initial, Shock_trajectory,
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
            best_i_A_Change_Toward_Low_H)

        plot_trajectories(ContingentOrNoRegret,p.K_SS, p.B_SS, p.C_SS,p.L_SS, p.G_SS, p.tax_labor_SS, Shock_trajectory, K_trajectory, A_trajectory, C_trajectory, L_trajectory, G_trajectory, A_Change_Toward_Low_trajectory,Value_of_debt_trajectory, tax_labor_trajectory)



    V_RES = V_grid_L[i_K_SS, i_A_SS]*p.AverageTimeLow/(p.AverageTimeLow+p.AverageTimeHigh)    +   \
                V_grid_H[i_K_SS,i_A_SS]*p.AverageTimeHigh/(p.AverageTimeLow+p.AverageTimeHigh)

    if ContingentOrNoRegret == "No Regret":
        print("Average Value Function under No Regret" , V_RES)
        if p.sigma==1:
            print("Gain under No Regret (in Consumption Equivalent):", (np.exp((1-p.beta)*(V_RES-p.V_SS)) -1 ))
            print("")
        else:
            print("Gain under No Regret (in Consumption Equivalent):", ((1-p.sigma)*(1-p.beta)*(V_RES-p.V_SS)/p.C_SS**(1-p.sigma))**(1/(1-p.sigma))-1)
            print("")

    if ContingentOrNoRegret == "Contingent":
        print("Average Value Function under Contingent" , V_RES)
        if p.sigma==1:
            print("Gain under Contingent (in Consumption Equivalent):", (np.exp((1-p.beta)*(V_RES-p.V_SS)) -1 ))
            print("")
        else:
            print("Gain under Contingent (in Consumption Equivalent):", ((1-p.sigma)*(1-p.beta)*(V_RES-p.V_SS)/p.C_SS**(1-p.sigma))**(1/(1-p.sigma))-1)
            print("")








plt.show()


# if __name__ == "__main__":
#     main(False)



