import numpy as np

import matplotlib.pyplot as plt

import B_functions as f
from B_functions import interp_bilinear

import C_econparameters as p

from PyPDF2 import PdfWriter

# Persistent figure and axes for plot_trajectories (reused across calls)
fig_11 = None
fig_12 = None
fig_13 = None
fig_14 = None
fig_15 = None
fig_16 = None
fig_17 = None
fig_18 = None


def compute_trajectories(
    K_initial,
    A_initial,
    C_minus_one,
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
    best_i_A_Change_Toward_Low_H,

) :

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


    tax_capital_trajectory = np.zeros(T_max)
    
    
    Inherited_A_Change_trajectory = np.zeros(T_max)
    tax_debt_trajectory = np.zeros(T_max)


    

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
         



        if t==0:
            tax_capital_trajectory[t] = f.tax_rate_capital(K_trajectory[t],L_trajectory[t],C_minus_one,C_trajectory[t],p.sigma,p.alpha,p.delta,p.beta)
        else:
            tax_capital_trajectory[t] = f.tax_rate_capital(K_trajectory[t],L_trajectory[t],C_trajectory[t-1],C_trajectory[t],p.sigma,p.alpha,p.delta,p.beta)


        if t==0:
            Inherited_A_Change_trajectory[0] = 0
        else:
            if Shock_trajectory[t-1] == "Low" and Shock_trajectory[t] == "Low":
                Inherited_A_Change_trajectory[t] = A_Change_Toward_Low_trajectory[t-1]/p.p_LL
            elif Shock_trajectory[t-1] == "High" and Shock_trajectory[t] == "Low":
                Inherited_A_Change_trajectory[t] = A_Change_Toward_Low_trajectory[t-1]/p.p_HL
            elif Shock_trajectory[t-1] == "Low" and Shock_trajectory[t] == "High":
                Inherited_A_Change_trajectory[t] = - A_Change_Toward_Low_trajectory[t-1]/p.p_LH
            elif Shock_trajectory[t-1] == "High" and Shock_trajectory[t] == "High":
                Inherited_A_Change_trajectory[t] = - A_Change_Toward_Low_trajectory[t-1]/p.p_HH
             
        if t==0:
            tax_debt_trajectory[t] = (  A_trajectory[t] * ( 1-C_minus_one**(-p.sigma)*C_trajectory[t]**p.sigma   )   -  Inherited_A_Change_trajectory[t]  )   / (   A_trajectory[t] - Inherited_A_Change_trajectory[t]    ) 

        else:
            tax_debt_trajectory[t] = (  A_trajectory[t] * ( 1-C_trajectory[t-1]**(-p.sigma)*C_trajectory[t]**p.sigma   )  -  Inherited_A_Change_trajectory[t]  )   / (   A_trajectory[t] - Inherited_A_Change_trajectory[t]    ) 

    return K_trajectory, A_trajectory, C_trajectory, L_trajectory, G_trajectory, A_Change_Toward_Low_trajectory, \
        Value_of_debt_trajectory, tax_labor_trajectory, tax_capital_trajectory, tax_debt_trajectory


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
    tax_labor_trajectory,
    tax_capital_trajectory,
    tax_debt_trajectory
) -> None:


    global fig_11, fig_12, fig_13, fig_14, fig_15, fig_16, fig_17, fig_18

    T_max = len(K_trajectory)
    T = np.arange(T_max)

    List_of_figures = [ \
        [11, fig_11, "Capital","K", K_trajectory, K_SS, "brown", "lower right"],\
        [12, fig_12, "Net-of-tax debt","B", Value_of_debt_trajectory, B_SS, "black", "lower center"],\
        [13, fig_13, "Consumption","C", C_trajectory, C_SS, "red", "lower right"],\
        [14, fig_14, "Labor","L", L_trajectory, L_SS, "blue", "upper right"],\
        [15, fig_15, "Government spending ","G", G_trajectory, G_SS, "green", "upper right"],\
        [16, fig_16, "Labor tax rate","Labor tax", tax_labor_trajectory, tax_labor_SS, "blue", "lower left"],\
        [17, fig_17, "Capital tax rate","Capital tax", tax_capital_trajectory, 0, "brown", "upper right"], \
        [18, fig_18, "Debt tax rate","Debt tax", tax_debt_trajectory, 0, "black", "upper right"]
        ]

    for num_figure, figure, title, label, trajectory, steady_state, color, loc_legend in List_of_figures:

        # Get or create the figure, and ensure it has an Axes.
        if not plt.fignum_exists(num_figure):
            figure = plt.figure(num_figure, figsize=(20,4))
        else:
            figure = plt.figure(num_figure)

        if len(figure.axes) == 0:
            ax = figure.add_subplot(111)
            ax.tick_params(axis='both',labelsize=25)   
            # ax.set_ylabel(label, fontsize=25)
            ax.set_xlabel("Years", fontsize=25)
            # ax.set_title(title, fontsize=30)

            # Uniform grey bands for "High" periods, 0.5 wider on both sides ([t-0.5, t+0.5])
            for t in range(T_max):
                if Shock_trajectory[t] == "High":
                    ax.axvspan(t - 0.5, t + 0.5, facecolor="gray", alpha=0.3)
        else:
            ax = figure.axes[0]

        # Plot steady-state reference lines only on first call (no axes children yet)
        if len(ax.get_lines()) == 0:
            ax.plot(
                T,
                steady_state * np.ones(T_max),
                linestyle="--",
                label=label + " unshocked steady-state",
                linewidth=0.8,
                alpha=0.7,
                color="black",
                # fontsize=25
            )

        if ContingentOrNoRegret == "Contingent":
            ax.plot(
                T,
                trajectory,
                label=label + " Contingent",
                marker="s",
                markersize=15,
                fillstyle="none",
                color=color,
                linestyle="None",
            )

        if ContingentOrNoRegret == "No Regret":
            ax.plot(
                T,
                trajectory,
                label=label + " No Regret",
                marker="x",
                markersize=15,
                color=color,
                linestyle="None",
            )



#%%

# #%%
        ax.legend(fontsize=20,framealpha=1,loc=loc_legend)
        plt.tight_layout()


        
        #############  SAVE FIGURES IN PDF 
        pdf_merger = PdfWriter()
        plt.savefig("ZZ_"+label+".pdf",format="pdf")
        pdf_merger.append("ZZ_"+label+".pdf")
        pdf_merger.close()