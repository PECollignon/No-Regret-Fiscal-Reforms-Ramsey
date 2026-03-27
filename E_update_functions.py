from typing import Tuple
import sys
import numpy as np
import os
import matplotlib.pyplot as plt
# from scipy.interpolate import RegularGridInterpolator


# from C_functions import f.interp_bilinear,utility,production
import B_functions as f
import C_econparameters as p

from numba import prange, njit

# @njit
@njit(parallel=True)
def update_policies_and_values(
    window_size,
    ContingentOrNoRegret,

    p_LL,
    p_LH,
    p_HH,
    p_HL,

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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    One iteration on the value function and policy rules.
    """
    V_grid_L_new = np.empty((n_K_grid, n_A_grid))
    best_i_C_L_new = np.empty((n_K_grid, n_A_grid), dtype=np.int64)
    best_i_L_L_new = np.empty((n_K_grid, n_A_grid), dtype=np.int64)
    best_i_G_L_new = np.empty((n_K_grid, n_A_grid), dtype=np.int64)
    best_i_A_Change_Toward_Low_L_new = np.empty((n_K_grid, n_A_grid), dtype=np.int64)

    V_grid_H_new = np.empty((n_K_grid, n_A_grid))
    best_i_C_H_new = np.empty((n_K_grid, n_A_grid), dtype=np.int64)
    best_i_L_H_new = np.empty((n_K_grid, n_A_grid), dtype=np.int64)
    best_i_G_H_new = np.empty((n_K_grid, n_A_grid), dtype=np.int64)
    best_i_A_Change_Toward_Low_H_new = np.empty((n_K_grid, n_A_grid), dtype=np.int64)

    for i_K in prange(n_K_grid):
        K=K_grid[i_K]
        for i_A in prange(n_A_grid):
            A=A_grid[i_A]
            RHS_max = -1e10

            window_min = 0-window_size
            window_max = 1+window_size        
            for i_L in range(
                    int(max(0, window_min + best_i_L_L[i_K, i_A])),
                    int(min(n_L_grid, window_max + best_i_L_L[i_K, i_A])),
            ):
                L = L_grid[i_L]
                Y = f.production(K, L, p.alpha, p.delta)

                for i_C in range(
                    int(max(0, window_min + best_i_C_L[i_K, i_A])),
                    int(min(n_C_grid, window_max + best_i_C_L[i_K, i_A])),
                ):
                    C = C_grid[i_C]

                    A_plus = f.A_plus(A, C, L, p.sigma, p.kappa, p.psi, p.beta)
                    for i_G in range(
                        int(max(0, window_min + best_i_G_L[i_K, i_A])),
                        int(min(n_G_grid, window_max + best_i_G_L[i_K, i_A])),
                    ):
                        G = G_grid[i_G]
                        K_plus = min(K_grid[n_K_grid - 1],Y - C - G)
                        # A_plus = A_plus_grid[i_A, i_C, i_L]
                        

                        i_best_L = best_i_A_Change_Toward_Low_L[i_K, i_A]
                        if ContingentOrNoRegret=="Contingent":
                            start_L = int(max(0, window_min + i_best_L))
                            end_L = int(min(n_A_Change_Toward_Low_grid, window_max + i_best_L))
                        else:
                            start_L = max(0, min(i_best_L, n_A_Change_Toward_Low_grid - 1))
                            end_L = start_L + 1
                        for i_A_Change_Toward_Low in range(start_L, end_L):
                            A_Change_Toward_Low = A_Change_Toward_Low_grid[i_A_Change_Toward_Low]


                            # RHS = f.utility(C, L, G, p.sigma, p.kappa, p.psi, p.theta_L, p.xi) + p.beta * ( 
                            #     p_LL*f.interp_bilinear(K_plus, max(A_grid[0], A_plus+A_Change_Toward_Low/p_LL), K_grid, A_grid, V_grid_L) + \
                            #     p_LH*f.interp_bilinear(K_plus, max(A_grid[0], A_plus-A_Change_Toward_Low/p_LH), K_grid, A_grid, V_grid_H) )
            

                            RHS = f.utility(C, L, G, p.sigma, p.kappa, p.psi, p.theta_L, p.xi) + p.beta * ( 
                                p_LL*f.interp_bilinear(K_plus,  A_plus+A_Change_Toward_Low/p_LL, K_grid, A_grid, V_grid_L) + \
                                p_LH*f.interp_bilinear(K_plus,  A_plus-A_Change_Toward_Low/p_LH, K_grid, A_grid, V_grid_H) )
            


                            if RHS > RHS_max:
                                RHS_max = RHS
                                V_grid_L_new[i_K, i_A] = RHS_max
                                best_i_C_L_new[i_K, i_A] = i_C
                                best_i_L_L_new[i_K, i_A] = i_L
                                best_i_G_L_new[i_K, i_A] = i_G
                                best_i_A_Change_Toward_Low_L_new[i_K, i_A] = i_A_Change_Toward_Low


    for i_K, K in enumerate(K_grid):
        for i_A, A in enumerate(A_grid):
            RHS_max = -1e10

            window_min = 0-window_size
            window_max = 1+window_size

            for i_C in range(
                int(max(0, window_min + best_i_C_H[i_K, i_A])),
                int(min(n_C_grid, window_max + best_i_C_H[i_K, i_A])),
            ):
                C = C_grid[i_C]
                for i_L in range(
                    int(max(0, window_min + best_i_L_H[i_K, i_A])),
                    int(min(n_L_grid, window_max + best_i_L_H[i_K, i_A])),
                ):
                    L = L_grid[i_L]
                    # Y = Y_grid[i_K, i_L]
                    Y = f.production(K, L, p.alpha, p.delta)

                    for i_G in range(
                        int(max(0, window_min + best_i_G_H[i_K, i_A])),
                        int(min(n_G_grid, window_max + best_i_G_H[i_K, i_A])),
                    ):
                        G = G_grid[i_G]
                        K_plus = min(K_grid[n_K_grid - 1],Y - C - G)
                        # A_plus = A_plus_grid[i_A, i_C, i_L]
                        A_plus = f.A_plus(A, C, L, p.sigma, p.kappa, p.psi, p.beta)

                        i_best_H = best_i_A_Change_Toward_Low_H[i_K, i_A]
                        if ContingentOrNoRegret=="Contingent":
                            start_H = int(max(0, window_min + i_best_H))
                            end_H = int(min(n_A_Change_Toward_Low_grid, window_max + i_best_H))
                        else:
                            start_H = max(0, min(i_best_H, n_A_Change_Toward_Low_grid - 1))
                            end_H = start_H + 1
                        for i_A_Change_Toward_Low in range(start_H, end_H):
                            A_Change_Toward_Low = A_Change_Toward_Low_grid[i_A_Change_Toward_Low]

                            # RHS = f.utility(C, L, G, p.sigma, p.kappa, p.psi, p.theta_H, p.xi) + p.beta * (  
                            #      p_HL*f.interp_bilinear(K_plus, max(A_grid[0], A_plus+A_Change_Toward_Low/p_HL), K_grid, A_grid, V_grid_L)+ \
                            #      p_HH*f.interp_bilinear(K_plus, max(A_grid[0], A_plus-A_Change_Toward_Low/p_HH), K_grid, A_grid, V_grid_H) )

                            RHS = f.utility(C, L, G, p.sigma, p.kappa, p.psi, p.theta_H, p.xi) + p.beta * (  
                                 p_HL*f.interp_bilinear(K_plus,  A_plus+A_Change_Toward_Low/p_HL, K_grid, A_grid, V_grid_L)+ \
                                 p_HH*f.interp_bilinear(K_plus,  A_plus-A_Change_Toward_Low/p_HH, K_grid, A_grid, V_grid_H) )
                                                 

                            if RHS > RHS_max:
                                RHS_max = RHS
                                V_grid_H_new[i_K, i_A] = RHS_max
                                best_i_C_H_new[i_K, i_A] = i_C
                                best_i_L_H_new[i_K, i_A] = i_L
                                best_i_G_H_new[i_K, i_A] = i_G
                                best_i_A_Change_Toward_Low_H_new[i_K, i_A] = i_A_Change_Toward_Low
                                
    # for i_K in range(n_K_grid):
    #     for i_A in range(n_A_grid - 2, -1, -1):
    #         V_grid_L_new[i_K, i_A] =max(V_grid_L_new[i_K, i_A], V_grid_L_new[i_K, i_A + 1])
    #         V_grid_H_new[i_K, i_A] =max(V_grid_H_new[i_K, i_A], V_grid_H_new[i_K, i_A + 1])


    # for i_K in range(n_K_grid):
    #     for i_A in range(1,n_A_grid):
    #         best_i_C_H_new[i_K, i_A]=min(best_i_C_H_new[i_K, i_A], best_i_C_H_new[i_K, i_A-1])
    #         best_i_C_L_new[i_K, i_A]=min(best_i_C_L_new[i_K, i_A], best_i_C_L_new[i_K, i_A-1])
            
    #         best_i_L_H_new[i_K, i_A]=min(best_i_L_H_new[i_K, i_A], best_i_L_H_new[i_K, i_A-1])
    #         best_i_L_L_new[i_K, i_A]=min(best_i_L_L_new[i_K, i_A], best_i_L_L_new[i_K, i_A-1])

    #         best_i_G_H_new[i_K, i_A]=min(best_i_G_H_new[i_K, i_A], best_i_G_H_new[i_K, i_A-1])
    #         best_i_G_L_new[i_K, i_A]=min(best_i_G_L_new[i_K, i_A], best_i_G_L_new[i_K, i_A-1])

    # for i_A in range(n_A_grid):
    #     for i_K in range(1,n_K_grid):
    #         V_grid_L_new[i_K, i_A] =max(V_grid_L_new[i_K, i_A], V_grid_L_new[i_K - 1, i_A])
    #         V_grid_H_new[i_K, i_A] =max(V_grid_H_new[i_K, i_A], V_grid_H_new[i_K - 1, i_A])

    #         best_i_C_H_new[i_K, i_A]=max(best_i_C_H_new[i_K, i_A], best_i_C_H_new[i_K - 1, i_A])
    #         best_i_C_L_new[i_K, i_A]=max(best_i_C_L_new[i_K, i_A], best_i_C_L_new[i_K - 1, i_A])
            
    #         best_i_G_H_new[i_K, i_A]=max(best_i_G_H_new[i_K, i_A], best_i_G_H_new[i_K - 1, i_A])
    #         best_i_G_L_new[i_K, i_A]=max(best_i_G_L_new[i_K, i_A], best_i_G_L_new[i_K - 1, i_A])


            

    return  V_grid_L_new, best_i_C_L_new, best_i_L_L_new, best_i_G_L_new, best_i_A_Change_Toward_Low_L_new, \
    V_grid_H_new, best_i_C_H_new, best_i_L_H_new, best_i_G_H_new, best_i_A_Change_Toward_Low_H_new           




def Bellman_loops(
    n_it,
    n_it_V,
    ContingentOrNoRegret,

    p_LL,
    p_LH,
    p_HH,
    p_HL,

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
    ):

    it = 0
    while it < n_it:
        it += 1
        if it % 100 == 0:
            print("iteration ", it)

        window_size = 1

        V_grid_L_new, best_i_C_L_new, best_i_L_L_new, best_i_G_L_new, best_i_A_Change_Toward_Low_L_new, \
        V_grid_H_new, best_i_C_H_new, best_i_L_H_new, best_i_G_H_new, best_i_A_Change_Toward_Low_H_new           = \
        update_policies_and_values(    
            window_size,
            ContingentOrNoRegret,   # ContingentOrNoRegret: search over A_Change_Toward_Low

            p_LL,
            p_LH,
            p_HH,
            p_HL,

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

        policies_unchanged = (
            np.array_equal(best_i_C_L, best_i_C_L_new)
            and np.array_equal(best_i_L_L, best_i_L_L_new)
            and np.array_equal(best_i_G_L, best_i_G_L_new)
            and np.array_equal(best_i_A_Change_Toward_Low_L, best_i_A_Change_Toward_Low_L_new)
            and np.array_equal(best_i_C_H, best_i_C_H_new)
            and np.array_equal(best_i_L_H, best_i_L_H_new)
            and np.array_equal(best_i_G_H, best_i_G_H_new)
            and np.array_equal(best_i_A_Change_Toward_Low_H, best_i_A_Change_Toward_Low_H_new)
        )
        if policies_unchanged:
            for it_V in range(n_it_V):
                if it_V < n_it_V-1:
                    window_size = 0 
                else:
                    window_size = 1
                V_grid_L_new, best_i_C_L_new, best_i_L_L_new, best_i_G_L_new, best_i_A_Change_Toward_Low_L_new, \
                V_grid_H_new, best_i_C_H_new, best_i_L_H_new, best_i_G_H_new, best_i_A_Change_Toward_Low_H_new         = \
                update_policies_and_values(    
                    window_size,
                    ContingentOrNoRegret,  # ContingentOrNoRegret: fix A_Change_Toward_Low at previous best

                    p_LL,
                    p_LH,
                    p_HH,
                    p_HL,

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
            policies_unchanged = (
            np.array_equal(best_i_C_L, best_i_C_L_new)
            and np.array_equal(best_i_L_L, best_i_L_L_new)
            and np.array_equal(best_i_G_L, best_i_G_L_new)
            and np.array_equal(best_i_A_Change_Toward_Low_L, best_i_A_Change_Toward_Low_L_new)
            and np.array_equal(best_i_C_H, best_i_C_H_new)
            and np.array_equal(best_i_L_H, best_i_L_H_new)
            and np.array_equal(best_i_G_H, best_i_G_H_new)
            and np.array_equal(best_i_A_Change_Toward_Low_H, best_i_A_Change_Toward_Low_H_new)
            )

            if policies_unchanged:
                print("Policies converged at iteration", it)
                # Use converged values before exiting (otherwise we would return stale data)
                V_grid_L = V_grid_L_new
                V_grid_H = V_grid_H_new
                best_i_C_L = best_i_C_L_new
                best_i_L_L = best_i_L_L_new
                best_i_G_L = best_i_G_L_new
                best_i_A_Change_Toward_Low_L = best_i_A_Change_Toward_Low_L_new
                best_i_C_H = best_i_C_H_new
                best_i_L_H = best_i_L_H_new
                best_i_G_H = best_i_G_H_new
                best_i_A_Change_Toward_Low_H = best_i_A_Change_Toward_Low_H_new
                break

        
        V_grid_L = V_grid_L_new
        V_grid_H = V_grid_H_new
        best_i_C_L = best_i_C_L_new
        best_i_L_L = best_i_L_L_new
        best_i_G_L = best_i_G_L_new
        best_i_A_Change_Toward_Low_L = best_i_A_Change_Toward_Low_L_new
        best_i_C_H = best_i_C_H_new
        best_i_L_H = best_i_L_H_new
        best_i_G_H = best_i_G_H_new
        best_i_A_Change_Toward_Low_H = best_i_A_Change_Toward_Low_H_new

    
        plt.figure(1)
        plt.plot(
            K_grid,
            V_grid_L[:, ((n_A_grid -1)// 2)],
            marker="o",
            linestyle="None",
            label=f"it {it}",
        )

    # Save solutions when exiting (including after convergence break)
    solutions_dir = "Contingent Solutions" if ContingentOrNoRegret == "Contingent" else "No Regret Solutions"
    os.makedirs(solutions_dir, exist_ok=True)
    np.save(os.path.join(solutions_dir, "Z_V_grid_L.npy"), V_grid_L)
    np.save(os.path.join(solutions_dir, "Z_best_i_C_L.npy"), best_i_C_L)
    np.save(os.path.join(solutions_dir, "Z_best_i_L_L.npy"), best_i_L_L)
    np.save(os.path.join(solutions_dir, "Z_best_i_G_L.npy"), best_i_G_L)
    np.save(os.path.join(solutions_dir, "Z_best_i_A_Change_Toward_Low_L.npy"), best_i_A_Change_Toward_Low_L)
    np.save(os.path.join(solutions_dir, "Z_V_grid_H.npy"), V_grid_H)
    np.save(os.path.join(solutions_dir, "Z_best_i_C_H.npy"), best_i_C_H)
    np.save(os.path.join(solutions_dir, "Z_best_i_L_H.npy"), best_i_L_H)
    np.save(os.path.join(solutions_dir, "Z_best_i_G_H.npy"), best_i_G_H)
    np.save(os.path.join(solutions_dir, "Z_best_i_A_Change_Toward_Low_H.npy"), best_i_A_Change_Toward_Low_H)
    print("Bellman_loops finished for", ContingentOrNoRegret)

    return V_grid_L, best_i_C_L, best_i_L_L, best_i_G_L, best_i_A_Change_Toward_Low_L, \
        V_grid_H, best_i_C_H, best_i_L_H, best_i_G_H, best_i_A_Change_Toward_Low_H