import numpy as np
import os


import B_functions as f
import C_econparameters as p






import numpy as np
from scipy.optimize import minimize

production_simple = lambda K, L: f.production(K, L, p.alpha, p.delta)
A_plus_simple = lambda A, C, L: f.A_plus(A, C, L, p.sigma, p.kappa, p.psi, p.beta)
utility_simple = lambda C, L, G: f.utility(C, L, G, p.sigma, p.kappa, p.psi, p.theta_SS, p.xi)


def maximize_static_utility(K, A):
    """
    For given state (K, A), finds (C, L, G) that maximize utility(C, L, G, ...)
    subject to constraints that K and A are unchanged in the next period.
    
    Parameters
    ----------
    K : float
        Capital stock at time t.
    A : float
        Macro variable at time t.
    sigma, kappa, psi, theta, xi, alpha, delta, beta : floats
        Model parameters.

    Returns
    -------
    dict: {
        "C": value of C,
        "L": value of L,
        "G": value of G,
        "util": maximum utility found,
        "success": optimizer success flag,
        "message": optimizer message
    }
    """

    # Constraint: K_next == K,  A_next == A
    def constraint_eqs(x):
        C, L, G = x
        return [
            production_simple(K, L) - C - G-0.99*K-0.01*p.K_SS,         # K remains unchanged
            A_plus_simple(A, C, L) -0.99*A-0.01*p.A_SS                # A remains unchanged
            # production_simple(K, L) - C - G-0.99*K-0.01*K_SS,         # K remains unchanged
            # A_plus_simple(A, C, L) - A-0.99*A-0.01*A_SS                # A remains unchanged
        ]

    # Choose a guess near steady state if possible
    # These SS values should exist in p (B_econparameters)
    C_guess = 1.0    # rough guess
    L_guess = 1.0
    G_guess = 0.2 

    x0 = np.array([C_guess, L_guess, G_guess])
    bounds = [(1e-8, 3), (1e-8, 3), (1e-8, 3)]

    # Set up the optimization (minimize negative utility for maximization)
    opt = minimize(
        lambda x: -utility_simple(x[0], x[1], x[2]),
        x0,
        bounds=bounds,
        constraints={"type": "eq", "fun": constraint_eqs},
        options={"ftol": 1e-9, "maxiter": 200}
    )

    C_opt, L_opt, G_opt = opt.x
    # util_value = utility_simple(C_opt, L_opt, G_opt)

    return C_opt, L_opt, G_opt



C_optmized, L_optimized, G_optimized = maximize_static_utility(p.K_SS, p.A_SS)
print("C_optmized, L_optimized, G_optimized", C_optmized, L_optimized, G_optimized)





def load_or_create_initial_solutions(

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
    

):
    """
    Initialize or load V_grid and policy indices, and ensure they are feasible
    on the (K, A) grid. Returns V_grid, best_i_* and their float copies.
    """
    solution_directory = "Contingent Solutions" if ContingentOrNoRegret == "Contingent" else "No Regret Solutions"
    os.makedirs(solution_directory, exist_ok=True)
    if (
        os.path.exists(os.path.join(solution_directory, "Z_V_grid_L.npy"))
        and os.path.exists(os.path.join(solution_directory, "Z_best_i_C_L.npy"))
        and os.path.exists(os.path.join(solution_directory, "Z_best_i_L_L.npy"))    
        and os.path.exists(os.path.join(solution_directory, "Z_best_i_G_L.npy"))
        and os.path.exists(os.path.join(solution_directory, "Z_best_i_A_Change_Toward_Low_L.npy"))
        and os.path.exists(os.path.join(solution_directory, "Z_V_grid_H.npy"))
        and os.path.exists(os.path.join(solution_directory, "Z_best_i_C_H.npy"))
        and os.path.exists(os.path.join(solution_directory, "Z_best_i_L_H.npy"))
        and os.path.exists(os.path.join(solution_directory, "Z_best_i_G_H.npy"))
        and os.path.exists(os.path.join(solution_directory, "Z_best_i_A_Change_Toward_Low_H.npy"))
    ):
        V_grid_L_candidate = np.load(os.path.join(solution_directory, "Z_V_grid_L.npy"))
        best_i_C_L_candidate = np.load(os.path.join(solution_directory, "Z_best_i_C_L.npy"))
        best_i_L_L_candidate = np.load(os.path.join(solution_directory, "Z_best_i_L_L.npy"))
        best_i_G_L_candidate = np.load(os.path.join(solution_directory, "Z_best_i_G_L.npy"))
        best_i_A_Change_Toward_Low_L_candidate = np.load(os.path.join(solution_directory, "Z_best_i_A_Change_Toward_Low_L.npy"))
        V_grid_H_candidate = np.load(os.path.join(solution_directory, "Z_V_grid_H.npy"))
        best_i_C_H_candidate = np.load(os.path.join(solution_directory, "Z_best_i_C_H.npy"))
        best_i_L_H_candidate = np.load(os.path.join(solution_directory, "Z_best_i_L_H.npy"))
        best_i_G_H_candidate = np.load(os.path.join(solution_directory, "Z_best_i_G_H.npy"))
        best_i_A_Change_Toward_Low_H_candidate = np.load(os.path.join(solution_directory, "Z_best_i_A_Change_Toward_Low_H.npy"))

        if V_grid_L_candidate.shape == (n_K_grid, n_A_grid) :
            V_grid_L = V_grid_L_candidate
            best_i_C_L = best_i_C_L_candidate
            best_i_L_L = best_i_L_L_candidate
            best_i_G_L = best_i_G_L_candidate
            best_i_A_Change_Toward_Low_L = best_i_A_Change_Toward_Low_L_candidate
            V_grid_H = V_grid_H_candidate
            best_i_C_H = best_i_C_H_candidate
            best_i_L_H = best_i_L_H_candidate
            best_i_G_H = best_i_G_H_candidate
            best_i_A_Change_Toward_Low_H = best_i_A_Change_Toward_Low_H_candidate

            loaded = True
            print("Value functions and policies loaded")

        else:
            loaded = False

    else:
        loaded = False

    if not loaded:

        V_grid_L = np.zeros((n_K_grid, n_A_grid))
        best_i_C_L = np.zeros((n_K_grid, n_A_grid), dtype=int)
        best_i_L_L = np.zeros((n_K_grid, n_A_grid), dtype=int)
        best_i_G_L = np.zeros((n_K_grid, n_A_grid), dtype=int)
        best_i_A_Change_Toward_Low_L = np.zeros((n_K_grid, n_A_grid), dtype=int)

        V_grid_H = np.zeros((n_K_grid, n_A_grid))
        best_i_C_H = np.zeros((n_K_grid, n_A_grid), dtype=int)
        best_i_L_H = np.zeros((n_K_grid, n_A_grid), dtype=int)
        best_i_G_H = np.zeros((n_K_grid, n_A_grid), dtype=int)
        best_i_A_Change_Toward_Low_H = np.zeros((n_K_grid, n_A_grid), dtype=int)        


        for i_K, K in enumerate(K_grid):
            for i_A, A in enumerate(A_grid):
                C, L, G = maximize_static_utility(K, A)
                # print("C, L, G", C, L, G)

                V_grid_L[i_K, i_A] = f.utility(C, L, G, p.sigma, p.kappa, p.psi, p.theta_SS, p.xi)/(1-p.beta)
                best_i_C_L[i_K, i_A] = int(np.argmin(np.abs(C_grid - C)))
                best_i_L_L[i_K, i_A] = int(np.argmin(np.abs(L_grid - L)))
                best_i_G_L[i_K, i_A] = int(np.argmin(np.abs(G_grid - G)))
                best_i_A_Change_Toward_Low_L[i_K, i_A] = int(np.argmin(np.abs(A_Change_Toward_Low_grid - 0.)))

                V_grid_H[i_K, i_A] = f.utility(C, L, G, p.sigma, p.kappa, p.psi, p.theta_SS, p.xi)/(1-p.beta)
                best_i_C_H[i_K, i_A] = int(np.argmin(np.abs(C_grid - C)))
                best_i_L_H[i_K, i_A] = int(np.argmin(np.abs(L_grid - L)))
                best_i_G_H[i_K, i_A] = int(np.argmin(np.abs(G_grid - G)))
                best_i_A_Change_Toward_Low_H[i_K, i_A] = int(np.argmin(np.abs(A_Change_Toward_Low_grid - 0.)))




        # V_grid_L = (
        #     np.ones((n_K_grid, n_A_grid))
        #     * f.utility(
        #         p.C_SS,
        #         p.L_SS,
        #         p.G_SS,
        #         p.sigma,
        #         p.kappa,
        #         p.psi,
        #         p.theta_SS,
        #         p.xi,
        #     )
        #     / (1 - p.beta)
        # )

        # i_C_SS = int(np.argmin(np.abs(C_grid - p.C_SS)))
        # i_L_SS = int(np.argmin(np.abs(L_grid - p.L_SS)))
        # # i_L_SS =0
        # i_G_SS = int(np.argmin(np.abs(G_grid - p.G_SS)))
        # # i_G_SS =0
        # i_A_Change_Toward_Low_SS = int(np.argmin(np.abs(A_Change_Toward_Low_grid - 0.)))
        
        # print("load or create initial solutions: i_C_SS, i_L_SS, i_G_SS, i_A_Change_Toward_Low_SS", i_C_SS, i_L_SS, i_G_SS, i_A_Change_Toward_Low_SS)


        # best_i_C_L = np.full((n_K_grid, n_A_grid), i_C_SS, dtype=int)
        # best_i_L_L = np.full((n_K_grid, n_A_grid), i_L_SS, dtype=int)
        # best_i_G_L = np.full((n_K_grid, n_A_grid), i_G_SS, dtype=int)
        # best_i_A_Change_Toward_Low_L = np.full((n_K_grid, n_A_grid), i_A_Change_Toward_Low_SS, dtype=int)


        # for i_K, K in enumerate(K_grid):
        #     for i_A, A in enumerate(A_grid):
        #         i_C = best_i_C_L[i_K, i_A]
        #         i_L = best_i_L_L[i_K, i_A]
        #         i_G = best_i_G_L[i_K, i_A]


        #         C = C_grid[i_C]
        #         L = L_grid[i_L]
        #         G = G_grid[i_G]

        #         # Y = Y_grid[i_K, i_L]
        #         Y = f.production(K, L, p.alpha, p.delta)
                

        #         K_plus = Y - C - G
        #         # A_plus = A_plus_grid[i_A, i_C, i_L]
        #         A_plus = f.A_plus(A, C, L, p.sigma, p.kappa, p.psi, p.beta)

        #         max_tries = 10000
        #         tries = 0
        #         while not (
        #             A_plus <= A_grid[n_A_grid - 1]
        #             and A_plus >= A_grid[0]
        #             and K_plus <= K_grid[n_K_grid - 1]
        #             and K_plus >= K_grid[0]
        #         ) and tries <= max_tries:
        #             tries += 1
        #             i_C = np.random.randint(0, n_C_grid)
        #             C = C_grid[i_C]
        #             i_L = np.random.randint(0, n_L_grid)
        #             L = L_grid[i_L]
        #             i_G = np.random.randint(0, n_G_grid)
        #             G = G_grid[i_G]

        #             # Y = Y_grid[i_K, i_L]
        #             Y = f.production(K, L, p.alpha, p.delta)
                    
        #             K_plus = Y - C - G
        #             # A_plus = A_plus_grid[i_A, i_C, i_L]
        #             A_plus = f.A_plus(A, C, L, p.sigma, p.kappa, p.psi, p.beta)

        #             if (
        #                 A_plus <= A_grid[n_A_grid - 1]
        #                 and A_plus >= A_grid[0]
        #                 and K_plus <= K_grid[n_K_grid - 1]
        #                 and K_plus >= K_grid[0]
        #             ):
        #                 best_i_C_L[i_K, i_A] = i_C
        #                 best_i_L_L[i_K, i_A] = i_L
        #                 best_i_G_L[i_K, i_A] = i_G

        #             if tries == max_tries:
        #                 print("max tries")

        # V_grid_H = (
        #     np.ones((n_K_grid, n_A_grid))
        #     * f.utility(
        #         p.C_SS,
        #         p.L_SS,
        #         p.G_SS,
        #         p.sigma,
        #         p.kappa,
        #         p.psi,
        #         p.theta_SS,
        #         p.xi,
        #     )
        #     / (1 - p.beta)
        # )

        # i_C_SS = int(np.argmin(np.abs(C_grid - p.C_SS)))
        # i_L_SS = int(np.argmin(np.abs(L_grid - p.L_SS)))
        # # i_L_SS =0
        # i_G_SS = int(np.argmin(np.abs(G_grid - p.G_SS)))
        # # i_G_SS =0
        
        # i_A_Change_Toward_Low_SS = int(np.argmin(np.abs(A_Change_Toward_Low_grid - 0.)))

        
        # best_i_C_H = np.full((n_K_grid, n_A_grid), i_C_SS, dtype=int)
        # best_i_L_H = np.full((n_K_grid, n_A_grid), i_L_SS, dtype=int)
        # best_i_G_H = np.full((n_K_grid, n_A_grid), i_G_SS, dtype=int)
        # best_i_A_Change_Toward_Low_H = np.full((n_K_grid, n_A_grid), i_A_Change_Toward_Low_SS, dtype=int)


        # for i_K, K in enumerate(K_grid):
        #     for i_A, A in enumerate(A_grid):
        #         i_C = best_i_C_H[i_K, i_A]
        #         i_L = best_i_L_H[i_K, i_A]
        #         i_G = best_i_G_H[i_K, i_A]


        #         C = C_grid[i_C]
        #         L = L_grid[i_L]
        #         G = G_grid[i_G]

        #         # Y = Y_grid[i_K, i_L]
        #         Y = f.production(K, L, p.alpha, p.delta)
        #         K_plus = Y - C - G
        #         # A_plus = A_plus_grid[i_A, i_C, i_L]
        #         A_plus = f.A_plus(A, C, L, p.sigma, p.kappa, p.psi, p.beta)

        #         max_tries = 10000
        #         tries = 0
        #         while not (
        #             A_plus <= A_grid[n_A_grid - 1]
        #             and A_plus >= A_grid[0]
        #             and K_plus <= K_grid[n_K_grid - 1]
        #             and K_plus >= K_grid[0]
        #         ) and tries <= max_tries:
        #             tries += 1
        #             i_C = np.random.randint(0, n_C_grid)
        #             C = C_grid[i_C]
        #             i_L = np.random.randint(0, n_L_grid)
        #             L = L_grid[i_L]
        #             i_G = np.random.randint(0, n_G_grid)
        #             G = G_grid[i_G]

        #             # Y = Y_grid[i_K, i_L]    
        #             Y = f.production(K, L, p.alpha, p.delta)    
        #             K_plus = Y - C - G
        #             # A_plus = A_plus_grid[i_A, i_C, i_L]
        #             A_plus = f.A_plus(A, C, L, p.sigma, p.kappa, p.psi, p.beta)

        #             if (
        #                 A_plus <= A_grid[n_A_grid - 1]
        #                 and A_plus >= A_grid[0]
        #                 and K_plus <= K_grid[n_K_grid - 1]
        #                 and K_plus >= K_grid[0]
        #             ):
        #                 best_i_C_H[i_K, i_A] = i_C
        #                 best_i_L_H[i_K, i_A] = i_L
        #                 best_i_G_H[i_K, i_A] = i_G

        #             if tries == max_tries:
        #                 print("max tries")

                

    return V_grid_L, best_i_C_L, best_i_L_L, best_i_G_L, best_i_A_Change_Toward_Low_L, V_grid_H, best_i_C_H, best_i_L_H, best_i_G_H, best_i_A_Change_Toward_Low_H

