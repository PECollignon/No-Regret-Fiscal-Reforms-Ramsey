import numpy as np
from numba import njit



@njit
def utility(C, L, G, sigma, kappa, psi, theta, xi):
  # Utility from private consumption
    if C <= 0.0:
        u_C = -1e100
    elif sigma == 1.0:
        u_C = np.log(C)
    else:
        u_C = (C ** (1.0 - sigma)) / (1.0 - sigma)

    # Disutility from labor
    if L <= 0.0:
        v_L = 1e100
    else:
        v_L = kappa * (L ** (1.0 + psi)) / (1.0 + psi)

    # Utility from public good
    if G <= 0.0:
        w_G = -1e100
    elif xi == 1.0:
        w_G =  theta *np.log(G)
    else:
        w_G = theta * (G ** (1.0 - xi)) / (1.0 - xi)

    return u_C - v_L + w_G

@njit
def production(K,L,alpha,delta):
    if K <= 0.0 or L <= 0.0:
        return -1e100

    else:
        return K**alpha * L**(1 - alpha)+(1-delta)*K


@njit
def A_plus(A, C, L, sigma, kappa, psi, beta):
    return (A - C ** (1.0 - sigma) + kappa * L ** (1.0 + psi)) / beta


@njit
def Value_of_debt(A, K, C, L, sigma, alpha, delta):
    return A*C**sigma -K*( alpha*K**(alpha-1) * L**(1-alpha) + (1-delta))



@njit
def tax_rate_labour_income(K,C,L,alpha,sigma,kappa,psi):
    return 1 -  kappa*L**(psi)/ ( C**(-sigma) *   (1-alpha)*K**alpha * L**(- alpha) )  



@njit
def tax_rate_capital(K,L,C_minus_one,C,sigma,alpha,delta,beta):
    return 1- C_minus_one**(-sigma) * C**sigma / beta / (alpha*K**(alpha-1) * L**(1-alpha) + (1-delta)) 



@njit
def interp_bilinear(K, A, K_grid, A_grid, V_grid):
    """
    Bilinear interpolation of V on the (K, A) grid at point (K, A).

    Parameters
    ----------
    K : float
        Capital value.
    A : float
        A value.
    K_grid : 1D array
        Grid of capital values (monotonic).
    A_grid : 1D array
        Grid of A values (monotonic).
    V_grid : 2D array
        Values on the grid; V_grid[i_K, i_A] corresponds to (K_grid[i_K], A_grid[i_A]).


    Returns
    -------
    float
        Interpolated value. If (K, A) is outside the grid, returns -1e1000.
    """
    n_K = K_grid.shape[0]
    n_A = A_grid.shape[0]
    if n_K < 2 or n_A < 2:
        return V_grid[0, 0]

    K_lo = K_grid[0]
    K_hi = K_grid[n_K - 1]
    A_lo = A_grid[0]
    A_hi = A_grid[n_A - 1]
    # Outside grid: return extremely negative value
    if K < K_lo or K > K_hi or A < A_lo or A > A_hi:
        return -1e1000 - 1e1000 * abs(K - K_lo) - 1e1000 * abs(K - K_hi) - 1e1000 * abs(A - A_lo) - 1e1000 * abs(A - A_hi)

    # Find cell index for K: largest i such that K_grid[i] <= K
    i_K = int(np.floor((K - K_lo) / (K_hi - K_lo) * (n_K - 1)))
    # Find cell index for A: largest i such that A_grid[i] <= A
    i_A = int(np.floor((A - A_lo) / (A_hi - A_lo) * (n_A - 1)))


    K0 = K_grid[i_K]
    K1 = K_grid[i_K + 1]
    A0 = A_grid[i_A]
    A1 = A_grid[i_A + 1]

    # Weights (0 if step is zero to avoid div by zero)
    dK = K1 - K0
    dA = A1 - A0
    t = (K - K0) / dK if dK > 0.0 else 0.0
    s = (A - A0) / dA if dA > 0.0 else 0.0

    # Bilinear: (1-t)(1-s)*V00 + (1-t)s*V01 + t(1-s)*V10 + t*s*V11
    V00 = V_grid[i_K, i_A]
    V01 = V_grid[i_K, i_A + 1]
    V10 = V_grid[i_K + 1, i_A]
    V11 = V_grid[i_K + 1, i_A + 1]

    return (1.0 - t) * (1.0 - s) * V00 + (1.0 - t) * s * V01 + t * (1.0 - s) * V10 + t * s * V11


 # Function: given (K, A), compute (C, L, G) that maximize utility under the constraint that next period's K and A are unchanged


# C_SS, L_SS, G_SS = maximize_static_utility_same_KA(p.K_SS, p.A_SS)
# print("C_SS, L_SS, G_SS", C_SS, L_SS, G_SS)
