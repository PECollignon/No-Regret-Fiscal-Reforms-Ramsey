import B_functions as f
import numpy as np

beta = 0.96
sigma = 1.
psi = 2.
xi= 1.
alpha = 0.33

L_SS=1.
RatioKY_SS=3.
ShareGovSpending_SS=0.2
#  Net of taxe nominal value of debt in the beginning of a period
RatioDebtGDP_SS=0.75


#  To get persistent shocks
AverageTimeLow=6.
AverageTimeHigh=4.

coefficient_of_variation_of_the_shocks = 0.5



K_SS=RatioKY_SS**(1/(1-alpha))

delta=1-1/beta+alpha *K_SS **(alpha-1)   #depreciation

G_SS=K_SS **  alpha *  ShareGovSpending_SS

C_SS= K_SS **  alpha  - G_SS - delta * K_SS


F_L_SS=C_SS +G_SS - K_SS *(1/beta-1)

tax_labor_SS = ( G_SS + (1/beta-1)*K_SS**alpha*ShareGovSpending_SS) / (F_L_SS)

kappa=C_SS**(1-sigma)  - (1-beta)*C_SS**(-sigma)*( K_SS/beta + RatioDebtGDP_SS * K_SS **  alpha)


# print(K_SS)
# print(kappa)

A_SS=(C_SS**(1-sigma)-kappa)/(1-beta)

print(A_SS)

theta_SS_2=   ( (1+xi) + (sigma-1) *kappa )/ ( (1+xi) + (sigma-1) * ( C_SS+G_SS- K_SS*(1/beta-1) ) *C_SS**(-sigma))*C_SS**(-sigma)


theta_SS= ( C_SS**(-sigma)* ( (1-sigma)*kappa-(1+psi) ) ) / ( G_SS**(-xi)* ((1-sigma)*C_SS**(-sigma)*F_L_SS - (1+psi) ) )




V_SS=f.utility(C_SS, L_SS, G_SS, sigma, kappa, psi, theta_SS, xi)/(1-beta)
B_SS=f.Value_of_debt(A_SS, K_SS, C_SS, L_SS, sigma, alpha, delta)




# e.g. War for x years and peace for y years
p_LL=1-1/AverageTimeLow
p_LH=1/AverageTimeLow

p_HH=1-1/AverageTimeHigh
p_HL=1/AverageTimeHigh

 #dispersion around theta_SS

size_of_shocks = coefficient_of_variation_of_the_shocks  / (  AverageTimeHigh/(AverageTimeHigh+AverageTimeLow) *  AverageTimeLow/(AverageTimeHigh+AverageTimeLow)   )**0.5

theta_L=theta_SS*(1-size_of_shocks*AverageTimeHigh/(AverageTimeHigh+AverageTimeLow))
theta_H=theta_SS*(1+size_of_shocks*AverageTimeLow/(AverageTimeHigh+AverageTimeLow))


print("beta = ", beta)
print("psi = ", psi)
print("sigma = ", sigma)
print("xi = ", xi)
print("alpha = ", alpha)

print("delta = ", delta)
print("kappa = ", kappa)
print("L_SS = ", L_SS)
print("theta_SS = ", theta_SS)
print("size_of_shocks = ", size_of_shocks)
print("coefficient_of_variation_of_the_shocks = ", coefficient_of_variation_of_the_shocks)
print("theta_L = ", theta_L)
print("theta_H = ", theta_H)
print("p_LL = ", p_LL)
print("p_LH = ", p_LH)
print("p_HH = ", p_HH)
print("p_HL = ", p_HL)

print("RatioKY_SS = ", RatioKY_SS)
print("ShareGovSpending_SS = ", ShareGovSpending_SS)
print("RatioDebtGDP_SS = ", RatioDebtGDP_SS)
print("AverageTimeLow = ", AverageTimeLow)
print("AverageTimeHigh = ", AverageTimeHigh)

print("V_SS = ", V_SS)
print("B_SS = ", B_SS)
print("A_SS = ", A_SS)
print("K_SS = ", K_SS)
print("G_SS = ", G_SS)
print("C_SS = ", C_SS)
print("F_L_SS = ", F_L_SS)
print("tax_labor_SS = ", tax_labor_SS)




import numpy as np
from scipy.optimize import minimize

production_simple = lambda K, L: f.production(K, L, alpha, delta)
A_plus_simple = lambda A, C, L: f.A_plus(A, C, L, sigma, kappa, psi, beta)
utility_simple = lambda C, L, G: f.utility(C, L, G, sigma, kappa, psi, theta_SS, xi)


def maximize_static_utility_same_KA(K, A):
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
            production_simple(K, L) - C - G-0.99*K-0.01*K_SS,         # K remains unchanged
            A_plus_simple(A, C, L) -0.99*A-0.01*A_SS                # A remains unchanged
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

print("K_SS, A_SS", K_SS, A_SS)

C_optmized, L_optimized, G_optimized = maximize_static_utility_same_KA(K_SS, A_SS)
print("C_optmized, L_optimized, G_optimized", C_optmized, L_optimized, G_optimized)