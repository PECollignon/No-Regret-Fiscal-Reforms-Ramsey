import C_functions as f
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
size_of_shocks=1.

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





# # Transition matrix for persistent shocks
# TM=np.zeros((2,2)) 

# # e.g. War for x years and peace for y years
# TM[0,0]=1-1/AverageTimeLow
# TM[0,1]=1/AverageTimeLow

# TM[1,1]=1-1/AverageTimeHigh
# TM[1,0]=1/AverageTimeHigh

# e.g. War for x years and peace for y years
p_LL=1-1/AverageTimeLow
p_LH=1/AverageTimeLow

p_HH=1-1/AverageTimeHigh
p_HL=1/AverageTimeHigh

 #dispersion around theta_SS

theta_L=theta_SS*(1-size_of_shocks*AverageTimeHigh/(AverageTimeHigh+AverageTimeLow))
theta_H=theta_SS*(1+size_of_shocks*AverageTimeLow/(AverageTimeHigh+AverageTimeLow))




# print(C_SS**(-sigma))
# print(theta_SS*G_SS**(-xi))


# print(theta_SS_2*G_SS**(-xi))
