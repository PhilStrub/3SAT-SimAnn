import numpy as np
from SimAnn_v2 import simann
from KSAT_v3 import KSAT
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8')

## We want to study the probability of solving a random instance of 3-SAT as
## the problem size increases
N = np.arange(200, 801, 100) # we now consider different values of N
M = np.arange(200, 1001, 50)
n_instances = 30 

## We run n times SimAnn for each problem size and compute the empirical probabilities
def emp_prob_test(N, M, n_instances=30,
                  mcmc_steps = 600,
                  anneal_steps = 20,
                  beta0 = 0.1,
                  beta1 = 7.0,
                  plots = False): # set to True to produce and save plots for each value of N

    len_N = len(N)
    len_M = len(M)
    emp_prob_array = np.zeros((len_M, len_N))

    for i in range(len_N):
        for j in range(len_M):
            solved_instances = 0
            for k in range(n_instances):
                ksat = KSAT(N[i], M[j], 3)
                res = simann(ksat, mcmc_steps = mcmc_steps, anneal_steps = anneal_steps,
                             beta0 = beta0, beta1 = beta1,
                             lower_bound_cost = 0,
                             debug_delta_cost = False,
                             verbose = False)
                if res.best_c == 0:
                    solved_instances += 1
            emp_prob_array[j,i] = (solved_instances/n_instances)
        
        ## if plots is True we produce and save plots of the empirical probabilities
        ## found for each value of N, highlighting the algorithmic threshold
        if plots == True:
            plt.clf()
            plt.plot(M, emp_prob_array[:,i], color='midnightblue')
            plt.title(f'Empirical probability of success with N={N[i]}\n' \
                    'as the number of clauses increases')
            plt.ylabel('Empirical Probability of Success')
            plt.xlabel('Number of Clauses')
            
            ## We identify the algorithmic threshold
            emp_prob_array_i = emp_prob_array[:,i]
            
            ## If the the algorithmic threshold is surpassed in the range of M we took 
            ## in consideration, we plot the first value of M for which P(M, N) < 0.5
            if emp_prob_array_i[-1] < 0.5:
                
                emp_prob_array_i[emp_prob_array_i >= 0.5] -= 1
        
                argmin = emp_prob_array_i.argmin() + 1
                y_star = emp_prob_array_i[argmin]
                threshold = M[argmin]
                print(f'threshold for N = {N[i]}: {threshold}')
                
                plt.scatter([threshold], [y_star], color='red', s=100, zorder=5) 
                plt.axvline(x=threshold, color='red', linestyle='--', linewidth=1, alpha=0.8)  # Vertical line to x-axis
                
                emp_prob_array_i[emp_prob_array_i >= 0.5] += 1
                
            plt.savefig(f'Empirical probability with N={N[i]} v2', dpi=300)
        
    return emp_prob_array

emp_prob_array_v2 = emp_prob_test(N, M, n_instances=30, plots=True)


