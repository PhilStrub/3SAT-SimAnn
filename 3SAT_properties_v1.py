from SimAnn_v2 import simann
from KSAT_v3 import KSAT
import matplotlib.pyplot as plt
import numpy as np
plt.style.use('seaborn-v0_8')

## We want to study the probability of solving a random instance of 3-SAT as
## the problem size increases

N = 200 # we keep N fixed
M = [n for n in range(200,1001,50)] 

## We run n times SimAnn for each problem size and compute the empirical probabilities
n_instances = 30 

mcmc_steps = 600
anneal_steps = 20
beta0 = 0.1
beta1 = 7.0

emp_prob = [] # initialize a list of the empirical probabilites

for m in M:
    solved_instances = 0
    for k in range(n_instances):
        ksat = KSAT(N, m, 3)
        res = simann(ksat, mcmc_steps = mcmc_steps, anneal_steps = anneal_steps,
                            beta0 = beta0, beta1 = beta1,
                            debug_delta_cost = False,
                            lower_bound_cost = 0,
                            verbose = True) # set false to suppress print calls
        if res.success == True:
            solved_instances += 1
    emp_prob.append(solved_instances/n_instances)


plt.clf()    
plt.plot(M, emp_prob, color="midnightblue")
plt.title('Empirical probability of solving 3-SAT with 200 variables\n' \
          'as the number of clauses increases')
plt.ylabel('Empirical Probability of Success')
plt.xlabel('Number of Clauses')
plt.savefig('Empirical_probability_v1', dpi=300)


## We identify the algorithmic threshold 
emp_prob_array = np.array(emp_prob)

emp_prob_array[emp_prob_array >= 0.5] -= 1

argmin = emp_prob_array.argmin() + 1
y_star = emp_prob_array[argmin]
threshold = M[argmin]
print(threshold)

emp_prob_array[emp_prob_array >= 0.5] += 1

plt.scatter([threshold], [y_star], color='red', s=100, zorder=5) 
plt.axvline(x=threshold, color='red', linestyle='--', linewidth=1, alpha=0.8)  # Vertical line to x-axis

## Uncomment the following line to save the figure
# plt.savefig(f'Empirical probability with N={200}  v1', dpi=300)

    


