import SimAnn_v2
from KSAT_v3 import KSAT
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8')

## Generate a problem to solve.
# This generates a K-SAT instance with N variables and M Clauses
N = 200
M = 800
ksat = KSAT(N, M, 3, seed=989898)

## Optimize it.
mcmc_steps = 600
anneal_steps = 20
beta0 = 0.1
beta1 = 7.0

result = SimAnn_v2.simann(ksat,
                     mcmc_steps = mcmc_steps, anneal_steps = anneal_steps,
                     beta0 = beta0, beta1 = beta1,
                     seed = 989898,
                     debug_delta_cost = False, # set to True to enable the check
                     lower_bound_cost = 0,
                     verbose = True) # set false to suppress print calls

plt.clf()
plt.title(f"Acceptance Rate \n" \
          f"with β0 = {beta0}, β1 = {beta1}, mcmc steps = {mcmc_steps}, annealing steps = {anneal_steps} \n" \
          f" With Parameters N = {N}, M = {M}")
plt.xlabel("Annealing steps")
plt.ylabel("Acceptance rate")
plt.plot(result.acc_rates, "-", color='red')

## Uncomment the following line to save the figure
# plt.savefig(f'Acceptance rates with N = {N}, M = {M}', dpi=300)



# %% Plotting the final best cost as the problem size increases
import SimAnn_v2
from KSAT_v3 import KSAT
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8')

mcmc_steps = 600
anneal_steps = 20
beta0 = 0.1
beta1 = 7.0

N = 200
M = [m for m in range(200, 1500, 10)]
best_costs = []

for m in M:
    ksat = KSAT(N, m, 3, seed=989898)
    result = SimAnn_v2.simann(ksat,
                          mcmc_steps = mcmc_steps, anneal_steps = anneal_steps,
                          beta0 = beta0, beta1 = beta1,
                          debug_delta_cost = False, # set to True to enable the check
                          lower_bound_cost = 0,
                          verbose = True) # set false to suppress print calls
    
    best_costs.append(result.best_c)

plt.clf()
plt.title("Final cost found by SimAnn\n"
          "as problem size increases")
plt.plot(M, best_costs, "-", color='blue')

## Uncomment the following line to save the figure
# plt.savefig('Final cost found by SimAnn for growing M', dpi=300)




