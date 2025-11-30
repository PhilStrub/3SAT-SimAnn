import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from plotting import scat_plot_3D, animate_3D
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as mpatches
import time
from SimAnn_v2 import simann
from KSAT_v3 import KSAT

## We not try to find the best parameters to use for SimAnn to solve 3SAT, 
## based on its properties and simulation.

## We first compute the mean delta costs proposed by each move as the problem size increases
## note the initial parameters are completely arbitrary but do not influence the oservations
mcmc_steps = 500
anneal_steps = 20
beta0 = 1.0
beta1 = 100.0

Ν = 200
M = [m for m in range(200, 1500, 50)]
mean_delta_costs = []
for m in M:
    ksat = KSAT(N, m, 3)
    result = SimAnn_v2.simann(ksat,
                          mcmc_steps = mcmc_steps, anneal_steps = anneal_steps,
                          beta0 = beta0, beta1 = beta1,
                          track_delta_cost=True,
                          debug_delta_cost = False, # set to True to enable the check
                          lower_bound_cost = 0,
                          verbose = True)
    
    mean_delta_costs.append(np.mean(result.deltas))
    
print(mean_delta_costs)
plt.clf()
plt.title("Mean delta costs of move proposed\n"
          "as problem size increases")
plt.plot(M, mean_delta_costs, "-", color='blue')
plt.show()

## Uncomment the following line to save the figure
# plt.savefig('Mean delta costs for growing M', dpi=300)



## Having identified the average delta cost per move, we run SimAnn for a 
## range of feasible values for ann_steps, beta1, mcmc_steps and for arbitrary 
## values of beta0, N and M, considering that for N = 200, M = 600, average delta_c ≈ 1.75
 
ann_steps_values = np.arange(10, 31, 5)
beta1_values = np.arange(2.0, 10.0, 0.5)
mcmc_steps_values = np.linspace(100, 1600, 16, dtype=int)
N = 200
M = 600

def parameters_test(N, M, beta0, ann_steps_values, mcmc_steps_values, beta1_values):
    l = []
    for anneal_steps in ann_steps_values:
        for mcmc_steps in mcmc_steps_values:
                for beta1 in beta1_values:
                    
                    obs = []
                    
                    t0 = time.time()
                    ksat = KSAT(N, M, 3, seed=989898)
                    res = simann(ksat, mcmc_steps = mcmc_steps, anneal_steps = anneal_steps,
                                 beta0 = beta0, beta1 = beta1,
                                 seed=989898,
                                 debug_delta_cost = False,
                                 lower_bound_cost = 0,
                                 verbose = False)
                    t1 = time.time()
                    
                    runtime = t1-t0
                    obs = [anneal_steps, mcmc_steps, beta0, beta1, res.success, runtime]
                    l.append(obs)
            
    df = pd.DataFrame(l, columns=['anneal_steps', 'mcmc_steps', 'beta0','beta1','success', 'runtime'])
    
    return df

df = parameters_test(N, M, 0.1, ann_steps_values, mcmc_steps_values, beta1_values)



## We plot the runtime against the parameters' values, with color representing 
## the annealing steps
fig, ax = scat_plot_3D(X=df.loc[:, 'mcmc_steps'], 
                       Y=df.loc[:, 'beta1'], 
                       C=df.loc[:, 'anneal_steps'], 
                       Z=df.loc[:, 'runtime'], 
                       color_description='Number of annealing steps')

ax.set_xlabel("mcmc steps")
ax.set_ylabel("β1 value")
ax.set_zlabel("runtime")
ax.set_title("Runtime of SimAnn solving 3-SAT\n" \
             "for different values of its parameters")

## Uncomment the following line to save the 3D scatter-plot as a rotating gif 
# animate_3D(fig, ax, name='Runtime_given_anneal_steps.gif')



## We plot the runtime against the parameters' values, with color representing 
## whether a solution was found by the algorithm 
fig, ax = scat_plot_3D(X=df.loc[:, 'mcmc_steps'], 
                       Y=df.loc[:, 'beta1'], 
                       C=df.loc[:, 'success'], 
                       Z=df.loc[:, 'runtime'], 
                       cmap = "coolwarm_r")

blu_patch = mpatches.Patch(color='#3B4CC0', label='Success')
red_patch = mpatches.Patch(color='#B40426', label='Failure')
ax.legend(handles=[blu_patch, red_patch], loc='upper right')

ax.set_xlabel("mcmc steps")
ax.set_ylabel("β1 value")
ax.set_zlabel("runtime")
ax.set_title("Runtime of SimAnn solving 3-SAT\n" \
             "for different values of its parameters")

## Uncomment the following line to save the 3D scatter-plot as a rotating gif 
# animate_3D(fig, ax, name='Runtime_given_success.gif')



## We identify the top 10% successful parameters' choices with respect to runtime
successful = df['success'] == True
q10 = df.loc[successful, 'runtime'].quantile(0.10)
print(df.loc[successful & (df['runtime'] < q10)])


