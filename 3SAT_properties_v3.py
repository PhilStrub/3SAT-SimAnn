import numpy as np
from SimAnn_v2 import simann
from KSAT_v3 import KSAT
import matplotlib.pyplot as plt
from plotting import surf_plot_3D, animate_3D
from matplotlib import cm
from scipy.optimize import minimize
plt.style.use('seaborn-v0_8')

## We want to study the probability of solving a random instance of 3-SAT as
## the problem size increases

N = np.arange(200, 1001, 25) # we now consider diferent values of N 
M = np.arange(200, 1001, 25)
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
                if res.success == True:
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
            
            emp_prob_array_i[emp_prob_array_i >= 0.5] -= 1
    
            argmin = emp_prob_array_i.argmin() + 1
            
            ## If the the algorithmic threshold is surpassed in the range of M we took 
            ## in consideration, we plot the first value of M for which P(M, N) < 0.5
            if argmin < len(M):
                y_star = emp_prob_array_i[argmin]
                threshold = M[argmin]
                print(f'threshold for N = {N[i]}: {threshold}')
                
                plt.scatter([threshold], [y_star], color='red', s=100, zorder=5) 
                plt.axvline(x=threshold, color='red', linestyle='--', linewidth=1, alpha=0.8)  
                plt.savefig(f'Empirical probability with N={N[i]}', dpi=300)
                
            emp_prob_array_i[emp_prob_array_i >= 0.5] += 1
        
    return emp_prob_array

## Uncomment the following line to run the sampling peocess with emp_prob_test 
# emp_prob_array_v3 = emp_prob_test(N, M, n_instances=30)

## Uncomment the following line to load the data without having to run emp_prob_test again
emp_prob_array_v3 = np.load('emp_prob_array_v3.npy')



## First we plot the empirical probabilities as a function of N and M, restricting 
## the plot to values of variables and clauses for which M/N is high 
N_grid = np.arange(200, 701, 25)
M_grid  = np.arange(500, 1001, 25)
N_grid, M_grid = np.meshgrid(N_grid, M_grid)
Z = emp_prob_array_v3[12:, :21]

plt.clf()

## Uncomment the following line to show the contour plot
# plt.contour(N, M, Z, 50, cmap=cm.coolwarm)

## Uncomment the following line to show the 3D surface plot
fig, ax = surf_plot_3D(N_grid, M_grid, Z, color_description='P(M, N)')
ax.set_xlabel("Variables")
ax.set_ylabel("Clauses")
ax.set_title("Empirical probability of solving 3-SAT with SimAnn\n" \
             "as a function of M and N")

## Uncomment the following line to save the 3D surface plot as a rotating gif
# animate_3D(fig, ax, name='empirical_probabilities_surface_v3.gif')
    
plt.show()



## Secondly, we plot the all collapsed datapoints for the rescaled parameter M/N
parameters_rescaled = []
for i in range(len(M)):
    for j in range(len(N)):
        parameters_rescaled.append(M[i]/N[j])
        
X = np.array(parameters_rescaled)
Y = emp_prob_array_v3.ravel()
    
plt.clf()
plt.plot(X, Y, 'o', color='indianred')
plt.xlabel('Clauses/Variables ratio')
plt.ylabel('P(M, N)')



## To find a fitting model for the data we use minimize to run a linear regression
# def linear(x, a, b):
#     return np.multiply(x, a) + b

# def linear_loss(z, x_train, y_train):
#     a = z[0]
#     b = z[1] 
#     y_pred = linear(x_train, a, b) 
#     return np.mean((y_pred - y_train)**2)

# linear_guess = [-1, 1]
# res = minimize(lambda zz: linear_loss(zz, X, Y), linear_guess)
# z_min_linear = res.x

# print(f"Minimize linear regression parameters: {z_min_linear}")
# print(f"Loss with guessed parameter = {linear_loss(z_min_linear, X, Y)}")

# plt.plot(sorted(X), linear(sorted(X), 
#           z_min_linear[0], z_min_linear[1]), 
#           color="orange", label="Minimize trained linear model")



## Looking at the data-model fit we opt for a logistic regression instead
def logistic(x, k, x0):
    return 1/(1+np.exp(-k*(x0 - x))) # note the numerator is 1 as the max value of Y is 1

def logistic_loss(z, x_train, y_train):
    k = z[0]
    x0 = z[1] 
    y_pred = logistic(x_train, k, x0)  
    return np.mean((y_pred - y_train)**2)

logistic_guess = [0.4, 2] 
res = minimize(lambda zz: logistic_loss(zz, X, Y), logistic_guess)
z_min_logistic = res.x

print(f"Minimize-trained logistic regression parameters: {z_min_logistic}")
print(f"Loss with guessed parameter = {logistic_loss(z_min_logistic, X, Y)}")

plt.plot(sorted(X), logistic(sorted(X),
         z_min_logistic[0], z_min_logistic[1]), 
         color="blue", label="Minimize-trained logistic model")
plt.title('Collapsed observations of the empirical probability of solving 3-SAT\n' \
          ' with SimAnn, rescaled for the ratio M/N')



## Finally we look for the value of the M/N ratio that correspond to the algorithmic threshold
xs = np.linspace(1., 5., 10000)
x_star = z_min_logistic[1]
plt.plot([x_star, x_star], [0.0, 0.5], "--o", color='black', 
         label=f"P(M, N) = 0.5 threshold: {np.round(x_star, 5)}")

plt.legend()
plt.show()

## Uncomment the following line to save the figure
plt.savefig('collapsed_probabilities_v3', dpi=300)
