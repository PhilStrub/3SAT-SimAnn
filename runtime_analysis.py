import numpy as np
import SimAnn_v2
import KSAT_v1
import KSAT_v2
import KSAT_v3
import time

N = 200
mcmc_steps = 200
anneal_steps = 10
beta0 = 0.1
beta1 = 5.0


## We randomly test the runtime of the class initialization and 
## SimAnn on K-SAT instances with N=200 variables and M=200 Clauses
for M in range(200, 801, 200):
    sum_time_v1 = 0
    sum_time_v2 = 0
    sum_time_v3 = 0
    for i in range(50):
        seed = np.random.randint(999999999)
    
        # test the runtime if the problem is formulated with KSAT_v1
        t1 = time.time()
        ksat1 = KSAT_v1.KSAT(N, M, 3, seed=seed)
        res = SimAnn_v2.simann(ksat1,
                         mcmc_steps = mcmc_steps, anneal_steps = anneal_steps,
                         beta0 = beta0, beta1 = beta1,
                         seed = seed,
                         lower_bound_cost = 0,
                         debug_delta_cost = False,
                         verbose = False) 
    
        sum_time_v1 += time.time()-t1
        
        
        # test the runtime if the problem is formulated with KSAT_v2
        t2 = time.time()
        ksat2 = KSAT_v2.KSAT(N, M, 3, seed=seed)
        res = SimAnn_v2.simann(ksat2,
                         mcmc_steps = mcmc_steps, anneal_steps = anneal_steps,
                         beta0 = beta0, beta1 = beta1,
                         seed = seed,
                         lower_bound_cost = 0,
                         debug_delta_cost = False,
                         verbose = False) 
    
        sum_time_v2 += time.time()-t2
        
        # test the runtime if the problem is formulated with KSAT_v3
        t3 = time.time()
        ksat3 = KSAT_v3.KSAT(N, M, 3, seed=seed)
        res = SimAnn_v2.simann(ksat3,
                         mcmc_steps = mcmc_steps, anneal_steps = anneal_steps,
                         beta0 = beta0, beta1 = beta1,
                         seed = seed,
                         lower_bound_cost = 0,
                         debug_delta_cost = False,
                         verbose = False) 
    
        sum_time_v3 += time.time()-t3
    
    ## We compute mean times
    
    mean_time_v1 = sum_time_v1/50 
    mean_time_v2 = sum_time_v2/50
    mean_time_v3 = sum_time_v3/50
    
    print(f"SIZE: {M}")
    print(f"mean time for KSAT_v1: {mean_time_v1}")
    print(f"mean time for KSAT_v2: {mean_time_v2}")
    print(f"mean time for KSAT_v3: {mean_time_v3}\\\\")
        
        
        