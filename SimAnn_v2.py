import numpy as np

## Stochastically determine whether to accept a move according to the
## Metropolis rule (valid for symmetric proposals)

def accept(delta_c, beta):
    ## If the cost doesn't increase, we always accept
    if delta_c <= 0:
        return True
    ## If the cost increases and beta is infinite, we always reject
    if beta == np.inf:
        return False
    ## Otherwise the probability is going to be somewhere between 0 and 1
    p = np.exp(-beta * delta_c)
    ## Returns True with probability p
    return np.random.rand() < p


## The simulated annealing generic solver ##

## Assumes that the proposals are symmetric.
## The `probl` object must implement these methods:
##    init_config()               # returns None [changes internal config]
##    cost()                      # returns a real number
##    propose_move()              # returns a (problem-dependent) move - must be symmetric!
##    compute_delta_cost(move)    # returns a real number
##    accept_move(move)           # returns None [changes internal config]
##    copy()                      # returns a new, independent opbject
## NOTE: The default beta0 and beta1 are arbitrary.

def simann(probl,
           anneal_steps = 10, mcmc_steps = 100,
           beta0 = 0.1, beta1 = 10.0,
           seed = None, 
           lower_bound_cost = None,
           track_delta_cost = False,
           debug_delta_cost = False,
           verbose = False):
    
    ## Optionally set up the random number generator state
    if seed is not None:
        np.random.seed(seed)
        
    ## Set up the list of betas.
    # First allocate an array with the required number of steps
    beta_list = np.zeros(anneal_steps)
    # All but the last one are evenly spaced between beta0 and beta1 (included)
    beta_list[:-1] = np.linspace(beta0, beta1, anneal_steps - 1)
    # The last one is set to infinty
    beta_list[-1] = np.inf

    ## Set up the initial configuration, compute and print the initial cost
    probl.init_config()
    c = probl.cost()
    
    if verbose == True:
        print(f"initial cost = {c}")

    ## Keep the best cost seen so far, and its associated configuration.
    best_probl = probl.copy()
    best_c = c
    success = False ## Adding a variable to record whether the problem has been solved 
    
    ## Initializing a list for the acceptance rate evolution
    acc_rates = []
    
    ## Initializing a counter for the number of annealing steps performed
    nsteps = 0
    
    ## Initializing a list to keep record of positive delta costs
    deltas = None
    if track_delta_cost == True:
        deltas = []

    ## Main loop of the annaling: Loop over the betas
    for beta in beta_list:
        # At each beta, we want to record the acceptance rate, so we need a
        # counter for the number of accepted moves
        accepted = 0
        # For each beta, perform a number of MCMC steps
        for t in range(mcmc_steps):
            move = probl.propose_move()
            delta_c = probl.compute_delta_cost(move)
            
            if track_delta_cost == True and delta_c > 0:
                deltas.append(delta_c)
            
            ## Optional (expensive) check that `compute_delta_cost` works
            if debug_delta_cost:
                probl_copy = probl.copy()
                probl_copy.accept_move(move)
                assert abs(c + delta_c - probl_copy.cost()) < 1e-10
            
            ## Metropolis rule
            if accept(delta_c, beta):
                probl.accept_move(move)
                c += delta_c
                accepted += 1
                if c <= best_c:
                    best_c = c
                    best_probl = probl.copy()
                    
        acc_rates.append(accepted/mcmc_steps)
        nsteps += 1
        
        if verbose == True:
            print(f"acc.rate={accepted/mcmc_steps} beta={beta} c={c} [best={best_c}]")
        
        ## If the cost reached at temperature beta is alredy optimal stop 
        if lower_bound_cost is not None and best_c == lower_bound_cost:
            success = True
            break

    ## Return the best instance
    if verbose == True:
        print(f"final cost = {best_c}")
        
    res = SimAnn_res(success, best_probl, acc_rates, best_c, nsteps, deltas)
        
    return res


## We define a class to store all the information collected running simann
class SimAnn_res:
    def __init__(self, success, best_probl, acc_rates, best_c, nsteps, deltas=None):
        self.success = success
        self.best_probl = best_probl
        self.acc_rates = acc_rates
        self.best_c = best_c
        self.nsteps = nsteps
        self.deltas = deltas
        
    ## method to print a message containing the main information    
    def __repr__(self):
        s = 'message: Annealing terminated '
        if self.success == True:
            s += 'succesfully \n'
        else:
            s += 'unsuccesfully \n'
        s += f'success: {self.success} \n'
        s += f'final cost: {self.best_c} \n'
        s += f'annealing terminated in: {self.nsteps} steps\n'
        return s
        