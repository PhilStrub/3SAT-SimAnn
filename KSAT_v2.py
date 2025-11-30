import numpy as np
from copy import deepcopy

class KSAT:
    def __init__(self, N, M, K, seed = None):
        if not (isinstance(K, int) and K >= 2):
            raise Exception("k must be an int greater or equal than 2")
        self.K = K
        self.M = M
        self.N = N

        ## Optionally set up the random number generator state
        if seed is not None:
            np.random.seed(seed)
    
        ## s is the sign matrix
        s = np.random.choice([-1,1], size=(M,K))
        
        ## index is the matrix reporting the index of the K variables of the m-th clause 
        index = np.zeros((M,K), dtype = int)        
        for m in range(M):
            index[m] = np.random.choice(N, size=(K), replace=False)
            
        ## Dictionary for keeping track of literals in clauses
        clauses = []   
        for n in range(N):
            clauses.append([i for i, row in enumerate(index) if n in row])
        
        self.s, self.index, self.clauses = s, index, clauses  
        
        ## Inizialize the configuration
        x = np.ones(N, dtype=int)
        self.x = x
        self.init_config()
        

    ## Initialize (or reset) the current configuration
    def init_config(self):
        N = self.N 
        self.x[:] = np.random.choice([-1,1], size=(N))
  
        
    ## Compute the cost using eq.(4) of the pdf file
    def cost(self):
        x = self.x
        s = self.s
        index = self.index
        
        ## For-loops approach – uncomment all comments with one # to verify it is equivalent to the vectorized method
        # cost_naive = 0
        # for m in range(self.M):                                    ## summing the number of unsatisfied clauses
        #    clause_cost = 1
        #    for k in range(self.K):                                 ## verifying if clause k is satisfied
        #        clause_cost *= ((1 - s[m, k] * x[index[m, k]])/2)
        #    cost_naive += clause_cost
        
        ## Vectorized approach
        match = s*x[index]                             ## creating a matrix to keep track of element-wise match
        cost_vect = np.sum(np.prod((1-match)/2, axis=1))         
        
        # print(cost_naive, cost_vect)
        # assert cost_naive == cost_vect
        return cost_vect
                
 
    ## Propose a valid random move (flip one variable) 
    def propose_move(self):
        N = self.N
        move = np.random.choice(N)
        return move
    
    
    ## Modify the current configuration, accepting the proposed move
    def accept_move(self, move):
        self.x[move] *= -1


    ## Compute the extra cost of the move (new-old, negative means convenient)
    def compute_delta_cost(self, move):
         
         ## "Naive copy approach" – uncomment all comments with one # to verify it is equivalent to the efficient method
         # new_KSAT = self.copy()
         # old_c = new_KSAT.cost()
         # new_KSAT.accept_move(move)
         # new_c = new_KSAT.cost()
         # delta_c_naive = new_c - old_c
         
         ## Efficient delta cost computation
         x = self.x
         s = self.s
         index = self.index
         clauses = self.clauses
         
         affected_clauses = clauses[move]                                ## we identify clauses affected by the move
         match = s[affected_clauses, :] * x[index[affected_clauses, :]]  ## we find matching variables in the clauses affected by the move 
                                                                                                              
         old_c = (np.prod((1-match)/2, axis=1)).sum()      ## we compute the cost of those clauses under old x
         mask = index[affected_clauses] == move            ## we select the position of the chosen variable in the clauses
         match[mask] = match[mask] * -1                    ## we flip the value of the variable chosen in all clauses
         new_c = (np.prod((1-match)/2, axis=1)).sum()      ## we compute the cost of those clauses under new x                                            
         delta_c = new_c - old_c  
         
         # print(s)
         # print(delta_c_naive, delta_c)
         # assert delta_c == delta_c_naive
         
         return delta_c
              

    ## Make an entirely independent duplicate of the current object.
    def copy(self):
        return deepcopy(self)
   
    
    ## The __repr__ function is implemented for manual sanity checks
    def __repr__(self):
        s = self.s
        index = self.index
        return str(s*(np.sort(index.copy())+1)) 
   
    
    ## The display function should not be implemented
    def display(self):
        pass 
    
        

## TESTS ## uncomment one at a time to see the functioning of the methods 

#trial = KSAT(3,8,3, 23079)
# print(trial)
# trial.cost()
# move = trial.propose_move()
# trial.compute_delta_cost(move)


