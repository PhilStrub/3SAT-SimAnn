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
  
        
    ## Compute the cost using eq.(4) of pdf file
    def cost(self):
        x = self.x
        s = self.s
        index = self.index
        
        ## For-loops approach 
        cost = 0
        for m in range(self.M):                                    ## summing the number of unsatisfied clauses
            clause_cost = 1
            for k in range(self.K):                                ## verifying if clause k is satisfied
                clause_cost *= ((1 - s[m, k] * x[index[m, k]])/2)
            cost += clause_cost
        
        return cost
                
 
    ## Propose a valid random move. 
    def propose_move(self):
        N = self.N
        move = np.random.choice(N)
        return move
    
    
    ## Modify the current configuration, accepting the proposed move
    def accept_move(self, move):
        self.x[move] *= -1


    ## Compute the extra cost of the move (new-old, negative means convenient)
    def compute_delta_cost(self, move):
         
         ## "Naive copy approach" 
         new_KSAT = self.copy()
         old_c = new_KSAT.cost()
         new_KSAT.accept_move(move)
         new_c = new_KSAT.cost()
         delta_c_naive = new_c - old_c
         
         return delta_c_naive
              

    ## Make an entirely independent duplicate of the current object.
    def copy(self):
        return deepcopy(self)
   
    
    ## The __repr__ function is implemented for manual sanity checks
    def __repr__(self):
        s = self.s
        index = self.index
        return str(s*index)
        
        
    ## The display function should not be implemented
    def display(self):
        pass 
        

## TESTS ## uncomment one at a time to see the functioning of the methods 

# trial = KSAT(3,8,3, 23079)
# print(trial)
# trial.cost()
# move = trial.propose_move()
# trial.compute_delta_cost(move)


