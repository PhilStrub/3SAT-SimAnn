# Simulated Annealing for 3-SAT

This repository implements simulated annealing to solve random 3-SAT constraint satisfaction problems. The project investigates how algorithm performance depends on problem size, analyzing the relationship between the number of variables (N) and clauses (M).

## Repository Structure

### Core Algorithm Implementation

- [KSAT_v1.py](KSAT_v1.py), [KSAT_v2.py](KSAT_v2.py), [KSAT_v3.py](KSAT_v3.py): Progressive optimizations of the K-SAT problem class. v1 provides a baseline inefficient implementation, v2 introduces vectorized cost and delta-cost computation, and v3 further optimizes initialization through vectorized clause indexing (reducing complexity from O(NM) to O(N)).

- [SimAnn_v0.py](SimAnn_v0.py), [SimAnn_v1.py](SimAnn_v1.py), [SimAnn_v2.py](SimAnn_v2.py): Implementations of the simulated annealing algorithm with increasing features. SimAnn_v2 (used for all analysis) includes success tracking, acceptance rate monitoring, delta cost tracking, and early termination when optimal solutions are found.

### Analysis and Execution Scripts

- [runtime_analysis.py](runtime_analysis.py): Benchmarks the three KSAT versions to demonstrate performance improvements. Run this first to verify optimization effectiveness.

- [parameters_analysis.py](parameters_analysis.py): Explores annealing parameter selection by analyzing delta cost distributions and systematically testing combinations of mcmc_steps, anneal_steps, beta0, and beta1. Identifies optimal parameters (mcmc_steps=600, anneal_steps=20, beta0=0.1, beta1=7.0) for N=200, M≥200.

- [KSATrun.py](KSATrun.py): Demonstrates acceptance rate evolution during the annealing schedule for various problem sizes (M ∈ {200, 400, 600, 800, 1000} with N=200). Shows how graceful temperature decay maintains good exploration-exploitation balance.

- [3SAT_properties_v1.py](3SAT_properties_v1.py): Empirical analysis of success probability as M increases for fixed N=200. Identifies the algorithmic threshold M(Alg) around M=700 where success probability drops below 0.5.

- [3SAT_properties_v2.py](3SAT_properties_v2.py): Extends the analysis across multiple values of N (200 to 800), demonstrating that algorithmic thresholds shift to higher M values as N increases.

- [3SAT_properties_v3.py](3SAT_properties_v3.py): Comprehensive phase transition analysis. Samples N and M in range [200, 1020] and collapses observations by clause-to-variable ratio M/N. Uses logistic regression to identify the phase transition threshold M/N*.

- [plotting.py](plotting.py): Utility module containing plotting functions used across analysis scripts.

## Main Findings

The report demonstrates that algorithm performance degrades as the clause-to-variable ratio M/N increases, exhibiting a phase transition around M/N ≈ 3.28. This threshold aligns with known phase transition phenomena in random satisfiability where the solution space fragments into disconnected clusters. The implementation employs vectorized NumPy operations for scalable computation and systematically explores how annealing parameters (temperature schedule, MCMC steps) affect success rates and runtime efficiency.

## Recommended Analysis Order

1. **Start with [runtime_analysis.py](runtime_analysis.py)** to verify that optimization levels provide expected speedups (KSAT_v3 should be ~10x faster than KSAT_v1).

2. **Run [parameters_analysis.py](parameters_analysis.py)** to understand delta cost distributions and reproduce the parameter selection process.

3. **Execute [KSATrun.py](KSATrun.py)** to observe acceptance rate curves and verify graceful temperature decay for the selected parameters.

4. **Run [3SAT_properties_v1.py](3SAT_properties_v1.py)** to explore how success probability varies with M for a fixed N.

5. **Execute [3SAT_properties_v2.py](3SAT_properties_v2.py)** to see how different values of N affect the algorithmic threshold.

6. **Finally, run [3SAT_properties_v3.py](3SAT_properties_v3.py)** to perform comprehensive phase transition analysis and identify M/N* through regression.

## Documentation

For detailed analysis of the implementation, parameter optimization, empirical success probabilities, and theoretical context, see the [report folder](report/).
