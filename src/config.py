"""Hyperparameters for a simple NEAT run.

This file provides only module-level variables (no classes) intended for
simple NEAT experiments. The names follow the original project's
convention so other modules can import them directly, e.g.:

	from src.config import popSize, maxGen

Edit these values to tune the algorithm.
"""

# Input/output configuration(CartPole-v0)
task = "CartPole-v1"    # name of OpenAI Gym task
nInp = 4					# number of input sensors
nOut = 1					# number of output actions

# Experiment basics
maxGen = 16                 # number of generations to run
popSize = 64                # number of individuals in population

# Evaluation
nReps = 2                # repetitions when evaluating individuals
nPerform = 4		  # number of individuals to test in parallel

# Speciation (simple NEAT defaults)
spec_thresh = 2.0            # compatibility threshold
spec_dropOffAge = 15        # generations before species considered stagnant
spec_geneCoef = 1.0         # weight for disjoint/excess genes
spec_weightCoef = 0.5       # weight for weight differences
fitness_weight = 0.9
connection_size_exp = 0.4  # exponent for connection size in fitness sharing

# Genetic operators (probabilities)
prob_addConn = 0.05         # chance to add connection
prob_addNode = 0.03         # chance to add node
prob_crossover = 0.75       # chance of crossover when breeding
prob_mutConn = 0.3          # chance to mutate connection weight
prob_newW = 0.1            # chance to assign a new weight instead of perturbing
prob_enable = 0.25        # chance to enable a disabled gene
prob_disable = 0.1         # chance to disable an enabled gene
prob_initEnable = 0.5       # chance initial connection is enabled

# Selection
select_eliteRatio = 0.1     # fraction of population copied unchanged
select_cullRatio = 0.5      # fraction of population culled each generation
select_tournSize = 3        # tournament size for selection

# Saving / evaluation of best
save_mod = 10               # generations between saving results to disk
bestReps = 5                 # number of best genomes to save
nBesteval = 5              # evaluations for best genome at end of run