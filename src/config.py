"""Hyperparameters for a simple NEAT run.

This file provides only module-level variables (no classes) intended for
simple NEAT experiments. The names follow the original project's
convention so other modules can import them directly, e.g.:

    from src.config import popSize, maxGen

Edit these values to tune the algorithm.
"""

# Task configuration (MountainCar-v0)
task = "CartPole-v1"    # Gymnasium task name
nInp = 4                   # number of input sensors
nOut = 1                   # number of discrete actions (argmax over outputs)

# Experiment basics
maxGen = 16                # more generations (sparse rewards)
popSize = 64              # larger population improves diversity in tough tasks

# Evaluation
nReps = 6                  # repetitions per evaluation (stabler fitness)
nPerform = 3               # number of top genomes tracked/evaluated

# Speciation (simple NEAT defaults)
spec_thresh = 2.0          # tuned to prevent over-merging
spec_dropOffAge = 30       # more patience before marking species stagnant
spec_geneCoef = 1.0        # weight for disjoint/excess genes
spec_weightCoef = 0.5      # weight for weight differences

# Genetic operators (probabilities)
prob_addConn = 0.08        # more exploration for sparse rewards
prob_addNode = 0.08        # allow structure growth
prob_crossover = 0.7       # chance of crossover when breeding
prob_mutConn = 0.6         # mutation more likely than crossover early on
prob_newW = 0.1            # chance to assign new random weight
prob_disable = 0.35        # disable weak genes
prob_initEnable = 0.5      # chance initial connection is enabled

# Selection
select_eliteRatio = 0.1    # fraction of population copied unchanged
select_cullRatio = 0.4     # keep diversity (avoid losing potential)
select_tournSize = 4       # slightly stronger selection pressure

# Saving / evaluation of best
bestReps = 1               # number of best genomes retained across gens
nBesteval = 15             # evaluations for best genome at end of run
