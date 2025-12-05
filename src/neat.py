import os
import numpy as np
import src.config as p
from util.eval import get_reward
from src.gather_data import GatherData
from src.population import Population
from concurrent.futures import ProcessPoolExecutor

# Top-level helper for multiprocessing (must be importable/pickleable)
def evaluate_genome_mp(genome, seed=None):
    """
    Worker-safe evaluation using deterministic seeding derived from config.
    Returns mean reward over p.nReps; caller can combine with simplicity term.
    """
    # Deterministic seed for this (gen, idx) task
    if seed is None:
        np.random.seed(seed)

    total = 0.0
    count = 0
    reps = getattr(p, 'nReps', 1)
    for r in range(reps):
        seed = seed + r if seed is not None else None
        reward = get_reward(genome.wMatrix, seed)
        total += float(reward)
        count += 1
    if count == 0:
        return float('-inf')
    return total / count

class Neat:
    def __init__(self):
        self.population = Population()
        self.data_gatherer = GatherData()
        print("Initializing population.....")
        self.population.initialize()
        print("Initial population ready.")

    def train(self, seed=None):
        print("Training initiated.....")
        # Use one fewer than CPU cores by default (but at least 1)
        n_workers = max(1, os.cpu_count()-1)
        print(f"Training with up to {n_workers} worker processes.")

        for gen in range(1, p.maxGen + 1):
            print(f"Generation {gen}/{p.maxGen}.....")
            
            # Evaluate genomes in parallel with deterministic seeds
            print(" -> Evaluating genomes.....")
            genomes = self.population.genomes  # list of Genome objects
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = [executor.submit(evaluate_genome_mp, genome, seed) for genome in genomes]
                results = [f.result() for f in futures]

            # Assign results back to the original genomes in the parent process
            for genome, fitness in zip(genomes, results):
                conn_sz = np.sum(genome.connections[4, :] == 1)
                simplicity_bonus = conn_sz ** p.connection_size_exp
                genome.fitness_score = p.fitness_weight*float(fitness) + (1-p.fitness_weight)*simplicity_bonus
            print(" -> Evaluation completed.")
            
            # Record data for this generation
            self.data_gatherer.record_generation(self.population)

            # Speciate the new population
            self.population.speciate()

            # Evolve to create the next generation
            self.population.evolve(seed=seed)

            print(f"Generation {gen} evaluation completed.")
        print("Training finished.")
        return 0

    def test(self):
        print(f'Testing initiated.....')
        print('Searching for best genome to test.....')
        best_genome = self.data_gatherer.get_best_genome()
        print(f'Best genome found with fitness score: {best_genome.fitness_score:.4f}')
        print("Testing initiated.....")
        
        # test the best genome multiple times to get reliable performance estimate
        n_workers = max(1, os.cpu_count()-1)
        scores = np.zeros((p.nBesteval,))
        seeds = np.random.randint(0, 10000, size=(p.nBesteval
,))
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(evaluate_genome_mp, best_genome, int(seeds[i])) for i in range(p.nBesteval)]
            scores = [f.result() for f in futures]
        avg_score = np.mean(scores)
        var_score = np.var(scores)
        print('Testing finished.')
        print(f"Best genome average score over {p.nBesteval} evaluations: {avg_score:.4f} (var: {var_score:.4f})")
        return best_genome, avg_score, var_score
    
    def run(self, genome):
        """Run a single genome in the environment for demonstration."""
        print("Running genome...")
        reward = get_reward(genome.wMatrix, view=True)
        print(f"Run completed with reward: {reward}")
        pass
