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
    if seed is not None:
        np.random.seed(seed)

    total = 0.0
    count = 0
    reps = getattr(p, 'nReps', 1)
    for r in range(reps):
        reward = get_reward(genome.get_wMatrix(), seed)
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
            
            # make the rewards absolute (non-negative)
            if min(results) <= 0:
                min_reward = abs(min(results))
                max_reward = max([abs(r) for r in results])
                results = np.array([r + min_reward + max_reward + 0.01 for r in results]) # small offset to avoid zero fitness

            # Assign results back to the original genomes in the parent process
            for genome, fitness in zip(genomes, results):
                genome.fitness_score = fitness
            print(f' -> Evaluated {len(self.population.genomes)} genomes.')
            
            # Record data for this generation
            print(f' -> Recording best genomes.....')
            self.data_gatherer.record_generation(self.population)
            print(f' -> {p.bestReps} genomes recorded.')

            # Speciate the new population
            print(" -> Speciating population.....")
            self.population.speciate()
            print(f' -> {len(self.population.species)} species found.')

            # Evolve to create the next generation
            print(" -> Evolving population.....")
            self.population.evolve()
            print(f" -> {len(self.population.genomes)} new offsprings produced.")

            best_genome = self.population.genomes[np.argmax([g.fitness_score for g in self.population.genomes])]
            print(f'Best Genome -> Fitness Score: {best_genome.fitness_score}, num Nodes: {best_genome.nodes.shape[1]}, num Connections: {best_genome.connections.shape[1]}')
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

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(evaluate_genome_mp, best_genome) for i in range(p.nBesteval)]
            scores = [f.result() for f in futures]
        avg_score = np.mean(scores)
        var_score = np.var(scores)
        print('Testing finished.')
        print(f"Best genome average score over {p.nBesteval} evaluations: {avg_score:.4f} (var: {var_score:.4f})")
        return best_genome, avg_score, var_score
    
    def run(self, genome):
        """Run a single genome in the environment for demonstration."""
        print("Running genome...")
        reward = get_reward(genome.get_wMatrix(), view=True)
        print(f"Run completed with reward: {reward}")
        pass
