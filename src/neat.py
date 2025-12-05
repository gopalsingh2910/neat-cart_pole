import os
from concurrent.futures import ProcessPoolExecutor
import src.config as p
from src.population import Population

# Top-level helper for multiprocessing (must be importable/pickleable)
def evaluate_genome_mp(genome):
    """
    This function will run in worker process.
    It calls the genome's instance method and returns the numeric fitness.
    """
    # You may have evaluate_fitness set fields inside Genome or return a value.
    # Normalize by returning a numeric fitness value.
    result = genome.evaluate_fitness()
    return result


class Neat:
    def __init__(self):
        self.population = Population()
        print("Initializing population...")
        self.population.initialize()
        print("Initial population ready.")

    def train(self):
        # Use one fewer than CPU cores by default (but at least 1)
        n_workers = max(1, os.cpu_count()-1)
        print(f"Training with up to {n_workers} worker processes.")

        for gen in range(1, p.maxGen + 1):
            print(f"\n=== Generation {gen}/{p.maxGen} ===")

            # Evolve to create the next generation
            self.population.evolve()
            genomes = self.population.genomes  # list of Genome objects

            # Evaluate genomes in parallel
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                results = list(executor.map(evaluate_genome_mp, genomes))

            # Assign results back to the original genomes in the parent process
            for genome, fitness in zip(genomes, results):
                genome.fitness_score = float(fitness)
            print(f"Generation {gen} evaluation complete.")
        print("Training finished.")

    def test(self):
        print("Testing initiated.....")
        
        
        pass
