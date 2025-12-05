import os
import numpy as np
import src.config as p
from util.eval import get_reward
from concurrent.futures import ProcessPoolExecutor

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

class GatherData:
    def __init__(self):
        self.best_genomes = []
        pass

    def record_generation(self, generation):
        # choose the best p.nPerform genomes to test
        sorted_genomes = sorted(generation.genomes, key=lambda g: g.fitness_score, reverse=True)
        top_genomes = sorted_genomes[:p.nPerform]
        self.best_genomes.extend(top_genomes)
        pass

    def get_best_genome(self):
        n_workers = max(1, os.cpu_count() - 1)

        # Evaluate multiple times to get mean + variance
        scores = np.zeros((p.bestReps, len(self.best_genomes)))
        seeds = np.random.randint(0, 10000, size=(p.bestReps, len(self.best_genomes))).astype(int)

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            for i in range(p.bestReps):
                futures = [
                    executor.submit(evaluate_genome_mp, genome, int(seeds[i, j]))
                    for j, genome in enumerate(self.best_genomes)
                ]
                scores[i, :] = [f.result() for f in futures]

        avg_scores = np.mean(scores, axis=0)
        var_scores = np.var(scores, axis=0)

        # Highest mean score
        best_index = np.argmax(avg_scores)

        # If multiple top performers, select among them ↓
        best_avg = avg_scores[best_index]
        candidates = [i for i, s in enumerate(avg_scores) if np.isclose(s, best_avg, atol=1e-5)]

        # Choose lowest variance among candidates
        candidate_vars = var_scores[candidates]
        best_var_index = candidates[np.argmin(candidate_vars)]

        return self.best_genomes[best_var_index]
