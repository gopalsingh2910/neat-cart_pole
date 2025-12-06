import numpy as np
import src.config as p

class Species:
    def __init__(self, rep, species_id=0):
        self.id = species_id
        self.rep = rep    # The genome that defines this species
        self.gens_since_imp = 0        # Generations since improvement
        self.members = [rep]       # List of genomes in this species
        self.best_fitness = rep.fitness_score
        self.specie_fitness = 0.0
        self.nOffspring = 0
        self.specie_age = 0
        
        pass

    def reset(self):
        """Clear members for the next generation."""
        self.members = []
        pass

    def add_member(self, genome):
        """Add a genome to this species."""
        self.members.append(genome)
        pass

    def update_rep(self):
        """Pick a new representative for the next generation."""
        # Usually the new champion, or the one closest to the center.
        if len(self.members) == 0:
            return
        
        # Sort members by fitness (descending)
        self.members.sort(key=lambda g: g.fitness_score, reverse=True)
        
        # The best member becomes the new representative
        self.rep = self.members[0]
        
        # Update stagnation counters
        if self.rep.fitness_score > self.best_fitness:
            self.best_fitness = self.rep.fitness_score
            self.gens_since_imp = 0
        else:
            self.gens_since_imp += 1

        if self.gens_since_imp >= p.spec_dropOffAge:
            self.specie_fitness = 0.0  # Penalize stagnant species
        pass

    def produce_offspring(self, innovation_tracker=None):
        """Generate offspring from this species."""
        self.kill_weak()
        offsprings = []
        if not self.members:
            return offsprings
        
        nElite = max(1, int(len(self.members) * p.select_eliteRatio))
        offsprings = [self.members[i].copy() for i in range(nElite)]  # Elitism
        for _ in range(self.nOffspring-nElite):
            child = None
            if np.random.random() < p.prob_crossover and len(self.members) >= 2:
                # Crossover
                parent1 = self.tournament_select()
                parent2 = self.tournament_select()
                child = parent1.crossover(parent2)
            else:
                # Mutation
                parent = self.tournament_select()
                child = parent.mutate(innovation_tracker)
            offsprings.append(child)
        return offsprings
    
    def kill_weak(self):
        """Remove the worst performing members (culling)."""
        if len(self.members) > 2:
            # Keep top % defined in config
            # So we keep (1 - cullRatio)
            keep_ratio = 1.0 - p.select_cullRatio
            survivors = int(len(self.members) * keep_ratio)
            # Ensure at least one survives (the rep/best)
            survivors = max(1, survivors)
            self.members = self.members[:survivors]

    def tournament_select(self):
        """Select a parent using tournament selection."""
        k = min(len(self.members), p.select_tournSize)
        tournament = np.random.choice(self.members, k, replace=False) # Pick k random members
        return max(tournament, key=lambda g: g.fitness_score) # Return the one with highest score
    
    def copy(self):
        """Create a shallow copy of this species."""
        new_species = Species(self.repres.copy(), self.id)
        new_species.members = [g.copy() for g in self.members]
        new_species.gens_since_imp = self.gens_since_imp
        new_species.best_fitness = self.best_fitness
        new_species.nOffspring = self.nOffspring
        new_species.age = self.age
        return new_species

