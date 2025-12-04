import numpy as np
import config as p
from src.Species import Species

class Population:
    def __init__(self):
        self.genomes = []  # List to hold Genome instances
        self.species = []  # List to hold Species instances
        pass
    
    def evolve(self):
        """Evolve the population to the next generation."""
        pop = []
        for s in self.species:
            children = s.produce_offspring()
            for genome in children:
                pop.append(genome)
        self.genomes = pop
        # 3. Speciate the new population
        self.speciate()

    def speciate(self):
        """Group genomes into species."""
        # Clear old members
        for s in self.species:
            s.reset()

        # Assign each genome to a species
        species = [s for s in self.species]
        for g in self.genomes:
            found = False
            for s in species:
                if s.distance(g) < p.spec_thresh:
                    g.species = s.id
                    s.add_member(g)
                    found = True
                    break
            
            if not found:
                # Create new species
                new_id = len(species) + 1
                new_species = Species(g, new_id)
                g.species = new_id
                species.append(new_species)
                
        # Remove empty species and update representatives
        species = [s for s in species if s.members]

        # compute specie_fitness and update representatives
        for s in species:
            total_fitness = np.sum([g.fitness_score/len(s.members) for g in s.members])
            s.specie_fitness = total_fitness / len(s.members)
        
        for s in self.species:
            s.update_rep()
        
        species = [s for s in species if s.fitness_score > 0]
        self.species = species        
        pass

    def copy(self):
        """Create a deep copy of this population."""
        new_population = Population()
        new_population.genomes = [g.copy() for g in self.genomes]
        new_population.species = [s for s in self.species.copy()]
        return new_population
