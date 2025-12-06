import numpy as np
import src.config as p
from src.species import Species
from src.genome import Genome
from src.innovation import InnovationTracker

class Population:
    def __init__(self):
        self.genomes = []  # List to hold Genome instances
        self.species = []  # List to hold Species instances

        self.innov_tracker = InnovationTracker()
        pass

    def initialize(self):
        print('Initializing population...')
        nConn = p.nOut*(p.nInp + 1)
        nNodes = p.nInp + p.nOut + 1
        node_gene = np.empty((2, nNodes))               # 2 rows: id, type
        node_gene[0, :] = np.arange(0, nNodes, 1)       # input nodes
        node_gene[1, :p.nInp] = 0                       # input
        node_gene[1, p.nInp] = 3                        # bias
        node_gene[1, p.nInp+1:] = 1                     # output
        
        connection_gene = np.empty((5, nConn))  # 5 rows: innov, from, to, weight, enabled
        from_nodes = np.tile(np.arange(0, p.nInp + 1, 1), p.nOut)
        to_nodes = np.repeat(np.arange(p.nInp + 1, nNodes, 1), p.nInp + 1)
        connection_gene[0, :] = np.arange(0, nConn, 1)  # innovation numbers
        connection_gene[1, :] = from_nodes
        connection_gene[2, :] = to_nodes

        pop = []
        for _ in range(p.popSize):
            genome = Genome(node_gene, connection_gene)
            genome.connections[3, :] = np.random.uniform(-1, 1, nConn)  # weights
            genome.connections[4, :] = int(np.random.uniform(-1, 1) < p.prob_initEnable) # enabled
            genome.express()
            pop.append(genome)

        # update innovation tracker
        self.innov_tracker.innovation_number = nConn
        self.innov_tracker.node_id = nNodes
        for i in range(nConn):
            key = (connection_gene[1, i], connection_gene[2, i])
            self.innov_tracker.track(key, connection_gene[0, i])
        self.genomes = pop
        print('Population initialized.')
    
    def evolve(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        """Evolve the population to the next generation."""
        pop = []
        total_pop = 0
        for specie in self.species:
            children = specie.produce_offspring(self.innov_tracker)
            if len(children) != specie.nOffspring:
                print(f'#### Species {specie.id} offspring count mismatch: '
                      f'{len(children)} vs {specie.nOffspring} ####')
            total_pop += len(children)
            for genome in children:
                pop.append(genome)
        self.genomes = pop
        pass

    def speciate(self):
        """Group genomes into species."""
        # Remove old members
        for specie in self.species:
            specie.reset()

        # Assign each genome to species
        species = [s for s in self.species]
        for genome in self.genomes:
            found = False
            for specie in species:
                if genome.get_distance(specie.rep) < p.spec_thresh:
                    genome.species = specie.id
                    specie.add_member(genome)
                    specie.best_fitness = max(specie.best_fitness, genome.fitness_score)
                    found = True
                    break
            
            if not found:
                # Create new species
                new_id = len(species) + 1
                new_specie = Species(genome, new_id)
                genome.species = new_id
                species.append(new_specie)
                
        # Remove empty species and update representatives
        species = [s for s in species if len(s.members) > 0]

        # compute specie_fitness (mean over members) and update representatives
        for specie in species:
            if len(specie.members) > 0:
                specie.specie_fitness = np.mean([g.fitness_score for g in specie.members])/len(specie.members)
            else:
                specie.specie_fitness = 0.0
        # update representatives on the current species
        for specie in species:
            specie.update_rep()

        # Assign number of offspring based on specie_fitness and correct to match popSize
        total_fitness = float(np.sum([s.specie_fitness for s in species]))
        # Proportional shares (even if total_fitness is zero)
        if total_fitness > 0.0:
            shares = [(i, (species[i].specie_fitness / total_fitness) * p.popSize) for i in range(len(species))]
        else:
            equal = (p.popSize / max(1, len(species)))
            shares = [(i, equal) for i in range(len(species))]

        # Initial integer allocation
        for i, share in shares:
            species[i].nOffspring = int(np.floor(share))

        # Adjust to match exact popSize using fractional parts
        total_pop = int(np.sum([s.nOffspring for s in species]))
        remainder = p.popSize - total_pop
        if remainder > 0:
            frac_sorted = sorted(shares, key=lambda x: (x[1] - np.floor(x[1])), reverse=True)
            indices = [int(fs[0]) for fs in frac_sorted[:remainder]]
            for k in indices:
                species[k].nOffspring += 1
        total_pop = int(np.sum([s.nOffspring for s in species]))
        if total_pop != p.popSize:
            delta = p.popSize - total_pop
            species[0].nOffspring = max(1, species[0].nOffspring + delta)
        # Remove species with zero offspring
        species = [s for s in species if s.nOffspring > 0]
        self.species = species
        pass

    def copy(self):
        """Create a deep copy of this population."""
        new_population = Population()
        new_population.genomes = [g.copy() for g in self.genomes]
        new_population.species = [s for s in self.species.copy()]
        return new_population
