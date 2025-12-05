import numpy as np
import config as p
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
        for iPop in range(p.popSize):
            genome = Genome(node_gene, connection_gene)
            genome.connections[3, :] = np.random.uniform(-1, 1, nConn)  # weights
            genome.connections[4, :] = np.random.choice([0, 1], nConn, p=[1 - p.\
                                        prob_initEnable, p.prob_initEnable])  # enabled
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
        for s in self.species:
            children = s.produce_offspring()
            for genome in children:
                pop.append(genome)
        self.genomes = pop
        # Speciate the new population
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
