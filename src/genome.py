import numpy as np
import config as p
from util.sort import toposort

class Genome:
    def __init__(self, nodes, connections):
        self.nodes = toposort(np.copy(nodes)) # List of nodes sorted topologically
        self.connections = np.copy(connections) # List of connection genes
        self.nConnections = len(connections[0]) # Number of connections

        self.fitness = []
        self.fitness_score = 0.0
        self.species = -1
        pass

    def get_distance(self, other):
        """Calculate compatibility distance between this genome and another."""

        # Assume connections rows: [innovation number, in_node, out_node, weight, enabled]
        # Safety for empty connection arrays
        if self.nConnections == 0 and other.nConnections == 0:
            return 0.0
        elif self.nConnections == 0:
            # No matching genes; weight difference term should be 0
            excess = other.nConnections
            N = max(1, other.nConnections)
            return (p.spec_geneCoef * excess) / N
        elif other.nConnections == 0:
            # No matching genes; weight difference term should be 0
            excess = self.nConnections
            N = max(1, self.nConnections)
            return (p.spec_geneCoef * excess) / N
        
        # both genomes have connections
        innov_self = self.connections[0, :]
        innov_other = other.connections[0, :]
        
        idx_self = {int(innov): i for i, innov in enumerate(innov_self)}
        idx_other = {int(innov): i for i, innov in enumerate(innov_other)}

        max_innov_self = max(idx_self.keys()) if idx_self else -1
        max_innov_other = max(idx_other.keys()) if idx_other else -1

        N = max(self.nConnections, other.nConnections)
        if N < 20:
            N = 1  # Normalize for small genomes

        # Matching innovations
        matching = 0
        weight_diff = 0.0
        matching_keys = set(idx_self.keys()) & set(idx_other.keys())
        for k in matching_keys:
            i = idx_self[k]
            j = idx_other[k]
            weight_diff += abs(float(self.connections[3, i]) - float(other.connections[3, j]))
            matching += 1

        # Non-matching innovations
        excess = 0
        disjoint = 0
        only_self = set(idx_self.keys()) - set(idx_other.keys())
        only_other = set(idx_other.keys()) - set(idx_self.keys())
        for k in only_self:
            if k > max_innov_other:
                excess += 1
            else:
                disjoint += 1
        for k in only_other:
            if k > max_innov_self:
                excess += 1
            else:
                disjoint += 1

        weight_diff = weight_diff / matching if matching > 0 else 0.0
        distance = (p.spec_geneCoef * (disjoint + excess) / N) + (p.spec_weightCoef * weight_diff)
        return distance
    
    def mutate(self):
        """Apply mutation operations to this genome."""
        pass

    def crossover(self, other):
        """Perform crossover between this genome and another."""
        pass

    def copy(self):
        """Create a deep copy of this genome."""
        new_nodes = np.copy(self.nodes)
        new_connections = np.copy(self.connections)
        new_genome = Genome(new_nodes, new_connections)
        new_genome.fitness = list(self.fitness)
        new_genome.fitness_score = self.fitness_score
        return new_genome