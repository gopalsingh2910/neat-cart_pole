import numpy as np
import config as p
from src.genome import Genome

class Neat:
    def __init__(self):
        pass
    
    def initialize_population(self):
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
            
            pop.append(genome)
        print('Population initialized.')
        return pop
    

