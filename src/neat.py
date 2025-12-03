import numpy as np
import config as p
from src.genome import Genome

class Neat:
    def __init__(self):
        self.pop = []
        self.gen = 0
        self.innovation_number = []
        # global innovation tracker for connections/nodes
    
    def initialize_population(self):
        print('Initializing population...')
        # Population initialization logic would go here

        nConn = p.nOut*(p.nInp + 1)
        nNodes = p.nInp + p.nOut + 1
        for iPop in range(p.popSize):
            nodes = np.empty((2, nNodes))               # 2 rows: id, type
            nodes[0, :] = np.arange(0, nNodes, 1)       # input nodes
            nodes[1, :p.nInp] = 0                       # input
            nodes[1, p.nInp] = 3                        # bias
            nodes[1, p.nInp+1:] = 1                     # output
            
            connections = np.empty((5, nConn))  # 5 rows: innov, from, to, weight, enabled
            from_nodes = np.tile(np.arange(0, p.nInp + 1, 1), p.nOut)
            to_nodes = np.repeat(np.arange(p.nInp + 1, nNodes, 1), p.nInp + 1)
            # assign global innovation ids using the tracker so identical structural
            # connections share the same innovation id across genomes
            innov_ids = [self.innov.get_conn_innov(int(f), int(t)) for f, t in zip(from_nodes, to_nodes)]
            connections[0, :] = np.array(innov_ids, dtype=float)
            connections[1, :] = from_nodes
            connections[2, :] = to_nodes
            connections[3, :] = np.random.uniform(-1, 1, nConn)  # weights
            connections[4, :] = np.random.choice([0, 1], nConn, p=[1 - p.prob_initEnable, p.prob_initEnable])  # enabled
            
            genome = Genome(nodes, connections)
            self.pop.append(genome)
        print('Population initialized.')
        pass
    

