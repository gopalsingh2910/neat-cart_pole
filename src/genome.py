import numpy as np
from util.sort import toposort

class Genome:
    def __init__(self, nodes, connections):
        self.nodes = toposort(nodes) # List of nodes sorted topologically
        self.connections = connections # List of connection genes
        self.nConn = len(connections[0]) # Number of connections

        self.fitness = []
        self.wMatrix = None
        self.wVec = None