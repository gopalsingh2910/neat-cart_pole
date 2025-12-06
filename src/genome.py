import numpy as np
import src.config as p
from util.toposort import toposort

class Genome:
    def __init__(self, nodes, connections):
        # Ensure numpy arrays to support slice indexing like [:, i]
        self.nodes = np.copy(nodes)
        self.connections = np.copy(connections)

        self.layers = {}        # node id to layer mapping after expression
        self.fitness_score = 0.0
        self.species = -1
        pass

    def express(self):
        """Topologically sort nodes and determine layers of nodes based on connections."""

        prev_connections = self.connections
        
        _, sorted_node_ids = toposort(self.nodes, self.connections)
        if not sorted_node_ids:
            raise ValueError("Cycle detected in genome; cannot express network.")

        # Determine layers
        id2layer = {node_id:0 for node_id in sorted_node_ids}
        for iConn in range(prev_connections.shape[1]):
            if prev_connections[4, iConn] == 0:
                continue  # Skip disabled connections
            in_node = prev_connections[1, iConn]
            out_node = prev_connections[2, iConn]
            id2layer[out_node] = max(id2layer[out_node], id2layer[in_node] + 1)
        pass

    def get_wMatrix(self):
        nodes = self.nodes
        connections = self.connections
        id2idx = {node_id: i for i, node_id in enumerate(nodes[0, :])}

        # wMatrix construction
        nNodes = len(nodes[0, :])
        wMatrix = np.zeros((nNodes, nNodes))
        for iConn in range(connections.shape[1]):
            if self.connections[4, iConn] == 0:
                continue  # Skip disabled connections
            in_node = self.connections[1, iConn]
            out_node = self.connections[2, iConn]
            i = id2idx[in_node]
            j = id2idx[out_node]
            wMatrix[i, j] = 1
        return np.array(wMatrix)

    def get_distance(self, other):
        """Calculate compatibility distance between this genome and another."""

        # Assume connections rows: [innovation number, in_node, out_node, weight, enabled]
        # Safety for empty connection arrays
        if self.connections.shape[1] == 0 and other.connections.shape[1] == 0:
            return 0.0
        elif self.connections.shape[1] == 0:
            # No matching genes; weight difference term should be 0
            excess = other.connections.shape[1]
            N = max(1, other.connections.shape[1])
            return (p.spec_geneCoef * excess) / N
        elif other.connections.shape[1] == 0:
            # No matching genes; weight difference term should be 0
            excess = self.connections.shape[1]
            N = max(1, self.connections.shape[1])
            return (p.spec_geneCoef * excess) / N
        
        # both genomes have connections
        innov_self = self.connections[0, :]
        innov_other = other.connections[0, :]
        
        idx_self = {int(innov): i for i, innov in enumerate(innov_self)}
        idx_other = {int(innov): i for i, innov in enumerate(innov_other)}

        max_innov_self = max(idx_self.keys()) if idx_self else -1
        max_innov_other = max(idx_other.keys()) if idx_other else -1

        N = max(self.connections.shape[1], other.connections.shape[1])
        if N < 20:
            N = 1  # Normalize for small genomes

        # Matching innovations
        matching = 0
        weight_diff = 0.0
        matching_keys = set(idx_self.keys()) & set(idx_other.keys())
        for k in matching_keys:
            i = idx_self[k]
            j = idx_other[k]
            weight_diff += abs(float(self.connections[3, i])-float(other.connections[3, j]))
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
        distance = (p.spec_geneCoef*(disjoint + excess)/N) + (p.spec_weightCoef*weight_diff)
        return distance
    
    def mutate(self, innov_tracker):
        """Apply mutation operations to this genome."""
        
        # mutate connection weights (per-connection rate)
        nodes = np.copy(self.nodes)
        connections = np.copy(self.connections)
        for iConn in range(connections.shape[1]):
            if np.random.rand() < p.prob_mutConn:
                connections[3, iConn] = self.connections[3, iConn] + np.random.normal(0.0, 0.3)
            elif np.random.rand() < p.prob_newW:
                connections[3, iConn] = np.random.uniform(-1.0, 1.0)
            # preserve enabled flag
            if np.random.rand() < p.prob_disable:
                connections[4, iConn] = 0
        
        # mutate add connection
        if np.random.rand() < p.prob_addConn:
            # sources: non-output nodes (type != 1)
            src_candidates = np.where(self.nodes[1, :] != 1)[0]
            sources = self.nodes[0, src_candidates]
            for src in sources:
                # destinations: hidden or output (type != 0 input)
                dst_candidates = np.where(self.nodes[1, :] != 0)[0]
                dst_nodes = self.nodes[0, dst_candidates]
                # Cast node IDs to int when indexing dicts to avoid dtype mismatches
                dst_nodes = [dst for dst in dst_nodes
                             if dst != src
                             and self.layers.get(int(src), 0) < self.layers.get(int(dst), 0)
                             and innov_tracker.get((int(src), int(dst))) == -1]
                
                if len(dst_nodes) == 0:
                    continue  # no valid destinations for this source
                
                # assemble new connection column (5 x 1)
                dst = int(np.random.choice(dst_nodes))
                innov_id = innov_tracker.next()
                innov_tracker.update()
                innov_tracker.track((int(src), int(dst)), innov_id)
                weight = float(np.random.uniform(-1.0, 1.0))
                enabled = 1 if np.random.rand() < p.prob_initEnable else 0
                new_conn = np.array([[innov_id], [int(src)], [int(dst)], [weight], [enabled]], dtype=connections.dtype)
                connections = np.hstack((connections, new_conn))
                break
        
        # mutate add node
        if np.random.rand() < p.prob_addNode and self.connections.shape[1] > 0:
            # pick a random connection to split
            enabled_conns = np.where(connections[4, :] == 1)[0]
            if len(enabled_conns) > 0:
                conn_idx = np.random.choice(enabled_conns)
                in_node = connections[1, conn_idx]
                out_node = connections[2, conn_idx]
                
                # disable the old connection
                connections[4, conn_idx] = 0
                
                # add new node
                new_node_id = innov_tracker.next_node_id()
                new_node_type = 2  # hidden
                new_node = np.array([[new_node_id], [new_node_type]])
                nodes = np.hstack((nodes, new_node))
                
                # add two new connections
                innov_id1 = innov_tracker.next()
                innov_tracker.update()
                innov_tracker.track((in_node, new_node_id), innov_id1)
                
                innov_id2 = innov_tracker.next()
                innov_tracker.update()
                innov_tracker.track((new_node_id, out_node), innov_id2)
                
                w1 = 1.0
                w2 = float(connections[3, conn_idx])
                
                new_conn1 = np.array([[innov_id1], [in_node], [new_node_id], [w1], [1]], dtype=connections.dtype)
                new_conn2 = np.array([[innov_id2], [new_node_id], [out_node], [w2], [1]], dtype=connections.dtype)
                
                connections = np.hstack((connections, new_conn1, new_conn2))
        child = Genome(nodes, connections)
        child.express()
        return child

    def crossover(self, parent2):
        """Perform crossover between this genome and another."""
        # Ensure ndarray inputs
        self_nodes = np.asarray(self.nodes)
        self_conns = np.asarray(self.connections)
        p2_nodes = np.asarray(parent2.nodes)
        p2_conns = np.asarray(parent2.connections)

        nodes = []
        connections = []

        # inherit common genes
        innov_self = self_conns[0, :]
        innov_other = p2_conns[0, :]
        idx_self = {int(innov): i for i, innov in enumerate(innov_self)}
        idx_other = {int(innov): i for i, innov in enumerate(innov_other)}
        matching_keys = set(idx_self.keys()) & set(idx_other.keys())
        for k in matching_keys:
            i = idx_self[k]
            j = idx_other[k]
            if np.random.rand() < 0.5:
                connections.append(self_conns[:, i])
            else:
                connections.append(p2_conns[:, j])
        
        # inherit disjoint/excess genes from the more fit parent
        fitter = self if self.fitness_score >= parent2.fitness_score else parent2
        innov_fitter = (self_conns if fitter is self else p2_conns)[0, :]
        idx_fitter = {int(innov): i for i, innov in enumerate(innov_fitter)}
        only_fitter = set(idx_fitter.keys())-matching_keys
        for k in only_fitter:
            i = idx_fitter[k]
            if fitter is self:
                connections.append(self_conns[:, i])
            else:
                connections.append(p2_conns[:, i])
        # Ensure 2D connections array even if no genes were collected
        if len(connections) == 0:
            connections = np.empty((5, 0), dtype=self_conns.dtype)
        else:
            connections = np.array(connections, dtype=self_conns.dtype).T  # shape (5, connections.shape[1])
        # nodes: union of both parents' nodes
        node_ids = set(self_nodes[0, :].tolist()) | set(p2_nodes[0, :].tolist())
        for node_id in node_ids:
            if node_id in set(self_nodes[0, :].tolist()):
                idx = np.where(self_nodes[0, :] == node_id)[0][0]
                nodes.append(self_nodes[:, idx])
            else:
                idx = np.where(p2_nodes[0, :] == node_id)[0][0]
                nodes.append(p2_nodes[:, idx])
        # Ensure a 2D nodes array
        if len(nodes) == 0:
            nodes = np.empty((2, 0), dtype=self_nodes.dtype)
        else:
            nodes = np.array(nodes, dtype=self_nodes.dtype).T  # shape (2, nNodes)
        child = Genome(nodes, connections)
        child.express()
        return child
    
    def display(self):
        """Display the genome's structure."""
        print(f'Total nodes: {self.nodes.shape[1]}')
        print(f'Total connections: {self.connections.shape[1]}')
        print("Genome Structure:")
        print("Nodes:")
        nodes = self.nodes.copy()

        nodes_ids = nodes[0, :]
        nodes_types = nodes[1, :]
        print(f'{[[int(nodes_ids[i]), int(nodes_types[i])] for i in range(len(nodes_ids))]}')
        
        # compute graph from connections
        sources = self.connections[1, :]
        dests = self.connections[2, :]
        for i in range(len(nodes_ids)):
            node_id = int(nodes_ids[i])
            outgoing = [int(dests[i]) for i, src in enumerate(sources) if src == node_id]
            if outgoing != []:
                print(f'{node_id}: {outgoing}')

    def copy(self):
        """Create a deep copy of this genome."""
        new_nodes = np.copy(self.nodes)
        new_connections = np.copy(self.connections)
        new_genome = Genome(new_nodes, new_connections)
        new_genome.fitness_score = self.fitness_score
        new_genome.species = self.species
        new_genome.layers = dict(self.layers)
        return new_genome