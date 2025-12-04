import numpy as np

def toposort(nodes, connections):
    """
    Docstring for toposort
    
    :param nodes: 0 - array of nodeId's
                  1 - array of nodeTypes (0=input, 1=output, 2=hidden, 3=bias)
    :param connections: 0 - array of innovationNumbers
                        1 - array of inNodeId's
                        2 - array of outNodeId's
                        3 - array of weights
                        4 - array of states (enabled/disabled)
    """

    # Build adjacency list and in-degree count
    node_ids = nodes[0]
    in_degree = {node_id: 0 for node_id in node_ids}
    graph = {node_id: [] for node_id in node_ids}
    id_to_index = {node_id: i for i, node_id in enumerate(nodes[0])}

    for iConn in range(len(connections[0])):
        if connections[4, iConn] == 0:
            continue  # Skip disabled connections
        in_node = connections[1, iConn]
        out_node = connections[2, iConn]

        in_idx = id_to_index.get(in_node)
        out_idx = id_to_index.get(out_node)
        # Ensure referenced nodes exist
        if in_idx is None or out_idx is None:
            raise ValueError(f"Connection references unknown node(s): in={in_node}, out={out_node}")

        # Node type mapping (expected): 0=input, 1=output, 2=hidden, 3=bias
        # Reject connections that target input or bias nodes
        if nodes[1, out_idx] in (0, 3):
            raise ValueError(f"Invalid connection: cannot connect into input/bias node {out_node}")
        # Optionally reject connections originating from output nodes (keep original intent)
        if nodes[1, in_idx] == 1:
            raise ValueError(f"Invalid connection: connection originates from output node {in_node}")
        graph[in_node].append(out_node)
        in_degree[out_node] += 1
    
    # Kahn's algorithm for topological sorting
    from collections import deque
    queue = deque([node_id for node_id in node_ids if in_degree[node_id] == 0])
    sorted_nodes = []

    while queue:
        node = queue.popleft()
        sorted_nodes.append(node)
        for neigh in graph[node]:
            in_degree[neigh] -= 1
            if in_degree[neigh] == 0:
                queue.append(neigh)

    if len(sorted_nodes) != len(node_ids):
        return []  # Cycle detected; topological sort not possible

    # Reorder nodes accordingly
    sorted_indices = [id_to_index[nid] for nid in sorted_nodes]
    sorted_nodes = nodes[:, sorted_indices]

    return sorted_nodes

def sort_multiObjective(population, objectives):
    """
    Docstring for sort_multiObjective
    
    :param population: list of genomes
    :param objectives: list of functions to evaluate each genome
    """

    def dominates(g1, g2):
        better_in_all = True
        better_in_at_least_one = False
        for obj in objectives:
            val1 = obj(g1)
            val2 = obj(g2)
            if val1 > val2:
                better_in_all = False
            elif val1 < val2:
                better_in_at_least_one = True
        return better_in_all and better_in_at_least_one

    fronts = []
    S = {}
    n = {}
    rank = {}

    for p in population:
        S[p] = []
        n[p] = 0
        for q in population:
            if dominates(p, q):
                S[p].append(q)
            elif dominates(q, p):
                n[p] += 1
        if n[p] == 0:
            rank[p] = 0
            if len(fronts) == 0:
                fronts.append([])
            fronts[0].append(p)

    i = 0
    while i < len(fronts):
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 1
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        i += 1

    sorted_population = []
    for front in fronts:
        sorted_population.extend(front)

    return sorted_population