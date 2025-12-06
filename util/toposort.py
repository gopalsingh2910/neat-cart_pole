import numpy as np
from collections import deque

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
    node_ids = nodes[0, :]
    in_degree = {node_id: 0 for node_id in node_ids}
    graph = {node_id: [] for node_id in node_ids}
    id_to_index = {node_id: i for i, node_id in enumerate(nodes[0, :])}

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
        # Cycle detected; topological sort not possible
        # Return empty indices and nodes to keep a consistent return shape.
        return [], []

    # Reorder nodes accordingly
    sorted_indices = [id_to_index[nid] for nid in sorted_nodes] if sorted_nodes else []
    return sorted_indices, sorted_nodes