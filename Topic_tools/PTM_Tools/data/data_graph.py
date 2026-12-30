import torch
from torch.nn import functional as F


def build_seq_global_graph2(acid_representation, sequence, k=30, device='cpu'):
    """
    Build a protein sequence graph with three edge types:
    1. Self-loops: weight = 1, type = 0.
    2. Sequence-adjacency edges: weight = cosine similarity, type = 1.
    3. Global k-nearest-neighbor edges: weight = cosine similarity, type = 2.
    The nearest-neighbor search excludes self-loops and sequence-adjacent pairs.

    Args:
        acid_representation: Amino acid feature matrix.
        sequence (str): Protein sequence.

    Returns:
        dict: The graph data.
    """
    # Convert the input features to a tensor.
    acid_representation = torch.tensor(acid_representation.to_numpy(), dtype=torch.float32, device=device)
    
    # Apply L2 normalization.
    normed_acid = F.normalize(acid_representation, p=2, dim=1)
    
    # Calculate the cosine similarity matrix.
    acid_relation = torch.matmul(normed_acid, normed_acid.T)
    n_nodes = acid_representation.size(0)

    # 1. Build self-loops.
    self_loop_index = torch.arange(n_nodes, device=device).repeat(2, 1)  # (2, n_nodes)
    self_loop_attr = torch.ones(n_nodes, device=device)  # Weight = 1
    self_loop_type = torch.zeros(n_nodes, device=device, dtype=torch.long)  # Type = 0

    # 2. Build sequence-adjacency edges.
    # Forward edges (i -> i + 1)
    rows_forward = torch.arange(n_nodes - 1, device=device)
    cols_forward = rows_forward + 1
    # Reverse edges (i + 1 -> i)
    rows_backward = cols_forward
    cols_backward = rows_forward
    
    # Combine the sequence-adjacency edges.
    adj_rows = torch.cat([rows_forward, rows_backward])
    adj_cols = torch.cat([cols_forward, cols_backward])
    adj_index = torch.stack([adj_rows, adj_cols], dim=0)
    
    # Get the cosine-similarity weights for the sequence-adjacency edges.
    adj_attr = acid_relation[adj_rows, adj_cols]
    adj_type = torch.ones(adj_index.size(1), device=device, dtype=torch.long)  # Type = 1

    # 3. Build global k-nearest-neighbor edges.
    # Build a mask that excludes self-loops and sequence-adjacent pairs.
    mask = torch.ones((n_nodes, n_nodes), dtype=torch.bool, device=device)
    
    # Exclude self-loops.
    mask.fill_diagonal_(False)
    
    # Exclude sequence-adjacent pairs in both directions.
    mask[rows_forward, cols_forward] = False
    mask[cols_forward, rows_forward] = False
    
    # Apply the mask and find the top-k neighbors.
    masked_relation = acid_relation.masked_fill(~mask, -float('inf'))
    knn_vals, knn_indices = masked_relation.topk(k=k, dim=1)  # min(int(math.sqrt(n_nodes)), n_nodes - 1)
    
    # Build indices for the k-nearest-neighbor edges.
    knn_centers = torch.arange(n_nodes, device=device).repeat_interleave(knn_indices.size(1))
    knn_neighbors = knn_indices.flatten()
    # Forward direction: neighbor -> center
    forward_edges = torch.stack([knn_neighbors, knn_centers], dim=0)
    # Reverse direction: center -> neighbor
    reverse_edges = torch.stack([knn_centers, knn_neighbors], dim=0)
    # Combine edges in both directions.
    knn_index = torch.cat([forward_edges, reverse_edges], dim=1)
    knn_vals = torch.cat([knn_vals, knn_vals], dim=0)  # Duplicate the weights to match the bidirectional edge indices.

    # Keep only edges with positive cosine similarity.
    valid_mask = knn_vals.flatten() > 0  # Adjust this cutoff if needed.
    knn_index = knn_index[:, valid_mask]
    knn_attr = knn_vals.flatten()[valid_mask]
    knn_type = torch.full((1,knn_index.size(1)), 2, device=device, dtype=torch.long).squeeze()  # Type = 2

    # Combine all three edge types.
    edge_index = torch.cat([self_loop_index, adj_index, knn_index], dim=1)
    edge_attr = torch.cat([self_loop_attr, adj_attr, knn_attr])
    edge_type = torch.cat([self_loop_type, adj_type, knn_type])

    return {
        "x": acid_representation,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_type": edge_type,
        "sequence": sequence
    }


def backbone_coordinates2list(backbone_coords, atoms=None):
    """
    Extract coordinates for the requested backbone atoms.
    
    Parameters:
    backbone_coords (list): Per-residue dictionaries of backbone atom coordinates.
    atoms (list, optional): Atom keys to extract (default: ['N', 'CA', 'C', 'O']).
    
    Returns:
    list: Coordinates for each residue, with shape (len(atoms), 3) per residue.
    
    Raises:
    KeyError: If a requested atom is missing from a residue.
    """

    coordinates = []
    # Use the default atom keys.
    if atoms is None:   
        for residue in backbone_coords:
            coord = [
                residue["N"],   # Shape: (3,)
                residue["CA"],  # Shape: (3,)
                residue["C"],   # Shape: (3,)
                residue["O"]    # Shape: (3,)
            ]
            coordinates.append(coord)  # Each element has shape (4, 3).

    else:
        # Handle a custom selection, such as atoms=['CA', 'O'].
        for residue in backbone_coords:
            coord = []
            for atom in atoms:
                try:
                    # Look up the atom coordinates.
                    coord.append(residue[atom])
                except KeyError:
                    # Raise a more informative error if the atom is missing.
                    raise KeyError(f"Atom '{atom}' not found in residue. "
                                f"Available atoms: {list(residue.keys())}")
            coordinates.append(coord)  # Each element has shape (len(atoms), 3).

    
    return coordinates



def build_gvp_edges(sub_node_positions, sub_node_v, edge_mode, k=5, distance=10):
    """
    Args:
        sub_node_positions: 3D residue positions with shape (N, 3).
        sub_node_v: 3D backbone atom coordinates with shape (N, 4, 3).
        edge_mode: 'k_nearest' or 'distance_threshold'.
        k: Number of nearest neighbors, used only in 'k_nearest' mode.
        distance: Distance threshold, used only in 'distance_threshold' mode.
    
    Returns:
        edge_index: Edge indices of shape (2, E), ordered as neighbor to center.
        scalar_weights: Per-atom distances of shape (E, 4).
        vector_weights: Neighbor-to-center displacement vectors of shape (E, 4, 3).
    """
    device = sub_node_positions.device
    N = sub_node_positions.shape[0]
    
    # Compute the pairwise residue distances.
    dist_matrix = torch.cdist(sub_node_positions, sub_node_positions)  # (N, N)
    
    # Build the edge indices from center and neighbor node indices.
    if edge_mode == 'k_nearest':
        # Exclude self-neighbors by increasing the diagonal distances.
        eye = torch.eye(N, device=device) * 1e10
        masked_dist = dist_matrix + eye
        
        # Find the k nearest neighbors of each residue.
        _, neighbor_indices = torch.topk(masked_dist, k=k, dim=1, largest=False)
        center_indices = torch.arange(N, device=device).repeat_interleave(k)
        neighbor_indices = neighbor_indices.reshape(-1)
        
        # Forward direction: neighbor -> center
        forward_edges = torch.stack([neighbor_indices, center_indices], dim=0)
        # Reverse direction: center -> neighbor
        reverse_edges = torch.stack([center_indices, neighbor_indices], dim=0)
        # Combine edges in both directions.
        edge_index = torch.cat([forward_edges, reverse_edges], dim=1)

        
    elif edge_mode == 'distance_threshold':
        # Build a mask for non-diagonal entries within the threshold.
        mask = (dist_matrix <= distance) & ~torch.eye(N, dtype=torch.bool, device=device)
        center_indices, neighbor_indices = torch.where(mask)
        
        # Forward direction: neighbor -> center
        forward_edges = torch.stack([neighbor_indices, center_indices], dim=0)
        # Reverse direction: center -> neighbor
        reverse_edges = torch.stack([center_indices, neighbor_indices], dim=0)
        # Combine edges in both directions.
        edge_index = torch.cat([forward_edges, reverse_edges], dim=1)
        
    else:
        raise ValueError(f"Invalid edge_mode: {edge_mode}")
    
    # # Add a self-loop for each node.
    # self_loop = torch.stack([torch.arange(N, device=device), 
    #                          torch.arange(N, device=device)], dim=0)
    # edge_index = torch.cat([edge_index, self_loop], dim=1)  # (2, E + N)

    # Calculate edge weights in the neighbor-to-center direction.
    neighbor_atoms = sub_node_v[edge_index[0]]  # Neighbor atom coordinates of shape (E, 4, 3).
    center_atoms = sub_node_v[edge_index[1]]    # Center atom coordinates of shape (E, 4, 3).
    
    # Subtract neighbor from center coordinates to obtain displacement vectors.
    vector_weights = center_atoms - neighbor_atoms  # (E, 4, 3)
    
    # Take the vector norms to obtain per-atom distances.
    scalar_weights = torch.norm(vector_weights, dim=-1)  # (E, 4)
    
    return edge_index, scalar_weights, vector_weights


def build_strc_gvp_global_graph2(data, data2list, sequence, edge_mode='distance_threshold', distance=10, k=5, device='cpu'):
    """
    Build a point-cloud graph from protein structure coordinates.

    Args:
        data (pd.DataFrame): Node features and 3D coordinates.
        sequence (str): Protein sequence.
        distance (float): Distance threshold for edges in 'distance_threshold' mode.
        data2list (list): Per-residue dictionaries of backbone atom coordinates.
        edge_mode (str): Connect nodes using 'distance_threshold' or 'k_nearest'.
        k (int): Number of neighbors for each node in 'k_nearest' mode.

    Returns:
        dict: The node features, edge data, and protein sequence.
        Both scalar and vector features are included.
    """
    
    # Extract the C-alpha (CA) coordinates.
    node_positions = data.iloc[:, 4:7]
    node_positions = torch.tensor(node_positions.values, dtype=torch.float32, device=device)
    node_features = data.iloc[:, 7:]
    node_features = torch.tensor(node_features.values, dtype=torch.float32, device=device)
    node_v = torch.tensor(backbone_coordinates2list(data2list), dtype=torch.float32, device=device)


    # Build edges for the full protein structure.
    edge_index, edge_attr_s, edge_attr_v = build_gvp_edges(node_positions, node_v, edge_mode, k, distance=distance)
    
    return {
        "node_s": node_features,
        "node_v": node_v,
        "edge_index": edge_index,
        "edge_attr_s": edge_attr_s,
        "edge_attr_v": edge_attr_v,
        "sequence": sequence
    }