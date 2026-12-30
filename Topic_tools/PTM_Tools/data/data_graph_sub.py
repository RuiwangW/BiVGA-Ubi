# Import necessary libraries and modules
import torch
import numpy as np
from itertools import chain
from torch_geometric.data import Data
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def backbone_coordinates2list(backbone_coords):
    """
    Extract the N, CA, C, and O atom coordinates from each residue.

    Parameters:
    backbone_coords (list): Residue dictionaries with 'N', 'CA', 'C', and 'O' keys.

    Returns:
    list: The N, CA, C, and O atom coordinates for each residue, with shape (4, 3) per residue.
    """
    coordinates = []
    for residue in backbone_coords:
        coord = [
            residue["N"],   # Shape: (3,)
            residue["CA"],  # Shape: (3,)
            residue["C"],   # Shape: (3,)
            residue["O"]    # Shape: (3,)
        ]
        coordinates.append(coord)  # Each element has shape (4, 3).
    
    return coordinates



# Recursively flatten nested edge lists while keeping edge pairs intact.
def deep_flatten(lst):
    for item in lst:
        if isinstance(item, list) and len(item) == 2 and isinstance(item[0], int):
            yield item
        else:
            yield from deep_flatten(item)



def build_seq_graph(acid_representation, sequence, site, window_size=15, window_indices=None):
    """
    Build a subsequence graph around a site, using the strongest available edge when none meets the threshold.

    Args:
        acid_representation: Amino acid feature matrix.
        sequence (str): Protein sequence.
        site (int): 1-based index of the center site.
        window_size (int): Window size.
        window_indices (list | None): Optional 1-based residue indices for the window.

    Returns:
        Data: A PyTorch Geometric Data object for the subsequence graph.
    """
    # Convert the features to a tensor and calculate their similarity matrix.
    acid_representation = torch.tensor(acid_representation.to_numpy(), dtype=torch.float32, device=device)

    acid_representation.to(device)
    acid_relation = torch.matmul(acid_representation, acid_representation.T)

    # Calculate the window indices.
    if window_indices is None:
        window_start = max(site - (window_size-1)//2, 1)
        window_end = min(site + (window_size-1)//2, len(sequence))
        window_indices = list(range(window_start, window_end + 1))
    window = [i-1 for i in window_indices]  # Convert to 0-based indices.

    # Initialize the edge lists.
    edges = []
    edge_weights = []
    acid_relation_window = acid_relation[torch.tensor(window), :][:, torch.tensor(window)]

    for idx_i, i in enumerate(window):
        # Get all weights in the current row except the diagonal entry (i == j).
        row = acid_relation_window[idx_i]
        mask = np.arange(len(window)) != idx_i
        relevant_weights = row[mask]
        relevant_j = [window[idx_j] for idx_j in np.where(mask)[0]]
        
        # Pair each j with its weight and find the maximum.
        paired = list(zip(relevant_j, relevant_weights))
        max_j, max_w = max(paired, key=lambda x: x[1])
        
        # Keep edges with weights greater than 75.
        selected = [(j, w) for j, w in paired if w > 75]
        
        if not selected:
            # Add the edge with the highest weight.
            edges.append([[i, max_j]])
            edge_weights.append([max_w / 100])
        else:
            # Add all edges that meet the threshold.
            edges.append([[i, j] for j, _ in selected])
            edge_weights.append([w / 100 for _, w in selected])

    # Build the graph data.
    edge_index = torch.tensor(list(deep_flatten(edges)), dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(list(chain.from_iterable(edge_weights)), dtype=torch.float)
    x_node = acid_representation[window]

    # Map original node indices to their local indices in the window.
    mapping = {old: new for new, old in enumerate(window)}
    row = edge_index[0].apply_(lambda x: mapping[x])
    col = edge_index[1].apply_(lambda x: mapping[x])
    edge_index = torch.stack([row, col])

    # Build the final Data object.
    data = Data(x=x_node, edge_index=edge_index, edge_attr=edge_attr)
    data.site = site
    data.sequence = sequence
    data.window_indices_1_based = window_indices

    return data



def build_strc_graph(struct, sequence, site, window_size=15, distance=10, window_indices=None, mode='sequence', edge_mode='distance_threshold', k=5):
    """
    Build a point-cloud graph from protein structure coordinates.

    Args:
        struct: Parsed protein structure containing the C-alpha coordinates.
        sequence (str): Protein sequence.
        site (int): 1-based index of the center site.
        window_size (int): Number of residues in the window.
        distance (float): Distance threshold for edges in 'distance_threshold' mode.
        window_indices (list, optional): 1-based residue indices for the window.
        mode (str): Select window residues by 'sequence' order or by structural 'distance'.
        edge_mode (str): Connect nodes using 'distance_threshold' or 'k_nearest'.
        k (int): Number of neighbors for each node in 'k_nearest' mode.

    Returns:
        data (Data): PyTorch Geometric Data object for the point-cloud graph.
        The residue indices are stored in data.window_indices_1_based.
    """

    # Extract the C-alpha (CA) coordinates.
    ca_atoms = struct[struct.atom_name == "CA"]
    node_positions = torch.tensor(ca_atoms.coord, dtype=torch.float)
    # node_names = ca_atoms.res_name

    # Convert the site from 1-based to 0-based indexing.
    site = site - 1

    # Get the residue indices for the window.
    if window_indices is None:
        if mode == 'sequence':
            # Select the window in sequence order.
            window_start = max(site - int((window_size-1)/2), 0)  # Start at index 0 or later.
            window_end = min(site + int((window_size-1)/2 + 1), len(sequence))  # Add one because range excludes its stop value.
            window_indices = list(range(window_start, window_end))
        elif mode == 'distance':
            # Select the window by distance from the site.
            site_position = node_positions[site]  # Center site coordinates
            distances_to_site = torch.norm(node_positions - site_position, dim=1)  # Measure the distance from each residue to the center site.
            _, sorted_indices = torch.sort(distances_to_site)  # Sort by distance.
            window_indices = sorted_indices[:window_size].tolist()  # Take the window_size closest sites.
        else:
            raise ValueError("Invalid mode. Choose 'sequence' or 'distance'.")
    else:
        window_indices = [i-1 for i in window_indices]  # Convert to 0-based indices.

    # Extract the node coordinates for the window.
    sub_node_positions = node_positions[window_indices]

    # Build the edges.
    num_nodes = sub_node_positions.size(0)
    distances = torch.cdist(sub_node_positions, sub_node_positions, p=2)
    edge_index = []
    edge_attr = []

    if edge_mode == 'distance_threshold':
        # Build edges based on the distance threshold.
        for i in range(num_nodes):
            neighbors = (distances[i] < distance).nonzero(as_tuple=False).view(-1).tolist()
            neighbors.remove(i)  # Exclude the node itself.
            for neighbor in neighbors:
                edge_index.append([i, neighbor])
                edge_attr.append(distances[i][neighbor].item())
    elif edge_mode == 'k_nearest':
        # Connect each node to its k nearest neighbors.
        for i in range(num_nodes):
            _, sorted_neighbors = torch.sort(distances[i])
            k_neighbors = sorted_neighbors[1:k+1].tolist()  # Take the k nearest neighbors, excluding the node itself.
            for neighbor in k_neighbors:
                edge_index.append([i, neighbor])
                edge_attr.append(distances[i][neighbor].item())
    else:
        raise ValueError("Invalid edge_mode. Choose 'distance_threshold' or 'k_nearest'.")

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    data = Data(x=sub_node_positions, edge_index=edge_index, edge_attr=edge_attr)
    data.site = site + 1  # Convert the site back to 1-based indexing.
    data.sequence = sequence
    data.window_indices_1_based = [i + 1 for i in window_indices]

    return data



def build_strc_graph_from_DSSP(data, sequence, site, window_size=15, distance=10, window_indices=None, 
                               mode='sequence', edge_mode='distance_threshold', k=5):
    """
    Build a point-cloud graph from protein structure coordinates.

    Args:
        data (pd.DataFrame): Node features and 3D coordinates.
        sequence (str): Protein sequence.
        site (int): 1-based index of the center site.
        window_size (int): Number of residues in the window.
        distance (float): Distance threshold for edges in 'distance_threshold' mode.
        window_indices (list, optional): 1-based residue indices for the window.
        mode (str): Select window residues by 'sequence' order or by structural 'distance'.
        edge_mode (str): Connect nodes using 'distance_threshold' or 'k_nearest'.
        k (int): Number of neighbors for each node in 'k_nearest' mode.

    Returns:
        data (Data): PyTorch Geometric Data object for the point-cloud graph.
        The residue indices are stored in data.window_indices_1_based.
    """
    
    # Extract the C-alpha (CA) coordinates.
    node_positions = data.iloc[:, -3:]
    node_positions = torch.tensor(node_positions.values, dtype=torch.float32)
    node_features = data.iloc[:, 1:]
    node_features = torch.tensor(node_features.values, dtype=torch.float32)

    # Convert the site from 1-based to 0-based indexing.
    site = site - 1

    # Get the residue indices for the window.
    if window_indices is None:
        if mode == 'sequence':
            # Select the window in sequence order.
            window_start = max(site - int((window_size-1)/2), 0)  # Start at index 0 or later.
            window_end = min(site + int((window_size-1)/2 + 1), len(sequence))  # Add one because range excludes its stop value.
            window_indices = list(range(window_start, window_end))
        elif mode == 'distance':
            # Select the window by distance from the site.
            site_position = node_positions[site]  # Center site coordinates
            distances_to_site = torch.norm(node_positions - site_position, dim=1)  # Measure the distance from each residue to the center site.
            _, sorted_indices = torch.sort(distances_to_site)  # Sort by distance.
            window_indices = sorted_indices[:window_size].tolist()  # Take the window_size closest sites.
        else:
            raise ValueError("Invalid mode. Choose 'sequence' or 'distance'.")
    else:
        window_indices = [i-1 for i in window_indices]  # Convert to 0-based indices.

    # Extract the node coordinates for the window.
    sub_node_positions = node_positions[window_indices]
    sub_node_features = node_features[window_indices]

    # Build the edges.
    num_nodes = sub_node_positions.size(0)
    distances = torch.cdist(sub_node_positions, sub_node_positions, p=2)
    edge_index = []
    edge_attr = []

    if edge_mode == 'distance_threshold':
        # Build edges based on the distance threshold.
        for i in range(num_nodes):
            neighbors = (distances[i] < distance).nonzero(as_tuple=False).view(-1).tolist()
            neighbors.remove(i)  # Exclude the node itself.
            for neighbor in neighbors:
                edge_index.append([i, neighbor])
                edge_attr.append(distances[i][neighbor].item())
    elif edge_mode == 'k_nearest':
        # Connect each node to its k nearest neighbors.
        for i in range(num_nodes):
            _, sorted_neighbors = torch.sort(distances[i])
            k_neighbors = sorted_neighbors[1:k+1].tolist()  # Take the k nearest neighbors, excluding the node itself.
            for neighbor in k_neighbors:
                edge_index.append([i, neighbor])
                edge_attr.append(distances[i][neighbor].item())
    else:
        raise ValueError("Invalid edge_mode. Choose 'distance_threshold' or 'k_nearest'.")

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    data = Data(x=sub_node_features, edge_index=edge_index, edge_attr=edge_attr)
    data.site = site + 1  # Convert the site back to 1-based indexing.
    data.sequence = sequence
    data.window_indices_1_based = [i + 1 for i in window_indices]

    return data



def build_gvp_edges(sub_node_positions, sub_node_v, edge_mode, k=5, distance=10):
    """
    Args:
        sub_node_positions: 3D residue positions with shape (N, 3).
        sub_node_v: 3D backbone atom coordinates with shape (N, 4, 3).
        edge_mode: 'k_nearest' or 'distance_threshold'.
        k: Number of nearest neighbors, used only in 'k_nearest' mode.
        distance: Distance threshold, used only in 'distance_threshold' mode.
    
    Returns:
        edge_index: Edge indices with shape (2, E).
        scalar_weights: Per-atom distances of shape (E, 4).
        vector_weights: Per-atom displacement vectors with shape (E, 4, 3).
    """
    device = sub_node_positions.device
    N = sub_node_positions.shape[0]
    
    # Compute the pairwise residue distances.
    dist_matrix = torch.cdist(sub_node_positions, sub_node_positions)  # (N, N)
    
    # Build the edge indices.
    if edge_mode == 'k_nearest':
        # Exclude self-neighbors by increasing the diagonal distances.
        eye = torch.eye(N, device=device) * 1e10
        masked_dist = dist_matrix + eye
        
        # Find the k nearest neighbors of each residue.
        _, indices = torch.topk(masked_dist, k=k, dim=1, largest=False)
        rows = torch.arange(N, device=device).repeat_interleave(k)
        cols = indices.reshape(-1)
        
    elif edge_mode == 'distance_threshold':
        # Build a mask for non-diagonal entries within the threshold.
        mask = (dist_matrix <= distance) & ~torch.eye(N, dtype=torch.bool, device=device)
        rows, cols = torch.where(mask)
        
    else:
        raise ValueError(f"Invalid edge_mode: {edge_mode}")
    
    edge_index = torch.stack([rows, cols], dim=0)  # (2, E)
    
    # Calculate the edge weights.
    i_atoms = sub_node_v[edge_index[0]]  # (E, 4, 3)
    j_atoms = sub_node_v[edge_index[1]]  # (E, 4, 3)
    
    # Vector weights are displacements between corresponding atoms.
    vector_weights = j_atoms - i_atoms  # (E, 4, 3)
    
    # Scalar weights are the Euclidean distances between corresponding atoms.
    scalar_weights = torch.norm(vector_weights, dim=-1)  # (E, 4)
    
    return edge_index, scalar_weights, vector_weights



def build_strc_gvp_graph(data, data2list, sequence, site, window_size=15, window_indices=None,
                         mode='sequence', edge_mode='distance_threshold', distance=10, k=5):
    """
    Build a point-cloud graph from protein structure coordinates.

    Args:
        data (pd.DataFrame): Node features and 3D coordinates.
        sequence (str): Protein sequence.
        site (int): 1-based index of the center site.
        window_size (int): Number of residues in the window.
        distance (float): Distance threshold for edges in 'distance_threshold' mode.
        window_indices (list, optional): 1-based residue indices for the window.
        mode (str): Select window residues by 'sequence' order or by structural 'distance'.
        edge_mode (str): Connect nodes using 'distance_threshold' or 'k_nearest'.
        k (int): Number of neighbors for each node in 'k_nearest' mode.

    Returns:
        data (Data): PyTorch Geometric Data object for the point-cloud graph.
        The residue indices are stored in data.window_indices_1_based.
    """
    
    # Extract the C-alpha (CA) coordinates.
    node_positions = data.iloc[:, -3:]
    node_positions = torch.tensor(node_positions.values, dtype=torch.float32, device=device)
    node_features = data.iloc[:, 1:-3]
    node_features = torch.tensor(node_features.values, dtype=torch.float32, device=device)
    node_v = torch.tensor(backbone_coordinates2list(data2list), dtype=torch.float32, device=device)

    # Convert the site from 1-based to 0-based indexing.
    site = site - 1
    # Get the residue indices for the window.
    if window_indices is None:
        if mode == 'sequence':
            # Select the window in sequence order.
            window_start = max(site - int((window_size-1)/2), 0)  # Start at index 0 or later.
            window_end = min(site + int((window_size-1)/2 + 1), len(sequence))
            window_indices = list(range(window_start, window_end))
        elif mode == 'distance':
            # Select the window by distance from the site.
            site_position = node_positions[site]  # Center site coordinates
            distances_to_site = torch.norm(node_positions - site_position, dim=1)  # Measure the distance from each residue to the center site.
            _, sorted_indices = torch.sort(distances_to_site)  # Sort by distance.
            window_indices = sorted_indices[:window_size].tolist()  # Take the window_size closest sites.
        else:
            raise ValueError("Invalid mode. Choose 'sequence' or 'distance'.")
    else:
        window_indices = [i-1 for i in window_indices]  # Convert to 0-based indices.

    # Extract the node coordinates for the window.
    sub_node_positions = node_positions[window_indices]
    sub_node_s = node_features[window_indices]
    sub_node_v = node_v[window_indices]

    edge_index, edge_attr_s, edge_attr_v = build_gvp_edges(sub_node_positions, sub_node_v, edge_mode, k, distance=distance)

    data = Data(x=(sub_node_s, sub_node_v), edge_index=edge_index, edge_attr=(edge_attr_s, edge_attr_v))
    data.site = site + 1  # Convert the site back to 1-based indexing.
    data.sequence = sequence
    data.sub_node_positions = sub_node_positions
    data.window_indices_1_based = [i + 1 for i in window_indices]
    return data
