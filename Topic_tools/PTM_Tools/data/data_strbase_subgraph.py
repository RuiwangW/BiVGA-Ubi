import torch
from torch_geometric.data import Data



def find_nearest_neighbors(site, window_size, node_v, device='cpu'):
    """
    Find the nearest nodes to the specified site, including the center node.
    
    The implementation keeps the main neighbor search in tensor operations:
    1. Handle empty and trivial inputs before the main calculation.
    2. Use native PyTorch operations.
    3. Limit intermediate tensor allocation.
    4. Limit memory accesses.
    5. Run the main tensor operations on the selected device.
    
    Returns: (0-based indices including the center, 1-based indices including the center).
    """
    N = len(node_v)
    # Handle empty input and invalid site or window values.
    if window_size < 1 or N == 0 or site < 1 or site > N:
        return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)
    
    # Convert to a 0-based index.
    center_idx = site - 1
    
    # Return only the center if the window or graph has size 1.
    if window_size == 1 or N == 1:
        indices = torch.tensor([center_idx], dtype=torch.long, device=device)
        return indices, indices + 1
    
    # Return all nodes if the window covers the entire graph.
    if window_size >= N:
        indices = torch.arange(N, dtype=torch.long, device=device)
        indices, _ = indices.sort()
        return indices, indices + 1
    
    # Calculate distances using native tensor operations.
    # Move the data to the target device.
    node_v = node_v.to(device)
    center = node_v[center_idx]
    
    # Compute squared distances without taking square roots.
    dist_sq = torch.sum((node_v - center.unsqueeze(0))**2, dim=1)
    
    # Ensure the center node is included.
    dist_sq[center_idx] = -1
    
    # Select all nearest neighbors in one topk call.
    _, topk_indices = torch.topk(dist_sq, k=window_size, largest=False)
    
    # Replace the first entry in place if it is not the center.
    if topk_indices[0] != center_idx:
        topk_indices[0] = center_idx
    
    # Sort the indices and create their 1-based counterparts.
    topk_indices, _ = topk_indices.sort()
    one_base = topk_indices + 1
    
    return topk_indices, one_base



def subgraph_seq_with_label_strbase(graph_dict, base0_indices, base1_indices, label_str, label_hot, device):

    # Read the sequence length and node count first.
    N = len(graph_dict["sequence"])
    num_nodes = len(base0_indices)
    
    # Return an empty graph when no nodes are selected.
    if num_nodes == 0:
        return Data(num_nodes=0)
    
    # Create a node mask and use it to filter the edges.
    device_graph_dict = graph_dict['edge_index'].device
    base0_indices = base0_indices.to(device_graph_dict)
    base1_indices = base1_indices.to(device_graph_dict)
    node_mask = torch.zeros(N, dtype=torch.bool, device=device_graph_dict)
    node_mask[base0_indices] = True
    src, dst = graph_dict["edge_index"]
    edge_mask = node_mask[src] & node_mask[dst]
    
    # Remap node indices.
    remap = torch.full((N,), -1, dtype=torch.long, device=device_graph_dict)
    remap[base0_indices] = torch.arange(num_nodes, device=device_graph_dict)
    sub_edge_index = remap[graph_dict["edge_index"][:, edge_mask]].to(device)
    
    # Prepare the features on the target device.
    node_features = graph_dict["x"][base0_indices].to(device)
    edge_attr = graph_dict["edge_attr"][edge_mask].to(device)
    edge_type = graph_dict["edge_type"][edge_mask].to(device)
    
    # Prepare the labels.
    if torch.is_tensor(label_hot):
        label_hot = label_hot.to(device)
    
    # Create the subgraph object.
    sub_graph = Data(
        x=node_features,                 # Features for the selected nodes
        edge_index=sub_edge_index,       # Manually remapped edge indices
        edge_attr=edge_attr,             # Filtered edge features
        edge_type=edge_type,             # Filtered edge types
        label_str=label_str,
        label_hot=label_hot,
        base0_indices=base0_indices.to(device),     # Node indices in the original protein
        base1_indices=base1_indices.to(device),
        num_nodes=num_nodes,             # Explicit node count
    )
    
    return sub_graph



def subgraph_str_with_label_strbase(graph_dict, base0_indices, base1_indices, label_str, label_hot, device):

    # Read the sequence length first.
    N = len(graph_dict["sequence"])
    num_nodes = len(base0_indices)
    
    # Handle the case where no nodes are selected.
    if num_nodes == 0:
        return Data(num_nodes=0)
    
    # Prepare the node mask for edge filtering.
    device_graph_dict = graph_dict['edge_index'].device
    base0_indices = base0_indices.to(device_graph_dict)
    base1_indices = base1_indices.to(device_graph_dict)
    node_mask = torch.zeros(N, dtype=torch.bool, device=device_graph_dict)
    node_mask[base0_indices] = True
    src, dst = graph_dict["edge_index"]
    edge_mask = node_mask[src] & node_mask[dst]
    
    # Create the node index mapping.
    remap = torch.full((N,), -1, dtype=torch.long, device=device_graph_dict)
    remap[base0_indices] = torch.arange(num_nodes, device=device_graph_dict)
    sub_edge_index = remap[graph_dict["edge_index"][:, edge_mask]].to(device)
    
    # Prepare both node feature channels on the target device.
    s_features = graph_dict["node_s"][base0_indices].to(device)
    v_features = graph_dict["node_v"][base0_indices].to(device)
    
    # Prepare both edge feature channels on the target device.
    edge_attr_s = graph_dict["edge_attr_s"][edge_mask].to(device)
    edge_attr_v = graph_dict["edge_attr_v"][edge_mask].to(device)
    
    # Prepare the labels.
    if torch.is_tensor(label_hot):
        label_hot = label_hot.to(device)
    
    # Build the dual-channel subgraph.
    sub_graph = Data(
        x=(s_features, v_features),         # Dual-channel node features
        edge_index=sub_edge_index,           # Remapped edge indices
        edge_attr=(edge_attr_s, edge_attr_v), # Dual-channel edge features
        label_str=label_str,
        label_hot=label_hot,
        base0_indices=base0_indices.to(device),
        base1_indices=base1_indices.to(device),
        num_nodes=num_nodes
    )
    
    return sub_graph