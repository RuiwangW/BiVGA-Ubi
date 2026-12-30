import torch
from torch_geometric.data import Data



def get_window_indices(site, window_size, max_nodes, device='cpu'):
    """Get window indices without creating an intermediate list."""
    center = site - 1  # Convert to 0-based indices.
    half_window = (window_size - 1) // 2
    
    # Compute the start and stop indices directly.
    start = max(0, center - half_window)
    end = min(max_nodes, center + half_window + 1)
    
    # Create the tensor directly rather than converting a list.
    base0_indices = torch.arange(start, end, dtype=torch.long, device=device)
    base1_indices = torch.arange(start + 1, end + 1, dtype=torch.long, device=device)
    
    return base0_indices, base1_indices



def subgraph_seq_with_label_seqbase(graph_dict, base0_indices, base1_indices, label_str, label_hot, device):
    """Build the subgraph with fewer copies and device transfers."""
    
    # Read frequently used values first.
    max_nodes = len(graph_dict["sequence"])
    sequence_len = max_nodes  # The maximum node count is the sequence length.
    num_nodes = len(base0_indices)
    
    # Select the subgraph nodes with a mask.
    device_graph_dict = graph_dict['edge_index'].device
    base0_indices = base0_indices.to(device_graph_dict)
    base1_indices = base1_indices.to(device_graph_dict)
    node_mask = torch.zeros(sequence_len, dtype=torch.bool, device=device_graph_dict)
    node_mask[int(base0_indices[0]):int(base1_indices[-1])] = True
    
    # Use the node mask to filter edges directly.
    src, dst = graph_dict["edge_index"]
    edge_mask = node_mask[src] & node_mask[dst]
    
    # Remap node indices.
    remap = torch.full((sequence_len,), -1, dtype=torch.long, device=device_graph_dict)
    remap[base0_indices] = torch.arange(num_nodes, device=device_graph_dict)
    
    # Remap edge indices.
    sub_edge_index = remap[graph_dict["edge_index"][:, edge_mask]].to(device)
    
    # Extract only the requested features.
    x_sub = graph_dict["x"][base0_indices].to(device)
    edge_attr_sub = graph_dict["edge_attr"][edge_mask].to(device)
    edge_type_sub = graph_dict["edge_type"][edge_mask].to(device)
    
    # Move label_hot to the target device if it is a tensor.
    if torch.is_tensor(label_hot):
        label_hot = label_hot.to(device)
    
    # Create the subgraph without copying the data again.
    sub_graph = Data(
        x=x_sub,
        edge_index=sub_edge_index,
        edge_attr=edge_attr_sub,
        edge_type=edge_type_sub,
        # label_str=label_str,
        label_hot=label_hot,
        base0_indices=base0_indices.to(device),
        base1_indices=base1_indices.to(device),
        num_nodes=num_nodes,
    )
    
    return sub_graph



def subgraph_str_with_label_seqbase(graph_dict, base0_indices, base1_indices, label_str, label_hot, device):
    """Build a subgraph with two feature channels."""
    
    # Read the sequence length first.
    max_nodes = len(graph_dict["sequence"])
    sequence_len = max_nodes
    num_nodes = len(base0_indices)
    
    # Create the node mask.
    device_graph_dict = graph_dict['edge_index'].device
    base0_indices = base0_indices.to(device_graph_dict)
    base1_indices = base1_indices.to(device_graph_dict)
    node_mask = torch.zeros(sequence_len, dtype=torch.bool, device=device_graph_dict)
    node_mask[int(base0_indices[0]):int(base1_indices[-1])] = True
    
    # Filter the relevant edges directly.
    src, dst = graph_dict["edge_index"]
    edge_mask = node_mask[src] & node_mask[dst]
    
    # Remap node indices.
    remap = torch.full((sequence_len,), -1, dtype=torch.long, device=device_graph_dict)
    remap[base0_indices] = torch.arange(num_nodes, device=device_graph_dict)
    
    # Remap edge indices.
    sub_edge_index = remap[graph_dict["edge_index"][:, edge_mask]].to(device)
    
    # Extract both node feature channels.
    s_features = graph_dict["node_s"][base0_indices].to(device)
    v_features = graph_dict["node_v"][base0_indices].to(device)
    
    # Extract both edge feature channels.
    edge_attr_s = graph_dict["edge_attr_s"][edge_mask].to(device)
    edge_attr_v = graph_dict["edge_attr_v"][edge_mask].to(device)
    
    # Prepare the labels.
    if torch.is_tensor(label_hot):
        label_hot = label_hot.to(device)
    
    # Build the dual-channel subgraph.
    sub_graph = Data(
        x=(s_features, v_features),
        edge_index=sub_edge_index,
        edge_attr=(edge_attr_s, edge_attr_v),
        # label_str=label_str,
        label_hot=label_hot,
        base0_indices=base0_indices.to(device),
        base1_indices=base1_indices.to(device),
        num_nodes=num_nodes
    )
    
    return sub_graph