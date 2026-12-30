import os
import torch
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Any


def organize_graph_data_z(
    label_true: torch.Tensor,
    z: torch.Tensor,
    batch_indices: torch.Tensor
) -> List[Dict[str, Any]]:

    # Validate the input tensor shapes.
    B = label_true.shape[0]
    N = z.shape[0]
    
    if label_true.shape != (B, 1):
        raise ValueError(f"label_pred must have shape ({B}, 1); got {label_true.shape}")
    if batch_indices.shape != (N,):
        raise ValueError(f"batch_indices must have shape ({N},); got {batch_indices.shape}")
    
    # Prepare to collect the per-graph records.
    graph_data = []
    for graph_idx in range(B):

        # Build the node mask for the current graph within the batch.
        node_mask = (batch_indices == graph_idx)
        
        # Extract the current graph's node features.
        graph_z = z[node_mask]  # [num_nodes_in_graph, feature_dim]
        
        # Extract the graph-level data.
        graph_label_true = label_true[graph_idx]

        # Store the data for the current graph.
        graph_data.append({
            "z": graph_z.cpu(),
            "label_true": graph_label_true.cpu(),
            "node_index_in_batch": torch.where(node_mask)[0].cpu()  # Node indices in the original batch
        })
    
    return graph_data



def VGAE_val(model, dataloader, device):

    # Initialize optimizer and scheduler
    model.eval()
    loss_running = 0.0  # Running sum of the loss
    lists_graph = []
    
    with torch.no_grad():
        for sem_batch, struc_batch, targets in tqdm(dataloader, desc="Processing"):
            
            # Move data to device
            sem_batch = sem_batch.to(device)
            struc_batch = struc_batch.to(device)
            targets = targets.to(device)
            
            # Forward pass
            outputs = model(sem_batch, struc_batch)
            list_graph = organize_graph_data_z(targets, outputs['model_out'], outputs['batch'])

            # Compute loss
            loss_outputs = model.compute_loss(outputs)
            total_loss = loss_outputs['total_loss']
            
            # Record loss
            loss_running = loss_running + total_loss.item()
            lists_graph.extend(list_graph)
            
        # Calculate epoch statistics
        loss_avg = loss_running / len(dataloader)

    return {"loss_val":loss_avg, "list_latent": lists_graph}



def VGAE_info(model, dataloader, device):

    # Initialize optimizer and scheduler
    model.eval()
    lists_graph = []
    
    with torch.no_grad():
        for sem_batch, struc_batch, targets in tqdm(dataloader, desc="Processing"):
            
            # Move data to device
            sem_batch = sem_batch.to(device)
            struc_batch = struc_batch.to(device)
            targets = targets.to(device)
            
            # Forward pass
            outputs = model.inference(sem_batch, struc_batch)
            list_graph = organize_graph_data_z(targets, outputs['model_out'], outputs['batch'])
            lists_graph.extend(list_graph)

    return lists_graph
