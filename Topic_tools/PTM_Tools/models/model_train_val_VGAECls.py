import os
import torch
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Any
from .model_train_val_Cls import combine_batch_predresults, combine_batch_logitresults


def organize_graph_data(
    label_true: torch.Tensor,
    label_pred: torch.Tensor,
    logit: torch.Tensor,
    attention_weight: torch.Tensor,
    z: torch.Tensor,
    z_pooled: torch.Tensor,
    # base1_indices: torch.Tensor,
    sem_batch: torch.Tensor,
    struc_batch: torch.Tensor,
    batch_indices: torch.Tensor
) -> List[Dict[str, Any]]:

    # Validate the input tensor shapes.
    B = label_pred.shape[0]
    N = z.shape[0]
    
    assert sem_batch.batch.dim() == 1, "batch must be 1D tensor"
    assert sem_batch.edge_index.dim() == 2, "edge_index must be 2D tensor"
    assert struc_batch.batch.dim() == 1, "batch must be 1D tensor"
    assert struc_batch.edge_index.dim() == 2, "edge_index must be 2D tensor"

    # Add a dimension to 1D tensors.
    if label_true.ndim == 1:
        label_true = label_true.unsqueeze(1)  # Expand (B,) to (B, 1).
    elif label_true.shape != (B, 1):
        raise ValueError(f"label_true must have shape ({B},) or ({B}, 1); got {label_true.shape}")
    if label_pred.ndim == 1:
        label_pred = label_pred.unsqueeze(1)  # Expand (B,) to (B, 1).
    elif label_pred.shape != (B, 1):
        raise ValueError(f"label_pred must have shape ({B},) or ({B}, 1); got {label_pred.shape}")
    if logit.ndim == 1:
        logit = logit.unsqueeze(1)  # Expand (B,) to (B, 1).
    elif logit.shape != (B, 1):
        raise ValueError(f"logit must have shape ({B},) or ({B}, 1); got {logit.shape}")
    
    num_heads = attention_weight.shape[0]
    if attention_weight.shape != (num_heads, N, N):
        raise ValueError(f"attention_weight must have shape ({num_heads}, {N}, {N}); got {attention_weight.shape}")
    if z_pooled.shape != (B, z.shape[1]):
        raise ValueError(f"z_pooled must have shape ({B}, {z.shape[1]}); got {z_pooled.shape}")
    if batch_indices.shape != (N,):
        raise ValueError(f"batch_indices must have shape ({N},); got {batch_indices.shape}")
    
    graph_counts = torch.bincount(sem_batch.batch)
    graph_offsets = torch.cat([torch.tensor([0], device=sem_batch.batch.device), torch.cumsum(graph_counts, dim=0)[:-1]])

    # Prepare to collect the per-graph records.
    graph_data = []
    for (graph_idx, i) in zip(range(B), range(len(graph_counts))):

        start_idx = graph_offsets[i]
        end_idx = start_idx + graph_counts[i]
        
        # Mask edges to select only those in the current graph.
        sem_src_mask = (sem_batch.edge_index[0] >= start_idx) & (sem_batch.edge_index[0] < end_idx)
        sem_dst_mask = (sem_batch.edge_index[1] >= start_idx) & (sem_batch.edge_index[1] < end_idx)
        sem_mask = sem_src_mask & sem_dst_mask

        struc_src_mask = (struc_batch.edge_index[0] >= start_idx) & (struc_batch.edge_index[0] < end_idx)
        struc_dst_mask = (struc_batch.edge_index[1] >= start_idx) & (struc_batch.edge_index[1] < end_idx)
        struc_mask = struc_src_mask & struc_dst_mask
        
        # Extract and convert the indices.
        sem_local_edges = sem_batch.edge_index[:, sem_mask].clone()
        sem_local_edges -= start_idx  # Convert batch-wide indices to local graph indices.
        sem_local_edges_attr = sem_batch.edge_attr[[sem_mask]].clone()
        sem_local_edges_type = sem_batch.edge_type[[sem_mask]].clone()


        struc_local_edges = struc_batch.edge_index[:, struc_mask].clone()
        struc_local_edges -= start_idx  # Convert batch-wide indices to local graph indices.
        struc_local_edges_attr = 1/torch.mean(struc_batch.edge_attr[0], dim=1) 
        struc_local_edges_attr = struc_local_edges_attr[[struc_mask]].clone()

        # Build the node mask for the current graph within the batch.
        node_mask = (batch_indices == graph_idx)
        graph_z = z[node_mask]  # [num_nodes_in_graph, feature_dim]
        graph_attn_weights = attention_weight[:,node_mask,:][:,:,node_mask]
        
        # Extract the graph-level data.
        graph_label_true = label_true[graph_idx]
        graph_label_pred = label_pred[graph_idx]      # [1]
        graph_logit = logit[graph_idx]           # [1]
        graph_z_pooled = z_pooled[graph_idx]     # [feature_dim]
        # graph_base1_indices = base1_indices[graph_idx]
        
        if graph_label_true.cpu() == 1 and graph_label_pred.cpu() == 1:
            group = 'TP'
        elif graph_label_true.cpu() == 0 and graph_label_pred.cpu() == 0:
            group = 'TN'
        elif graph_label_true.cpu() == 0 and graph_label_pred.cpu() == 1:
            group = 'FP'
        elif graph_label_true.cpu() == 1 and graph_label_pred.cpu() == 0:
            group = 'FN'
        else:
            continue  # Skip invalid labels.

        # Store the data for the current graph.
        graph_data.append({
            "label_true": graph_label_true.cpu(),
            "label_pred": graph_label_pred.cpu(),
            "logit": graph_logit.cpu(),
            "group": group,
            "sem_edge_index": sem_local_edges.cpu(),
            "sem_edge_attr": sem_local_edges_attr.cpu(),
            "sem_edge_type": sem_local_edges_type.cpu(),
            "struc_edge_index": struc_local_edges.cpu(),
            "struc_edge_attr": struc_local_edges_attr.cpu(),
            # "base1_indices": graph_base1_indices.cpu(),
            "z_pooled": graph_z_pooled.cpu(),
            "z": graph_z.cpu(),
            "attention_weights": graph_attn_weights.cpu(),  # num_heads matrices of shape [num_nodes, num_nodes]
        })
    
    return graph_data



def process_batch(sem_batch, struc_batch, mode="all", random_feature=False, random_edgedelete=False, edge_collection_rate=0.5):
    """
    Process a batch, optionally randomizing features and removing random edges.
    
    Args:
        sem_batch: Batch of semantic graphs.
        struc_batch: Batch of structural graphs.
        mode: Processing mode: "only-sem", "only-struc", or "all" (default: "all").
        random_feature: Whether to randomize features (default: False).
        random_edgedelete: Whether to remove randomly selected edges (default: False).
        edge_collection_rate: Fraction of edges to retain (default: 0.5).
    
    Returns:
        The processed sem_batch and struc_batch.
    """
    with torch.no_grad():
        if random_feature:
            if mode in ["only-sem", "all"]:
                # Randomize the semantic graph features.
                sem_batch.x = torch.rand(sem_batch.x.size()) * (sem_batch.x.max().item() - sem_batch.x.min().item()) + sem_batch.x.min().item()
            if mode in ["only-struc", "all"]:
                # Randomize the structural graph features.
                struc_batch.x[0] = torch.rand(struc_batch.x[0].size()) * (struc_batch.x[0].max().item() - struc_batch.x[0].min().item()) + struc_batch.x[0].min().item()
        
        if random_edgedelete:
            if mode in ["only-sem", "all"]:
                # Sample edges from the semantic graph.
                num_edges = sem_batch.edge_index.shape[1]
                indices_to_keep = torch.randperm(num_edges)[:int(num_edges * edge_collection_rate)]
                indices_to_keep = indices_to_keep.sort().values  # Sort the sampled edge indices to preserve their original order.
                sem_batch.edge_index = sem_batch.edge_index[:, indices_to_keep]
                sem_batch.edge_attr = sem_batch.edge_attr[indices_to_keep]
                sem_batch.edge_type = sem_batch.edge_type[indices_to_keep]   

            if mode in ["only-struc", "all"]:
                # Sample edges from the structural graph.
                num_edges = struc_batch.edge_index.shape[1]
                indices_to_keep = torch.randperm(num_edges)[:int(num_edges * edge_collection_rate)]
                indices_to_keep = indices_to_keep.sort().values  # Sort the sampled edge indices to preserve their original order.
                struc_batch.edge_index = struc_batch.edge_index[:, indices_to_keep]
                struc_batch.edge_attr[0] = struc_batch.edge_attr[0][indices_to_keep,:]
                struc_batch.edge_attr[1] = struc_batch.edge_attr[1][indices_to_keep,:,:]
    
    return sem_batch, struc_batch


def VGAECls_train(model, datasetloader_train, function_loss, dawl, optimizer, step, history_step, model_type, device, accumulation_steps=2):
    
    model.train()  # Enable training mode.
    loss_running = 0.0  # Running sum of the loss
    
    # Initialize the lists for batch tensors.
    list_true_labels = []
    list_logits = []

    # Initialize the gradient accumulation counter.
    accumulation_count = 0

    for batch_idx, (sem_batch, struc_batch, targets) in tqdm(enumerate(datasetloader_train), total=len(datasetloader_train), desc=f"model Training", leave=False):
        
        sem_batch = sem_batch.to(device)
        struc_batch = struc_batch.to(device)
        targets = targets.to(device)
        
        # Run the forward pass and read the classification output.
        outputs = model(sem_batch, struc_batch)
        logit = outputs['cls_logits']
        
        list_true_labels.append(targets)
        list_logits.append(logit)

        # Calculate the individual loss terms.
        loss_cls = function_loss.forward(outputs['cls_logits'], targets.unsqueeze(1))
        loss_output = model.compute_loss(outputs)
        
        # Combine the individual losses.
        if model_type == "VGAE2Cls_GAGV":
            loss_sum = dawl.calc_mt_loss([loss_cls, outputs['sparse_loss'], 
                                            loss_output['sem_adj_loss'], loss_output['sem_recon_loss'], loss_output['sem_kl_loss'], 
                                            loss_output['struc_adj_loss'], loss_output['struc_recon_loss'], loss_output['struc_kl_loss']])
        elif model_type == "VGAE2Cls_GAGVA":
            loss_sum = dawl.calc_mt_loss([loss_cls, outputs['sparse_loss'], 
                                            loss_output['sem_adj_loss'], loss_output['sem_recon_loss'], loss_output['sem_kl_loss'], 
                                            loss_output['struc_adj_loss'], loss_output['struc_recon_loss'], loss_output['struc_kl_loss']])
        elif model_type == "VGAE2Cls_GA":
            loss_sum = dawl.calc_mt_loss([loss_cls, outputs['sparse_loss'], 
                                            loss_output['sem_adj_loss'], loss_output['sem_recon_loss'], loss_output['sem_kl_loss']])
        elif model_type == "VGAE2Cls_GV":
            loss_sum = dawl.calc_mt_loss([loss_cls, outputs['sparse_loss'], 
                                            loss_output['struc_adj_loss'], loss_output['struc_recon_loss'], loss_output['struc_kl_loss']])
        elif model_type == "VGAE2Cls_GVA":
            loss_sum = dawl.calc_mt_loss([loss_cls, outputs['sparse_loss'], 
                                            loss_output['struc_adj_loss'], loss_output['struc_recon_loss'], loss_output['struc_kl_loss']])
        
        elif model_type == "VGAE2Cls_GAGVA_nr":
            loss_sum = dawl.calc_mt_loss([loss_cls, outputs['sparse_loss'], 
                                            loss_output['sem_adj_loss'], loss_output['sem_recon_loss'],
                                            loss_output['struc_adj_loss'], loss_output['struc_recon_loss']])
        elif model_type == "VGAE2Cls_GAGVA_na":
            loss_sum = dawl.calc_mt_loss([loss_cls,
                                            loss_output['sem_adj_loss'], loss_output['sem_recon_loss'], loss_output['sem_kl_loss'], 
                                            loss_output['struc_adj_loss'], loss_output['struc_recon_loss'], loss_output['struc_kl_loss']])
        elif model_type == "VGAE2Cls_GAGVA_nrec":
            loss_sum = dawl.calc_mt_loss([loss_cls, outputs['sparse_loss'], 
                                            loss_output['sem_kl_loss'], 
                                            loss_output['struc_kl_loss']])
        elif model_type == "VGAE2Cls_GAGVA_nkl":
            loss_sum = dawl.calc_mt_loss([loss_cls, outputs['sparse_loss'], 
                                            loss_output['sem_adj_loss'], loss_output['sem_recon_loss'],
                                            loss_output['struc_adj_loss'], loss_output['struc_recon_loss']])
        elif model_type == "VGAE2Cls_GAGVA_ndawl":
            loss_sum = loss_cls + outputs['sparse_loss'] + loss_output['sem_adj_loss'] + loss_output['sem_recon_loss'] + loss_output['sem_kl_loss'] + \
                       loss_output['struc_adj_loss'] + loss_output['struc_recon_loss'] + loss_output['struc_kl_loss']

        
        # Scale the loss by the number of accumulation steps.
        scaled_loss = loss_sum / accumulation_steps
        scaled_loss.backward()  # Accumulate gradients.
        accumulation_count += 1

        # Update parameters once the accumulation window is full.
        if accumulation_count % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()  # Clear accumulated gradients.
        
        # Record the original, unscaled loss.
        step = step + 1
        loss_running = loss_running + loss_sum.item()
        history_step.append({"Step": step, "Step_loss": loss_sum.item()}) 

    # Apply gradients from any remaining batches in an incomplete window.
    if accumulation_count % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()

    return loss_running, list_true_labels, list_logits, step, history_step


def VGAECls_val(model, dataloader, metric='MCC', device='cpu'):

    model.eval()
    # Initialize the lists for batch outputs.
    true_labels_list = []
    logits_list = []

    with torch.no_grad():
        for sem_batch, struc_batch, targets in tqdm(dataloader, desc="model val", leave=False):
            # Transfer each batch to the target device without blocking.
            sem_batch = sem_batch.to(device, non_blocking=True)
            struc_batch = struc_batch.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            
            # Run model inference.
            global_out = model(sem_batch, struc_batch)
            logit = global_out['cls_logits']
            
            # Collect the batch outputs on the CPU.
            true_labels_list.append(targets.cpu())
            logits_list.append(logit.cpu())
    
    return combine_batch_logitresults(true_labels_list, logits_list, metric)


def VGAECls_predlogits(model, dataloader, device='cpu', mode="all", random_feature=False, random_edgedelete=False, edge_collection_rate=0.5):
    
    model.eval()

    # Initialize the lists for batch outputs.
    list_label_true = []
    list_logits = []
    
    with torch.no_grad():
        for sem_batch, struc_batch, targets in tqdm(dataloader, desc="model info", leave=False):
            
            if random_feature or random_edgedelete:
                sem_batch, struc_batch = process_batch(sem_batch, struc_batch, mode, random_feature, random_edgedelete, edge_collection_rate)            
            
            sem_batch = sem_batch.to(device)
            struc_batch = struc_batch.to(device)
            targets = targets.to(device)
            
            # Forward pass
            outputs = model.inference(sem_batch, struc_batch)
            logit = outputs['cls_logits']
            
            # Collect pooled embeddings and targets for the current batch.
            list_label_true.append(targets.cpu())
            list_logits.append(logit.cpu())

    return list_label_true, list_logits



def VGAECls_info(model, dataloader, loss_fn, threshold, device='cpu', mode="all", random_feature=False, random_edgedelete=False, edge_collection_rate=0.5):
    
    model.eval()
    graph_lists = []

    # Initialize the lists for batch outputs.
    list_label_pred = []
    list_label_true = []
    list_logits = []
    
    with torch.no_grad():
        # for sem_batch, struc_batch, targets, base1_indices in tqdm(dataloader, desc="model info", leave=False):
        for sem_batch, struc_batch, targets in tqdm(dataloader, desc="model info", leave=True):

            if random_feature or random_edgedelete:
                sem_batch, struc_batch = process_batch(sem_batch, struc_batch, mode, random_feature, random_edgedelete, edge_collection_rate)

            sem_batch = sem_batch.to(device)
            struc_batch = struc_batch.to(device)
            targets = targets.to(device)
            # base1_indices = base1_indices.to(device)
            
            # Forward pass
            outputs = model.inference(sem_batch, struc_batch)
            label_pred, logit = loss_fn.classify(outputs['cls_logits'], threshold)
            attention_weight = outputs['multiattention_information']
            z = outputs['model_out']
            z_pooled = outputs['pooled']
            batch_indices = outputs['batch']
            
            # Collect pooled embeddings and targets for the current batch.
            list_label_true.append(targets.cpu())
            list_label_pred.append(label_pred.cpu())
            list_logits.append(logit.cpu())

            # graph_list = organize_graph_data(targets, label_pred, logit, attention_weight[0].cpu(), z.cpu(), z_pooled.cpu(), base1_indices.cpu(), sem_batch.cpu(), struc_batch.cpu(), batch_indices.cpu())
            graph_list = organize_graph_data(targets, label_pred, logit, attention_weight[0].cpu(), z.cpu(), z_pooled.cpu(), sem_batch.cpu(), struc_batch.cpu(), batch_indices.cpu())
            graph_lists.extend(graph_list)

    return combine_batch_predresults(list_label_pred, list_label_true, list_logits), graph_lists