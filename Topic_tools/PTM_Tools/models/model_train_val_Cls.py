import torch
import numpy as np
import pandas as pd
from math import sqrt
from tqdm import tqdm



# Compute a metric from confusion-matrix counts.
def calculate_metric(tp, fp, fn, tn, metric, beta):
    eps = 1e-7  # Prevent numerical instability.
    
    if metric == 'MCC':
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return (tp * tn - fp * fn) / (denom + eps) if denom > eps else 0
        
    elif metric == 'ACC':
        return (tp + tn) / (tp + fp + fn + tn + eps)
        
    elif metric == 'F1':
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        return 2 * precision * recall / (precision + recall + eps)
        
    elif metric == 'Fbeta':
        beta2 = beta ** 2
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        return (1 + beta2) * precision * recall / (beta2 * precision + recall + eps)
        
    elif metric == 'Precision' or metric == 'PPV':
        return tp / (tp + fp + eps)
        
    elif metric == 'Recall' or metric == 'Sensitivity' or metric == 'TPR':
        return tp / (tp + fn + eps)
        
    elif metric == 'Specificity' or metric == 'TNR':
        return tn / (tn + fp + eps)
        
    elif metric == 'Youden':
        tpr = tp / (tp + fn + eps)
        tnr = tn / (tn + fp + eps)
        return tpr + tnr - 1
        
    elif metric == 'Balanced_ACC':
        tpr = tp / (tp + fn + eps)
        tnr = tn / (tn + fp + eps)
        return (tpr + tnr) / 2
        
    elif metric == 'NPV':
        return tn / (tn + fn + eps)
        
    else:
        raise ValueError(f"Unsupported metric type: {metric}")



def find_optimal_threshold(logits, labels, metric='MCC', beta=1.0):
    """
    Find a binary classification threshold that maximizes the selected metric.
    
    Parameters:
    logits (torch.Tensor): Model logits with shape [N].
    labels (torch.Tensor): Ground-truth labels with shape [N].
    metric (str): Metric to maximize.
    beta (float): Beta parameter for the F-beta score.
    
    Returns:
    best_threshold (float): The best threshold found.
    best_preds (torch.Tensor): Predictions at the best threshold.
    best_metric (float): The metric value at the best threshold.
    """
    assert logits.shape == labels.shape, "The shapes of logits and labels do not match."
    
    # Flatten and detach the logits and labels.
    logits = logits.flatten().detach()
    labels = labels.flatten().detach()
    
    # Compute probabilities on the logits' device.
    with torch.no_grad():
        probs = torch.sigmoid(logits)
    
    # Explicitly copy large CUDA tensors to the CPU before NumPy conversion.
    if probs.device.type == 'cuda' and probs.numel() > 1e6:
        probs_np = probs.cpu().numpy()
        labels_np = labels.cpu().numpy()
    else:
        probs_np = probs.numpy()
        labels_np = labels.numpy()
    
    # Count positive and negative labels before testing thresholds.
    P = (labels_np == 1).sum()
    N = len(labels_np) - P
    
    # Test thresholds on sorted probabilities.
    thresholds = np.linspace(0, 1, 101)  # Use 101 evenly spaced thresholds.
    sorted_idx = np.argsort(probs_np)
    sorted_probs = probs_np[sorted_idx]
    sorted_labels = labels_np[sorted_idx]
    
    # Precompute cumulative counts for the threshold search.
    cum_tp = np.cumsum(sorted_labels[::-1])[::-1]
    cum_count = np.arange(len(sorted_probs), 0, -1)
    cum_fp = cum_count - cum_tp
    
    best_metric = -np.inf
    best_threshold = 0.5
    best_idx = len(sorted_probs) // 2
    
    # Search for the best threshold.
    for i in range(len(thresholds)):
        # Find the index of the current threshold in the sorted probabilities.
        idx = np.searchsorted(sorted_probs, thresholds[i])
        
        if idx >= len(sorted_probs):
            tp = 0
            fp = 0
        else:
            tp = cum_tp[idx] if idx < len(cum_tp) else 0
            fp = cum_fp[idx] if idx < len(cum_fp) else 0
        
        fn = P - tp
        tn = N - fp
        
        score = calculate_metric(tp, fp, fn, tn, metric, beta)
        
        if score > best_metric:
            best_metric = score
            best_threshold = thresholds[i]
            best_idx = idx
    
    # Generate predictions from the probability tensor.
    best_preds = (probs >= best_threshold).float()
    
    return float(best_threshold), best_preds, float(best_metric)



def combine_batch_logitresults(true_labels_list, logits_list, metric='MCC'):

    # Flatten batches lazily with a generator.
    def flatten_tensors(tensor_list):
        for tensor in tensor_list:
            yield tensor.detach().flatten()
    
    # Concatenate the flattened batches.
    true_labels_all = torch.cat(list(flatten_tensors(true_labels_list)))
    logits_all = torch.cat(list(flatten_tensors(logits_list)))

    
    # Find the threshold that maximizes the selected metric.
    best_threshold, best_preds, _ = find_optimal_threshold(
        logits=logits_all, 
        labels=true_labels_all, 
        metric=metric
    )
    
    # Build the results DataFrame.
    result_df = pd.DataFrame({
        'predict_labels': best_preds.cpu().numpy(),
        'true_labels': true_labels_all.cpu().numpy(),
        'logits': logits_all.cpu().numpy()
    })
    
    return result_df, float(best_threshold)



def combine_batch_logitresults_info(true_labels_list, logits_list, metric='MCC'):

    true_labels_all = torch.tensor(true_labels_list)
    logits_all = torch.tensor(logits_list)
    
    # Find the threshold that maximizes the selected metric.
    best_threshold, best_preds, _ = find_optimal_threshold(
        logits=logits_all, 
        labels=true_labels_all, 
        metric=metric
    )
    
    # Build the results DataFrame.
    result_df = pd.DataFrame({
        'predict_labels': best_preds.cpu().numpy(),
        'true_labels': true_labels_all.cpu().numpy(),
        'logits': logits_all.cpu().numpy()
    })
    
    return result_df, float(best_threshold)



def combine_batch_logitresults_with_threshold(true_labels_list, logits_list, threshold):

    # Yield one flattened batch at a time.
    def tensor_generator(tensor_list):
        for tensor in tensor_list:
            yield tensor.detach().flatten()
    
    # Concatenate the batches and move the results to the CPU.
    true_labels_cat = torch.cat(list(tensor_generator(true_labels_list))).cpu()
    logits_cat = torch.cat(list(tensor_generator(logits_list))).cpu()
    
    # Apply sigmoid and threshold the probabilities to obtain predicted labels.
    with torch.no_grad():
        probs = torch.sigmoid(logits_cat)
        pred_labels = (probs > threshold).int()
    
    # Build the results DataFrame.
    result_df = pd.DataFrame({
        'true_labels': true_labels_cat.numpy(),
        'predict_labels': pred_labels.numpy(),
        'logits': logits_cat.numpy()
    })
    
    return result_df



def combine_batch_predresults(pred_labels_list, true_labels_list, logits_list):
    
    # Concatenate all batches on their current device.
    pred_labels_all = torch.cat(pred_labels_list, dim=0)
    true_labels_all = torch.cat(true_labels_list, dim=0)
    logits_all = torch.cat(logits_list, dim=0)

    # Flatten predictions, labels, and logits to matching dimensions.
    pred_labels_all = pred_labels_all.flatten()
    true_labels_all = true_labels_all.flatten()
    logits_all = logits_all.flatten()

    # Move each combined output to the CPU once.
    pred_np = pred_labels_all.detach().cpu().numpy()
    true_np = true_labels_all.detach().cpu().numpy()
    logits_np = logits_all.detach().cpu().numpy()

    # Create the DataFrame.
    result_df = pd.DataFrame({
        'predict_labels': pred_np,
        'true_labels': true_np,
        'logits': logits_np
    })
    
    return result_df



def model_evl(model, dataloader, metric='MCC', device='cpu'):
    """
    Evaluate the classifier and select a threshold using the combined batch results.
    
    Inputs:
        The model processes semantic and structural graph batches provided by dataloader.
        Inference runs on device; metric determines how thresholds are ranked.
    
    Returns:
        result_df: Batch results with 'predict_labels', 'true_labels', and 'logits' columns.
        best_threshold: The threshold that best scores on the selected metric.
        The threshold search uses logits from all batches.
        Batch outputs are collected on the CPU.
    """
    model.eval()
    
    # Initialize the lists for batch outputs.
    true_labels_list = []
    logits_list = []

    with torch.no_grad():
        for sem_batch, struc_batch, targets in tqdm(dataloader, desc="Processing"):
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



def model_pred(model, dataloader, loss_fn, threshold, device='cpu'):
    """
    Classify each batch at the supplied threshold and combine the results.
    
    Inputs:
        The model processes semantic and structural graph batches provided by dataloader.
        loss_fn.classify applies the supplied threshold to each batch on device.
    
    Returns:
        result_df: Batch results with 'predict_labels', 'true_labels', and 'logits' columns.
        The supplied threshold is used for each batch.
        Predictions and labels are flattened across batches.
        Batch outputs are collected on the CPU.
    """
    model.eval()
    
    # Initialize the lists for batch outputs.
    pred_labels_list = []
    true_labels_list = []
    logits_list = []

    with torch.no_grad():
        for sem_batch, struc_batch, targets in tqdm(dataloader, desc="Processing"):
            # Transfer each batch to the target device without blocking.
            sem_batch = sem_batch.to(device, non_blocking=True)
            struc_batch = struc_batch.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            
            # Run model inference.
            global_out = model(sem_batch, struc_batch)
            pred_label, logit = loss_fn.classify(global_out['cls_logits'], threshold)
            
            # Collect the batch outputs on the CPU.
            pred_labels_list.append(pred_label.cpu())
            true_labels_list.append(targets.cpu())
            logits_list.append(logit.cpu())

    return combine_batch_predresults(pred_labels_list, true_labels_list, logits_list)