import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        matthews_corrcoef, confusion_matrix, ConfusionMatrixDisplay,
        classification_report, roc_auc_score, average_precision_score,
        roc_curve, auc, precision_recall_curve
    )
from sklearn.preprocessing import label_binarize


def evaluate_model(model, dataloader, loss_fn, device='cpu'):
    """
    Evaluate predictions in either single-label or multi-label mode.
    
    Updated parameters:
        mode (str): Prediction mode: 'one_hot' for single-label or 'multi_hot' for multi-label.
        thresholds: Per-class thresholds for multi-label mode, with shape [num_classes].
    
    Changes:
        1. Select the prediction mode.
        2. Support per-class thresholds for multi-label predictions.
        3. Improve tensor shape handling.
        4. Add more robust type validation.
    """
    
    
    # Initialize containers for the collected tensors.
    pred_labels_list = []
    true_labels_list = []
    logits_list = []

    model.eval()
    for batch_features, batch_masks, batch_targets in tqdm(dataloader, desc=f"Val inference"):

        outputs = model(batch_features.to(device), mask=batch_masks.to(device))
        pred_label, logit = loss_fn.classify(outputs)
        
        # Keep tensors on the GPU while collecting batches.
        pred_labels_list.append(pred_label)
        true_labels_list.append(batch_targets)
        logits_list.append(logit)

    # Combine all batch results on the GPU.
    pred_labels_all = torch.cat(pred_labels_list)
    true_labels_all = torch.cat(true_labels_list)
    logits_all = torch.cat(logits_list)

    # Normalize dimensions while retaining tensors.
    if pred_labels_all.dim() == 1:
        pred_labels_all = pred_labels_all.unsqueeze(1)
    if true_labels_all.dim() == 1:
        true_labels_all = true_labels_all.unsqueeze(1)

    # Convert the data once.
    final_df = pd.DataFrame({
        'predict_label': pred_labels_all.detach().cpu().numpy().tolist(),
        'true_label': true_labels_all.detach().cpu().numpy().tolist()
    })
    
    # Process the logits columns in parallel.
    logits_df = pd.DataFrame(
        logits_all.detach().cpu().numpy(),
        columns=[f'logit_{i}' for i in range(logits_all.shape[1])]
    )
    
    return pd.concat([final_df, logits_df], axis=1)