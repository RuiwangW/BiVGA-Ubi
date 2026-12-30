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
import seaborn as sns


def count_predict_label_columns(df, headname_col = "predict_label"):
    """Count columns whose names start with headname_col."""
    # Require a pandas DataFrame.
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")
    
    # Find the matching columns.
    predict_cols = [col for col in df.columns if col.startswith(headname_col)]
    return len(predict_cols)



def evaluate_classification(df, save_path, title="val", save_image=True):
    """
    Evaluate the classifier and optionally save a report and plots.
    
    Parameters:
    df: DataFrame with 'predict_labels', 'true_labels', and 'logits' columns.
    save_path: Output directory for the report and plots.
    title: Output filename prefix (default: 'val').
    
    Returns:
    dict: The evaluation metrics.
    """
    
    # Create the output directory when saving is enabled.
    if save_image:
        os.makedirs(save_path, exist_ok=True) 

    # Read the true labels and predictions, and convert logits to probabilities.
    y_true = df['true_labels']
    y_pred = df['predict_labels']
    y_probs = 1 / (1 + np.exp(-df['logits']))
    
    # =====================
    # 1. Plot the ROC curve.
    # =====================
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {title}')
    plt.legend(loc="lower right")
    if save_image:
        plt.savefig(os.path.join(save_path, f"{title}_roc_auc.png"))
    plt.close()
    
    # =====================
    # 2. Plot the precision-recall curve.
    # =====================
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(recall, precision)
    
    plt.figure()
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {title}')
    plt.legend(loc="lower left")
    if save_image:
        plt.savefig(os.path.join(save_path, f"{title}_pr_auc.png"))
    plt.close()
    
    # =====================
    # 3. Plot the confusion matrix as percentages.
    # =====================
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_percent, annot=True, fmt='.2f', cmap='Blues', 
               xticklabels=['0', '1'], 
               yticklabels=['0', '1'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title(f'Confusion Matrix (%) - {title}')
    if save_image:
        plt.savefig(os.path.join(save_path, f"{title}_confusion_matrix.png"))
    plt.close()
    
    # =====================
    # 4. Calculate the evaluation metrics.
    # =====================
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average='macro')
    recall_macro = recall_score(y_true, y_pred, average='macro')
    f1_macro = f1_score(y_true, y_pred, average='macro')
    mcc = matthews_corrcoef(y_true, y_pred)
    
    # Assemble the report.
    if save_image:
        report = f"Evaluation Mode: SINGLE_LABEL (1 classes)\n\n"
        report += "=== Metrics ===\n"
        report += f"AUC: {roc_auc:.4f}\n"
        report += f"PR_AUC: {pr_auc:.4f}\n"
        report += f"Accuracy: {accuracy:.4f}\n"
        report += f"Precision (Macro): {precision_macro:.4f}\n"
        report += f"Recall (Macro): {recall_macro:.4f}\n"
        report += f"F1 (Macro): {f1_macro:.4f}\n"
        report += f"MCC: {mcc:.4f}\n\n"
        
        report += "=== Classification Report ===\n"
        report += classification_report(y_true, y_pred, target_names=['0.0', '1.0'])
        
        # Save the report to a file.
        with open(os.path.join(save_path, f"{title}_report.txt"), 'w') as f:
            f.write(report)
    
    # =====================
    # 5. Build the metrics dictionary.
    # =====================
    metrics_dict = {
        'AUC': roc_auc,
        'PR_AUC': pr_auc,
        'Accuracy': accuracy,
        'Precision_Macro': precision_macro,
        'Recall_Macro': recall_macro,
        'F1_Macro': f1_macro,
        'MCC': mcc
    }
    
    return metrics_dict
