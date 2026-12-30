import torch
from tqdm import tqdm
import pandas as pd
import os



def select_best_checkpoint(save_path, file_name='train_history.csv', metric_column='val_acc', mode = 'min'):
    """
    Read the training history, find the best epoch for the selected metric, and retain its checkpoint.
    
    Parameters:
    save_path: Directory containing the training history and checkpoints.
    metric_column: Column used to rank epochs (default: 'val_acc').
    """
    # Read the training history.
    history_path = os.path.join(save_path, file_name)
    df = pd.read_csv(history_path)
    
    # Check that the metric column exists.
    if metric_column not in df.columns:
        raise ValueError(f"Column '{metric_column}' not found in training history")
    
    # Find the best epoch for the selected metric.
    if mode == 'min':
        best_epoch = df.loc[df[metric_column].idxmin(), 'Epoch']
    elif mode == 'max':
        best_epoch = df.loc[df[metric_column].idxmax(), 'Epoch']
    else:
        raise ValueError("mode must be either 'min' or 'max'")
    
    # Iterate over the directory and keep the best checkpoint.
    for fname in os.listdir(save_path):
        # Match the checkpoint filename pattern.
        if fname.startswith("checkpoint") and fname.endswith(".pth"):
            # Extract the epoch number from the filename.
            file_epoch = int(fname.replace("checkpoint", "").replace(".pth", ""))
            # Remove checkpoint files for the other epochs.
            if file_epoch != best_epoch:
                os.remove(os.path.join(save_path, fname))
    
    #print(f"Keeping the best checkpoint: checkpoint{best_epoch}.pth")
    return best_epoch



def select_best_checkpoint_from_df(df, metric_column='val_acc', mode = 'min'):
    """
    Find the best epoch for the selected metric in the training history DataFrame.
    
    Parameters:
    df: Training history with an 'Epoch' column and the selected metric column.
    metric_column: Column used to rank epochs (default: 'val_acc').
    """
    
    # Check that the metric column exists.
    if metric_column not in df.columns:
        raise ValueError(f"Column '{metric_column}' not found in training history")
    
    # Find the best epoch for the selected metric.
    if mode == 'min':
        best_epoch = df.loc[df[metric_column].idxmin(), 'Epoch']
    elif mode == 'max':
        best_epoch = df.loc[df[metric_column].idxmax(), 'Epoch']
    else:
        raise ValueError("mode must be either 'min' or 'max'")
    
    return best_epoch