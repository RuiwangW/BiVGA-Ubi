from concurrent.futures import ThreadPoolExecutor
import numpy as np
import h5py
import torch


def parallel_load_h5(file_path, workers=4):
    """Load HDF5 data using multiple threads."""
    data_list = []
    
    with h5py.File(file_path, "r") as f:
        features = f["features"]
        targets = f["targets"]
        
        def process_sample(i):
            # Process one sample.
            flat = features[i]
            seq_len = flat.shape[0] // 256
            return (
                torch.from_numpy(flat.reshape(seq_len, 256)).float(),
                torch.tensor(targets[i])
            )
        
        # Process samples in parallel using a thread pool.
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(process_sample, i) for i in range(len(features))]
            for future in futures:
                data_list.append(future.result())
    
    return data_list





def load_h5_to_list(file_path):
    """Load variable-length data from an HDF5 file into a list of PyTorch tensors."""
    data_list = []
    
    with h5py.File(file_path, "r") as f:
        # Get references to the datasets.
        features = f["features"]
        targets = f["targets"]
        
        # Check that the datasets are consistent.
        assert len(features) == len(targets), "The feature and label counts do not match"
        
        # Process each sample in turn.
        for i in range(len(features)):
            # Read the features and restore their shape.
            flat_feature = features[i]
            seq_len = flat_feature.shape[0] // 256  # Calculate the original sequence length.
            feature_tensor = torch.from_numpy(
                flat_feature.reshape(seq_len, 256)  # Restore the feature dimension.
            ).float()
            
            # Read and convert the labels.
            target_tensor = torch.tensor(targets[i], dtype=torch.long)
            
            data_list.append((feature_tensor, target_tensor))
    
    return data_list
