import os
import torch
import random
from tqdm import tqdm
from torch.utils.data import Dataset
from torch_geometric.data import Batch
from torch.utils.data import DataLoader
from ..data import subgraph_seq_with_label_seqbase, subgraph_str_with_label_seqbase
from ..data import subgraph_seq_with_label_strbase, subgraph_str_with_label_strbase



class SubGraphPairDataset_seqbase5(Dataset):
    def __init__(self, graphpath_seq, graphpath_str, df, dict_indices, windows=7, 
                 hot_colname="Ubiquitination", drop_indices=None, balance=False, device="cpu"):
        self.graphpath_seq = graphpath_seq
        self.graphpath_str = graphpath_str
        self.dict_indices = dict_indices
        self.windows = windows
        self.sites = [site for site in df['Position']]
        self.Label_str = [label for label in df['Modification']]
        self.Label_hot = torch.tensor(df[hot_colname].values.astype(int), dtype=torch.float32)
        self.device = device
        self.balance = balance  # Store the class-balancing flag.

        # Initialize the indices of columns to drop.
        if drop_indices is None:
            self.drop_indices = []
        elif isinstance(drop_indices, int):
            self.drop_indices = [drop_indices]
        else:
            self.drop_indices = drop_indices

        # Check that the files exist and load the graphs into dictionaries.
        self.entry_names = [entry for entry in df['Entry']]
        expected_files = [f"{entry}.pt" for entry in df['Entry']]
        self.common_files = []
        
        # Initialize the graph dictionaries.
        self.graphdicts_seq = {}
        self.graphdicts_str = {}
        
        for filename in tqdm(expected_files, desc="Loading graph data", unit="file"):
            sem_path = os.path.join(graphpath_seq, filename)
            struc_path = os.path.join(graphpath_str, filename)
            if os.path.exists(sem_path) and os.path.exists(struc_path):
                self.common_files.append(filename)
                # Load the graphs into dictionaries keyed by filename.
                self.graphdicts_seq[filename] = torch.load(sem_path, weights_only=True)
                self.graphdicts_str[filename] = torch.load(struc_path, weights_only=True)
            else:
                print(f"Warning: {filename} not found in both directories")

        # Build separate index lists for positive and negative examples.
        self._init_class_indices()

    def _init_class_indices(self):
        """Build the base index mapping with separate positive and negative indices."""
        self.all_indices = list(range(len(self.common_files)))
        self.pos_indices = [idx for idx in self.all_indices if self.Label_hot[idx] == 1]
        self.neg_indices = [idx for idx in self.all_indices if self.Label_hot[idx] == 0]
        
        self.current_neg_indices = []  # Negative indices for the current epoch.
        print(f"Dataset initialized: Total={len(self.all_indices)}, "
              f"Positive={len(self.pos_indices)}, Negative={len(self.neg_indices)}, "
              f"Balancing={'ON' if self.balance else 'OFF'}")

    def resample_negatives(self):
        """In balanced mode, call each epoch to sample as many negatives as positives."""
        if not self.balance:
            return
            
        # Randomly sample as many negatives as positives.
        num_pos = len(self.pos_indices)
        self.current_neg_indices = random.sample(self.neg_indices, min(num_pos, len(self.neg_indices)))
        print(f"Resampled negatives: {len(self.current_neg_indices)} "
              f"({len(self.current_neg_indices)}/{len(self.neg_indices)} negatives used)")
        
        # Build the combined index for the current epoch.
        self.composite_indices = self.pos_indices + self.current_neg_indices
        random.shuffle(self.composite_indices)  # Shuffle the positive and negative examples together.

    def __len__(self):
        if self.balance:
            # In balanced mode, return twice the positive count (positives plus as many negatives).
            return len(self.composite_indices) if hasattr(self, 'composite_indices') else 2 * len(self.pos_indices)
        return len(self.common_files)

    def __getitem__(self, idx):
        # Use the combined index mapping in balanced mode.
        if self.balance:
            if not hasattr(self, 'composite_indices'):
                self.resample_negatives()  # Initialize the combined index before first use.
            real_idx = self.composite_indices[idx]
        else:
            real_idx = idx

        entry_name = self.entry_names[real_idx]
        filename = self.common_files[real_idx]
        site = self.sites[real_idx]
        label_str = self.Label_str[real_idx]
        label_hot = self.Label_hot[real_idx]
        ws = self.windows
        
        # Retrieve the graphs from the dictionaries rather than loading them from disk.
        graphdict_seq = self.graphdicts_seq[filename]
        graphdict_str = self.graphdicts_str[filename]

        key = f"{entry_name}_{site}"
        base0_indices = self.dict_indices[ws][key]['base0_indices']
        base1_indices = self.dict_indices[ws][key]['base1_indices']

        # ======== Diagnostic checks ========
        # Check the index bounds using the number of nodes in graphdict_str.
        num_nodes_str = graphdict_str['node_s'].shape[0]
        if base0_indices.max() >= num_nodes_str or base0_indices.min() < 0:
            print(f"=== Out of bounds at dataset idx {idx} (real_idx {real_idx}) ===")
            print(f"  entry_name: {entry_name}, site: {site}, filename: {filename}")
            print(f"  graphdict_str node_s shape: {graphdict_str['node_s'].shape}")
            print(f"  base0_indices min: {base0_indices.min().item()}, max: {base0_indices.max().item()}")
            print(f"  base0_indices: {base0_indices}")   # For many indices, consider printing only those that are out of bounds.
            # Set a breakpoint here or raise an exception to stop execution.
            raise IndexError(f"base0_indices max {base0_indices.max()} >= num_nodes {num_nodes_str}")
        # =============================

        try:
            subgraph_seq = subgraph_seq_with_label_seqbase(graphdict_seq, base0_indices, base1_indices, label_str, label_hot, self.device)
            subgraph_str = subgraph_str_with_label_seqbase(graphdict_str, base0_indices, base1_indices, label_str, label_hot, self.device)
        except Exception as e:
            print(f"Error at dataset idx {idx} (real_idx {real_idx}): {e}")
            raise

        # subgraph_seq = subgraph_seq_with_label_seqbase(graphdict_seq, base0_indices, base1_indices, label_str, label_hot, self.device)
        # subgraph_str = subgraph_str_with_label_seqbase(graphdict_str, base0_indices, base1_indices, label_str, label_hot, self.device)
        target = label_hot.to(self.device)
        
        # Drop the specified columns.
        if self.drop_indices:
            mask = torch.ones_like(target, dtype=torch.bool)
            mask[self.drop_indices] = False
            target = target[mask]
        
        return subgraph_seq, subgraph_str, target



class SubGraphPairDataset_strbase5(Dataset):
    def __init__(self, graphpath_seq, graphpath_str, df, dict_indices, windows=7, 
                 hot_colname="Ubiquitination", drop_indices=None, balance=False, device="cpu"):
        self.graphpath_seq = graphpath_seq
        self.graphpath_str = graphpath_str
        self.dict_indices = dict_indices
        self.windows = windows
        self.sites = [site for site in df['Position']]
        self.Label_str = [label for label in df['Modification']]
        self.Label_hot = torch.tensor(df[hot_colname].values.astype(int), dtype=torch.float32)
        self.device = device
        self.balance = balance  # Store the class-balancing flag.

        # Initialize the indices of columns to drop.
        if drop_indices is None:
            self.drop_indices = []
        elif isinstance(drop_indices, int):
            self.drop_indices = [drop_indices]
        else:
            self.drop_indices = drop_indices

        # Check that the files exist and load the graphs into dictionaries.
        self.entry_names = [entry for entry in df['Entry']]
        expected_files = [f"{entry}.pt" for entry in df['Entry']]
        self.common_files = []
        
        # Initialize the graph dictionaries.
        self.graphdicts_seq = {}
        self.graphdicts_str = {}
        
        for filename in tqdm(expected_files, desc="Loading graph data", unit="file"):
            sem_path = os.path.join(graphpath_seq, filename)
            struc_path = os.path.join(graphpath_str, filename)
            if os.path.exists(sem_path) and os.path.exists(struc_path):
                self.common_files.append(filename)
                # Load the graphs into dictionaries keyed by filename.
                self.graphdicts_seq[filename] = torch.load(sem_path, weights_only=True)
                self.graphdicts_str[filename] = torch.load(struc_path, weights_only=True)
            else:
                print(f"Warning: {filename} not found in both directories")

        # Build separate index lists for positive and negative examples.
        self._init_class_indices()

    def _init_class_indices(self):
        """Build the base index mapping with separate positive and negative indices."""
        self.all_indices = list(range(len(self.common_files)))
        self.pos_indices = [idx for idx in self.all_indices if self.Label_hot[idx] == 1]
        self.neg_indices = [idx for idx in self.all_indices if self.Label_hot[idx] == 0]
        
        self.current_neg_indices = []  # Negative indices for the current epoch.
        print(f"Dataset initialized: Total={len(self.all_indices)}, "
              f"Positive={len(self.pos_indices)}, Negative={len(self.neg_indices)}, "
              f"Balancing={'ON' if self.balance else 'OFF'}")

    def resample_negatives(self):
        """In balanced mode, call each epoch to sample as many negatives as positives."""
        if not self.balance:
            return
            
        # Randomly sample as many negatives as positives.
        num_pos = len(self.pos_indices)
        self.current_neg_indices = random.sample(self.neg_indices, min(num_pos, len(self.neg_indices)))
        print(f"Resampled negatives: {len(self.current_neg_indices)} "
              f"({len(self.current_neg_indices)}/{len(self.neg_indices)} negatives used)")
        
        # Build the combined index for the current epoch.
        self.composite_indices = self.pos_indices + self.current_neg_indices
        random.shuffle(self.composite_indices)  # Shuffle the positive and negative examples together.

    def __len__(self):
        if self.balance:
            # In balanced mode, return twice the positive count (positives plus as many negatives).
            return len(self.composite_indices) if hasattr(self, 'composite_indices') else 2 * len(self.pos_indices)
        return len(self.common_files)

    def __getitem__(self, idx):
        # Use the combined index mapping in balanced mode.
        if self.balance:
            if not hasattr(self, 'composite_indices'):
                self.resample_negatives()  # Initialize the combined index before first use.
            real_idx = self.composite_indices[idx]
        else:
            real_idx = idx

        entry_name = self.entry_names[real_idx]
        filename = self.common_files[real_idx]
        site = self.sites[real_idx]
        label_str = self.Label_str[real_idx]
        label_hot = self.Label_hot[real_idx]
        ws = self.windows
        
        # Retrieve the graphs from the dictionaries rather than loading them from disk.
        graphdict_seq = self.graphdicts_seq[filename]
        graphdict_str = self.graphdicts_str[filename]

        key = f"{entry_name}_{site}"
        base0_indices = self.dict_indices[ws][key]['base0_indices']
        base1_indices = self.dict_indices[ws][key]['base1_indices']

        subgraph_seq = subgraph_seq_with_label_strbase(graphdict_seq, base0_indices, base1_indices, label_str, label_hot, self.device)
        subgraph_str = subgraph_str_with_label_strbase(graphdict_str, base0_indices, base1_indices, label_str, label_hot, self.device)
        target = label_hot.to(self.device)
        
        # Drop the specified columns.
        if self.drop_indices:
            mask = torch.ones_like(target, dtype=torch.bool)
            mask[self.drop_indices] = False
            target = target[mask]
        
        return subgraph_seq, subgraph_str, target



def dual_modal_collate5(batch):
    """Collate paired semantic and structural graphs into batches.
    Args:
        batch: List of (sem_graph, struc_graph, target) tuples.
               Both sem_graph and struc_graph are Data objects.
    Returns:
        sem_batch (Batch): Batched semantic graphs.
        struc_batch (Batch): Batched structural graphs.
        targets (Tensor): Stacked labels of shape [batch_size, ...].
    """
    # Unpack the data for each modality.
    sem_list = [item[0] for item in batch]
    struc_list = [item[1] for item in batch]
    targets = torch.stack([item[2] for item in batch])
    
    # Check that both modalities contain the same number of graphs (optional).
    assert len(sem_list) == len(struc_list), "The two modalities contain different numbers of graphs"
    
    # # ---------- Debug: inspect string attributes in all graphs in sem_list ----------
    # for i, data in enumerate(sem_list):
    #     for key in data.keys():
    #         if isinstance(data[key], str):
    #             print(f"[sem_list] sample {i}, key='{key}', value='{data[key]}'")
    # for i, data in enumerate(struc_list):
    #     for key in data.keys():
    #         if isinstance(data[key], str):
    #             print(f"[struc_list] sample {i}, key='{key}', value='{data[key]}'")
    # ---------------------------------------------------------
    sem_batch = Batch.from_data_list(sem_list)
    struc_batch = Batch.from_data_list(struc_list)
    
    return sem_batch, struc_batch, targets



# The data loader needs a worker reset function.
def reset_worker(dataset):
    if hasattr(dataset, 'resample_negatives'):
        dataset.resample_negatives()



def load_dataset5(readpath_subgraph_seq, readpath_subgraph_str, set_data, dict_indices, ws, batchsize, dataset_type, hot_colname="Ubiquitination", drop_indices=None, shuffle=True, balance=True, device='cpu'):
    if dataset_type == "seqbase":
        dataset = SubGraphPairDataset_seqbase5(
            readpath_subgraph_seq, readpath_subgraph_str, 
            set_data, dict_indices, windows=ws, hot_colname=hot_colname, 
            drop_indices=drop_indices, balance=balance, device=device
        )
    elif dataset_type == "strbase":
        dataset = SubGraphPairDataset_strbase5(
            readpath_subgraph_seq, readpath_subgraph_str,
            set_data, dict_indices, windows=ws, hot_colname=hot_colname, 
            drop_indices=drop_indices, balance=balance, device=device
        )
    return DataLoader(dataset, batch_size=batchsize, shuffle=shuffle, collate_fn=dual_modal_collate5, worker_init_fn=reset_worker, num_workers=0)