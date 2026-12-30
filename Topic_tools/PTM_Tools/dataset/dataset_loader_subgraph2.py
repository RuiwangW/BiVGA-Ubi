import os
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch
from torch.utils.data import DataLoader
from ..data import subgraph_seq_with_label_seqbase, subgraph_str_with_label_seqbase
from ..data import subgraph_seq_with_label_strbase, subgraph_str_with_label_strbase



def pad_to_size(tensor, target_size):
    """
    Pad a 1-D tensor to the target length by appending zeros.
    
    Args:
        tensor (torch.Tensor): Input tensor of shape (N,).
        target_size (int): Target length ws (ws >= N).
    
    Returns:
        torch.Tensor: Padded tensor of shape (ws,).
    """
    current_size = tensor.size(0)
    # Return the original tensor if it already has the target length.
    if current_size == target_size:
        return tensor
    
    # Check that the target length is valid.
    if target_size < current_size:
        raise ValueError(f"Target length ({target_size}) is shorter than the current tensor length ({current_size})")
    
    # Allocate the padded tensor and copy the original data.
    padded = torch.zeros(target_size, dtype=tensor.dtype, device=tensor.device)
    padded[:current_size] = tensor
    
    return padded



class SubGraphPairDataset_seqbase2(Dataset):
    def __init__(self, graphpath_seq, graphpath_str, df, dict_indices, windows=7, hot_colname = "Ubiquitination", drop_indices=None, device="cpu"): # hot_colname = 'Pupylation'
        self.graphpath_seq = graphpath_seq
        self.graphpath_str = graphpath_str
        self.dict_indices = dict_indices
        self.windows = windows
        self.sites = [site for site in df['Position']]
        self.Label_str = [label for label in df['Modification']]
        self.Label_hot = torch.tensor(df[hot_colname].values.astype(int), dtype=torch.float32)
        # self.Label_hot = torch.tensor(df.iloc[:,-12:].values.astype(int), dtype=torch.float32)
        self.device = device

        # Initialize the indices of columns to drop.
        if drop_indices is None:
            self.drop_indices = []
        elif isinstance(drop_indices, int):
            self.drop_indices = [drop_indices]
        else:
            self.drop_indices = drop_indices

        # Check that the files exist.
        self.entry_names = [entry for entry in df['Entry']]
        expected_files = [f"{entry}.pt" for entry in df['Entry']]
        self.common_files = []
        for filename in expected_files:
            sem_path = os.path.join(graphpath_seq, filename)
            struc_path = os.path.join(graphpath_str, filename)
            if os.path.exists(sem_path) and os.path.exists(struc_path):
                self.common_files.append(filename)
            else:
                print(f"Warning: {filename} not found in both directories")

    def __len__(self):
        return len(self.common_files)

    def __getitem__(self, idx):
        entry_name = self.entry_names[idx]
        filename = self.common_files[idx]
        site = self.sites[idx]
        label_str = self.Label_str[idx]
        label_hot = self.Label_hot[idx]
        ws = self.windows
        
        graphdict_seq = torch.load(os.path.join(self.graphpath_seq, filename), weights_only=True)
        graphdict_str = torch.load(os.path.join(self.graphpath_str, filename), weights_only=True)

        base0_indices = self.dict_indices[ws][f"{entry_name}_{site}"]['base0_indices']
        base1_indices = self.dict_indices[ws][f"{entry_name}_{site}"]['base1_indices']

        subgraph_seq = subgraph_seq_with_label_seqbase(graphdict_seq, base0_indices, base1_indices, label_str, label_hot, self.device)
        subgraph_str = subgraph_str_with_label_seqbase(graphdict_str, base0_indices, base1_indices, label_str, label_hot, self.device)
        target = label_hot.to(self.device)
        
        # Drop the specified columns.
        if self.drop_indices:
            # Build a mask for the columns to keep.
            mask = torch.ones_like(target, dtype=torch.bool)
            mask[self.drop_indices] = False
            target = target[mask]
        
        return subgraph_seq, subgraph_str, target, pad_to_size(base1_indices, ws)



class SubGraphPairDataset_strbase2(Dataset):
    def __init__(self, graphpath_seq, graphpath_str, df, dict_indices, windows=7, hot_colname = "Ubiquitination", drop_indices=None, device="cpu"): # hot_colname = 'Pupylation'
        self.graphpath_seq = graphpath_seq
        self.graphpath_str = graphpath_str
        self.dict_indices = dict_indices
        self.windows = windows
        self.sites = [site for site in df['Position']]
        self.Label_str = [label for label in df['Modification']]
        self.Label_hot = torch.tensor(df[hot_colname].values.astype(int), dtype=torch.float32)
        # self.Label_hot = torch.tensor(df.iloc[:,-12:].values.astype(int), dtype=torch.float32)
        self.device = device

        # Initialize the indices of columns to drop.
        if drop_indices is None:
            self.drop_indices = []
        elif isinstance(drop_indices, int):
            self.drop_indices = [drop_indices]
        else:
            self.drop_indices = drop_indices

        # Check that the files exist.
        self.entry_names = [entry for entry in df['Entry']]
        expected_files = [f"{entry}.pt" for entry in df['Entry']]
        self.common_files = []
        for filename in expected_files:
            sem_path = os.path.join(graphpath_seq, filename)
            struc_path = os.path.join(graphpath_str, filename)
            if os.path.exists(sem_path) and os.path.exists(struc_path):
                self.common_files.append(filename)
            else:
                print(f"Warning: {filename} not found in both directories")

    def __len__(self):
        return len(self.common_files)

    def __getitem__(self, idx):
        entry_name = self.entry_names[idx]
        filename = self.common_files[idx]
        site = self.sites[idx]
        label_str = self.Label_str[idx]
        label_hot = self.Label_hot[idx]
        ws = self.windows
        
        graphdict_seq = torch.load(os.path.join(self.graphpath_seq, filename), weights_only=True)
        graphdict_str = torch.load(os.path.join(self.graphpath_str, filename), weights_only=True)

        base0_indices = self.dict_indices[ws][f"{entry_name}_{site}"]['base0_indices']
        base1_indices = self.dict_indices[ws][f"{entry_name}_{site}"]['base1_indices']

        subgraph_seq = subgraph_seq_with_label_strbase(graphdict_seq, base0_indices, base1_indices, label_str, label_hot, self.device)
        subgraph_str = subgraph_str_with_label_strbase(graphdict_str, base0_indices, base1_indices, label_str, label_hot, self.device)
        target = label_hot.to(self.device)
        
        # Drop the specified columns.
        if self.drop_indices:
            # Build a mask for the columns to keep.
            mask = torch.ones_like(target, dtype=torch.bool)
            mask[self.drop_indices] = False
            target = target[mask]
        
        return subgraph_seq, subgraph_str, target, pad_to_size(base1_indices, ws)



def dual_modal_collate2(batch):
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
    base1_indices = torch.stack([item[3] for item in batch])
    
    # Check that both modalities contain the same number of graphs (optional).
    assert len(sem_list) == len(struc_list), "The two modalities contain different numbers of graphs"
    
    # Batch the graphs in each modality, automatically offsetting node and edge indices.
    sem_batch = Batch.from_data_list(sem_list)
    struc_batch = Batch.from_data_list(struc_list)
    
    return sem_batch, struc_batch, targets, base1_indices



def load_dataset2(readpath_subgraph_seq, readpath_subgraph_str, set_data, dict_indices, ws, batchsize, dataset_type, hot_colname="Ubiquitination", drop_indices=None, shuffle=True, device='cpu'):
    if dataset_type == "seqbase":
        dataset = SubGraphPairDataset_seqbase2(
            readpath_subgraph_seq, readpath_subgraph_str, 
            set_data, dict_indices, windows=ws, hot_colname=hot_colname, 
            drop_indices=drop_indices, device=device
        )
    elif dataset_type == "strbase":
        dataset = SubGraphPairDataset_strbase2(
            readpath_subgraph_seq, readpath_subgraph_str,
            set_data, dict_indices, windows=ws, hot_colname=hot_colname, 
            drop_indices=drop_indices, device=device
        )
    return DataLoader(dataset, batch_size=batchsize, shuffle=shuffle, collate_fn=dual_modal_collate2, num_workers=0)