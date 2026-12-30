import torch
from torch.utils.data import Dataset, DataLoader


class CustomDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list  # Each data_list item is assumed to be a (tensor[N, 256], target) pair.
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]



def collate_fn(batch):
    features, targets = zip(*batch)
    lengths = [f.size(0) for f in features]
    max_len = max(lengths)
    
    padded_features = []
    masks = []
    for f in features:
        pad = (0, 0, 0, max_len - f.size(0))  # Pad along the sequence dimension (dimension 0).
        padded = torch.nn.functional.pad(f, pad)
        padded_features.append(padded)
        mask = torch.cat([torch.ones(f.size(0)), torch.zeros(max_len - f.size(0))])
        masks.append(mask.bool())  # Convert to a Boolean mask.
    
    padded_features = torch.stack(padded_features)
    masks = torch.stack(masks)
    targets = torch.stack(targets)
    return padded_features, masks, targets