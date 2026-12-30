import torch
import torch.nn as nn


# Combine the strengths of inner-product decoding and feature concatenation.
class HybridDecoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.linear = nn.Linear(hidden_dim * 2, hidden_dim)
        
    def forward(self, z, edge_index):
        # Inner-product decoding for global topology.
        dot_product = (z[edge_index[0]] * z[edge_index[1]]).sum(dim=1)
        # Concatenate local features.
        concat = torch.cat([z[edge_index[0]], z[edge_index[1]]], dim=1)
        mlp_out = self.linear(concat)
        return (dot_product + mlp_out) / 2  # Fuse the two representations.





