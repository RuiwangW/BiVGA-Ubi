import torch.nn as nn
from torch_geometric.nn import GCNConv



class EdgeWeightedGCN(nn.Module):
    """Graph convolutional network variant with edge-weight support."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.gcn = GCNConv(in_dim, out_dim, 
                          improved=False, 
                          cached=False,
                          add_self_loops=True,
                          normalize=True)
        
    def forward(self, x, edge_index, edge_weights):
        # Squeeze edge weights from [E, 1] to [E].
        return self.gcn(x, edge_index, edge_weight=edge_weights.squeeze())

class ResidualGCN(nn.Module):
    def __init__(self, in_dim=1280, hidden_dim=512, out_dim=256, dropout=0.3, use_residual=True):
        super().__init__()
        # First layer: 1280 -> 512.
        self.gcn1 = EdgeWeightedGCN(in_dim, hidden_dim)
        
        # Second layer: 512 -> 512 (optional residual connection).
        self.gcn2 = EdgeWeightedGCN(hidden_dim, hidden_dim)
        
        # Third layer: 512 -> 256.
        self.gcn3 = EdgeWeightedGCN(hidden_dim, out_dim)
        
        # Shared components.
        self.activation = nn.ELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = use_residual  # Flag for enabling residual connections.

    def forward(self, x, edge_index, edge_weights):
        # First layer.
        x = self.gcn1(x, edge_index, edge_weights)
        x = self.activation(x)
        x = self.dropout(x)

        # Second layer with an optional residual connection.
        identity = x  # Save the input for the residual connection.
        x = self.gcn2(x, edge_index, edge_weights)
        if self.residual:  # Add the residual only if enabled.
            x = x + identity
        x = self.activation(x)
        x = self.dropout(x)

        # Third layer.
        x = self.gcn3(x, edge_index, edge_weights)
        x = self.activation(x)
        x = self.dropout(x)

        return x