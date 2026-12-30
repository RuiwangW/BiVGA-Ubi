import torch
import torch.nn as nn
from torch_geometric.nn import GATConv



class EdgeWeightedGAT(nn.Module):
    """Graph attention network with edge-weight support."""
    def __init__(self, in_dim, out_dim_per_head, heads=4):
        super().__init__()
        self.heads = heads
        # Total output dimension = per-head output dimension × number of heads.
        self.gat = GATConv(in_dim, out_dim_per_head, heads=heads, edge_dim=1, concat=True)
        
    def forward(self, x, edge_index, edge_weights):
        return self.gat(x, edge_index, edge_attr=edge_weights)



class AutoencoderGAT(nn.Module):
    def __init__(self, in_dim=1280, hidden_dim=512, out_dim=256, heads=4, 
                 dropout=0.3, use_residual=True):
        super().__init__()
        self.gat1 = EdgeWeightedGAT(in_dim, hidden_dim//heads, heads)
        self.gat2 = EdgeWeightedGAT(hidden_dim, hidden_dim//heads, heads)
        
        # Shared computation layer (optional).
        self.gat_shared = EdgeWeightedGAT(hidden_dim, out_dim//heads, heads)
        self.mu_proj = nn.Linear(out_dim, out_dim)
        self.logvar_proj = nn.Linear(out_dim, out_dim)
        
        # Normalization layer.
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm_mu = nn.LayerNorm(out_dim)
        self.norm_logvar = nn.LayerNorm(out_dim)
        
        self.activation = nn.ELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = use_residual

    def forward(self, x, edge_index, edge_weights):
        # First layer.
        x = self.gat1(x, edge_index, edge_weights)
        x = self.activation(x)
        x = self.dropout(x)

        # Second layer with a residual connection.
        identity = x
        x = self.gat2(x, edge_index, edge_weights)
        if self.residual:
            x = x + identity
        x = self.norm1(x)  # Normalize.
        x = self.activation(x)
        x = self.dropout(x)

        # Shared computation.
        shared = self.gat_shared(x, edge_index, edge_weights)
        
        # Mean (mu) branch.
        x_mu = self.mu_proj(shared)
        x_mu = self.norm_mu(x_mu)
        
        # Log-variance (logvar) branch with clamping.
        x_logvar = self.logvar_proj(shared)
        x_logvar = self.norm_logvar(x_logvar)
        x_logvar = torch.clamp(x_logvar, min=-10, max=10)  # Stabilize training.
        
        return x_mu, x_logvar


class AutoencoderGAT_nr(nn.Module):
    def __init__(self, in_dim=1280, hidden_dim=512, out_dim=256, heads=4, 
                 dropout=0.3, use_residual=True):
        super().__init__()
        self.gat1 = EdgeWeightedGAT(in_dim, hidden_dim//heads, heads)
        self.gat2 = EdgeWeightedGAT(hidden_dim, hidden_dim//heads, heads)
        
        # Shared computation layer (optional).
        self.gat_shared = EdgeWeightedGAT(hidden_dim, out_dim//heads, heads)
        
        # Normalization layer.
        self.norm1 = nn.LayerNorm(hidden_dim)
        
        self.activation = nn.ELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = use_residual

    def forward(self, x, edge_index, edge_weights):
        # First layer.
        x = self.gat1(x, edge_index, edge_weights)
        x = self.activation(x)
        x = self.dropout(x)

        # Second layer with a residual connection.
        identity = x
        x = self.gat2(x, edge_index, edge_weights)
        if self.residual:
            x = x + identity
        x = self.norm1(x)  # Normalize.
        x = self.activation(x)
        x = self.dropout(x)

        # Shared computation.
        shared = self.gat_shared(x, edge_index, edge_weights)
        
        return shared



class AutodecoderGAT(nn.Module):
    def __init__(self, in_dim=256, hidden_dim=512, out_dim=1280, heads=4, dropout=0.3, use_residual=True):
        super().__init__()
        self.gat1 = EdgeWeightedGAT(in_dim, hidden_dim//heads, heads)
        self.gat2 = EdgeWeightedGAT(hidden_dim, hidden_dim//heads, heads)
        self.gat3 = EdgeWeightedGAT(hidden_dim, out_dim//heads, heads)
        
        # Residual connection across layers.
        self.skip_conn = nn.Linear(hidden_dim, out_dim) if hidden_dim != out_dim else nn.Identity()
        
        # Normalization layer.
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        
        self.activation = nn.ELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = use_residual

    def forward(self, x, edge_index, edge_weights):
        # First layer.
        x = self.gat1(x, edge_index, edge_weights)
        x = self.activation(x)
        x = self.dropout(x)
        identity1 = x  # Save the first layer's output.

        # Second layer with a residual connection.
        identity2 = x
        x = self.gat2(x, edge_index, edge_weights)
        if self.residual:
            x = x + identity2
        x = self.norm1(x)  # Normalize.
        x = self.activation(x)
        x = self.dropout(x)

        # Third layer without activation or dropout.
        x = self.gat3(x, edge_index, edge_weights)
        
        # Residual connection across layers.
        if self.residual:
            skip = self.skip_conn(identity1)
            x = x + skip
        x = self.norm2(x)  # Normalize the output.

        return x