import torch
import torch.nn as nn
from gvp import GVPConvLayer



# class GVP_ResidualLayer(nn.Module):
#     def __init__(
#         self,
#         input_scalar_dim: int = 10, hidden_scalar_dim: int = 64, input_vector_dim: int = 4,
#         edge_scalar_dim: int = 4, edge_vector_dim: int = 4,
#         n_message: int = 3, n_feedforward: int = 2, drop_rate: float = 0.2,
#         use_norm: bool = True,   # Flag for enabling normalization.
#         use_residual: bool = True  # Flag for enabling the residual connection.
#     ):
#         super().__init__()
#         self.use_norm = use_norm
#         self.use_residual = use_residual  # Store the residual connection flag.

#         # Scalar feature expansion layer.
#         self.scalar_up = nn.Sequential(
#             nn.Linear(input_scalar_dim, hidden_scalar_dim),
#             nn.ReLU(),
#             nn.Dropout(drop_rate)
#         )
        
#         # Layer normalization for scalar features.
#         if use_norm:
#             # self.norm_pre = nn.LayerNorm(hidden_scalar_dim)
#             self.norm_post = nn.LayerNorm(hidden_scalar_dim)
        
#         # GVP message-passing layer.
#         self.gvp_conv = GVPConvLayer(
#             node_dims=(hidden_scalar_dim, input_vector_dim),
#             edge_dims=(edge_scalar_dim, edge_vector_dim),
#             n_message=n_message,
#             n_feedforward=n_feedforward,
#             drop_rate=drop_rate
#         )

#     def forward(self, node_features, edge_index, edge_features):
#         s_in, v_in = node_features
#         edge_s, edge_v = edge_features
        
#         # Expand scalar features.
#         s_hidden = self.scalar_up(s_in)
        
#         # # Pre-normalization.
#         # if self.use_norm:
#         #     s_hidden = self.norm_pre(s_hidden)
        
#         # GVP message passing.
#         s_gvp, v_gvp = self.gvp_conv(
#             (s_hidden, v_in), edge_index, (edge_s, edge_v)
#         )
        
#         # Apply the residual connection if enabled.
#         if self.use_residual:
#             s_out = s_gvp + s_hidden  # Residual connection.
#         else:
#             s_out = s_gvp             # Pass through without a residual.
        
#         # Post-normalization.
#         if self.use_norm:
#             s_out = self.norm_post(s_out)
        
#         return (s_out, v_gvp)




# class ThreeLayerGVP(nn.Module):
#     def __init__(self, in_dim = 10, hidden1_dim = 64, hidden2_dim = 128, out_dim = 256, use_residual = True):
#         super().__init__()
#         # First layer: 10 -> 64.
#         self.layer1 = GVP_ResidualLayer(
#             input_scalar_dim=in_dim,
#             hidden_scalar_dim=hidden1_dim,
#             use_residual = use_residual
#         )
#         # Second layer: 64 -> 128.
#         self.layer2 = GVP_ResidualLayer(
#             input_scalar_dim=hidden1_dim,
#             hidden_scalar_dim=hidden2_dim,
#             use_residual = use_residual
#         )
#         # Third layer: 128 -> 256.
#         self.layer3 = GVP_ResidualLayer(
#             input_scalar_dim=hidden2_dim,
#             hidden_scalar_dim=out_dim,
#             use_residual = use_residual
#         )

#     def forward(self, node_features, edge_index, edge_features):
#         s, v = node_features
#         edge_s, edge_v = edge_features
        
#         # Pass features through three layers.
#         s, v = self.layer1((s, v), edge_index, (edge_s, edge_v))
#         s, v = self.layer2((s, v), edge_index, (edge_s, edge_v))
#         s, v = self.layer3((s, v), edge_index, (edge_s, edge_v))
        
#         return (s, v)



# class AutoencoderGVP(nn.Module):
#     def __init__(self, in_dim = 10, hidden1_dim = 64, hidden2_dim = 128, out_dim = 256, use_residual = True):
#         super().__init__()
#         # First layer: 10 -> 64.
#         self.layer1 = GVP_ResidualLayer(
#             input_scalar_dim=in_dim,
#             hidden_scalar_dim=hidden1_dim,
#             use_residual = use_residual
#         )
#         # Second layer: 64 -> 128.
#         self.layer2 = GVP_ResidualLayer(
#             input_scalar_dim=hidden1_dim,
#             hidden_scalar_dim=hidden2_dim,
#             use_residual = use_residual
#         )
#         # layer shared
#         self.layer_shared = GVP_ResidualLayer(
#             input_scalar_dim=hidden2_dim,
#             hidden_scalar_dim=out_dim,
#             use_residual = use_residual
#         )

#         # Projection layers for each branch.
#         self.mu_proj = nn.Linear(out_dim, out_dim)
#         self.logvar_proj = nn.Linear(out_dim, out_dim)


#     def forward(self, node_features, edge_index, edge_features):
#         s, v = node_features
#         edge_s, edge_v = edge_features
        
#         # Pass features through three layers.
#         s, v = self.layer1((s, v), edge_index, (edge_s, edge_v))
#         s, v = self.layer2((s, v), edge_index, (edge_s, edge_v))
#         s_shared, v_shared = self.layer_shared((s, v), edge_index, (edge_s, edge_v))

#         # Mean (mu) branch.
#         s_mu = self.mu_proj(s_shared)
        
#         # Log-variance (logvar) branch with clamping.
#         s_logvar = self.logvar_proj(s_shared)
#         s_logvar = torch.clamp(s_logvar, min=-10, max=10)  # Clamp for numerical stability.
        
#         return (s_mu, s_logvar, v_shared)



# class GVPconvLayer_encoder(nn.Module):
#     def __init__(
#         self,
#         input_scalar_dim: int = 512,
#         hidden_scalar_dim: int = 256,
#         input_vector_dim: int = 4,
#         edge_scalar_dim: int = 4,
#         edge_vector_dim: int = 4,
#         n_conv_layers: int = 3,  # Use this instead of n_message to set the convolution layer count.
#         n_message: int = 3,
#         n_feedforward: int = 2,
#         drop_rate: float = 0.2,
#         use_norm: bool = True,
#     ):
#         super().__init__()
#         self.use_norm = use_norm
        
#         # Build the configured number of GVP convolutional layers.
#         self.conv_layers = nn.ModuleList([
#             GVPConvLayer(
#                 node_dims=(input_scalar_dim, input_vector_dim),
#                 edge_dims=(edge_scalar_dim, edge_vector_dim),
#                 n_message=n_message,
#                 n_feedforward=n_feedforward,
#                 drop_rate=drop_rate
#             ) for _ in range(n_conv_layers)
#         ])
        
#         # Reduce the scalar feature dimension.
#         self.scalar_down = nn.Sequential(
#             nn.Linear(input_scalar_dim, hidden_scalar_dim),
#             nn.ReLU(),
#             nn.Dropout(drop_rate)
#             )
        
#         # Layer normalization.
#         if use_norm:
#             self.norm_post = nn.LayerNorm(hidden_scalar_dim)

#     def forward(self, node_features, edge_index, edge_features):
#         s, v = node_features
#         edge_s, edge_v = edge_features
        
#         # Iterate over all convolutional layers.
#         for conv_layer in self.conv_layers:
#             s, v = conv_layer((s, v), edge_index, (edge_s, edge_v))
        
#         # Reduce the scalar feature dimension.
#         s_down = self.scalar_down(s)
        
#         # Normalize.
#         if self.use_norm:
#             s_down = self.norm_post(s_down)
        
#         return (s_down, v)





class AutoencoderGVP2(nn.Module):
    def __init__(
        self,
        input_scalar_dim: int = 512,
        hidden_scalar_dim: int = 256,
        input_vector_dim: int = 4,
        edge_scalar_dim: int = 4,
        edge_vector_dim: int = 4,
        n_conv_layers: int = 3,  # Use this instead of n_message to set the convolution layer count.
        n_message: int = 3,
        n_feedforward: int = 2,
        drop_rate: float = 0.2,
        use_norm: bool = True,
    ):
        super().__init__()
        self.use_norm = use_norm
        
        # Build the configured number of GVP convolutional layers.
        self.conv_layers = nn.ModuleList([
            GVPConvLayer(
                node_dims=(input_scalar_dim, input_vector_dim),
                edge_dims=(edge_scalar_dim, edge_vector_dim),
                n_message=n_message,
                n_feedforward=n_feedforward,
                drop_rate=drop_rate
            ) for _ in range(n_conv_layers)
        ])
        
        # Branch projection layers.
        self.mu_proj = nn.Linear(input_scalar_dim, hidden_scalar_dim)
        self.logvar_proj = nn.Linear(input_scalar_dim, hidden_scalar_dim)

    def forward(self, node_features, edge_index, edge_features):
        s, v = node_features
        edge_s, edge_v = edge_features
        
        # Iterate over all convolutional layers.
        for conv_layer in self.conv_layers:
            s,  v = conv_layer((s, v), edge_index, (edge_s, edge_v))
        
        # Mean (mu) branch.
        s_mu = self.mu_proj(s)
        
        # Log-variance (logvar) branch with clamping.
        s_logvar = self.logvar_proj(s)
        s_logvar = torch.clamp(s_logvar, min=-10, max=10)  # Clamp for numerical stability.
        
        return (s_mu, s_logvar, v)



class AutodecoderGVP2(nn.Module):
    def __init__(
        self,
        input_scalar_dim: int = 256,
        hidden_scalar_dim: int = 512,
        input_vector_dim: int = 4,
        edge_scalar_dim: int = 4,
        edge_vector_dim: int = 4,
        n_conv_layers: int = 3,  # Use this instead of n_message to set the convolution layer count.
        n_message: int = 3,
        n_feedforward: int = 2,
        drop_rate: float = 0.2,
        use_norm: bool = True,
    ):
        super().__init__()
        self.use_norm = use_norm
        
        # Branch projection layers.
        self.s_proj = nn.Linear(input_scalar_dim, hidden_scalar_dim)

        # Build the configured number of GVP convolutional layers.
        self.conv_layers = nn.ModuleList([
            GVPConvLayer(
                node_dims=(hidden_scalar_dim, input_vector_dim),
                edge_dims=(edge_scalar_dim, edge_vector_dim),
                n_message=n_message,
                n_feedforward=n_feedforward,
                drop_rate=drop_rate
            ) for _ in range(n_conv_layers)
        ])
        

    def forward(self, node_features, edge_index, edge_features):
        s, v = node_features
        edge_s, edge_v = edge_features

        s = self.s_proj(s)  # Project to the hidden dimension.
        
        # Iterate over all convolutional layers.
        for conv_layer in self.conv_layers:
            s, v = conv_layer((s, v), edge_index, (edge_s, edge_v))
        
        return (s, v)