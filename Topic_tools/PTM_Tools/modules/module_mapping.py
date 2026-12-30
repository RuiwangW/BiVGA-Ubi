import torch
import torch.nn as nn


class GaussianNoiseLayer(nn.Module):
    """Add Gaussian noise only during training."""
    def __init__(self, stddev):
        super().__init__()
        self.stddev = stddev

    def forward(self, x, use_noise=True):
        if self.training and use_noise and self.stddev > 0:
            noise = torch.randn_like(x) * self.stddev
            return x + noise
        return x



class MappingLayer(nn.Module):
    def __init__(self, 
                 input_dim=256, 
                 hidden_dim=512,
                 output_dim=768, 
                 dropout_rate=0.2,
                 use_residual=True,  # Controls only the intermediate residual connection.
                 use_noise=True,
                 noise_stddev=0.1):
        super().__init__()
        self.use_residual = use_residual
        self.use_noise = use_noise

        # Configure the noise layer.
        self.noise = GaussianNoiseLayer(noise_stddev) if use_noise else None
        
        # Core layer structure.
        self.block = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Intermediate layer with a residual connection.
        self.mid_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Output layer.
        self.out_layer = nn.Linear(hidden_dim, output_dim)

        # Residual adapter (identity because the dimensions match).
        self.mid_residual_adjust = nn.Identity()

        self._init_weights()

    def _init_weights(self):
        """Keep the existing weight initialization scheme."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode='fan_in',
                    nonlinearity='relu'
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        # Inject noise.
        if self.use_noise:
            x = self.noise(x)
        
        # Apply the first layer.
        x = self.block(x)
        
        # Residual connection for the intermediate layer.
        if self.use_residual:
            residual = x  # Save the intermediate layer input.
            x = self.mid_block(x)
            x += self.mid_residual_adjust(residual)  # Add the residual.
        else:
            x = self.mid_block(x)  # Mode without a residual connection.
        
        # Final output.
        return self.out_layer(x)