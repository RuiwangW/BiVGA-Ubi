import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationHead(nn.Module):
    """Classification head that reduces feature dimensionality and predicts classes."""
    def __init__(self, input_dim=256, hidden_dim=128, output_dim=11, dropout_rate=0.2):
        super().__init__()
        
        # Build the classification network.
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),       # Normalization layer.
            nn.ReLU(inplace=False),                      # Activation function.
            nn.Dropout(dropout_rate),       # Regularization.
            nn.Linear(hidden_dim, output_dim)  # Final classification layer.
        )
        
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using the same strategy as MappingLayer."""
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
        """Reduce feature dimensionality and classify the inputs."""
        out = self.layers(x)
        return out




class EnsembleClassificationHead(nn.Module):
    """Voting ensemble of num_heads independent, lightweight classifiers running in parallel."""
    def __init__(self, input_dim=256, hidden_dim=64, output_dim=11, 
                 num_heads=3, dropout_rate=0.2):
        super().__init__()
        self.num_heads = num_heads
        
        # Build parallel classifiers with a shared input projection.
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),     # Separate normalization layer for each classifier.
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_dim, output_dim)
            ) for _ in range(num_heads)
        ])
        
        # Dynamic voting weight generator.
        self.weight_generator = nn.Sequential(
            nn.Linear(input_dim, num_heads),
            nn.Softmax(dim=-1)
        )
        
        self._init_weights()

    def _init_weights(self):
        """Keep the input layer initialization and give each classifier a distinct initialization."""
        # Input projection layer.
        nn.init.kaiming_normal_(self.input_proj.weight, nonlinearity='relu')
        nn.init.zeros_(self.input_proj.bias)
        
        # Initialize each classifier differently.
        for i, head in enumerate(self.heads):
            for module in head: # type: ignore
                if isinstance(module, nn.Linear):
                    # Use a different random seed for each classifier.
                    with torch.random.fork_rng():
                        torch.manual_seed(i * 100)  # Ensure each head starts with different weights.
                        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                        nn.init.zeros_(module.bias)
        
        # Initialize the weight generator.
        nn.init.orthogonal_(self.weight_generator[0].weight)
        nn.init.zeros_(self.weight_generator[0].bias)

    def forward(self, x):
        """Combine predictions with dynamically weighted voting."""
        # 1. Project features through the shared input layer.
        projected = self.input_proj(x)  # [B, D] -> [B, H]
        
        # 2. Evaluate the classifiers in parallel.
        logits = torch.stack([head(projected) for head in self.heads], dim=1)  # [B, N, C]
        
        # 3. Generate dynamic voting weights.
        weights = self.weight_generator(x).unsqueeze(-1)  # [B, N, 1]
        
        # 4. Aggregate predictions with differentiable weighting.
        final_logits = torch.sum(weights * logits, dim=1)  # [B, C]
        
        return final_logits