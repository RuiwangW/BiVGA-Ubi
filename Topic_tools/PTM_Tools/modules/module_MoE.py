import torch
import torch.nn as nn
import torch.nn.functional as F

class MoELayer(nn.Module):
    def __init__(self, input_dim=256, output_dim=256, num_experts=8, k=2):
        super(MoELayer, self).__init__()
        self.num_experts = num_experts
        self.k = k  # Number of experts activated by top-k routing.
        
        # Expert networks: each expert is an independent MLP.
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, 512),
                nn.ReLU(),
                nn.Linear(512, output_dim)
            ) for _ in range(num_experts)
        ])
        
        # Gating network for dynamic routing.
        self.gate = nn.Sequential(
            nn.Linear(input_dim, num_experts),
            nn.Softmax(dim=-1)
        )
        
        # Load-balancing regularization parameter.
        self.aux_loss_weight = 0.01

    def forward(self, x):
        batch_size = x.size(0)
        
        # 1. Compute gate scores and select experts.
        gate_scores = self.gate(x)  # [B, num_experts]
        topk_vals, topk_idx = torch.topk(gate_scores, self.k, dim=-1)  # Select the top-k experts.
        
        # 2. Activate selected experts and compute their outputs.
        expert_outputs = []
        for i in range(self.num_experts):
            mask = (topk_idx == i).any(dim=-1)  # Check whether the current expert was selected.
            if mask.sum() == 0:
                expert_outputs.append(torch.zeros_like(x))
                continue
            selected_x = x[mask]
            expert_out = self.experts[i](selected_x)
            expert_outputs.append(expert_out)
        
        # 3. Fuse the weighted expert outputs.
        output = torch.zeros_like(x)
        for i in range(self.k):
            expert_idx = topk_idx[:, i]
            weight = topk_vals[:, i].unsqueeze(-1)
            for b in range(batch_size):
                expert = expert_outputs[expert_idx[b]][b]
                output[b] += weight[b] * expert
        
        # 4. Compute the auxiliary load-balancing loss.
        if self.training:
            expert_counts = torch.mean(gate_scores, dim=0)
            aux_loss = torch.var(expert_counts) * self.aux_loss_weight
        else:
            aux_loss = 0.0
        
        return output, aux_loss