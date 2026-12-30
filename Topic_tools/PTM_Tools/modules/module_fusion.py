import torch
import torch.nn as nn



class SimpleFusion(nn.Module):
    """Fuse batched features directly, without attention."""
    def __init__(self, dim, fusion_method="concat", use_residual=True):
        super().__init__()
        self.dim = dim
        self.fusion_method = fusion_method
        self.use_residual = use_residual

        # Fusion layer.
        if self.fusion_method == "concat":
            self.fc_concat = nn.Sequential(
                nn.Linear(2*dim, dim),
                nn.GELU(),
                nn.LayerNorm(dim)
            )
        self.norm = nn.LayerNorm(dim) if use_residual else None

    def forward(self, h_sem, h_struc, batch_sem, batch_struc):
        """
        Args:
            h_sem: Semantic graph node features [N, D].
            h_struc: Structural graph node features [N, D].
            batch_sem: Sample IDs for semantic graph nodes [N] (retained for API compatibility).
            batch_struc: Sample IDs for structural graph nodes [N] (retained for API compatibility).
        """
        # ---- Direct feature fusion ----
        if self.fusion_method == "concat":
            fused = torch.cat([h_sem, h_struc], dim=-1)
            fused = self.fc_concat(fused)
        elif self.fusion_method == "sum":
            fused = h_sem + h_struc
        else:
            raise ValueError(f"Unsupported fusion method: {self.fusion_method}")

        # Residual connection.
        if self.use_residual:
            fused = fused + h_sem + h_struc
            if self.norm is not None:
                fused = self.norm(fused)

        return fused, (None, None, batch_sem)  # Keep the output format compatible.



class BidirectionalCrossAttentionFusion(nn.Module):
    """Fuse batched features with bidirectional cross-attention restricted to nodes in the same sample."""
    def __init__(self, dim, fusion_method="concat", use_residual=True):
        super().__init__()
        self.dim = dim
        self.fusion_method = fusion_method
        self.use_residual = use_residual

        # Attention parameters.
        self.query_sem = nn.Linear(dim, dim)
        self.key_struc = nn.Linear(dim, dim)
        self.query_struc = nn.Linear(dim, dim)
        self.key_sem = nn.Linear(dim, dim)

        # Fusion layer.
        if self.fusion_method == "concat":
            self.fc_concat = nn.Sequential(
                nn.Linear(2*dim, dim),
                nn.GELU(),
                nn.LayerNorm(dim)
            )
        self.norm = nn.LayerNorm(dim) if use_residual else None

    def expand_batches(self, batch_sem, batch_struc):
        # Process semantic batch
        sem_batch_tensor = batch_sem  # shape [N]
        expanded_sem = sem_batch_tensor.unsqueeze(1).expand(-1, sem_batch_tensor.size(0))  # shape [N, N]
        
        # Process structural batch
        struc_batch_tensor = batch_struc  # shape [N]
        expanded_struc = struc_batch_tensor.unsqueeze(0).expand(struc_batch_tensor.size(0), -1)  # shape [N, N]
        
        return expanded_sem, expanded_struc

    def forward(self, h_sem, h_struc, batch_sem, batch_struc):
        """
        Args:
            h_sem: Semantic graph node features [N_sem, D].
            h_struc: Structural graph node features [N_struc, D].
            batch_sem: Sample IDs for semantic graph nodes [N_sem].
            batch_struc: Sample IDs for structural graph nodes [N_struc].
        """
        # Use the smallest finite value for the tensor dtype to avoid overflow.
        fill_value = -1e9
        
        # Mask cross-modal interactions between different samples.
        expanded_sem, expanded_struc = self.expand_batches(batch_sem, batch_struc)
        mask = (expanded_sem == expanded_struc)  # [N_sem, N_struc]

        # ---- Semantic-to-structural attention ----
        Q_sem = self.query_sem(h_sem)  # [N_sem, D]
        K_struc = self.key_struc(h_struc)  # [N_struc, D]
        attn_s2t = (Q_sem @ K_struc.T) / (self.dim ** 0.5)  # [N_sem, N_struc]
        attn_s2t = attn_s2t.masked_fill(~mask, fill_value)
        alpha = torch.softmax(attn_s2t, dim=1)  # Normalize each row.

        # ---- Structural-to-semantic attention ----
        Q_struc = self.query_struc(h_struc)  # [N_struc, D]
        K_sem = self.key_sem(h_sem)  # [N_sem, D]
        attn_t2s = (Q_struc @ K_sem.T) / (self.dim ** 0.5)  # [N_struc, N_sem]
        attn_t2s = attn_t2s.masked_fill(~mask.T, fill_value)
        beta = torch.softmax(attn_t2s, dim=1)  # Normalize each row.

        # ---- Cross-modal feature aggregation ----
        # Aggregate structural features at semantic nodes.
        h_sem_enriched = alpha @ h_struc  # [N_sem, D]
        # Aggregate semantic features at structural nodes.
        h_struc_enriched = beta @ h_sem  # [N_struc, D]

        # ---- Feature fusion ----
        if self.fusion_method == "concat":
            fused = torch.cat([h_sem_enriched, h_struc_enriched], dim=-1)
            fused = self.fc_concat(fused)
        elif self.fusion_method == "sum":
            fused = h_sem_enriched + h_struc_enriched
        else:
            raise ValueError(f"Unsupported fusion method: {self.fusion_method}")

        # Residual connection.
        if self.use_residual:
            fused = fused + h_sem + h_struc
            fused = self.norm(fused) # type: ignore

        return fused, (alpha, beta, batch_sem)



# Approach 1.
class MoEFusion(nn.Module):
    def __init__(self, input_dim, num_experts=4, k=2, capacity_factor=1.2, noise_eps=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        self.capacity_factor = capacity_factor
        self.noise_eps = noise_eps

        # Use LayerNorm to improve gating network stability.
        self.gate = nn.Sequential(
            nn.Linear(input_dim * 2, 256),
            nn.LayerNorm(256),  # Add LayerNorm.
            nn.GELU(),
            nn.Linear(256, num_experts),
            nn.Softmax(dim=-1)
        )

        # Enhanced expert networks.
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim * 2, input_dim * 4),
                nn.LayerNorm(input_dim * 4),
                nn.GELU(),
                nn.Linear(input_dim * 4, input_dim),
                nn.Dropout(0.1)
            ) for _ in range(num_experts)
        ])

        # Learnable fusion weight for the shared expert.
        self.alpha = nn.Parameter(torch.tensor(0.2))  # Learnable scaling coefficient.

        # Shared expert.
        self.shared_expert = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.GELU()
        )

        # Buffer for tracking expert usage.
        self.register_buffer("expert_counts", torch.zeros(num_experts))

    def forward(self, gat_feat, gvp_feat):
        x = torch.cat([gat_feat, gvp_feat], dim=-1)  # (N, 512)
        N = x.size(0)

        # 1. Compute expert weights with the gating network.
        raw_scores = self.gate[:-1](x)  # Extract the intermediate scores.
        if self.training:
            noise = torch.randn_like(raw_scores) * self.noise_eps
            raw_scores += noise
        scores = self.gate[-1](raw_scores)  # Apply softmax.

        # 2. Select the top-k routes.
        topk_scores, topk_idx = torch.topk(scores, self.k, dim=-1)  # (N, k)

        # 3. Compute expert capacity dynamically.
        expert_capacity = int(self.capacity_factor * N / self.num_experts)

        # 4. Use vectorized load balancing instead of looping over individual experts.
        combine_mask = self._vectorized_load_balancing(topk_scores, topk_idx, expert_capacity)

        # 5. Evaluate experts in parallel.
        expert_inputs = x.unsqueeze(1).expand(-1, self.num_experts, -1)  # (N, E, 512)
        expert_outputs = torch.stack([expert(expert_inputs[:, i]) for i, expert in enumerate(self.experts)], dim=1)  # (N, E, 256)

        # 6. Fuse the weighted expert outputs.
        combined = torch.einsum("ne,nep->np", combine_mask, expert_outputs)

        # 7. Fuse the shared expert output with a learnable weight.
        shared_out = self.shared_expert(x)
        final_out = combined + self.alpha * shared_out  # Dynamic fusion.

        # 8. Compute the load-balancing loss.
        aux_loss = 0.0
        if self.training:
            expert_usage = combine_mask.sum(0)  # (E,)
            self.expert_counts += expert_usage.detach()
            # Use variance rather than standard deviation to reduce sensitivity to outliers.
            aux_loss = expert_usage.var() / (expert_usage.mean() + 1e-6)

        return final_out, aux_loss

    def _vectorized_load_balancing(self, topk_scores, topk_idx, expert_capacity):
        """
        Use vectorized load balancing instead of a separate loop for each expert.
        """
        N, k = topk_scores.shape
        device = topk_scores.device

        # Flatten the top-k indices and scores.
        flat_idx = topk_idx.view(-1)  # (N*k,)
        flat_scores = topk_scores.view(-1)  # (N*k,)

        # Generate global indices.
        global_indices = torch.arange(N, device=device).unsqueeze(-1).expand(-1, k).reshape(-1)

        # Group and sort assignments by expert.
        sorted_indices = []
        for expert_id in range(self.num_experts):
            # Find the indices assigned to the current expert.
            mask = (flat_idx == expert_id)
            if mask.any():
                # Get and rank the scores.
                scores = flat_scores[mask]
                indices = global_indices[mask]
                _, topk_indices = torch.topk(scores, min(scores.shape[0], expert_capacity), largest=True)
                sorted_indices.append(indices[topk_indices])

        # Combine the selected indices across experts.
        if sorted_indices:
            selected_indices = torch.cat(sorted_indices)
            # Build the mask.
            mask = torch.zeros(N * k, device=device)
            mask[selected_indices] = 1.0
            mask = mask.view(N, k)
            # Update combine_mask.
            combine_mask = torch.zeros(N, self.num_experts, device=device)
            combine_mask.scatter_add_(1, topk_idx, topk_scores * mask)
        else:
            combine_mask = torch.zeros(N, self.num_experts, device=device)

        return combine_mask