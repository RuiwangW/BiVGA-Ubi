import torch
import torch.nn as nn
from torch_scatter import scatter_add, scatter_mean



class BatchAwareMultiHeadAttentionPooling(nn.Module):
    """Multi-head attention pooling applied independently to each graph in a batch."""
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear transformations.
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        # Initialize parameters.
        nn.init.xavier_uniform_(self.W_Q.weight)
        nn.init.xavier_uniform_(self.W_k.weight)
        nn.init.xavier_uniform_(self.W_v.weight)
        nn.init.xavier_uniform_(self.W_o.weight)


    def expand_batches(self, batch_sem, batch_struc):
        # Process semantic batch
        sem_batch_tensor = batch_sem  # shape [N]
        expanded_sem = sem_batch_tensor.unsqueeze(1).expand(-1, sem_batch_tensor.size(0))  # shape [N, N]
        
        # Process structural batch
        struc_batch_tensor = batch_struc  # shape [N]
        expanded_struc = struc_batch_tensor.unsqueeze(0).expand(struc_batch_tensor.size(0), -1)  # shape [N, N]
        
        return expanded_sem, expanded_struc


    def forward(self, x, batch_sem, batch_struc):
        """
        Args:
            x: Node features [total_nodes, d_model].
            batch: Graph batch assignments [total_nodes].
        Returns:
            pooled: Pooled features [batch_size, d_model].
            attn_weights: Attention weights [total_nodes, num_heads].
        """
        N, D = x.shape
        batch_size = batch_sem.max().item() + 1
        fill_value = -1e9

        # Mask interactions between different samples.
        expanded_sem, expanded_struc = self.expand_batches(batch_sem, batch_struc)
        mask = (expanded_sem == expanded_struc)  # [N_sem, N_struc]
        
        # 1. Project the keys and values.
        Q = self.W_Q(x).view(N, self.num_heads, self.d_k).view(self.num_heads, N, self.d_k)    # [h, N, d_k]
        K = self.W_k(x).view(N, self.num_heads, self.d_k).view(self.num_heads, N, self.d_k)    # [h, N, d_k]
        V = self.W_v(x).view(N, self.num_heads, self.d_k).view(self.num_heads, N, self.d_k)    # [h, N, d_k]
        
        # 2. Compute attention scores.
        attn_heads = torch.einsum('hid,hjd->hij', Q, K) / (self.d_k ** 0.5)  # [h, N, N]
        attn_heads = attn_heads.masked_fill(~mask, fill_value)
        attn_scores = torch.softmax(attn_heads, dim=2)  # [h, N, N]
        
        # 3. Aggregate value vectors using the attention weights.
        weighted_V = torch.einsum('hij,hjd->hid', attn_scores, V) # [h, N, d_k]
        weighted_V = weighted_V.view(N, self.num_heads, self.d_k) # [N, h, d_k]
        V_flatten = weighted_V.view(N, D) # [N, h*d_k]
        pooled = scatter_add(V_flatten, batch_sem, dim=0, dim_size=batch_size)  # [B, h*d_k]
        
        # 5. Transform the output.
        pooled = self.W_o(pooled)  # [B, d_model]
        return pooled, (attn_scores, mask, batch_sem)





class SparseAttentionPooling(BatchAwareMultiHeadAttentionPooling):
    """Attention pooling with cross-modal batching and a sparsity loss."""
    def __init__(self, d_model, num_heads=4, lambda_sparse=1):
        super().__init__(d_model, num_heads)
        self.lambda_sparse = lambda_sparse
        
    def forward(self, x, batch_sem, batch_struc, mode="l1"):
        """
        Args:
            x: Node features [total_nodes, d_model].
            batch_sem: Semantic graph batch assignments [total_nodes].
            batch_struc: Structural graph batch assignments [total_nodes].
            mode: Sparsity loss mode: "entropy" or "l1".
        Returns:
            pooled: Pooled features [batch_size, d_model].
            attn_scores: Attention weights [num_heads, total_nodes, total_nodes].
            sparse_loss: Sparsity loss term.
        """
        # Run the parent class's forward pass.
        pooled, (attn_scores, mask, batch) = super().forward(x, batch_sem, batch_struc)
        epsilon = 1e-9

        mask = mask.unsqueeze(0)  # [1, N, N]
        valid_probs = attn_scores * mask  # Zero out invalid positions.
        valid_probs = valid_probs / (valid_probs.sum(dim=-1, keepdim=True) + epsilon)  # Renormalize.
        
        # Compute the sparsity loss.
        if mode == "entropy":
            # Entropy regularization: calculate entropy for each head's attention distribution.
            entropy = entropy = -torch.sum(valid_probs * torch.log(valid_probs + epsilon), dim=-1)  # [h, N]
            entropy = entropy.mean(dim=0)  # Average over attention heads [N].
            sparse_loss = self.lambda_sparse * scatter_mean(entropy, batch_sem, dim=0).mean()
            
        elif mode == "l1":
            # L1 regularization: compute the L1 norm of the attention weights.
            l1_norm = torch.sum(torch.abs(valid_probs), dim=-1)  # [h, N]
            l1_norm = l1_norm.mean(dim=0)  # [N]
            sparse_loss = self.lambda_sparse * scatter_mean(l1_norm, batch_sem, dim=0).mean()
        
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        
        return pooled, (attn_scores, mask, batch), sparse_loss