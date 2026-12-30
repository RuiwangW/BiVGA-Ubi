import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..modules import ResidualGAT, ThreeLayerGVP
from ..modules import BidirectionalCrossAttentionFusion, SimpleFusion
from ..modules import SparseAttentionPooling
from ..modules import MappingLayer




class GAGV_BiCA_pretrain(nn.Module):
    def __init__(self, 
                 sem_in_dim = 1280, sem_hidden_dim = 512,
                 struc_in_dim = 10, struc_hidden1_dim = 64, struc_hidden2_dim = 128,
                 fused_dim = 256, 
                 heads = 4, use_residual=True,
                 mask_ratio=0.70, mask_token_learnable=True
                 ):
        super().__init__()
        self.mask_ratio = mask_ratio

        # Structural feature projection
        self.struc_projection = nn.Sequential(
            nn.LayerNorm(struc_in_dim),  # Normalize the input features first.
            nn.Linear(struc_in_dim, struc_hidden1_dim),
            nn.GELU()  # Nonlinear activation
        )
        self.proj_weight = self.struc_projection[1].weight  # [hidden_dim, in_dim]

        # Dual-modality encoders
        self.sem_encoder = ResidualGAT(in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, out_dim=fused_dim, heads=heads, dropout=0.3, use_residual=use_residual)
        self.struc_encoder = ThreeLayerGVP(in_dim=struc_hidden1_dim, hidden1_dim=struc_hidden2_dim, hidden2_dim=struc_hidden2_dim, out_dim=fused_dim, use_residual=use_residual)
        
        # Dynamic fusion module
        self.fusion = BidirectionalCrossAttentionFusion(dim = fused_dim, use_residual=use_residual)

        # Feature reconstruction heads
        self.sem_recon_head = nn.Sequential(
            nn.Linear(fused_dim, sem_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),  # Dropout regularization
            nn.Linear(sem_hidden_dim, sem_in_dim)
        )

        self.struc_recon_head = nn.Sequential(
            nn.Linear(fused_dim, struc_hidden1_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),  # Dropout regularization
            nn.Linear(struc_hidden1_dim, struc_in_dim)
        )
        
        # Cross-modal contrastive loss
        self.CrossEntropyLoss = nn.CrossEntropyLoss()
        self.MSELoss = nn.MSELoss(reduction="mean")

        
        # Mask tokens
        if mask_token_learnable:
            self.sem_mask_token = nn.Parameter(torch.zeros(1, sem_in_dim))
            self.struc_mask_token = nn.Parameter(torch.zeros(1, struc_in_dim))
            nn.init.normal_(self.sem_mask_token, std=0.02)
            nn.init.normal_(self.struc_mask_token, std=0.02)
        else:
            self.register_buffer('sem_mask_token', torch.zeros(1, sem_in_dim))
            self.register_buffer('struc_mask_token', torch.zeros(1, struc_in_dim))


    def sem_random_masking(self, x, mask_ratio, mask_token):
        """
        Randomly mask dimensions of the node features x, which has shape [N, D].

        Returns:
            masked_x: The masked feature tensor, shape [N, D].
            mask: A Boolean feature mask, shape [N, D].
        """
        N, D = x.shape
        num_masked = int(mask_ratio * D)
        
        # Randomly choose which feature dimensions to mask for each node.
        rand_indices = torch.rand(N, D, device=x.device).argsort(dim=-1)
        mask = rand_indices < num_masked  # [N, D]
        
        # Apply the mask.
        masked_x = x.clone()
        masked_x[mask] = mask_token.expand_as(masked_x)[mask]
        return masked_x, mask


    def struc_random_masking(self, input, mask_ratio, mask_token):
        """
        Randomly mask scalar features in a pair of scalar and vector tensors.

        Returns:
            features: The masked scalar features and unchanged vectors.
            mask: A Boolean feature mask, shape [N, D].
        """
        (x, y) = input
        masked_x, mask = self.sem_random_masking(x, mask_ratio, mask_token)
        return (masked_x, y), mask


    def strucmask_adapter(self, mask):
        
        mask = (~mask).long()
        with torch.no_grad():
            # Use absolute weights to measure each projected feature's dependence on the inputs.
            weight_importance = torch.abs(self.proj_weight)  # [hidden_dim, in_dim]
            # Map the mask onto the projected feature dimensions.
            proj_mask = torch.matmul(mask.float(), weight_importance.T)  # [N, hidden_dim]
            # Normalize by the sum of absolute weights for each projected feature.
            proj_mask = proj_mask / (weight_importance.sum(dim=1) + 1e-9)  # [N, hidden_dim]

        return proj_mask


    def forward(self, sem_data, struc_data):
        x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        batch_1 = sem_data.batch  # Get the graph ID for each node.
        batch_2 = struc_data.batch
        
        # Generate and apply the masks.
        sem_masked, sem_mask = self.sem_random_masking(x_sem, self.mask_ratio, self.sem_mask_token)
        struc_masked, struc_mask = self.struc_random_masking(x_struc, self.mask_ratio, self.struc_mask_token)

        struc_masked = (self.struc_projection(struc_masked[0]), struc_masked[1])
        struc_projection = self.struc_projection(x_struc[0]).detach()
        struc_mask_valid = self.strucmask_adapter(struc_mask).detach()

        # Encode each modality in a separate branch.
        h_sem = self.sem_encoder(sem_masked, edge_index_sem, edge_weights_sem)
        h_struc = self.struc_encoder(struc_masked, edge_index_struc, edge_weights_struc)
        
        # Fuse the two modalities.
        fused, cross_atten_information = self.fusion(h_sem, h_struc[0], batch_1, batch_2)

        # Reconstruct the features for each modality.
        sem_recon = self.sem_recon_head(fused)  # [N_sem, sem_in_dim]
        struc_recon = self.struc_recon_head(fused)  # [N_struc, struc_in_dim]
        struc_recon_projection = self.struc_projection(struc_recon)

        return {
            'model_out': fused,
            'recon_sem': sem_recon,
            'recon_struc_projection': struc_recon_projection,
            'original_sem': x_sem,
            'original_struc_projection': struc_projection,
            'mask_sem': sem_mask,
            'mask_struc_valid': struc_mask_valid,
            'batch': sem_data.batch,
        }
    
    def inference(self, sem_data, struc_data):
        x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        batch_1 = sem_data.batch  # Get the graph ID for each node.
        batch_2 = struc_data.batch
        

        x_struc = (self.struc_projection(x_struc[0]), x_struc[1])
        
        # Encode each modality in a separate branch.
        h_sem = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        h_struc = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        
        # Fuse the two modalities.
        fused, cross_atten_information = self.fusion(h_sem, h_struc[0], batch_1, batch_2)

        return {
            'model_out': fused,
            'batch': sem_data.batch,
            'cross_attention': cross_atten_information
        }

    def compute_loss(self, outputs):
        # Semantic feature reconstruction loss
        sem_valid = outputs['mask_sem']
        sem_recon = outputs['recon_sem'][sem_valid]
        sem_gt = outputs['original_sem'][sem_valid]
        sem_recon_loss = self.MSELoss(sem_recon, sem_gt)

        # Structural feature reconstruction loss
        struc_valid = outputs['mask_struc_valid']
        struc_recon = outputs['recon_struc_projection']*struc_valid
        struc_gt = outputs['original_struc_projection']*struc_valid
        struc_recon_loss = self.MSELoss(struc_recon, struc_gt)

        # Optional weighting by valid-example count (disabled below)
        # num_sem = sem_valid.sum()
        # num_struc = struc_valid.sum()
        # total = num_sem + num_struc + 1e-8  # Avoid division by zero.
        # loss = (sem_recon_loss * num_sem + struc_recon_loss * num_struc) / total
        loss = sem_recon_loss + struc_recon_loss

        return {
            "total_loss":loss,
            "sem_recon_loss":sem_recon_loss,
            "struc_recon_loss":struc_recon_loss
            }



# # Dynamically weighted loss
# class DynamicWeightLoss(nn.Module):
#     def __init__(self, num_features):
#         super().__init__()
#         self.weights = nn.Parameter(torch.ones(num_features))
        
#     def forward(self, recon, target, mask):
#         # recon/target: [batch, num_features]
#         # mask: [batch, num_features]
#         weighted_mse = (recon - target)**2 * self.weights.abs()
#         return weighted_mse[mask].mean()