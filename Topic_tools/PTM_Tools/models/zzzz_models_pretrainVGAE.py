import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling
from ..modules import AutoencoderGVP, ThreeLayerGVP, AutoencoderGAT, AutodecoderGAT
from ..modules import BidirectionalCrossAttentionFusion, SimpleFusion
from ..modules import SparseAttentionPooling
from ..modules import MappingLayer

class GAGV_BiCA_VGAE(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=10, struc_hidden1_dim=64, struc_hidden2_dim=128,
                 fused_dim=256, 
                 heads=4, use_residual=True,
                 mask_ratio=0.70, mask_token_learnable=True
                 ):
        super().__init__()
        self.mask_ratio = mask_ratio

        # Structural feature projection
        self.struc_projection = nn.Sequential(
            nn.LayerNorm(struc_in_dim),
            nn.Linear(struc_in_dim, struc_hidden1_dim),
            nn.GELU()
        )
        self.proj_weight = self.struc_projection[1].weight

        # Dual-modality encoders (output means and log variances)
        self.sem_encoder = AutoencoderGAT(
            in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_encoder = AutoencoderGVP(
            in_dim=struc_hidden1_dim, hidden1_dim=struc_hidden2_dim, hidden2_dim=struc_hidden2_dim, 
            out_dim=fused_dim, 
            use_residual=use_residual
        )
        
        # Dynamic fusion module
        self.fusion = BidirectionalCrossAttentionFusion(dim=fused_dim, use_residual=use_residual)

        # Feature reconstruction decoders
        self.sem_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=sem_hidden_dim, 
            out_dim=sem_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_feature_decoder = ThreeLayerGVP(
            in_dim=fused_dim, hidden1_dim=struc_hidden2_dim, hidden2_dim=struc_hidden1_dim, 
            out_dim=struc_in_dim, 
            use_residual=use_residual
        )
        
        # Adjacency reconstruction decoders
        self.sem_adj_decoder = nn.Sequential(
            nn.Linear(2 * fused_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.struc_adj_decoder = nn.Sequential(
            nn.Linear(2 * fused_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Loss functions
        self.MSELoss = nn.MSELoss(reduction="mean")
        self.BCELoss = nn.BCEWithLogitsLoss()
        
        # Mask tokens
        if mask_token_learnable:
            self.sem_mask_token = nn.Parameter(torch.zeros(1, sem_in_dim))
            self.struc_mask_token = nn.Parameter(torch.zeros(1, struc_in_dim))
            nn.init.normal_(self.sem_mask_token, std=0.02)
            nn.init.normal_(self.struc_mask_token, std=0.02)
        else:
            self.register_buffer('sem_mask_token', torch.zeros(1, sem_in_dim))
            self.register_buffer('struc_mask_token', torch.zeros(1, struc_in_dim))
    
    def reparameterize(self, mu, logvar):
        """Draw a latent sample using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def sem_random_masking(self, x, mask_ratio, mask_token):
        """Randomly mask semantic feature dimensions for each node."""
        N, D = x.shape
        num_masked = int(mask_ratio * D)
        rand_indices = torch.rand(N, D, device=x.device).argsort(dim=-1)
        mask = rand_indices < num_masked
        masked_x = x.clone()
        masked_x[mask] = mask_token.expand_as(masked_x)[mask]
        return masked_x, mask

    def struc_random_masking(self, input, mask_ratio, mask_token):
        """Randomly mask scalar structural features, leaving vector features unchanged."""
        (x, y) = input
        masked_x, mask = self.sem_random_masking(x, mask_ratio, mask_token)
        return (masked_x, y), mask

    def strucmask_adapter(self, mask):
        """Map unmasked structural features to the projected feature dimensions."""
        mask = (~mask).long()
        with torch.no_grad():
            weight_importance = torch.abs(self.proj_weight)
            proj_mask = torch.matmul(mask.float(), weight_importance.T)
            proj_mask = proj_mask / (weight_importance.sum(dim=1) + 1e-9)
        return proj_mask

    def forward(self, sem_data, struc_data):
        # Read the input graph data.
        x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        batch_1 = sem_data.batch
        batch_2 = struc_data.batch
        
        # Apply the feature masks.
        sem_masked, sem_mask = self.sem_random_masking(x_sem, self.mask_ratio, self.sem_mask_token)
        struc_masked, struc_mask = self.struc_random_masking(x_struc, self.mask_ratio, self.struc_mask_token)
        struc_masked = (self.struc_projection(struc_masked[0]), struc_masked[1])
        
        # Project the original structural features.
        struc_projection = self.struc_projection(x_struc[0]).detach()
        struc_mask_valid = self.strucmask_adapter(struc_mask).detach()
        
        # Encode the semantic features.
        sem_mu, sem_logvar = self.sem_encoder(sem_masked, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural features.
        struc_mu_logvar_v = self.struc_encoder(struc_masked, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu_logvar_v[0], struc_mu_logvar_v[1])
        
        # Fuse the two modalities.
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)
        
        # Reconstruct the node features.
        sem_recon = self.sem_feature_decoder(fused, edge_index_sem, edge_weights_sem)
        struc_recon = self.struc_feature_decoder((fused, struc_mu_logvar_v[2]), edge_index_struc, edge_weights_struc)
        struc_recon_projection = self.struc_projection(struc_recon[0])
        
        
        # Reconstruct the graph adjacency.
        ## Semantic graph adjacency reconstruction
        pos_edge_index = edge_index_sem
        neg_edge_index = negative_sampling(
            edge_index=pos_edge_index, 
            num_nodes=x_sem.size(0),
            num_neg_samples=pos_edge_index.size(1)
        )
        all_edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=-1)
        edge_labels = torch.cat([
            torch.ones(pos_edge_index.size(1)),
            torch.zeros(neg_edge_index.size(1))
        ], dim=0).to(x_sem.device)
        
        # Build edge representations from the endpoint embeddings.
        edge_repr = torch.cat([
            fused[all_edge_index[0]], 
            fused[all_edge_index[1]]
        ], dim=-1)
        sem_adj_pred = self.sem_adj_decoder(edge_repr).squeeze()
        
        ## Structural graph adjacency reconstruction
        pos_edge_index_struc = edge_index_struc
        neg_edge_index_struc = negative_sampling(
            edge_index=pos_edge_index_struc, 
            num_nodes=x_struc[0].size(0),
            num_neg_samples=pos_edge_index_struc.size(1)
        )
        all_edge_index_struc = torch.cat([pos_edge_index_struc, neg_edge_index_struc], dim=-1)
        edge_labels_struc = torch.cat([
            torch.ones(pos_edge_index_struc.size(1)),
            torch.zeros(neg_edge_index_struc.size(1))
        ], dim=0).to(x_struc[0].device)
        
        # Build edge representations from the endpoint embeddings.
        edge_repr_struc = torch.cat([
            fused[all_edge_index_struc[0]], 
            fused[all_edge_index_struc[1]]
        ], dim=-1)
        struc_adj_pred = self.struc_adj_decoder(edge_repr_struc).squeeze()
        
        return {
            'model_out': fused,
            
            'recon_sem': sem_recon,
            'recon_struc_projection': struc_recon_projection,
            'original_sem': x_sem,
            'original_struc_projection': struc_projection,
            
            'mask_sem': sem_mask,
            'mask_struc_valid': struc_mask_valid.detach(),
            
            'sem_adj_pred': sem_adj_pred,
            'sem_adj_labels': edge_labels,
            'struc_adj_pred': struc_adj_pred,
            'struc_adj_labels': edge_labels_struc,
            
            'sem_mu': sem_mu,
            'sem_logvar': sem_logvar,
            'struc_mu': struc_mu_logvar_v[0],
            'struc_logvar': struc_mu_logvar_v[1],
            
            'batch': sem_data.batch,
        }
    
    def inference(self, sem_data, struc_data):
        # At inference, use latent means instead of sampling.
        x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        x_struc = (self.struc_projection(x_struc[0]), x_struc[1])
        batch_1 = sem_data.batch
        batch_2 = struc_data.batch
        
        # Encode the semantic features.
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural features.
        struc_mu_logvar_v = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu_logvar_v[0], struc_mu_logvar_v[1])
        
        # Fuse the two modalities.
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)
        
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
        struc_recon = outputs['recon_struc_projection'] * struc_valid
        struc_gt = outputs['original_struc_projection'] * struc_valid
        struc_recon_loss = self.MSELoss(struc_recon, struc_gt)
        
        # Semantic graph adjacency reconstruction loss
        sem_adj_loss = self.BCELoss(outputs['sem_adj_pred'], outputs['sem_adj_labels'])
        # Structural graph adjacency reconstruction loss
        struc_adj_loss = self.BCELoss(outputs['struc_adj_pred'], outputs['struc_adj_labels'])
        
        # KL divergence loss
        sem_kl = -0.5 * torch.sum(1 + outputs['sem_logvar'] - outputs['sem_mu'].pow(2) - outputs['sem_logvar'].exp(), dim=1).mean()
        struc_kl = -0.5 * torch.sum(1 + outputs['struc_logvar'] - outputs['struc_mu'].pow(2) - outputs['struc_logvar'].exp(), dim=1).mean()
        
        # Loss components for the weighted total
        feature_recon_loss = sem_recon_loss + struc_recon_loss
        adj_recon_loss = sem_adj_loss + struc_adj_loss
        kl_loss = sem_kl + struc_kl
        
        # Combine the loss components with their weights.
        loss = feature_recon_loss + 0.5*adj_recon_loss + 0.01*kl_loss
        
        return {
            'total_loss': loss,
            'feature_recon_loss': feature_recon_loss,
            'adj_recon_loss': adj_recon_loss,
            'kl_loss': kl_loss,
            'sem_recon_loss': sem_recon_loss,
            'struc_recon_loss': struc_recon_loss,
            'sem_adj_loss': sem_adj_loss,
            'struc_adj_loss': struc_adj_loss
        }





class GV_BiCA_VGAE(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=10, struc_hidden1_dim=64, struc_hidden2_dim=128,
                 fused_dim=256, 
                 heads=4, use_residual=True,
                 mask_ratio=0.70, mask_token_learnable=True
                 ):
        super().__init__()
        self.mask_ratio = mask_ratio

        # Structural feature projection
        self.struc_projection = nn.Sequential(
            nn.LayerNorm(struc_in_dim),
            nn.Linear(struc_in_dim, struc_hidden1_dim),
            nn.GELU()
        )
        self.proj_weight = self.struc_projection[1].weight

        # Structural encoder (outputs the mean and log variance)
        self.struc_encoder = AutoencoderGVP(
            in_dim=struc_hidden1_dim, hidden1_dim=struc_hidden2_dim, hidden2_dim=struc_hidden2_dim, 
            out_dim=fused_dim, 
            use_residual=use_residual
        )
        
        # Feature reconstruction decoders
        self.struc_feature_decoder = ThreeLayerGVP(
            in_dim=fused_dim, hidden1_dim=struc_hidden2_dim, hidden2_dim=struc_hidden1_dim, 
            out_dim=struc_in_dim, 
            use_residual=use_residual
        )
        
        # Adjacency reconstruction decoders
        self.struc_adj_decoder = nn.Sequential(
            nn.Linear(2 * fused_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Loss functions
        self.MSELoss = nn.MSELoss(reduction="mean")
        self.BCELoss = nn.BCEWithLogitsLoss()
        
        # Mask tokens
        if mask_token_learnable:
            self.struc_mask_token = nn.Parameter(torch.zeros(1, struc_in_dim))
            nn.init.normal_(self.struc_mask_token, std=0.02)
        else:
            self.register_buffer('struc_mask_token', torch.zeros(1, struc_in_dim))
    
    def reparameterize(self, mu, logvar):
        """Draw a latent sample using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def sem_random_masking(self, x, mask_ratio, mask_token):
        """Randomly mask semantic feature dimensions for each node."""
        N, D = x.shape
        num_masked = int(mask_ratio * D)
        rand_indices = torch.rand(N, D, device=x.device).argsort(dim=-1)
        mask = rand_indices < num_masked
        masked_x = x.clone()
        masked_x[mask] = mask_token.expand_as(masked_x)[mask]
        return masked_x, mask

    def struc_random_masking(self, input, mask_ratio, mask_token):
        """Randomly mask scalar structural features, leaving vector features unchanged."""
        (x, y) = input
        masked_x, mask = self.sem_random_masking(x, mask_ratio, mask_token)
        return (masked_x, y), mask

    def strucmask_adapter(self, mask):
        """Map unmasked structural features to the projected feature dimensions."""
        mask = (~mask).long()
        with torch.no_grad():
            weight_importance = torch.abs(self.proj_weight)
            proj_mask = torch.matmul(mask.float(), weight_importance.T)
            proj_mask = proj_mask / (weight_importance.sum(dim=1) + 1e-9)
        return proj_mask

    def forward(self, sem_data, struc_data):
        # Read the input graph data.
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        batch_2 = struc_data.batch
        
        # Apply the feature masks.
        struc_masked, struc_mask = self.struc_random_masking(x_struc, self.mask_ratio, self.struc_mask_token)
        struc_masked = (self.struc_projection(struc_masked[0]), struc_masked[1])
        
        # Project the original structural features.
        struc_projection = self.struc_projection(x_struc[0]).detach()
        struc_mask_valid = self.strucmask_adapter(struc_mask).detach()
        
        # Encode the structural features.
        struc_mu_logvar_v = self.struc_encoder(struc_masked, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu_logvar_v[0], struc_mu_logvar_v[1])
        
        
        # Reconstruct the node features.
        struc_recon = self.struc_feature_decoder((z_struc, struc_mu_logvar_v[2]), edge_index_struc, edge_weights_struc)
        struc_recon_projection = self.struc_projection(struc_recon[0])
        
        
        # Reconstruct the graph adjacency.
        ## Structural graph adjacency reconstruction
        pos_edge_index_struc = edge_index_struc
        neg_edge_index_struc = negative_sampling(
            edge_index=pos_edge_index_struc, 
            num_nodes=x_struc[0].size(0),
            num_neg_samples=pos_edge_index_struc.size(1)
        )
        all_edge_index_struc = torch.cat([pos_edge_index_struc, neg_edge_index_struc], dim=-1)
        edge_labels_struc = torch.cat([
            torch.ones(pos_edge_index_struc.size(1)),
            torch.zeros(neg_edge_index_struc.size(1))
        ], dim=0).to(x_struc[0].device)
        
        # Build edge representations from the endpoint embeddings.
        edge_repr_struc = torch.cat([
            z_struc[all_edge_index_struc[0]], 
            z_struc[all_edge_index_struc[1]]
        ], dim=-1)
        struc_adj_pred = self.struc_adj_decoder(edge_repr_struc).squeeze()
        
        return {
            'model_out': z_struc,
            
            'recon_struc_projection': struc_recon_projection,
            'original_struc_projection': struc_projection,
            
            'mask_struc_valid': struc_mask_valid.detach(),
            
            'struc_adj_pred': struc_adj_pred,
            'struc_adj_labels': edge_labels_struc,
            
            'struc_mu': struc_mu_logvar_v[0],
            'struc_logvar': struc_mu_logvar_v[1],
            
            'batch': sem_data.batch,
        }
    
    def inference(self, sem_data, struc_data):
        
        # Inference mode
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        x_struc = (self.struc_projection(x_struc[0]), x_struc[1])
        batch_2 = struc_data.batch
        
        # Encode the structural features.
        struc_mu_logvar_v = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu_logvar_v[0], struc_mu_logvar_v[1])
        
        
        return {
            'model_out': z_struc,
            'batch': sem_data.batch,
            'cross_attention': 0
        }

    def compute_loss(self, outputs):
        
        # Structural feature reconstruction loss
        struc_valid = outputs['mask_struc_valid']
        struc_recon = outputs['recon_struc_projection'] * struc_valid
        struc_gt = outputs['original_struc_projection'] * struc_valid
        struc_recon_loss = self.MSELoss(struc_recon, struc_gt)
        
        # Structural graph adjacency reconstruction loss
        struc_adj_loss = self.BCELoss(outputs['struc_adj_pred'], outputs['struc_adj_labels'])
        
        # KL divergence loss
        struc_kl = -0.5 * torch.sum(1 + outputs['struc_logvar'] - outputs['struc_mu'].pow(2) - outputs['struc_logvar'].exp(), dim=1).mean()
        
        # Loss components for the weighted total
        feature_recon_loss = struc_recon_loss
        adj_recon_loss = struc_adj_loss
        kl_loss = struc_kl
        
        # Combine the loss components with their weights.
        loss = feature_recon_loss + 0.5*adj_recon_loss + 0.1*kl_loss
        
        return {
            'total_loss': loss,
            'feature_recon_loss': feature_recon_loss,
            'adj_recon_loss': adj_recon_loss,
            'kl_loss': kl_loss,
            'struc_recon_loss': struc_recon_loss,
            'struc_adj_loss': struc_adj_loss
        }





class GA_BiCA_VGAE(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=10, struc_hidden1_dim=64, struc_hidden2_dim=128,
                 fused_dim=256, 
                 heads=4, use_residual=True,
                 mask_ratio=0.70, mask_token_learnable=True
                 ):
        super().__init__()
        self.mask_ratio = mask_ratio

        # Semantic encoder (outputs the mean and log variance)
        self.sem_encoder = AutoencoderGAT(
            in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        
        # Feature reconstruction decoders
        self.sem_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=sem_hidden_dim, 
            out_dim=sem_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        
        # Adjacency reconstruction decoders
        self.sem_adj_decoder = nn.Sequential(
            nn.Linear(2 * fused_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Loss functions
        self.MSELoss = nn.MSELoss(reduction="mean")
        self.BCELoss = nn.BCEWithLogitsLoss()
        
        # Mask tokens
        if mask_token_learnable:
            self.sem_mask_token = nn.Parameter(torch.zeros(1, sem_in_dim))
            nn.init.normal_(self.sem_mask_token, std=0.02)
        else:
            self.register_buffer('sem_mask_token', torch.zeros(1, sem_in_dim))
    
    def reparameterize(self, mu, logvar):
        """Draw a latent sample using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def sem_random_masking(self, x, mask_ratio, mask_token):
        """Randomly mask semantic feature dimensions for each node."""
        N, D = x.shape
        num_masked = int(mask_ratio * D)
        rand_indices = torch.rand(N, D, device=x.device).argsort(dim=-1)
        mask = rand_indices < num_masked
        masked_x = x.clone()
        masked_x[mask] = mask_token.expand_as(masked_x)[mask]
        return masked_x, mask

    def struc_random_masking(self, input, mask_ratio, mask_token):
        """Randomly mask scalar structural features, leaving vector features unchanged."""
        (x, y) = input
        masked_x, mask = self.sem_random_masking(x, mask_ratio, mask_token)
        return (masked_x, y), mask

    def strucmask_adapter(self, mask):
        """Map unmasked structural features to the projected feature dimensions."""
        mask = (~mask).long()
        with torch.no_grad():
            weight_importance = torch.abs(self.proj_weight)
            proj_mask = torch.matmul(mask.float(), weight_importance.T)
            proj_mask = proj_mask / (weight_importance.sum(dim=1) + 1e-9)
        return proj_mask

    def forward(self, sem_data, struc_data):
        # Read the input graph data.
        x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        
        # Apply the feature masks.
        sem_masked, sem_mask = self.sem_random_masking(x_sem, self.mask_ratio, self.sem_mask_token)
        
        # Encode the semantic features.
        sem_mu, sem_logvar = self.sem_encoder(sem_masked, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        
        # Reconstruct the node features.
        sem_recon = self.sem_feature_decoder(z_sem, edge_index_sem, edge_weights_sem)
        
        
        # Reconstruct the graph adjacency.
        ## Semantic graph adjacency reconstruction
        pos_edge_index = edge_index_sem
        neg_edge_index = negative_sampling(
            edge_index=pos_edge_index, 
            num_nodes=x_sem.size(0),
            num_neg_samples=pos_edge_index.size(1)
        )
        all_edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=-1)
        edge_labels = torch.cat([
            torch.ones(pos_edge_index.size(1)),
            torch.zeros(neg_edge_index.size(1))
        ], dim=0).to(x_sem.device)
        
        # Build edge representations from the endpoint embeddings.
        edge_repr = torch.cat([
            z_sem[all_edge_index[0]], 
            z_sem[all_edge_index[1]]
        ], dim=-1)
        sem_adj_pred = self.sem_adj_decoder(edge_repr).squeeze()
        
        return {
            'model_out': z_sem,
            
            'recon_sem': sem_recon,
            'original_sem': x_sem,
            
            'mask_sem': sem_mask,
            
            'sem_adj_pred': sem_adj_pred,
            'sem_adj_labels': edge_labels,
            
            'sem_mu': sem_mu,
            'sem_logvar': sem_logvar,
            
            'batch': sem_data.batch,
        }
    
    def inference(self, sem_data, struc_data):
        # At inference, use latent means instead of sampling.
        x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        
        # Encode the semantic features.
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        
        return {
            'model_out': z_sem,
            'batch': sem_data.batch,
            'cross_attention': 0
        }

    def compute_loss(self, outputs):
        # Semantic feature reconstruction loss
        sem_valid = outputs['mask_sem']
        sem_recon = outputs['recon_sem'][sem_valid]
        sem_gt = outputs['original_sem'][sem_valid]
        sem_recon_loss = self.MSELoss(sem_recon, sem_gt)
        
        # Semantic graph adjacency reconstruction loss
        sem_adj_loss = self.BCELoss(outputs['sem_adj_pred'], outputs['sem_adj_labels'])
        
        # KL divergence loss
        sem_kl = -0.5 * torch.sum(1 + outputs['sem_logvar'] - outputs['sem_mu'].pow(2) - outputs['sem_logvar'].exp(), dim=1).mean()
        
        # Loss components for the weighted total
        feature_recon_loss = sem_recon_loss
        adj_recon_loss = sem_adj_loss
        kl_loss = sem_kl
        
        # Combine the loss components with their weights.
        loss = feature_recon_loss + 0.5*adj_recon_loss + 0.1*kl_loss
        
        return {
            'total_loss': loss,
            'feature_recon_loss': feature_recon_loss,
            'adj_recon_loss': adj_recon_loss,
            'kl_loss': kl_loss,
            'sem_recon_loss': sem_recon_loss,
            'sem_adj_loss': sem_adj_loss,
        }






class GAGV_BiCA_VGAECls(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=10, struc_hidden1_dim=64, struc_hidden2_dim=128,
                 fused_dim=256, 
                 heads=4, use_residual=True,
                 mask_ratio=0.70, mask_token_learnable=True
                 ):
        super().__init__()
        self.mask_ratio = mask_ratio

        # Structural feature projection
        self.struc_projection = nn.Sequential(
            nn.LayerNorm(struc_in_dim),
            nn.Linear(struc_in_dim, struc_hidden1_dim),
            nn.GELU()
        )
        self.proj_weight = self.struc_projection[1].weight

        # Dual-modality encoders (output means and log variances)
        self.sem_encoder = AutoencoderGAT(
            in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_encoder = AutoencoderGVP(
            in_dim=struc_hidden1_dim, hidden1_dim=struc_hidden2_dim, hidden2_dim=struc_hidden2_dim, 
            out_dim=fused_dim, 
            use_residual=use_residual
        )
        
        # Dynamic fusion module
        self.fusion = BidirectionalCrossAttentionFusion(dim=fused_dim, use_residual=use_residual)

        # Feature reconstruction decoders
        self.sem_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=sem_hidden_dim, 
            out_dim=sem_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_feature_decoder = ThreeLayerGVP(
            in_dim=fused_dim, hidden1_dim=struc_hidden2_dim, hidden2_dim=struc_hidden1_dim, 
            out_dim=struc_in_dim, 
            use_residual=use_residual
        )
        
        # Adjacency reconstruction decoders
        self.sem_adj_decoder = nn.Sequential(
            nn.Linear(2 * fused_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.struc_adj_decoder = nn.Sequential(
            nn.Linear(2 * fused_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Loss functions
        self.MSELoss = nn.MSELoss(reduction="mean")
        self.BCELoss = nn.BCEWithLogitsLoss()
        
        # Mask tokens
        if mask_token_learnable:
            self.sem_mask_token = nn.Parameter(torch.zeros(1, sem_in_dim))
            self.struc_mask_token = nn.Parameter(torch.zeros(1, struc_in_dim))
            nn.init.normal_(self.sem_mask_token, std=0.02)
            nn.init.normal_(self.struc_mask_token, std=0.02)
        else:
            self.register_buffer('sem_mask_token', torch.zeros(1, sem_in_dim))
            self.register_buffer('struc_mask_token', torch.zeros(1, struc_in_dim))
    
    def reparameterize(self, mu, logvar):
        """Draw a latent sample using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def sem_random_masking(self, x, mask_ratio, mask_token):
        """Randomly mask semantic feature dimensions for each node."""
        N, D = x.shape
        num_masked = int(mask_ratio * D)
        rand_indices = torch.rand(N, D, device=x.device).argsort(dim=-1)
        mask = rand_indices < num_masked
        masked_x = x.clone()
        masked_x[mask] = mask_token.expand_as(masked_x)[mask]
        return masked_x, mask

    def struc_random_masking(self, input, mask_ratio, mask_token):
        """Randomly mask scalar structural features, leaving vector features unchanged."""
        (x, y) = input
        masked_x, mask = self.sem_random_masking(x, mask_ratio, mask_token)
        return (masked_x, y), mask

    def strucmask_adapter(self, mask):
        """Map unmasked structural features to the projected feature dimensions."""
        mask = (~mask).long()
        with torch.no_grad():
            weight_importance = torch.abs(self.proj_weight)
            proj_mask = torch.matmul(mask.float(), weight_importance.T)
            proj_mask = proj_mask / (weight_importance.sum(dim=1) + 1e-9)
        return proj_mask

    def forward(self, sem_data, struc_data):
        # Read the input graph data.
        x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        batch_1 = sem_data.batch
        batch_2 = struc_data.batch
        
        # Apply the feature masks.
        sem_masked, sem_mask = self.sem_random_masking(x_sem, self.mask_ratio, self.sem_mask_token)
        struc_masked, struc_mask = self.struc_random_masking(x_struc, self.mask_ratio, self.struc_mask_token)
        struc_masked = (self.struc_projection(struc_masked[0]), struc_masked[1])
        
        # Project the original structural features.
        struc_projection = self.struc_projection(x_struc[0]).detach()
        struc_mask_valid = self.strucmask_adapter(struc_mask).detach()
        
        # Encode the semantic features.
        sem_mu, sem_logvar = self.sem_encoder(sem_masked, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural features.
        struc_mu_logvar_v = self.struc_encoder(struc_masked, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu_logvar_v[0], struc_mu_logvar_v[1])
        
        # Fuse the two modalities.
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)
        
        # Reconstruct the node features.
        sem_recon = self.sem_feature_decoder(fused, edge_index_sem, edge_weights_sem)
        struc_recon = self.struc_feature_decoder((fused, struc_mu_logvar_v[2]), edge_index_struc, edge_weights_struc)
        struc_recon_projection = self.struc_projection(struc_recon[0])
        
        
        # Reconstruct the graph adjacency.
        ## Semantic graph adjacency reconstruction
        pos_edge_index = edge_index_sem
        neg_edge_index = negative_sampling(
            edge_index=pos_edge_index, 
            num_nodes=x_sem.size(0),
            num_neg_samples=pos_edge_index.size(1)
        )
        all_edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=-1)
        edge_labels = torch.cat([
            torch.ones(pos_edge_index.size(1)),
            torch.zeros(neg_edge_index.size(1))
        ], dim=0).to(x_sem.device)
        
        # Build edge representations from the endpoint embeddings.
        edge_repr = torch.cat([
            fused[all_edge_index[0]], 
            fused[all_edge_index[1]]
        ], dim=-1)
        sem_adj_pred = self.sem_adj_decoder(edge_repr).squeeze()
        
        ## Structural graph adjacency reconstruction
        pos_edge_index_struc = edge_index_struc
        neg_edge_index_struc = negative_sampling(
            edge_index=pos_edge_index_struc, 
            num_nodes=x_struc[0].size(0),
            num_neg_samples=pos_edge_index_struc.size(1)
        )
        all_edge_index_struc = torch.cat([pos_edge_index_struc, neg_edge_index_struc], dim=-1)
        edge_labels_struc = torch.cat([
            torch.ones(pos_edge_index_struc.size(1)),
            torch.zeros(neg_edge_index_struc.size(1))
        ], dim=0).to(x_struc[0].device)
        
        # Build edge representations from the endpoint embeddings.
        edge_repr_struc = torch.cat([
            fused[all_edge_index_struc[0]], 
            fused[all_edge_index_struc[1]]
        ], dim=-1)
        struc_adj_pred = self.struc_adj_decoder(edge_repr_struc).squeeze()
        
        return {
            'model_out': fused,
            
            'recon_sem': sem_recon,
            'recon_struc_projection': struc_recon_projection,
            'original_sem': x_sem,
            'original_struc_projection': struc_projection,
            
            'mask_sem': sem_mask,
            'mask_struc_valid': struc_mask_valid.detach(),
            
            'sem_adj_pred': sem_adj_pred,
            'sem_adj_labels': edge_labels,
            'struc_adj_pred': struc_adj_pred,
            'struc_adj_labels': edge_labels_struc,
            
            'sem_mu': sem_mu,
            'sem_logvar': sem_logvar,
            'struc_mu': struc_mu_logvar_v[0],
            'struc_logvar': struc_mu_logvar_v[1],
            
            'batch': sem_data.batch,
        }
    
    def inference(self, sem_data, struc_data):
        # At inference, use latent means instead of sampling.
        x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        x_struc = (self.struc_projection(x_struc[0]), x_struc[1])
        batch_1 = sem_data.batch
        batch_2 = struc_data.batch
        
        # Encode the semantic features.
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural features.
        struc_mu_logvar_v = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu_logvar_v[0], struc_mu_logvar_v[1])
        
        # Fuse the two modalities.
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)
        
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
        struc_recon = outputs['recon_struc_projection'] * struc_valid
        struc_gt = outputs['original_struc_projection'] * struc_valid
        struc_recon_loss = self.MSELoss(struc_recon, struc_gt)
        
        # Semantic graph adjacency reconstruction loss
        sem_adj_loss = self.BCELoss(outputs['sem_adj_pred'], outputs['sem_adj_labels'])
        # Structural graph adjacency reconstruction loss
        struc_adj_loss = self.BCELoss(outputs['struc_adj_pred'], outputs['struc_adj_labels'])
        
        # KL divergence loss
        sem_kl = -0.5 * torch.sum(1 + outputs['sem_logvar'] - outputs['sem_mu'].pow(2) - outputs['sem_logvar'].exp(), dim=1).mean()
        struc_kl = -0.5 * torch.sum(1 + outputs['struc_logvar'] - outputs['struc_mu'].pow(2) - outputs['struc_logvar'].exp(), dim=1).mean()
        
        # Loss components for the weighted total
        feature_recon_loss = sem_recon_loss + struc_recon_loss
        adj_recon_loss = sem_adj_loss + struc_adj_loss
        kl_loss = sem_kl + struc_kl
        
        # Combine the loss components with their weights.
        loss = feature_recon_loss + 0.5*adj_recon_loss + 0.01*kl_loss
        
        return {
            'total_loss': loss,
            'feature_recon_loss': feature_recon_loss,
            'adj_recon_loss': adj_recon_loss,
            'kl_loss': kl_loss,
            'sem_recon_loss': sem_recon_loss,
            'struc_recon_loss': struc_recon_loss,
            'sem_adj_loss': sem_adj_loss,
            'struc_adj_loss': struc_adj_loss
        }