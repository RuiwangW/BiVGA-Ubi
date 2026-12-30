import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling
from ..modules import AutoencoderGVP2, AutodecoderGVP2, AutoencoderGAT, AutodecoderGAT
from ..modules import BidirectionalCrossAttentionFusion, SimpleFusion
from ..modules import SparseAttentionPooling
from ..modules import MappingLayer



class VGAE2_GAGV(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=512, 
                 fused_dim=256, 
                 sem_edge_type=3, heads=4, use_residual=True,
                 mask_ratio=0.50, mask_token_learnable=True
                 ):
        super().__init__()
        self.mask_ratio = mask_ratio

        # Gating embeddings
        self.gate_emb = nn.Embedding(sem_edge_type, 1)
        self.content_emb = nn.Embedding(sem_edge_type, 1)

        # Dual-modality encoders (output means and log variances)
        self.sem_encoder = AutoencoderGAT(
            in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_encoder = AutoencoderGVP2(
            input_scalar_dim=struc_in_dim, hidden_scalar_dim=fused_dim,
        )
        
        # Dynamic fusion module
        self.fusion = SimpleFusion(dim=fused_dim, fusion_method='concat', use_residual=use_residual)

        # Feature reconstruction decoders
        self.sem_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=sem_hidden_dim, 
            out_dim=sem_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_feature_decoder = AutodecoderGVP2(
            input_scalar_dim=fused_dim, hidden_scalar_dim=struc_in_dim,
        )
        
        # Adjacency reconstruction decoders
        self.sem_adj_decoder = nn.Sequential(
            nn.Linear(2 * fused_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.struc_adj_decoder = nn.Sequential(
            nn.Linear(2 * fused_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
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
        mask_ratio = mask_ratio-0.1
        masked_x, mask = self.sem_random_masking(x, mask_ratio, mask_token)
        return (masked_x, y), mask
    
    def gate_content_adapter(self, edge_type):
        gate = torch.sigmoid(self.gate_emb(edge_type)).squeeze(-1)
        content = torch.sigmoid(self.content_emb(edge_type)).squeeze(-1)
        return gate, content


    def forward(self, sem_data, struc_data):
        
        # Read the semantic graph inputs.
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Compute gated fusion.
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs.
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        batch_2 = struc_data.batch
        
        # Apply the feature masks.
        sem_masked, sem_mask = self.sem_random_masking(x_sem, self.mask_ratio, self.sem_mask_token)
        struc_masked, struc_mask = self.struc_random_masking(x_struc, self.mask_ratio, self.struc_mask_token)
        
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
        
        
        # Reconstruct the graph adjacency.
        ## Semantic graph adjacency reconstruction
        pos_edge_index = edge_index_sem
        neg_edge_index = negative_sampling(edge_index=pos_edge_index, num_nodes=x_sem.size(0), num_neg_samples=pos_edge_index.size(1))
        all_edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=-1)
        edge_labels = torch.cat([
            torch.ones(pos_edge_index.size(1), device=edge_weights_sem.device) * edge_weights_sem,
            torch.zeros(neg_edge_index.size(1), device=edge_weights_sem.device)
        ], dim=0).to(x_sem.device)
        # Build edge representations from the endpoint embeddings.
        edge_repr = torch.cat([fused[all_edge_index[0]], fused[all_edge_index[1]]], dim=-1)
        sem_adj_pred = self.sem_adj_decoder(edge_repr).squeeze()
        
        ## Structural graph adjacency reconstruction
        pos_edge_index_struc = edge_index_struc
        neg_edge_index_struc = negative_sampling(edge_index=pos_edge_index_struc, num_nodes=x_struc[0].size(0),num_neg_samples=pos_edge_index_struc.size(1))
        all_edge_index_struc = torch.cat([pos_edge_index_struc, neg_edge_index_struc], dim=-1)
        mean_attr = torch.mean(edge_weights_struc[0], dim=-1)  # Result shape: [N]
        edge_labels_struc = torch.cat([
            torch.ones(pos_edge_index_struc.size(1), device=mean_attr.device) * mean_attr,
            torch.zeros(neg_edge_index_struc.size(1), device=mean_attr.device)
        ], dim=0).to(x_struc[0].device)
        # Build edge representations from the endpoint embeddings.
        edge_repr_struc = torch.cat([fused[all_edge_index_struc[0]], fused[all_edge_index_struc[1]]], dim=-1)
        struc_adj_pred = self.struc_adj_decoder(edge_repr_struc).squeeze()
        
        return {
            'model_out': fused,
            
            'recon_sem': sem_recon,
            'recon_struc': struc_recon[0],
            'original_sem': x_sem,
            'original_struc': x_struc[0],
            
            'mask_sem': sem_mask,
            'mask_struc': struc_mask,
            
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

        # Read the semantic graph inputs.
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Compute gated fusion.
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs.
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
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


    def calculate_edge_loss(self, sem_jdp, sem_jdp_logits, struc_jdp, struc_jdp_logits):
        """
        Compute edge-prediction losses for both graphs from raw logits.
        
        Args:
            sem_jdp: Ground-truth semantic edge weights, shape [N].
            sem_jdp_logits: Predicted semantic edge logits, shape [N].
            struc_jdp: Ground-truth structural edge distances, shape [M].
            struc_jdp_logits: Predicted structural edge logits, shape [M].
        
        Returns:
            sem_loss: Weighted binary cross-entropy for semantic edges.
            struc_loss: Weighted binary cross-entropy for structural edges.
        """
        # 1. Generate binary labels (1 for an edge, 0 otherwise).
        sem_labels = (sem_jdp > 0).float()  # Positive weights indicate an edge.
        struc_labels = (struc_jdp > 0).float()  # Positive distances indicate an edge.
        
        # 2. Set the example weights.
        # Larger semantic edge weights contribute more to the loss.
        sem_weights = torch.where(sem_jdp > 0, sem_jdp, torch.ones_like(sem_jdp))
        
        # Use inverse distances to give shorter structural edges more weight.
        adjusted_dist = torch.where(struc_jdp > 0, struc_jdp, torch.ones_like(struc_jdp))
        struc_weights = torch.where(struc_jdp > 0, 1.0 / adjusted_dist, torch.ones_like(struc_jdp)) # Use unit weights for nonpositive distances to avoid division by zero.
        # Scale structural edge weights by their maximum.
        if struc_weights.max() > 0:
            struc_weights = struc_weights / struc_weights.max()
        
        # 3. Compute the weighted loss from raw logits.
        sem_loss_unreduced = F.binary_cross_entropy_with_logits(sem_jdp_logits, sem_labels, reduction='none')
        sem_loss = (sem_weights * sem_loss_unreduced).mean()
        
        struc_loss_unreduced = F.binary_cross_entropy_with_logits(struc_jdp_logits, struc_labels, reduction='none')
        struc_loss = (struc_weights * struc_loss_unreduced).mean()
        
        return sem_loss, struc_loss

    def kl_divergence(self, mu, logvar):
        # Clamp the log variance to avoid overflow when exponentiating.
        logvar = torch.clamp(logvar, min=-10, max=10)  # The lower and upper bounds are tunable.
        return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    def compute_loss(self, outputs):
        # Semantic feature reconstruction loss
        sem_valid = outputs['mask_sem']
        sem_recon = outputs['recon_sem'][sem_valid]
        sem_gt = outputs['original_sem'][sem_valid]
        sem_recon_loss = self.MSELoss(sem_recon, sem_gt)
        
        # Structural feature reconstruction loss
        struc_valid = outputs['mask_struc']
        struc_recon = outputs['recon_struc'][struc_valid]
        struc_gt = outputs['original_struc'][struc_valid]
        struc_recon_loss = self.MSELoss(struc_recon, struc_gt)
        
        # Weighted adjacency reconstruction losses for both graphs
        sem_adj_loss, struc_adj_loss = self.calculate_edge_loss(outputs['sem_adj_labels'], outputs['sem_adj_pred'], 
                                                                outputs['struc_adj_labels'], outputs['struc_adj_pred'])
        
        # KL divergence loss
        sem_kl = self.kl_divergence(outputs['sem_mu'], outputs['sem_logvar'])
        struc_kl = self.kl_divergence(outputs['struc_mu'], outputs['struc_logvar'])
        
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
            'struc_adj_loss': struc_adj_loss,
            'sem_kl_loss': sem_kl,
            'struc_kl_loss': struc_kl
        }



class VGAE2_GV(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=512, 
                 fused_dim=256, 
                 sem_edge_type=3, heads=4, use_residual=True,
                 mask_ratio=0.50, mask_token_learnable=True
                 ):
        super().__init__()
        self.mask_ratio = mask_ratio

        # Structural encoder (outputs the mean and log variance)
        self.struc_encoder = AutoencoderGVP2(
            input_scalar_dim=struc_in_dim, hidden_scalar_dim=fused_dim,
        )

        # Feature reconstruction decoders
        self.struc_feature_decoder = AutodecoderGVP2(
            input_scalar_dim=fused_dim, hidden_scalar_dim=struc_in_dim,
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

    def forward(self, sem_data, struc_data):
        
        # Read the semantic graph inputs.
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        # Read the structural graph inputs.
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        
        # Apply the feature masks.
        struc_masked, struc_mask = self.struc_random_masking(x_struc, self.mask_ratio, self.struc_mask_token)
        
        # Encode the structural features.
        struc_mu_logvar_v = self.struc_encoder(struc_masked, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu_logvar_v[0], struc_mu_logvar_v[1])
        
        # Reconstruct the node features.
        struc_recon = self.struc_feature_decoder((z_struc, struc_mu_logvar_v[2]), edge_index_struc, edge_weights_struc)
        
        
        # Reconstruct the graph adjacency.
        ## Structural graph adjacency reconstruction
        pos_edge_index_struc = edge_index_struc
        neg_edge_index_struc = negative_sampling(
            edge_index=pos_edge_index_struc, 
            num_nodes=x_struc[0].size(0),
            num_neg_samples=pos_edge_index_struc.size(1)
        )
        all_edge_index_struc = torch.cat([pos_edge_index_struc, neg_edge_index_struc], dim=-1)
        mean_attr = torch.mean(edge_weights_struc[0], dim=-1)  # Result shape: [N]
        edge_labels_struc = torch.cat([
            torch.ones(pos_edge_index_struc.size(1), device=mean_attr.device) * mean_attr,
            torch.zeros(neg_edge_index_struc.size(1), device=mean_attr.device)
        ], dim=0).to(x_struc[0].device)
        
        # Build edge representations from the endpoint embeddings.
        edge_repr_struc = torch.cat([
            z_struc[all_edge_index_struc[0]], 
            z_struc[all_edge_index_struc[1]]
        ], dim=-1)
        struc_adj_pred = self.struc_adj_decoder(edge_repr_struc).squeeze()
        
        return {
            'model_out': z_struc,
            
            'recon_struc': struc_recon[0],
            'original_struc': x_struc[0],
            
            'mask_struc': struc_mask,
            
            'struc_adj_pred': struc_adj_pred,
            'struc_adj_labels': edge_labels_struc,
            
            'struc_mu': struc_mu_logvar_v[0],
            'struc_logvar': struc_mu_logvar_v[1],
            
            'batch': struc_data.batch,
        }
    
    def inference(self, sem_data, struc_data):

        # Read the semantic graph inputs.
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type

        # Read the structural graph inputs.
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        batch_2 = struc_data.batch
        
        # Encode the structural features.
        struc_mu_logvar_v = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu_logvar_v[0], struc_mu_logvar_v[1])
        
        return {
            'model_out': z_struc,
            'batch': struc_data.batch,
            'cross_attention': 0
        }
    
    def calculate_edge_loss(self, struc_jdp, struc_jdp_logits):
        """
        Compute the structural graph edge-prediction loss from raw logits.
        
        Args:
            struc_jdp: Ground-truth structural edge distances, shape [M].
            struc_jdp_logits: Predicted structural edge logits, shape [M].
        
        Returns:
            The weighted mean binary cross-entropy for structural edges.
            Positive examples are weighted by normalized inverse distances.
        """
        # 1. Generate binary labels (1 for an edge, 0 otherwise).
        struc_labels = (struc_jdp > 0).float()  # Positive distances indicate an edge.
        
        # 2. Set the example weights.
        # Use inverse distances to give shorter structural edges more weight.
        adjusted_dist = torch.where(struc_jdp > 0, struc_jdp, torch.ones_like(struc_jdp))
        struc_weights = torch.where(struc_jdp > 0, 1.0 / adjusted_dist, torch.ones_like(struc_jdp)) # Use unit weights for nonpositive distances to avoid division by zero.
        # Scale structural edge weights by their maximum.
        if struc_weights.max() > 0:
            struc_weights = struc_weights / struc_weights.max()
        
        # 3. Compute the weighted loss from raw logits.
        struc_loss_unreduced = F.binary_cross_entropy_with_logits(struc_jdp_logits, struc_labels, reduction='none')
        struc_loss = (struc_weights * struc_loss_unreduced).mean()
        
        return struc_loss
    
    def kl_divergence(self, mu, logvar):
        # Clamp the log variance to avoid overflow when exponentiating.
        logvar = torch.clamp(logvar, min=-10, max=10)  # The lower and upper bounds are tunable.
        return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    def compute_loss(self, outputs):
                
        # Structural feature reconstruction loss
        struc_valid = outputs['mask_struc']
        struc_recon = outputs['recon_struc'][struc_valid]
        struc_gt = outputs['original_struc'][struc_valid]
        struc_recon_loss = self.MSELoss(struc_recon, struc_gt)
        
        # Structural graph adjacency reconstruction loss
        # Weight structural edges by inverse distance.
        struc_adj_loss = self.calculate_edge_loss(outputs['struc_adj_labels'], outputs['struc_adj_pred'])
        
        # KL divergence loss
        struc_kl = self.kl_divergence(outputs['struc_mu'], outputs['struc_logvar'])
        
        # Loss components for the weighted total
        feature_recon_loss = struc_recon_loss
        adj_recon_loss = struc_adj_loss
        kl_loss = struc_kl
        
        # Combine the loss components with their weights.
        loss = feature_recon_loss + 0.5*adj_recon_loss + 0.01*kl_loss
        
        return {
            'total_loss': loss,
            'feature_recon_loss': feature_recon_loss,
            'adj_recon_loss': adj_recon_loss,
            'kl_loss': kl_loss,
            'struc_recon_loss': struc_recon_loss,
            'struc_adj_loss': struc_adj_loss,
            'struc_kl_loss': struc_kl
        }



class VGAE2_GA(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=512, 
                 fused_dim=256, 
                 sem_edge_type=3, heads=4, use_residual=True,
                 mask_ratio=0.50, mask_token_learnable=True
                 ):
        super().__init__()
        self.mask_ratio = mask_ratio

        # Gating embeddings
        self.gate_emb = nn.Embedding(sem_edge_type, 1)
        self.content_emb = nn.Embedding(sem_edge_type, 1)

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
    
    def gate_content_adapter(self, edge_type):
        gate = torch.sigmoid(self.gate_emb(edge_type)).squeeze(-1)
        content = torch.sigmoid(self.content_emb(edge_type)).squeeze(-1)
        return gate, content


    def forward(self, sem_data, struc_data):
        
        # Read the semantic graph inputs.
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Compute gated fusion.
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs.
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
            torch.ones(pos_edge_index.size(1), device=edge_weights_sem.device) * edge_weights_sem,
            torch.zeros(neg_edge_index.size(1), device=edge_weights_sem.device)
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

        # Read the semantic graph inputs.
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Compute gated fusion.
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs.
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
        
        # Encode the semantic features.
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        
        return {
            'model_out': z_sem,
            'batch': sem_data.batch,
            'cross_attention': 0
        }


    def calculate_edge_loss(self, sem_jdp, sem_jdp_logits):
        """
        Compute the semantic graph edge-prediction loss from raw logits.
        
        Args:
            sem_jdp: Ground-truth semantic edge weights, shape [N].
            sem_jdp_logits: Predicted semantic edge logits, shape [N].
        
        Returns:
            The weighted mean binary cross-entropy for semantic edges.
            Positive examples are weighted by their observed edge weights.
        """
        # 1. Generate binary labels (1 for an edge, 0 otherwise).
        sem_labels = (sem_jdp > 0).float()  # Positive weights indicate an edge.
        
        # 2. Set the example weights.
        sem_weights = torch.where(sem_jdp > 0, sem_jdp, torch.ones_like(sem_jdp))
        
        # 3. Compute the weighted loss from raw logits.
        sem_loss_unreduced = F.binary_cross_entropy_with_logits(sem_jdp_logits, sem_labels, reduction='none')
        sem_loss = (sem_weights * sem_loss_unreduced).mean()
        
        return sem_loss

    def kl_divergence(self, mu, logvar):
        # Clamp the log variance to avoid overflow when exponentiating.
        logvar = torch.clamp(logvar, min=-10, max=10)  # The lower and upper bounds are tunable.
        return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    def compute_loss(self, outputs):
        # Semantic feature reconstruction loss
        sem_valid = outputs['mask_sem']
        sem_recon = outputs['recon_sem'][sem_valid]
        sem_gt = outputs['original_sem'][sem_valid]
        sem_recon_loss = self.MSELoss(sem_recon, sem_gt)
        
        # Semantic graph adjacency reconstruction loss
        sem_adj_loss = self.calculate_edge_loss(outputs['sem_adj_labels'], outputs['sem_adj_pred'])
        
        # KL divergence loss
        sem_kl = self.kl_divergence(outputs['sem_mu'], outputs['sem_logvar'])
        
        # Loss components for the weighted total
        feature_recon_loss = sem_recon_loss
        adj_recon_loss = sem_adj_loss
        kl_loss = sem_kl
        
        # Combine the loss components with their weights.
        loss = feature_recon_loss + 0.5*adj_recon_loss + 0.01*kl_loss
        
        return {
            'total_loss': loss,
            'feature_recon_loss': feature_recon_loss,
            'adj_recon_loss': adj_recon_loss,
            'kl_loss': kl_loss,
            'sem_recon_loss': sem_recon_loss,
            'sem_adj_loss': sem_adj_loss,
            'sem_kl_loss': sem_kl
        }