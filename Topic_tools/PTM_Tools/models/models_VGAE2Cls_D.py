import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling
from torch_geometric.nn import global_mean_pool
from ..modules import AutoencoderGAT_nr, AutoencoderGAT, AutodecoderGAT
from ..modules import SimpleFusion
from ..modules import SparseAttentionPooling, ClassificationHead


class VGAE2Cls_GAGVA(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=512, struc_hidden_dim=256,
                 fused_dim=256, 
                 Cls_hidden_dim=64, Cls_output_dim=2,
                 sem_edge_type=3, heads=4, use_residual=True,
                 ):
        super().__init__()

        # Gated embeddings
        self.gate_emb = nn.Embedding(sem_edge_type, 1)
        self.content_emb = nn.Embedding(sem_edge_type, 1)

        # Dual-modality encoders (output means and log variances)
        self.sem_encoder = AutoencoderGAT(
            in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_encoder = AutoencoderGAT(
            in_dim=struc_in_dim, hidden_dim=struc_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        
        # Dynamic fusion module
        self.fusion = SimpleFusion(dim=fused_dim, fusion_method='concat', use_residual=use_residual)
        # self.fusion = BidirectionalCrossAttentionFusion(dim=fused_dim, use_residual=use_residual)

        # Attention pooling and classification head
        self.attention_pooling = SparseAttentionPooling(d_model=fused_dim, num_heads=heads, lambda_sparse=1)
        self.ClassificationHead = ClassificationHead(input_dim=fused_dim, hidden_dim=Cls_hidden_dim, output_dim=Cls_output_dim, dropout_rate=0.2)

        # Feature reconstruction decoders
        self.sem_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=sem_hidden_dim, 
            out_dim=sem_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=struc_hidden_dim, 
            out_dim=struc_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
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
        
    
    def reparameterize(self, mu, logvar):
        """Sample a latent vector using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def gate_content_adapter(self, edge_type):
        gate = torch.sigmoid(self.gate_emb(edge_type)).squeeze(-1)
        content = torch.sigmoid(self.content_emb(edge_type)).squeeze(-1)
        return gate, content


    def forward(self, sem_data, struc_data):
        
        # Read the semantic graph inputs
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Apply gated fusion to semantic edge weights
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x[0], struc_data.edge_index, 1/torch.mean(struc_data.edge_attr[0], dim=1)
        batch_2 = struc_data.batch
        
        # Encode the semantic branch
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural branch
        struc_mu, struc_logvar = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu, struc_logvar)
        
        # Fuse the modalities
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)

        # Pool with attention and predict class logits
        pooled, multiattention_information, sparse_loss = self.attention_pooling(fused, batch_1, batch_2)
        cls_logits = self.ClassificationHead(pooled)
        
        # Reconstruct features
        sem_recon = self.sem_feature_decoder(fused, edge_index_sem, edge_weights_sem)
        struc_recon = self.struc_feature_decoder(fused, edge_index_struc, edge_weights_struc)
        
        # Reconstruct graph adjacency
        ## Reconstruct semantic graph adjacency
        pos_edge_index = edge_index_sem
        neg_edge_index = negative_sampling(edge_index=pos_edge_index, num_nodes=x_sem.size(0), num_neg_samples=pos_edge_index.size(1))
        all_edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=-1)
        edge_labels = torch.cat([
            torch.ones(pos_edge_index.size(1), device=edge_weights_sem.device) * edge_weights_sem,
            torch.zeros(neg_edge_index.size(1), device=edge_weights_sem.device)
        ], dim=0).to(x_sem.device)
        # Build latent edge representations
        edge_repr = torch.cat([fused[all_edge_index[0]], fused[all_edge_index[1]]], dim=-1)
        sem_adj_pred = self.sem_adj_decoder(edge_repr).squeeze()
        
        ## Reconstruct structural graph adjacency
        pos_edge_index_struc = edge_index_struc
        neg_edge_index_struc = negative_sampling(edge_index=pos_edge_index_struc, num_nodes=x_struc.size(0), num_neg_samples=pos_edge_index_struc.size(1))
        all_edge_index_struc = torch.cat([pos_edge_index_struc, neg_edge_index_struc], dim=-1)
        edge_labels_struc = torch.cat([
            torch.ones(pos_edge_index_struc.size(1), device=edge_weights_struc.device) * edge_weights_struc,
            torch.zeros(neg_edge_index_struc.size(1), device=edge_weights_struc.device)
        ], dim=0).to(x_struc[0].device)
        # Build latent edge representations
        edge_repr_struc = torch.cat([fused[all_edge_index_struc[0]], fused[all_edge_index_struc[1]]], dim=-1)
        struc_adj_pred = self.struc_adj_decoder(edge_repr_struc).squeeze()
        
        return {
            'model_out': fused,
            'pooled': pooled,
            'cls_logits': cls_logits,
            'sparse_loss': sparse_loss,
            'multiattention_information': multiattention_information,
            
            'recon_sem': sem_recon,
            'recon_struc': struc_recon[0],
            'original_sem': x_sem,
            'original_struc': x_struc[0],
            
            'sem_adj_pred': sem_adj_pred,
            'sem_adj_labels': edge_labels,
            'struc_adj_pred': struc_adj_pred,
            'struc_adj_labels': edge_labels_struc,
            
            'sem_mu': sem_mu,
            'sem_logvar': sem_logvar,
            'struc_mu': struc_mu,
            'struc_logvar': struc_logvar,
            
            'batch': sem_data.batch,
        }
    
    def inference(self, sem_data, struc_data):

        # Read the semantic graph inputs
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Apply gated fusion to semantic edge weights
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x[0], struc_data.edge_index, 1/torch.mean(struc_data.edge_attr[0], dim=1)
        batch_2 = struc_data.batch
        
        # Encode the semantic branch
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural branch
        struc_mu, struc_logvar = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu, struc_logvar)
        
        # Fuse the modalities
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)

        # Pool with attention and predict class logits
        pooled, multiattention_information, sparse_loss = self.attention_pooling(fused, batch_1, batch_2)
        cls_logits = self.ClassificationHead(pooled)
        
        return {
            'model_out': fused,
            'pooled': pooled,
            'cls_logits': cls_logits,
            'sparse_loss': sparse_loss,
            'batch': sem_data.batch,
            'cross_attention': cross_atten_information,
            'multiattention_information': multiattention_information,
        }


    def calculate_edge_loss(self, sem_jdp, sem_jdp_logits, struc_jdp, struc_jdp_logits):
        """
        Compute edge prediction loss from raw logits.
        
        Args:
        sem_jdp: Ground-truth semantic edge weights (Tensor, shape: [N]).
        sem_jdp_logits: Predicted semantic edge logits (Tensor, shape: [N]).
        struc_jdp: Ground-truth structural edge distances (Tensor, shape: [M]).
        struc_jdp_logits: Predicted structural edge logits (Tensor, shape: [M]).
        
        Returns:
        sem_loss: Semantic edge prediction loss.
        struc_loss: Structural edge prediction loss.
        """
        # 1. Create binary labels (1 for an edge, 0 otherwise)
        sem_labels = (sem_jdp > 0).float()  # Positive weights indicate edges
        struc_labels = (struc_jdp > 0).float()  # Positive distances indicate edges
        
        # 2. Assign sample weights
        # Semantic graph: higher weights give edges more importance
        sem_weights = torch.where(sem_jdp > 0, sem_jdp, torch.ones_like(sem_jdp))
        
        # Structural graph: use inverse distances to weight closer edges more heavily
        adjusted_dist = torch.where(struc_jdp > 0, struc_jdp, torch.ones_like(struc_jdp))
        struc_weights = torch.where(struc_jdp > 0, 1.0 / adjusted_dist, torch.ones_like(struc_jdp)) # Use a nonzero fallback to avoid division by zero
        # Normalize structural edge weights
        if struc_weights.max() > 0:
            struc_weights = struc_weights / struc_weights.max()
        
        # 3. Compute the weighted loss from logits
        sem_loss_unreduced = F.binary_cross_entropy_with_logits(sem_jdp_logits, sem_labels, reduction='none')
        sem_loss = (sem_weights * sem_loss_unreduced).mean()
        
        struc_loss_unreduced = F.binary_cross_entropy_with_logits(struc_jdp_logits, struc_labels, reduction='none')
        struc_loss = (struc_weights * struc_loss_unreduced).mean()
        
        return sem_loss, struc_loss
    
    def kl_divergence(self, mu, logvar):
        # Clamp log variance to prevent overflow when exponentiating
        logvar = torch.clamp(logvar, min=-10, max=10)  # Adjust these bounds if needed
        return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    def compute_loss(self, outputs):
        
        # Semantic feature reconstruction loss
        sem_recon_loss = self.MSELoss(outputs['recon_sem'], outputs['original_sem'])
        # Structural feature reconstruction loss
        struc_recon_loss = self.MSELoss(outputs['recon_struc'], outputs['original_struc'])
        
        # Weighted adjacency reconstruction loss for semantic and structural graphs
        sem_adj_loss, struc_adj_loss = self.calculate_edge_loss(outputs['sem_adj_labels'], outputs['sem_adj_pred'], 
                                                                outputs['struc_adj_labels'], outputs['struc_adj_pred'])
        
        # KL divergence loss
        sem_kl = self.kl_divergence(outputs['sem_mu'], outputs['sem_logvar'])
        struc_kl = self.kl_divergence(outputs['struc_mu'], outputs['struc_logvar'])
        
        # Weighted total loss
        feature_recon_loss = sem_recon_loss + struc_recon_loss
        adj_recon_loss = sem_adj_loss + struc_adj_loss
        kl_loss = sem_kl + struc_kl
        
        # Combine the loss terms
        loss = feature_recon_loss + adj_recon_loss + kl_loss
        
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


class VGAE2Cls_GAGVA_nr(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=512, struc_hidden_dim=256,
                 fused_dim=256, 
                 Cls_hidden_dim=64, Cls_output_dim=2,
                 sem_edge_type=3, heads=4, use_residual=True,
                 ):
        super().__init__()

        # Gated embeddings
        self.gate_emb = nn.Embedding(sem_edge_type, 1)
        self.content_emb = nn.Embedding(sem_edge_type, 1)

        # Dual-modality encoders (output means and log variances)
        self.sem_encoder = AutoencoderGAT_nr(
            in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_encoder = AutoencoderGAT_nr(
            in_dim=struc_in_dim, hidden_dim=struc_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        
        # Dynamic fusion module
        self.fusion = SimpleFusion(dim=fused_dim, fusion_method='concat', use_residual=use_residual)
        # self.fusion = BidirectionalCrossAttentionFusion(dim=fused_dim, use_residual=use_residual)

        # Attention pooling and classification head
        self.attention_pooling = SparseAttentionPooling(d_model=fused_dim, num_heads=heads, lambda_sparse=1)
        self.ClassificationHead = ClassificationHead(input_dim=fused_dim, hidden_dim=Cls_hidden_dim, output_dim=Cls_output_dim, dropout_rate=0.2)

        # Feature reconstruction decoders
        self.sem_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=sem_hidden_dim, 
            out_dim=sem_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=struc_hidden_dim, 
            out_dim=struc_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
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
        
    
    def reparameterize(self, mu, logvar):
        """Sample a latent vector using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def gate_content_adapter(self, edge_type):
        gate = torch.sigmoid(self.gate_emb(edge_type)).squeeze(-1)
        content = torch.sigmoid(self.content_emb(edge_type)).squeeze(-1)
        return gate, content


    def forward(self, sem_data, struc_data):
        
        # Read the semantic graph inputs
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Apply gated fusion to semantic edge weights
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x[0], struc_data.edge_index, 1/torch.mean(struc_data.edge_attr[0], dim=1)
        batch_2 = struc_data.batch
        
        # Encode the semantic branch
        z_sem = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        # Encode the structural branch
        z_struc = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        
        # Fuse the modalities
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)

        # Pool with attention and predict class logits
        pooled, multiattention_information, sparse_loss = self.attention_pooling(fused, batch_1, batch_2)
        cls_logits = self.ClassificationHead(pooled)
        
        # Reconstruct features
        sem_recon = self.sem_feature_decoder(fused, edge_index_sem, edge_weights_sem)
        struc_recon = self.struc_feature_decoder(fused, edge_index_struc, edge_weights_struc)
        
        # Reconstruct graph adjacency
        ## Reconstruct semantic graph adjacency
        pos_edge_index = edge_index_sem
        neg_edge_index = negative_sampling(edge_index=pos_edge_index, num_nodes=x_sem.size(0), num_neg_samples=pos_edge_index.size(1))
        all_edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=-1)
        edge_labels = torch.cat([
            torch.ones(pos_edge_index.size(1), device=edge_weights_sem.device) * edge_weights_sem,
            torch.zeros(neg_edge_index.size(1), device=edge_weights_sem.device)
        ], dim=0).to(x_sem.device)
        # Build latent edge representations
        edge_repr = torch.cat([fused[all_edge_index[0]], fused[all_edge_index[1]]], dim=-1)
        sem_adj_pred = self.sem_adj_decoder(edge_repr).squeeze()
        
        ## Reconstruct structural graph adjacency
        pos_edge_index_struc = edge_index_struc
        neg_edge_index_struc = negative_sampling(edge_index=pos_edge_index_struc, num_nodes=x_struc.size(0), num_neg_samples=pos_edge_index_struc.size(1))
        all_edge_index_struc = torch.cat([pos_edge_index_struc, neg_edge_index_struc], dim=-1)
        edge_labels_struc = torch.cat([
            torch.ones(pos_edge_index_struc.size(1), device=edge_weights_struc.device) * edge_weights_struc,
            torch.zeros(neg_edge_index_struc.size(1), device=edge_weights_struc.device)
        ], dim=0).to(x_struc[0].device)
        # Build latent edge representations
        edge_repr_struc = torch.cat([fused[all_edge_index_struc[0]], fused[all_edge_index_struc[1]]], dim=-1)
        struc_adj_pred = self.struc_adj_decoder(edge_repr_struc).squeeze()
        
        return {
            'model_out': fused,
            'pooled': pooled,
            'cls_logits': cls_logits,
            'sparse_loss': sparse_loss,
            'multiattention_information': multiattention_information,
            
            'recon_sem': sem_recon,
            'recon_struc': struc_recon[0],
            'original_sem': x_sem,
            'original_struc': x_struc[0],
            
            'sem_adj_pred': sem_adj_pred,
            'sem_adj_labels': edge_labels,
            'struc_adj_pred': struc_adj_pred,
            'struc_adj_labels': edge_labels_struc,
            
            'batch': sem_data.batch,
        }
    
    def inference(self, sem_data, struc_data):

        # Read the semantic graph inputs
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Apply gated fusion to semantic edge weights
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x[0], struc_data.edge_index, 1/torch.mean(struc_data.edge_attr[0], dim=1)
        batch_2 = struc_data.batch
        
        # Encode the semantic branch
        z_sem = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        # Encode the structural branch
        z_struc = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        
        # Fuse the modalities
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)

        # Pool with attention and predict class logits
        pooled, multiattention_information, sparse_loss = self.attention_pooling(fused, batch_1, batch_2)
        cls_logits = self.ClassificationHead(pooled)
        
        return {
            'model_out': fused,
            'pooled': pooled,
            'cls_logits': cls_logits,
            'sparse_loss': sparse_loss,
            'batch': sem_data.batch,
            'cross_attention': cross_atten_information,
            'multiattention_information': multiattention_information,
        }


    def calculate_edge_loss(self, sem_jdp, sem_jdp_logits, struc_jdp, struc_jdp_logits):
        """
        Compute edge prediction loss from raw logits.
        
        Args:
        sem_jdp: Ground-truth semantic edge weights (Tensor, shape: [N]).
        sem_jdp_logits: Predicted semantic edge logits (Tensor, shape: [N]).
        struc_jdp: Ground-truth structural edge distances (Tensor, shape: [M]).
        struc_jdp_logits: Predicted structural edge logits (Tensor, shape: [M]).
        
        Returns:
        sem_loss: Semantic edge prediction loss.
        struc_loss: Structural edge prediction loss.
        """
        # 1. Create binary labels (1 for an edge, 0 otherwise)
        sem_labels = (sem_jdp > 0).float()  # Positive weights indicate edges
        struc_labels = (struc_jdp > 0).float()  # Positive distances indicate edges
        
        # 2. Assign sample weights
        # Semantic graph: higher weights give edges more importance
        sem_weights = torch.where(sem_jdp > 0, sem_jdp, torch.ones_like(sem_jdp))
        
        # Structural graph: use inverse distances to weight closer edges more heavily
        adjusted_dist = torch.where(struc_jdp > 0, struc_jdp, torch.ones_like(struc_jdp))
        struc_weights = torch.where(struc_jdp > 0, 1.0 / adjusted_dist, torch.ones_like(struc_jdp)) # Use a nonzero fallback to avoid division by zero
        # Normalize structural edge weights
        if struc_weights.max() > 0:
            struc_weights = struc_weights / struc_weights.max()
        
        # 3. Compute the weighted loss from logits
        sem_loss_unreduced = F.binary_cross_entropy_with_logits(sem_jdp_logits, sem_labels, reduction='none')
        sem_loss = (sem_weights * sem_loss_unreduced).mean()
        
        struc_loss_unreduced = F.binary_cross_entropy_with_logits(struc_jdp_logits, struc_labels, reduction='none')
        struc_loss = (struc_weights * struc_loss_unreduced).mean()
        
        return sem_loss, struc_loss
    
    def kl_divergence(self, mu, logvar):
        # Clamp log variance to prevent overflow when exponentiating
        logvar = torch.clamp(logvar, min=-10, max=10)  # Adjust these bounds if needed
        return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    def compute_loss(self, outputs):
        
        # Semantic feature reconstruction loss
        sem_recon_loss = self.MSELoss(outputs['recon_sem'], outputs['original_sem'])
        # Structural feature reconstruction loss
        struc_recon_loss = self.MSELoss(outputs['recon_struc'], outputs['original_struc'])
        
        # Weighted adjacency reconstruction loss for semantic and structural graphs
        sem_adj_loss, struc_adj_loss = self.calculate_edge_loss(outputs['sem_adj_labels'], outputs['sem_adj_pred'], 
                                                                outputs['struc_adj_labels'], outputs['struc_adj_pred'])
        
        
        # Weighted total loss
        feature_recon_loss = sem_recon_loss + struc_recon_loss
        adj_recon_loss = sem_adj_loss + struc_adj_loss
        
        # Combine the loss terms
        loss = feature_recon_loss + adj_recon_loss
        
        return {
            'total_loss': loss,
            'feature_recon_loss': feature_recon_loss,
            'adj_recon_loss': adj_recon_loss,
            'sem_recon_loss': sem_recon_loss,
            'struc_recon_loss': struc_recon_loss,
            'sem_adj_loss': sem_adj_loss,
            'struc_adj_loss': struc_adj_loss,
        }

class VGAE2Cls_GAGVA_na(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=512, struc_hidden_dim=256,
                 fused_dim=256, 
                 Cls_hidden_dim=64, Cls_output_dim=2,
                 sem_edge_type=3, heads=4, use_residual=True,
                 ):
        super().__init__()

        # Gated embeddings
        self.gate_emb = nn.Embedding(sem_edge_type, 1)
        self.content_emb = nn.Embedding(sem_edge_type, 1)

        # Dual-modality encoders (output means and log variances)
        self.sem_encoder = AutoencoderGAT(
            in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_encoder = AutoencoderGAT(
            in_dim=struc_in_dim, hidden_dim=struc_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        
        # Dynamic fusion module
        self.fusion = SimpleFusion(dim=fused_dim, fusion_method='concat', use_residual=use_residual)
        # self.fusion = BidirectionalCrossAttentionFusion(dim=fused_dim, use_residual=use_residual)

        # Attention pooling and classification head
        # self.attention_pooling = SparseAttentionPooling(d_model=fused_dim, num_heads=heads, lambda_sparse=1)
        self.ClassificationHead = ClassificationHead(input_dim=fused_dim, hidden_dim=Cls_hidden_dim, output_dim=Cls_output_dim, dropout_rate=0.2)

        # Feature reconstruction decoders
        self.sem_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=sem_hidden_dim, 
            out_dim=sem_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=struc_hidden_dim, 
            out_dim=struc_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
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
        
    def reparameterize(self, mu, logvar):
        """Sample a latent vector using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def gate_content_adapter(self, edge_type):
        gate = torch.sigmoid(self.gate_emb(edge_type)).squeeze(-1)
        content = torch.sigmoid(self.content_emb(edge_type)).squeeze(-1)
        return gate, content

    def forward(self, sem_data, struc_data):
        
        # Read the semantic graph inputs
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Apply gated fusion to semantic edge weights
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x[0], struc_data.edge_index, 1/torch.mean(struc_data.edge_attr[0], dim=1)
        batch_2 = struc_data.batch
        
        # Encode the semantic branch
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural branch
        struc_mu, struc_logvar = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu, struc_logvar)
        
        # Fuse the modalities
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)

        # Pool with attention and predict class logits
        # pooled, multiattention_information, sparse_loss = self.attention_pooling(fused, batch_1, batch_2)
        # Mean-pool nodes by graph using the batch indices
        pooled = global_mean_pool(fused, batch_1)  # (B, D)
        cls_logits = self.ClassificationHead(pooled)
        
        # Reconstruct features
        sem_recon = self.sem_feature_decoder(fused, edge_index_sem, edge_weights_sem)
        struc_recon = self.struc_feature_decoder(fused, edge_index_struc, edge_weights_struc)
        
        # Reconstruct graph adjacency
        ## Reconstruct semantic graph adjacency
        pos_edge_index = edge_index_sem
        neg_edge_index = negative_sampling(edge_index=pos_edge_index, num_nodes=x_sem.size(0), num_neg_samples=pos_edge_index.size(1))
        all_edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=-1)
        edge_labels = torch.cat([
            torch.ones(pos_edge_index.size(1), device=edge_weights_sem.device) * edge_weights_sem,
            torch.zeros(neg_edge_index.size(1), device=edge_weights_sem.device)
        ], dim=0).to(x_sem.device)
        # Build latent edge representations
        edge_repr = torch.cat([fused[all_edge_index[0]], fused[all_edge_index[1]]], dim=-1)
        sem_adj_pred = self.sem_adj_decoder(edge_repr).squeeze()
        
        ## Reconstruct structural graph adjacency
        pos_edge_index_struc = edge_index_struc
        neg_edge_index_struc = negative_sampling(edge_index=pos_edge_index_struc, num_nodes=x_struc.size(0), num_neg_samples=pos_edge_index_struc.size(1))
        all_edge_index_struc = torch.cat([pos_edge_index_struc, neg_edge_index_struc], dim=-1)
        edge_labels_struc = torch.cat([
            torch.ones(pos_edge_index_struc.size(1), device=edge_weights_struc.device) * edge_weights_struc,
            torch.zeros(neg_edge_index_struc.size(1), device=edge_weights_struc.device)
        ], dim=0).to(x_struc[0].device)
        # Build latent edge representations
        edge_repr_struc = torch.cat([fused[all_edge_index_struc[0]], fused[all_edge_index_struc[1]]], dim=-1)
        struc_adj_pred = self.struc_adj_decoder(edge_repr_struc).squeeze()
        
        return {
            'model_out': fused,
            'pooled': pooled,
            'cls_logits': cls_logits,
            
            'recon_sem': sem_recon,
            'recon_struc': struc_recon[0],
            'original_sem': x_sem,
            'original_struc': x_struc[0],
            
            'sem_adj_pred': sem_adj_pred,
            'sem_adj_labels': edge_labels,
            'struc_adj_pred': struc_adj_pred,
            'struc_adj_labels': edge_labels_struc,
            
            'sem_mu': sem_mu,
            'sem_logvar': sem_logvar,
            'struc_mu': struc_mu,
            'struc_logvar': struc_logvar,
            
            'batch': sem_data.batch,
        }
    
    def inference(self, sem_data, struc_data):

        # Read the semantic graph inputs
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Apply gated fusion to semantic edge weights
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x[0], struc_data.edge_index, 1/torch.mean(struc_data.edge_attr[0], dim=1)
        batch_2 = struc_data.batch
        
        # Encode the semantic branch
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural branch
        struc_mu, struc_logvar = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu, struc_logvar)
        
        # Fuse the modalities
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)

        # Pool with attention and predict class logits
        # pooled, multiattention_information, sparse_loss = self.attention_pooling(fused, batch_1, batch_2)
        # Mean-pool nodes by graph using the batch indices
        pooled = global_mean_pool(fused, batch_1)  # (B, D
        cls_logits = self.ClassificationHead(pooled)
        
        return {
            'model_out': fused,
            'pooled': pooled,
            'cls_logits': cls_logits,
            'batch': sem_data.batch,
            'cross_attention': cross_atten_information,
        }

    def calculate_edge_loss(self, sem_jdp, sem_jdp_logits, struc_jdp, struc_jdp_logits):
        """
        Compute edge prediction loss from raw logits.
        
        Args:
        sem_jdp: Ground-truth semantic edge weights (Tensor, shape: [N]).
        sem_jdp_logits: Predicted semantic edge logits (Tensor, shape: [N]).
        struc_jdp: Ground-truth structural edge distances (Tensor, shape: [M]).
        struc_jdp_logits: Predicted structural edge logits (Tensor, shape: [M]).
        
        Returns:
        sem_loss: Semantic edge prediction loss.
        struc_loss: Structural edge prediction loss.
        """
        # 1. Create binary labels (1 for an edge, 0 otherwise)
        sem_labels = (sem_jdp > 0).float()  # Positive weights indicate edges
        struc_labels = (struc_jdp > 0).float()  # Positive distances indicate edges
        
        # 2. Assign sample weights
        # Semantic graph: higher weights give edges more importance
        sem_weights = torch.where(sem_jdp > 0, sem_jdp, torch.ones_like(sem_jdp))
        
        # Structural graph: use inverse distances to weight closer edges more heavily
        adjusted_dist = torch.where(struc_jdp > 0, struc_jdp, torch.ones_like(struc_jdp))
        struc_weights = torch.where(struc_jdp > 0, 1.0 / adjusted_dist, torch.ones_like(struc_jdp)) # Use a nonzero fallback to avoid division by zero
        # Normalize structural edge weights
        if struc_weights.max() > 0:
            struc_weights = struc_weights / struc_weights.max()
        
        # 3. Compute the weighted loss from logits
        sem_loss_unreduced = F.binary_cross_entropy_with_logits(sem_jdp_logits, sem_labels, reduction='none')
        sem_loss = (sem_weights * sem_loss_unreduced).mean()
        
        struc_loss_unreduced = F.binary_cross_entropy_with_logits(struc_jdp_logits, struc_labels, reduction='none')
        struc_loss = (struc_weights * struc_loss_unreduced).mean()
        
        return sem_loss, struc_loss
    
    def kl_divergence(self, mu, logvar):
        # Clamp log variance to prevent overflow when exponentiating
        logvar = torch.clamp(logvar, min=-10, max=10)  # Adjust these bounds if needed
        return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    def compute_loss(self, outputs):
        
        # Semantic feature reconstruction loss
        sem_recon_loss = self.MSELoss(outputs['recon_sem'], outputs['original_sem'])
        # Structural feature reconstruction loss
        struc_recon_loss = self.MSELoss(outputs['recon_struc'], outputs['original_struc'])
        
        # Weighted adjacency reconstruction loss for semantic and structural graphs
        sem_adj_loss, struc_adj_loss = self.calculate_edge_loss(outputs['sem_adj_labels'], outputs['sem_adj_pred'], 
                                                                outputs['struc_adj_labels'], outputs['struc_adj_pred'])
        
        # KL divergence loss
        sem_kl = self.kl_divergence(outputs['sem_mu'], outputs['sem_logvar'])
        struc_kl = self.kl_divergence(outputs['struc_mu'], outputs['struc_logvar'])
        
        # Weighted total loss
        feature_recon_loss = sem_recon_loss + struc_recon_loss
        adj_recon_loss = sem_adj_loss + struc_adj_loss
        kl_loss = sem_kl + struc_kl
        
        # Combine the loss terms
        loss = feature_recon_loss + adj_recon_loss + kl_loss
        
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

class VGAE2Cls_GAGVA_nrec(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=512, struc_hidden_dim=256,
                 fused_dim=256, 
                 Cls_hidden_dim=64, Cls_output_dim=2,
                 sem_edge_type=3, heads=4, use_residual=True,
                 ):
        super().__init__()

        # Gated embeddings
        self.gate_emb = nn.Embedding(sem_edge_type, 1)
        self.content_emb = nn.Embedding(sem_edge_type, 1)

        # Dual-modality encoders (output means and log variances)
        self.sem_encoder = AutoencoderGAT(
            in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_encoder = AutoencoderGAT(
            in_dim=struc_in_dim, hidden_dim=struc_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        
        # Dynamic fusion module
        self.fusion = SimpleFusion(dim=fused_dim, fusion_method='concat', use_residual=use_residual)
        # self.fusion = BidirectionalCrossAttentionFusion(dim=fused_dim, use_residual=use_residual)

        # Attention pooling and classification head
        self.attention_pooling = SparseAttentionPooling(d_model=fused_dim, num_heads=heads, lambda_sparse=1)
        self.ClassificationHead = ClassificationHead(input_dim=fused_dim, hidden_dim=Cls_hidden_dim, output_dim=Cls_output_dim, dropout_rate=0.2)
        
        # Loss functions
        self.MSELoss = nn.MSELoss(reduction="mean")
        
    
    def reparameterize(self, mu, logvar):
        """Sample a latent vector using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def gate_content_adapter(self, edge_type):
        gate = torch.sigmoid(self.gate_emb(edge_type)).squeeze(-1)
        content = torch.sigmoid(self.content_emb(edge_type)).squeeze(-1)
        return gate, content


    def forward(self, sem_data, struc_data):
        
        # Read the semantic graph inputs
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Apply gated fusion to semantic edge weights
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x[0], struc_data.edge_index, 1/torch.mean(struc_data.edge_attr[0], dim=1)
        batch_2 = struc_data.batch
        
        # Encode the semantic branch
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural branch
        struc_mu, struc_logvar = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu, struc_logvar)
        
        # Fuse the modalities
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)

        # Pool with attention and predict class logits
        pooled, multiattention_information, sparse_loss = self.attention_pooling(fused, batch_1, batch_2)
        cls_logits = self.ClassificationHead(pooled)
        
        return {
            'model_out': fused,
            'pooled': pooled,
            'cls_logits': cls_logits,
            'sparse_loss': sparse_loss,
            'multiattention_information': multiattention_information,
            
            'sem_mu': sem_mu,
            'sem_logvar': sem_logvar,
            'struc_mu': struc_mu,
            'struc_logvar': struc_logvar,
            
            'batch': sem_data.batch,
        }
    
    def inference(self, sem_data, struc_data):

        # Read the semantic graph inputs
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Apply gated fusion to semantic edge weights
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x[0], struc_data.edge_index, 1/torch.mean(struc_data.edge_attr[0], dim=1)
        batch_2 = struc_data.batch
        
        # Encode the semantic branch
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural branch
        struc_mu, struc_logvar = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu, struc_logvar)
        
        # Fuse the modalities
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)

        # Pool with attention and predict class logits
        pooled, multiattention_information, sparse_loss = self.attention_pooling(fused, batch_1, batch_2)
        cls_logits = self.ClassificationHead(pooled)
        
        return {
            'model_out': fused,
            'pooled': pooled,
            'cls_logits': cls_logits,
            'sparse_loss': sparse_loss,
            'batch': sem_data.batch,
            'cross_attention': cross_atten_information,
            'multiattention_information': multiattention_information,
        }


    # def calculate_edge_loss(self, sem_jdp, sem_jdp_logits, struc_jdp, struc_jdp_logits):
    #     """
    #     Compute edge prediction loss from raw logits.
        
    #     Args:
    #     sem_jdp: Ground-truth semantic edge weights (Tensor, shape: [N]).
    #     sem_jdp_logits: Predicted semantic edge logits (Tensor, shape: [N]).
    #     struc_jdp: Ground-truth structural edge distances (Tensor, shape: [M]).
    #     struc_jdp_logits: Predicted structural edge logits (Tensor, shape: [M]).
        
    #     Returns:
    #     sem_loss: Semantic edge prediction loss.
    #     struc_loss: Structural edge prediction loss.
    #     """
    #     # 1. Create binary labels (1 for an edge, 0 otherwise)
    #     sem_labels = (sem_jdp > 0).float()  # Positive weights indicate edges
    #     struc_labels = (struc_jdp > 0).float()  # Positive distances indicate edges
        
    #     # 2. Assign sample weights
    #     # Semantic graph: higher weights give edges more importance
    #     sem_weights = torch.where(sem_jdp > 0, sem_jdp, torch.ones_like(sem_jdp))
        
    #     # Structural graph: use inverse distances to weight closer edges more heavily
    #     adjusted_dist = torch.where(struc_jdp > 0, struc_jdp, torch.ones_like(struc_jdp))
    #     struc_weights = torch.where(struc_jdp > 0, 1.0 / adjusted_dist, torch.ones_like(struc_jdp)) # Use a nonzero fallback to avoid division by zero
    #     # Normalize structural edge weights
    #     if struc_weights.max() > 0:
    #         struc_weights = struc_weights / struc_weights.max()
        
    #     # 3. Compute the weighted loss from logits
    #     sem_loss_unreduced = F.binary_cross_entropy_with_logits(sem_jdp_logits, sem_labels, reduction='none')
    #     sem_loss = (sem_weights * sem_loss_unreduced).mean()
        
    #     struc_loss_unreduced = F.binary_cross_entropy_with_logits(struc_jdp_logits, struc_labels, reduction='none')
    #     struc_loss = (struc_weights * struc_loss_unreduced).mean()
        
    #     return sem_loss, struc_loss
    
    def kl_divergence(self, mu, logvar):
        # Clamp log variance to prevent overflow when exponentiating
        logvar = torch.clamp(logvar, min=-10, max=10)  # Adjust these bounds if needed
        return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    def compute_loss(self, outputs):
        
        # Semantic feature reconstruction loss
        # sem_recon_loss = self.MSELoss(outputs['recon_sem'], outputs['original_sem'])
        # Structural feature reconstruction loss
        # struc_recon_loss = self.MSELoss(outputs['recon_struc'], outputs['original_struc'])
        
        # Weighted adjacency reconstruction loss for semantic and structural graphs
        # sem_adj_loss, struc_adj_loss = self.calculate_edge_loss(outputs['sem_adj_labels'], outputs['sem_adj_pred'], 
        #                                                         outputs['struc_adj_labels'], outputs['struc_adj_pred'])
        
        # KL divergence loss
        sem_kl = self.kl_divergence(outputs['sem_mu'], outputs['sem_logvar'])
        struc_kl = self.kl_divergence(outputs['struc_mu'], outputs['struc_logvar'])
        
        # Weighted total loss
        # feature_recon_loss = sem_recon_loss + struc_recon_loss
        # adj_recon_loss = sem_adj_loss + struc_adj_loss
        kl_loss = sem_kl + struc_kl
        
        # Combine the loss terms
        # loss = feature_recon_loss + adj_recon_loss + kl_loss
        
        return {
            # 'total_loss': loss,
            # 'feature_recon_loss': feature_recon_loss,
            # 'adj_recon_loss': adj_recon_loss,
            'kl_loss': kl_loss,
            # 'sem_recon_loss': sem_recon_loss,
            # 'struc_recon_loss': struc_recon_loss,
            # 'sem_adj_loss': sem_adj_loss,
            # 'struc_adj_loss': struc_adj_loss,
            'sem_kl_loss': sem_kl,
            'struc_kl_loss': struc_kl
        }

class VGAE2Cls_GAGVA_ndawl(nn.Module):
    def __init__(self, 
                 sem_in_dim=1280, sem_hidden_dim=512,
                 struc_in_dim=512, struc_hidden_dim=256,
                 fused_dim=256, 
                 Cls_hidden_dim=64, Cls_output_dim=2,
                 sem_edge_type=3, heads=4, use_residual=True,
                 ):
        super().__init__()

        # Gated embeddings
        self.gate_emb = nn.Embedding(sem_edge_type, 1)
        self.content_emb = nn.Embedding(sem_edge_type, 1)

        # Dual-modality encoders (output means and log variances)
        self.sem_encoder = AutoencoderGAT(
            in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_encoder = AutoencoderGAT(
            in_dim=struc_in_dim, hidden_dim=struc_hidden_dim, 
            out_dim=fused_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        
        # Dynamic fusion module
        self.fusion = SimpleFusion(dim=fused_dim, fusion_method='concat', use_residual=use_residual)
        # self.fusion = BidirectionalCrossAttentionFusion(dim=fused_dim, use_residual=use_residual)

        # Attention pooling and classification head
        self.attention_pooling = SparseAttentionPooling(d_model=fused_dim, num_heads=heads, lambda_sparse=1)
        self.ClassificationHead = ClassificationHead(input_dim=fused_dim, hidden_dim=Cls_hidden_dim, output_dim=Cls_output_dim, dropout_rate=0.2)

        # Feature reconstruction decoders
        self.sem_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=sem_hidden_dim, 
            out_dim=sem_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
        )
        self.struc_feature_decoder = AutodecoderGAT(
            in_dim=fused_dim, hidden_dim=struc_hidden_dim, 
            out_dim=struc_in_dim, 
            heads=heads, dropout=0.3, 
            use_residual=use_residual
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
        
    
    def reparameterize(self, mu, logvar):
        """Sample a latent vector using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def gate_content_adapter(self, edge_type):
        gate = torch.sigmoid(self.gate_emb(edge_type)).squeeze(-1)
        content = torch.sigmoid(self.content_emb(edge_type)).squeeze(-1)
        return gate, content


    def forward(self, sem_data, struc_data):
        
        # Read the semantic graph inputs
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Apply gated fusion to semantic edge weights
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x[0], struc_data.edge_index, 1/torch.mean(struc_data.edge_attr[0], dim=1)
        batch_2 = struc_data.batch
        
        # Encode the semantic branch
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural branch
        struc_mu, struc_logvar = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu, struc_logvar)
        
        # Fuse the modalities
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)

        # Pool with attention and predict class logits
        pooled, multiattention_information, sparse_loss = self.attention_pooling(fused, batch_1, batch_2)
        cls_logits = self.ClassificationHead(pooled)
        
        # Reconstruct features
        sem_recon = self.sem_feature_decoder(fused, edge_index_sem, edge_weights_sem)
        struc_recon = self.struc_feature_decoder(fused, edge_index_struc, edge_weights_struc)
        
        # Reconstruct graph adjacency
        ## Reconstruct semantic graph adjacency
        pos_edge_index = edge_index_sem
        neg_edge_index = negative_sampling(edge_index=pos_edge_index, num_nodes=x_sem.size(0), num_neg_samples=pos_edge_index.size(1))
        all_edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=-1)
        edge_labels = torch.cat([
            torch.ones(pos_edge_index.size(1), device=edge_weights_sem.device) * edge_weights_sem,
            torch.zeros(neg_edge_index.size(1), device=edge_weights_sem.device)
        ], dim=0).to(x_sem.device)
        # Build latent edge representations
        edge_repr = torch.cat([fused[all_edge_index[0]], fused[all_edge_index[1]]], dim=-1)
        sem_adj_pred = self.sem_adj_decoder(edge_repr).squeeze()
        
        ## Reconstruct structural graph adjacency
        pos_edge_index_struc = edge_index_struc
        neg_edge_index_struc = negative_sampling(edge_index=pos_edge_index_struc, num_nodes=x_struc.size(0), num_neg_samples=pos_edge_index_struc.size(1))
        all_edge_index_struc = torch.cat([pos_edge_index_struc, neg_edge_index_struc], dim=-1)
        edge_labels_struc = torch.cat([
            torch.ones(pos_edge_index_struc.size(1), device=edge_weights_struc.device) * edge_weights_struc,
            torch.zeros(neg_edge_index_struc.size(1), device=edge_weights_struc.device)
        ], dim=0).to(x_struc[0].device)
        # Build latent edge representations
        edge_repr_struc = torch.cat([fused[all_edge_index_struc[0]], fused[all_edge_index_struc[1]]], dim=-1)
        struc_adj_pred = self.struc_adj_decoder(edge_repr_struc).squeeze()
        
        return {
            'model_out': fused,
            'pooled': pooled,
            'cls_logits': cls_logits,
            'sparse_loss': sparse_loss,
            'multiattention_information': multiattention_information,
            
            'recon_sem': sem_recon,
            'recon_struc': struc_recon[0],
            'original_sem': x_sem,
            'original_struc': x_struc[0],
            
            'sem_adj_pred': sem_adj_pred,
            'sem_adj_labels': edge_labels,
            'struc_adj_pred': struc_adj_pred,
            'struc_adj_labels': edge_labels_struc,
            
            'sem_mu': sem_mu,
            'sem_logvar': sem_logvar,
            'struc_mu': struc_mu,
            'struc_logvar': struc_logvar,
            
            'batch': sem_data.batch,
        }
    
    def inference(self, sem_data, struc_data):

        # Read the semantic graph inputs
        x_sem, edge_index_sem, edge_weights_sem, edge_type_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr, sem_data.edge_type
        batch_1 = sem_data.batch
        # Apply gated fusion to semantic edge weights
        gate, content = self.gate_content_adapter(edge_type_sem)
        edge_weights_sem = gate * edge_weights_sem + (1 - gate) * content
        # Read the structural graph inputs
        x_struc, edge_index_struc, edge_weights_struc = struc_data.x[0], struc_data.edge_index, 1/torch.mean(struc_data.edge_attr[0], dim=1)
        batch_2 = struc_data.batch
        
        # Encode the semantic branch
        sem_mu, sem_logvar = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
        z_sem = self.reparameterize(sem_mu, sem_logvar)
        # Encode the structural branch
        struc_mu, struc_logvar = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        z_struc = self.reparameterize(struc_mu, struc_logvar)
        
        # Fuse the modalities
        fused, cross_atten_information = self.fusion(z_sem, z_struc, batch_1, batch_2)

        # Pool with attention and predict class logits
        pooled, multiattention_information, sparse_loss = self.attention_pooling(fused, batch_1, batch_2)
        cls_logits = self.ClassificationHead(pooled)
        
        return {
            'model_out': fused,
            'pooled': pooled,
            'cls_logits': cls_logits,
            'sparse_loss': sparse_loss,
            'batch': sem_data.batch,
            'cross_attention': cross_atten_information,
            'multiattention_information': multiattention_information,
        }


    def calculate_edge_loss(self, sem_jdp, sem_jdp_logits, struc_jdp, struc_jdp_logits):
        """
        Compute edge prediction loss from raw logits.
        
        Args:
        sem_jdp: Ground-truth semantic edge weights (Tensor, shape: [N]).
        sem_jdp_logits: Predicted semantic edge logits (Tensor, shape: [N]).
        struc_jdp: Ground-truth structural edge distances (Tensor, shape: [M]).
        struc_jdp_logits: Predicted structural edge logits (Tensor, shape: [M]).
        
        Returns:
        sem_loss: Semantic edge prediction loss.
        struc_loss: Structural edge prediction loss.
        """
        # 1. Create binary labels (1 for an edge, 0 otherwise)
        sem_labels = (sem_jdp > 0).float()  # Positive weights indicate edges
        struc_labels = (struc_jdp > 0).float()  # Positive distances indicate edges
        
        # 2. Assign sample weights
        # Semantic graph: higher weights give edges more importance
        sem_weights = torch.where(sem_jdp > 0, sem_jdp, torch.ones_like(sem_jdp))
        
        # Structural graph: use inverse distances to weight closer edges more heavily
        adjusted_dist = torch.where(struc_jdp > 0, struc_jdp, torch.ones_like(struc_jdp))
        struc_weights = torch.where(struc_jdp > 0, 1.0 / adjusted_dist, torch.ones_like(struc_jdp)) # Use a nonzero fallback to avoid division by zero
        # Normalize structural edge weights
        if struc_weights.max() > 0:
            struc_weights = struc_weights / struc_weights.max()
        
        # 3. Compute the weighted loss from logits
        sem_loss_unreduced = F.binary_cross_entropy_with_logits(sem_jdp_logits, sem_labels, reduction='none')
        sem_loss = (sem_weights * sem_loss_unreduced).mean()
        
        struc_loss_unreduced = F.binary_cross_entropy_with_logits(struc_jdp_logits, struc_labels, reduction='none')
        struc_loss = (struc_weights * struc_loss_unreduced).mean()
        
        return sem_loss, struc_loss
    
    def kl_divergence(self, mu, logvar):
        # Clamp log variance to prevent overflow when exponentiating
        logvar = torch.clamp(logvar, min=-10, max=10)  # Adjust these bounds if needed
        return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    def compute_loss(self, outputs):
        
        # Semantic feature reconstruction loss
        sem_recon_loss = self.MSELoss(outputs['recon_sem'], outputs['original_sem'])
        # Structural feature reconstruction loss
        struc_recon_loss = self.MSELoss(outputs['recon_struc'], outputs['original_struc'])
        
        # Weighted adjacency reconstruction loss for semantic and structural graphs
        sem_adj_loss, struc_adj_loss = self.calculate_edge_loss(outputs['sem_adj_labels'], outputs['sem_adj_pred'], 
                                                                outputs['struc_adj_labels'], outputs['struc_adj_pred'])
        
        # KL divergence loss
        sem_kl = self.kl_divergence(outputs['sem_mu'], outputs['sem_logvar'])
        struc_kl = self.kl_divergence(outputs['struc_mu'], outputs['struc_logvar'])
        
        # Weighted total loss
        feature_recon_loss = sem_recon_loss + struc_recon_loss
        adj_recon_loss = sem_adj_loss + struc_adj_loss
        kl_loss = sem_kl + struc_kl
        
        # Combine the loss terms
        loss = feature_recon_loss + adj_recon_loss + kl_loss
        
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


def create_VGAE2Cls_model_D(model_type, model_config):
    """
    Instantiate the requested model with the given configuration.
    
    Args:
        model_type (str): Name of a supported model variant.
        model_config (dict): Model configuration parameters.
        
    Returns:
        model: The instantiated model.
    """
    if model_type == "VGAE2Cls_GAGVA_nr":
        model_class = VGAE2Cls_GAGVA_nr
    elif model_type == "VGAE2Cls_GAGVA_na":
        model_class = VGAE2Cls_GAGVA_na
    elif model_type == "VGAE2Cls_GAGVA_nrec":
        model_class = VGAE2Cls_GAGVA_nrec
    elif model_type == "VGAE2Cls_GAGVA_ndawl":
        model_class = VGAE2Cls_GAGVA_ndawl
    elif model_type == "VGAE2Cls_GAGVA_nkl":
        model_class = VGAE2Cls_GAGVA
    # elif model_type == "VGAE2Cls_GVA":
    #     model_class = VGAE2Cls_GVA
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Pass the required configuration entries as keyword arguments
    return model_class(
        sem_in_dim=model_config["sem_in_dim"],
        sem_hidden_dim=model_config["sem_hidden_dim"],
        struc_in_dim=model_config["struc_in_dim"],
        fused_dim=model_config["fused_dim"],
        Cls_hidden_dim=model_config["Cls_hidden_dim"],
        Cls_output_dim=model_config["Cls_output_dim"]
    )
