# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from ..modules import TwoLayerGAT, ThreeLayerGVP
# from ..modules import SimpleFusion, MoEFusion
# from ..modules import SparseAttentionPooling
# from ..modules import MappingLayer
# from ..modules import ClassificationHead, EnsembleClassificationHead



# class GAGV2_NoCA_UMA_Cls(nn.Module):
#     def __init__(self, 
#                  sem_in_dim = 1280, sem_hidden_dim = 512,
#                  struc_in_dim = 10, struc_hidden1_dim = 64, struc_hidden2_dim = 128,
#                  fused_dim = 256, hidden_dim = 64, output_dim = 11, 
#                  heads = 4, use_residual=True
#                  ):
#         super().__init__()
        
#         # Dual-modality encoders
#         self.sem_encoder = TwoLayerGAT(in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, out_dim=fused_dim, heads=heads, dropout=0.3)
#         self.struc_encoder = ThreeLayerGVP(in_dim=struc_in_dim, hidden1_dim=struc_hidden1_dim, hidden2_dim=struc_hidden2_dim, out_dim=fused_dim, use_residual=use_residual)
        
#         # Dynamic fusion module
#         self.fusion = SimpleFusion(dim = fused_dim, use_residual=use_residual)

#         # Pooling layer
#         self.AttentionPooling = SparseAttentionPooling(fused_dim, heads)
        
#         # Output mapping
#         self.classifer = ClassificationHead(input_dim=fused_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout_rate=0.2)
        
#         # Cross-modal contrastive loss
#         self.CrossEntropyLoss = nn.CrossEntropyLoss()

#     def forward(self, sem_data, struc_data):

#         x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
#         x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
#         batch_1 = sem_data.batch  # Get the graph ID for each node.
#         batch_2 = struc_data.batch
        
#         # Encode the semantic modality.
#         h_sem = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
#         # Encode the structural modality.
#         h_struc = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        
#         # Fuse the two modalities.
#         fused, cross_atten_information = self.fusion(h_sem, h_struc[0], batch_1, batch_2)
#         # Pool node embeddings.
#         global_out, head_atten_information, sparse_loss = self.AttentionPooling(fused, batch_1, batch_2)  # global_out: [B, output_dim]
        
#         out = self.classifer(global_out)
        
#         return (out, (h_sem, h_struc[0], batch_1, batch_2), cross_atten_information, head_atten_information, sparse_loss)


#     def update_tau(self, tau, epoch, max_epoch, min_tau=0.1):
#         # Use a cosine schedule for the temperature.
#         tau = 0.5 * (1 + math.cos(math.pi * epoch / max_epoch))
#         return max(tau, min_tau)

#     def contrast_loss(self, z1, z2, epoch=None, max_epoch=None, tau=0.5):
#         # Update the temperature when epoch information is available.
#         if epoch is not None and max_epoch is not None:
#             tau = self.update_tau(tau, epoch, max_epoch)
        
#         # Normalize the features.
#         z1 = F.normalize(z1, dim=-1)
#         z2 = F.normalize(z2, dim=-1)
        
#         # Compute the pairwise similarity matrix.
#         sim_matrix = torch.mm(z1, z2.T) / tau  # [N, N]
        
#         # Mark only diagonal entries as positive pairs.
#         pos_mask = torch.eye(z1.size(0), device=z1.device)  # [N, N]
        
#         # Compute the InfoNCE terms using pos_mask.
#         numerator = torch.sum(pos_mask * sim_matrix, dim=1)          # [N] Similarity for each positive pair
#         denominator = torch.logsumexp(sim_matrix, dim=1)             # [N] Log-sum-exp over positive and negative pairs
        
#         # Average the per-node losses.
#         loss = (denominator - numerator).mean()
#         return loss



# class GAGV2_NoCA_UMA_MCls(nn.Module):
#     def __init__(self, 
#                  sem_in_dim = 1280, sem_hidden_dim = 512,
#                  struc_in_dim = 10, struc_hidden1_dim = 64, struc_hidden2_dim = 128,
#                  fused_dim = 256, hidden_dim = 64, output_dim = 11, 
#                  heads = 4, use_residual=True
#                  ):
#         super().__init__()
        
#         # Dual-modality encoders
#         self.sem_encoder = TwoLayerGAT(in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, out_dim=fused_dim, heads=heads, dropout=0.3)
#         self.struc_encoder = ThreeLayerGVP(in_dim=struc_in_dim, hidden1_dim=struc_hidden1_dim, hidden2_dim=struc_hidden2_dim, out_dim=fused_dim, use_residual=use_residual)
        
#         # Dynamic fusion module
#         self.fusion = SimpleFusion(dim = fused_dim, use_residual=use_residual)

#         # Pooling layer
#         self.AttentionPooling = SparseAttentionPooling(fused_dim, heads)
        
#         # Output mapping
#         self.classifer = EnsembleClassificationHead(input_dim=fused_dim, hidden_dim=hidden_dim, output_dim=output_dim, num_heads=3, dropout_rate=0.2)
        
#         # Cross-modal contrastive loss
#         self.CrossEntropyLoss = nn.CrossEntropyLoss()

#     def forward(self, sem_data, struc_data):

#         x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
#         x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
#         batch_1 = sem_data.batch  # Get the graph ID for each node.
#         batch_2 = struc_data.batch
        
#         # Encode the semantic modality.
#         h_sem = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
#         # Encode the structural modality.
#         h_struc = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        
#         # Fuse the two modalities.
#         fused, cross_atten_information = self.fusion(h_sem, h_struc[0], batch_1, batch_2)
#         # Pool node embeddings.
#         global_out, head_atten_information, sparse_loss = self.AttentionPooling(fused, batch_1, batch_2)  # global_out: [B, output_dim]
        
#         out = self.classifer(global_out)
        
#         return (out, (h_sem, h_struc[0], batch_1, batch_2), cross_atten_information, head_atten_information, sparse_loss)


#     def update_tau(self, tau, epoch, max_epoch, min_tau=0.1):
#         # Use a cosine schedule for the temperature.
#         tau = 0.5 * (1 + math.cos(math.pi * epoch / max_epoch))
#         return max(tau, min_tau)

#     def contrast_loss(self, z1, z2, epoch=None, max_epoch=None, tau=0.5):
#         # Update the temperature when epoch information is available.
#         if epoch is not None and max_epoch is not None:
#             tau = self.update_tau(tau, epoch, max_epoch)
        
#         # Normalize the features.
#         z1 = F.normalize(z1, dim=-1)
#         z2 = F.normalize(z2, dim=-1)
        
#         # Compute the pairwise similarity matrix.
#         sim_matrix = torch.mm(z1, z2.T) / tau  # [N, N]
        
#         # Mark only diagonal entries as positive pairs.
#         pos_mask = torch.eye(z1.size(0), device=z1.device)  # [N, N]
        
#         # Compute the InfoNCE terms using pos_mask.
#         numerator = torch.sum(pos_mask * sim_matrix, dim=1)          # [N] Similarity for each positive pair
#         denominator = torch.logsumexp(sim_matrix, dim=1)             # [N] Log-sum-exp over positive and negative pairs
        
#         # Average the per-node losses.
#         loss = (denominator - numerator).mean()
#         return loss



# class GAGV2_NoCAMoE_UMA_Cls(nn.Module):
#     def __init__(self, 
#                  sem_in_dim = 1280, sem_hidden_dim = 512,
#                  struc_in_dim = 10, struc_hidden1_dim = 64, struc_hidden2_dim = 128,
#                  fused_dim = 256, hidden_dim = 64, output_dim = 11, 
#                  heads = 4, use_residual=True
#                  ):
#         super().__init__()
        
#         # Dual-modality encoders
#         self.sem_encoder = TwoLayerGAT(in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, out_dim=fused_dim, heads=heads, dropout=0.3)
#         self.struc_encoder = ThreeLayerGVP(in_dim=struc_in_dim, hidden1_dim=struc_hidden1_dim, hidden2_dim=struc_hidden2_dim, out_dim=fused_dim, use_residual=use_residual)
        
#         # Dynamic fusion module
#         self.fusion = MoEFusion(input_dim = fused_dim, num_experts=4, k=2, capacity_factor=1.2, noise_eps=0.1)

#         # Pooling layer
#         self.AttentionPooling = SparseAttentionPooling(fused_dim, heads)
        
#         # Output mapping
#         self.classifer = ClassificationHead(input_dim=fused_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout_rate=0.2)
        
#         # Cross-modal contrastive loss
#         self.CrossEntropyLoss = nn.CrossEntropyLoss()

#     def forward(self, sem_data, struc_data):

#         x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
#         x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
#         batch_1 = sem_data.batch  # Get the graph ID for each node.
#         batch_2 = struc_data.batch
        
#         # Encode the semantic modality.
#         h_sem = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
#         # Encode the structural modality.
#         h_struc = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        
#         # Fuse the two modalities.
#         fused, aux_loss = self.fusion(h_sem, h_struc[0])
#         # Pool node embeddings.
#         global_out, head_atten_information, sparse_loss = self.AttentionPooling(fused, batch_1, batch_2)  # global_out: [B, output_dim]
        
#         out = self.classifer(global_out)
        
#         return (out, (h_sem, h_struc[0], batch_1, batch_2), aux_loss, head_atten_information, sparse_loss)


#     def update_tau(self, tau, epoch, max_epoch, min_tau=0.1):
#         # Use a cosine schedule for the temperature.
#         tau = 0.5 * (1 + math.cos(math.pi * epoch / max_epoch))
#         return max(tau, min_tau)

#     def contrast_loss(self, z1, z2, epoch=None, max_epoch=None, tau=0.5):
#         # Update the temperature when epoch information is available.
#         if epoch is not None and max_epoch is not None:
#             tau = self.update_tau(tau, epoch, max_epoch)
        
#         # Normalize the features.
#         z1 = F.normalize(z1, dim=-1)
#         z2 = F.normalize(z2, dim=-1)
        
#         # Compute the pairwise similarity matrix.
#         sim_matrix = torch.mm(z1, z2.T) / tau  # [N, N]
        
#         # Mark only diagonal entries as positive pairs.
#         pos_mask = torch.eye(z1.size(0), device=z1.device)  # [N, N]
        
#         # Compute the InfoNCE terms using pos_mask.
#         numerator = torch.sum(pos_mask * sim_matrix, dim=1)          # [N] Similarity for each positive pair
#         denominator = torch.logsumexp(sim_matrix, dim=1)             # [N] Log-sum-exp over positive and negative pairs
        
#         # Average the per-node losses.
#         loss = (denominator - numerator).mean()
#         return loss



# class GAGV2_NoCAMoE_UMA_MCls(nn.Module):
#     def __init__(self, 
#                  sem_in_dim = 1280, sem_hidden_dim = 512,
#                  struc_in_dim = 10, struc_hidden1_dim = 64, struc_hidden2_dim = 128,
#                  fused_dim = 256, hidden_dim = 64, output_dim = 11, 
#                  heads = 4, use_residual=True
#                  ):
#         super().__init__()
        
#         # Dual-modality encoders
#         self.sem_encoder = TwoLayerGAT(in_dim=sem_in_dim, hidden_dim=sem_hidden_dim, out_dim=fused_dim, heads=heads, dropout=0.3)
#         self.struc_encoder = ThreeLayerGVP(in_dim=struc_in_dim, hidden1_dim=struc_hidden1_dim, hidden2_dim=struc_hidden2_dim, out_dim=fused_dim, use_residual=use_residual)
        
#         # Dynamic fusion module
#         self.fusion = MoEFusion(input_dim = fused_dim, num_experts=4, k=2, capacity_factor=1.2, noise_eps=0.1)

#         # Pooling layer
#         self.AttentionPooling = SparseAttentionPooling(fused_dim, heads)
        
#         # Output mapping
#         self.classifer = EnsembleClassificationHead(input_dim=fused_dim, hidden_dim=hidden_dim, output_dim=output_dim, num_heads=3, dropout_rate=0.2)
        
#         # Cross-modal contrastive loss
#         self.CrossEntropyLoss = nn.CrossEntropyLoss()

#     def forward(self, sem_data, struc_data):

#         x_sem, edge_index_sem, edge_weights_sem = sem_data.x, sem_data.edge_index, sem_data.edge_attr
#         x_struc, edge_index_struc, edge_weights_struc = struc_data.x, struc_data.edge_index, struc_data.edge_attr
#         batch_1 = sem_data.batch  # Get the graph ID for each node.
#         batch_2 = struc_data.batch
        
#         # Encode the semantic modality.
#         h_sem = self.sem_encoder(x_sem, edge_index_sem, edge_weights_sem)
#         # Encode the structural modality.
#         h_struc = self.struc_encoder(x_struc, edge_index_struc, edge_weights_struc)
        
#         # Fuse the two modalities.
#         fused, aux_loss = self.fusion(h_sem, h_struc[0])
#         # Pool node embeddings.
#         global_out, head_atten_information, sparse_loss = self.AttentionPooling(fused, batch_1, batch_2)  # global_out: [B, output_dim]
        
#         out = self.classifer(global_out)
        
#         return (out, (h_sem, h_struc[0], batch_1, batch_2), aux_loss, head_atten_information, sparse_loss)


#     def update_tau(self, tau, epoch, max_epoch, min_tau=0.1):
#         # Use a cosine schedule for the temperature.
#         tau = 0.5 * (1 + math.cos(math.pi * epoch / max_epoch))
#         return max(tau, min_tau)

#     def contrast_loss(self, z1, z2, epoch=None, max_epoch=None, tau=0.5):
#         # Update the temperature when epoch information is available.
#         if epoch is not None and max_epoch is not None:
#             tau = self.update_tau(tau, epoch, max_epoch)
        
#         # Normalize the features.
#         z1 = F.normalize(z1, dim=-1)
#         z2 = F.normalize(z2, dim=-1)
        
#         # Compute the pairwise similarity matrix.
#         sim_matrix = torch.mm(z1, z2.T) / tau  # [N, N]
        
#         # Mark only diagonal entries as positive pairs.
#         pos_mask = torch.eye(z1.size(0), device=z1.device)  # [N, N]
        
#         # Compute the InfoNCE terms using pos_mask.
#         numerator = torch.sum(pos_mask * sim_matrix, dim=1)          # [N] Similarity for each positive pair
#         denominator = torch.logsumexp(sim_matrix, dim=1)             # [N] Log-sum-exp over positive and negative pairs
        
#         # Average the per-node losses.
#         loss = (denominator - numerator).mean()
#         return loss