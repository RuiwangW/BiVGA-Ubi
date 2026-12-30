import torch
import torch.nn as nn
import torch.nn.functional as F



def adjust_targets_shape(targets):
    """
    Preserve the target tensor's shape:
    - Return multi-hot targets as-is, with shape [batch_size, num_classes].
    - Do not squeeze dimensions that could be required by the multi-hot encoding.
    """
    return targets

class SimilarityLoss(nn.Module):
    def __init__(self, label_embeddings, mode='multi_hot', thresholds=None):
        """
        Args:
            label_embeddings (Tensor): Label embedding matrix with shape [num_classes, embedding_dim].
            mode (str): Prediction mode: 'one_hot' or 'multi_hot' (default: 'multi_hot').
            thresholds (Tensor/list/array): Per-label thresholds of shape [num_classes], needed only in 'multi_hot' mode.
        """
        super(SimilarityLoss, self).__init__()
        # Register the normalized label embeddings as a buffer.
        self.register_buffer('label_embeddings', F.normalize(label_embeddings, p=2, dim=1))
        self.mode = mode
        self.thresholds = thresholds
        
    def forward(self, model_output, targets):
        """
        Calculate the classification loss from label-embedding similarities.
        Args:
            model_output (Tensor): Model output whose trailing dimensions flatten to embedding_dim.
            targets (Tensor): Multi-hot target matrix with shape [batch_size, num_classes].
        Returns:
            loss (Tensor): Cross-entropy loss for 'one_hot', or binary cross-entropy for 'multi_hot'.
        """
        # Flatten the model output, including 3D input such as (batch_size, 1, dim).
        model_output_flat = model_output.view(model_output.size(0), -1)  # [batch_size, embedding_dim]
        
        # Normalize the flattened model output.
        normalized_output = F.normalize(model_output_flat, p=2, dim=1)
        
        # Compute the cosine similarity matrix of shape [batch_size, num_classes].
        logits = torch.mm(normalized_output, self.label_embeddings.T.to(normalized_output.device))
        
        # Preserve the target shape, move it to the same device, and cast to float.
        targets = adjust_targets_shape(targets).to(normalized_output.device).float()
        
        # Select the loss function for the prediction mode.
        if self.mode == 'one_hot':  # Single-label mode
            return F.cross_entropy(logits, targets.argmax(dim=1), reduction='mean')
        else:  # Multilabel mode
            return F.binary_cross_entropy_with_logits(logits, targets, reduction='mean')
    

    def classify(self, model_output):
        """
        Generate one-hot or multi-hot predictions.
        Args:
            model_output (Tensor): Model output, flattened per sample before classification.

        Returns:
            predictions (Tensor): Binary predictions of shape [batch_size, num_classes].
            probs (Tensor): Probabilities before thresholding, of shape [batch_size, num_classes].
        """
        # Flatten and normalize the model output.
        model_output_flat = model_output.view(model_output.size(0), -1)
        normalized_output = F.normalize(model_output_flat, p=2, dim=1)
        
        # Compute similarities and convert them to probabilities.
        logits = torch.mm(normalized_output, self.label_embeddings.T.to(normalized_output.device))
        probs = torch.sigmoid(logits)
        
        # Generate predictions according to the prediction mode.
        if self.mode == 'one_hot':
            # Encode the highest-scoring class as a one-hot prediction.
            max_indices = torch.argmax(logits, dim=1)
            predictions = torch.zeros_like(logits)
            predictions.scatter_(1, max_indices.unsqueeze(1), 1.0)
        elif self.mode == 'multi_hot':
            if self.thresholds is None:
                raise ValueError("Thresholds must be provided for multi_hot mode")
            # Convert the thresholds to a tensor and check its shape.
            thresholds_tensor = torch.as_tensor(self.thresholds, dtype=probs.dtype, device=probs.device)
            if thresholds_tensor.shape != (self.label_embeddings.size(0),):
                raise ValueError(f"Thresholds shape {thresholds_tensor.shape} should match num_classes {self.label_embeddings.size(0)}")
            predictions = (probs >= thresholds_tensor).float()
        else:
            raise ValueError(f"Unsupported mode: {self.mode}. Choose 'one_hot' or 'multi_hot'")
        
        return predictions, probs



class ClassificationLoss(nn.Module):
    def __init__(self, mode='multi_hot', thresholds=None):
        """
        Compute classification loss directly from logits.
        Args:
            mode (str): Prediction mode: 'one_hot' or 'multi_hot' (default: 'multi_hot').
            thresholds (Tensor/list/array): Per-label thresholds of shape [num_classes].
        """
        super().__init__()
        self.mode = mode
        
        # Prepare the threshold tensor.
        if thresholds is not None:
            thresholds_tensor = torch.as_tensor(thresholds, dtype=torch.float32)
            self.register_buffer('thresholds', thresholds_tensor)
        else:
            self.thresholds = None

    def forward(self, logits, targets):
        """
        Calculate the classification loss.
        Args:
            logits (Tensor): Raw model output with shape [batch_size, num_classes].
            targets (Tensor): Targets with a shape that depends on the prediction mode.
        """
        targets = targets.to(logits.device)
        
        if self.mode == 'one_hot':
            return F.cross_entropy(logits, targets, reduction='mean')
        return F.binary_cross_entropy_with_logits(
            logits, 
            targets.float(), 
            reduction='mean'
        )

    def classify(self, logits):
        """
        Generate the final predictions.
        Args:
            logits (Tensor): Raw model output.
        Returns:
            predictions (Tensor): Binary predictions.
            probs (Tensor): Probabilities before thresholding.
        """
        # Compute probabilities for all examples.
        if self.mode == 'multi_hot':
            probs = torch.sigmoid(logits)
        else:
            probs = F.softmax(logits, dim=-1)
        
        # Generate predictions for the selected mode.
        if self.mode == 'one_hot':
            indices = torch.argmax(probs, dim=1)
            predictions = F.one_hot(indices, probs.size(1)).to(probs.dtype)
        else:
            if self.thresholds is None:
                raise ValueError("Thresholds must be provided for multi_hot mode")
            # Match the threshold dtype to the probability dtype.
            thresholds = self.thresholds.to(probs.dtype)
            predictions = (probs >= thresholds).float()
        
        return predictions, probs



class BinaryClassifier:
    def __init__(self, pos_weight):
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    def forward(self, logits, targets):
        return self.criterion(logits, targets)
    
    def classify(self, logits, threshold=0.5):
        """Classify by applying a probability threshold."""
        probabilities = torch.sigmoid(logits)  # Convert logits to probabilities.
        predictions = (probabilities >= threshold).float()
        return predictions, probabilities