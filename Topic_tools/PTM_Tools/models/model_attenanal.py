


def generate_attention_table(attn_weights, cross_atten, node_metadata):
    """
    attn_weights: Tensor of shape (N,) or (N, num_heads).
    node_metadata: DataFrame with the original node information, such as text or attributes.
    """
    df = node_metadata.copy()
    
    if len(attn_weights.shape) == 1:
        # For a one-dimensional tensor, add a single "Attention" column.
        df["Attention"] = attn_weights.detach().numpy()
    else:
        # For a two-dimensional tensor, add one column per head and average the weights.
        for i in range(attn_weights.shape[1]):
            df[f"Head_{i}_Attention"] = attn_weights[:, i].detach().numpy()
        
        # Calculate the mean attention weight across heads.
        df["Head_average_Attention"] = df[[f"Head_{i}_Attention" for i in range(attn_weights.shape[1])]].mean(axis=1)
    
    sem, struc = cross_atten
    df["Cross_sem_Attention"] = sem[:, 0].detach().numpy()
    df["Cross_struc_Attention"] = struc[:, 0].detach().numpy()
    
    # Sort by the specified column.
    return df