import h5py
import torch
import numpy as np
import pandas as pd
from typing import Union
from sklearn.model_selection import train_test_split, KFold



def hdf5_embeddings_to_dataframe(
    file_path: str, 
    embedding_key: str = 'embedding',
    entity_key_hint: Union[str, int] = 0
) -> pd.DataFrame:
    """
    Convert entity embeddings in an HDF5 file to a structured DataFrame.

    Args:
        file_path (str): Path to the HDF5 file.
        embedding_key (str): Key for the embedding vector in an HDF5 group. Defaults to 'embedding'.
        entity_key_hint (Union[str, int]): Key or index of the example entity used to infer the embedding size. Defaults to the first entity (0).

    Returns:
        pd.DataFrame: A DataFrame with the following columns:
                      - entity: Entity name.
                      - embedding_0 through embedding_{N-1}: Values of each embedding dimension.

    Raises:
        ValueError: The file is empty or the embedding size cannot be determined.
        KeyError: A specified key does not exist.
    """
    with h5py.File(file_path, 'r') as f:
        # Get the entity keys.
        entity_keys = list(f.keys())
        if not entity_keys:
            raise ValueError("The HDF5 file is empty; no entities were found")

        # Resolve the key for the example entity.
        if isinstance(entity_key_hint, int):
            try:
                example_entity = entity_keys[entity_key_hint]
            except IndexError:
                raise ValueError(f"Invalid entity index {entity_key_hint}; the file contains {len(entity_keys)} entities")
        else:
            example_entity = entity_key_hint

        # Check that the example entity has an embedding.
        if example_entity not in f:
            raise KeyError(f"The specified example entity '{example_entity}' does not exist")
        if embedding_key not in f[example_entity]:
            raise KeyError(f"Embedding key '{embedding_key}' was not found in entity '{example_entity}'")

        # Get the embedding size.
        example_embedding = f[example_entity][embedding_key][()]
        embedding_dim = example_embedding.shape[0]

        # Initialize the data structure.
        data = {'entity': []}
        for i in range(embedding_dim):
            data[f'embedding_{i}'] = []

        # Populate the data structure.
        for entity_name in entity_keys:
            entity_group = f[entity_name]
            
            # Check that the embedding is present.
            if embedding_key not in entity_group:
                raise KeyError(f"Entity '{entity_name}' is missing embedding key '{embedding_key}'")
                
            embedding = entity_group[embedding_key][()]
            
            # Check for a consistent embedding size.
            if embedding.shape[0] != embedding_dim:
                raise ValueError(
                    f"Embedding size mismatch for entity '{entity_name}': "
                    f"expected {embedding_dim}, got {embedding.shape[0]}"
                )

            data['entity'].append(entity_name)
            for i, value in enumerate(embedding):
                data[f'embedding_{i}'].append(value)

    return pd.DataFrame(data)



def get_modification_mapping(data_sequence: pd.DataFrame,
                             str_col='Modification',
                             int_col='Modification_int') -> pd.DataFrame:
    """
    Build a DataFrame mapping modification types to integer labels.
    
    Args:
        data_sequence: Input data containing the str_col and int_col columns.
    
    Returns:
        A DataFrame of unique mappings with two columns:
        - Modification: Modification type.
        - Modification_int: Corresponding integer label.
    
    Processing:
        - Remove duplicates and validate that the mappings are consistent.
        - Sort the mappings by label.
    """
    # Select the relevant columns and remove duplicates.
    mapping_df = data_sequence[[str_col, int_col]].drop_duplicates()
    
    # Check that each modification type maps to one label.
    duplicated_mods = mapping_df.duplicated(subset=[str_col], keep=False)
    if duplicated_mods.any():
        conflicting = mapping_df[duplicated_mods].sort_values(str_col)
        error_msg = "Some modification types map to multiple labels:\n" + str(conflicting)
        raise ValueError(error_msg)
    
    # Sort by label and reset the index.
    mapping_df = mapping_df.sort_values(int_col).reset_index(drop=True)
    
    return mapping_df



def calculate_global_pos_weight(df, label_col='label'):
    """
    Compute the global positive-class weight (pos_weight) for binary classification.
    
    Args:
    df : pandas DataFrame
        Dataset containing the label column.
    label_col : str, default 'label'
        Name of the target label column.
    
    Returns:
    torch.Tensor: Weight tensor that can be passed directly to BCEWithLogitsLoss.
    """
    # Check that the label column exists.
    if label_col not in df.columns:
        raise ValueError(f"The DataFrame has no label column named '{label_col}'")
    
    # Extract the label column.
    labels = df[label_col]
    
    # Check that labels are numeric or Boolean.
    if not pd.api.types.is_numeric_dtype(labels) and not pd.api.types.is_bool_dtype(labels):
        raise TypeError(f"Label column '{label_col}' must be numeric or Boolean")
    
    # Convert labels to integers for the calculation.
    labels = labels.astype(int)
    
    # Count labels by class.
    class_counts = labels.value_counts()
    
    # Get the positive and negative counts, using zero for absent classes.
    num_neg = class_counts.get(0, 0)
    num_pos = class_counts.get(1, 0)
    
    # Handle edge cases.
    if num_pos == 0:  # Handle datasets without positive samples separately.
        print("⚠️ Warning: The dataset contains no positive samples (1)")
        if num_neg == 0:  # Neither class label is present.
            raise RuntimeError("Cannot calculate the weight: the label column contains no valid values")
        else:
            return torch.tensor([1.0])  # Default to equal class weights.
    
    # Calculate the global weight.
    pos_weight = num_neg / num_pos
    
    # Clamp the weight to avoid extreme values.
    if pos_weight > 100:
        print(f"⚠️ Notice: The negative-to-positive ratio is too high ({num_neg}:{num_pos}); clamping the weight to 100")
        pos_weight = 100.0
    elif pos_weight < 0.01:
        print(f"⚠️ Notice: The negative-to-positive ratio is too low ({num_neg}:{num_pos}); clamping the weight to 0.01")
        pos_weight = 0.01
    
    # Print diagnostic information.
    print(f"📊 Class distribution: negatives={num_neg}, positives={num_pos}, weight={pos_weight:.2f}")
    
    return torch.tensor([pos_weight])



# Step 1: Split the full dataset into test and working sets by Entry.
def split_by_entry2(df, test_size=0.2, random_state=42):
    """Split the dataset by Entry."""
    unique_entries = df['Entry'].unique()
    
    # Split the unique Entry values.
    work_entries, test_entries = train_test_split(
        unique_entries,
        test_size=test_size,
        random_state=random_state
    )
    
    # Create the corresponding subsets.
    work_df = df[df['Entry'].isin(work_entries)]
    test_df = df[df['Entry'].isin(test_entries)]
    
    print(f"Dataset split complete - total sequences: {len(unique_entries)}")
    print(f"  Working-set sequences: {len(work_entries)} | Rows: {len(work_df)}")
    print(f"  Test-set sequences: {len(test_entries)} | Rows: {len(test_df)}")
    
    return work_df, work_entries, test_df, test_entries

# Step 2: Set up five-fold cross-validation on the working set by Entry.
def create_cv_folds(work_df, work_entries, n_splits=5, random_state=42):
    """Build five-fold cross-validation splits for the working set."""
    # Shuffle the Entry values.
    np.random.seed(random_state)
    shuffled_entries = np.array(work_entries)
    np.random.shuffle(shuffled_entries)
    
    # Initialize KFold.
    kf = KFold(n_splits=n_splits, shuffle=False)  # The entries were already shuffled.
    
    cv_folds = []
    
    # Create the splits for each fold.
    for fold, (train_idx, val_idx) in enumerate(kf.split(shuffled_entries)):
        # Get the sequences for this fold.
        train_entries = shuffled_entries[train_idx]
        val_entries = shuffled_entries[val_idx]
        
        # Create the corresponding datasets.
        train_fold = work_df[work_df['Entry'].isin(train_entries)]
        val_fold = work_df[work_df['Entry'].isin(val_entries)]
        
        # Collect the split results.
        cv_folds.append({
            'fold': fold + 1,
            'train_set': train_fold,
            'val_set': val_fold,
            'train_entries': train_entries,
            'val_entries': val_entries
        })
        
        print(f"Fold {fold+1} - Training sequences: {len(train_entries)} | Validation sequences: {len(val_entries)}")
        print(f"        Training rows: {len(train_fold)} | Validation rows: {len(val_fold)}")
    
    return cv_folds

# Main routine: run the full splitting workflow.
def dataset_split_test_fold(data_df, test_size, n_splits, random_state=42):
    # 1. Split the test and working sets.
    work_df, work_entries, test_df, test_entries = split_by_entry2(data_df, test_size, random_state)
    
    # 2. Build five cross-validation folds on the working set.
    cv_folds = create_cv_folds(work_df, work_entries, n_splits, random_state)
    
    # 3. Combine the final results.
    final_results = {
        'test_set': test_df,
        'test_entries': test_entries,
        'cv_folds': cv_folds,
        'work_entries': work_entries
    }
    
    # 4. Check the final proportions.
    total_sequences = len(data_df['Entry'].unique())
    print("\n===== Final data distribution =====")
    print(f"Total sequences: {total_sequences}")
    print(f"Test-set sequences: {len(test_df['Entry'].unique())} ({len(test_df['Entry'].unique())/total_sequences:.1%})")
    print(f"Working-set sequences: {len(work_entries)} ({len(work_entries)/total_sequences:.1%})")
    
    # Compute the validation sequence proportion in each fold.
    for fold in cv_folds:
        fold_val_ratio = len(fold['val_entries']) / len(work_entries)
        print(f"Fold {fold['fold']} - Validation sequence proportion: {fold_val_ratio:.1%}")
    
    return final_results


def create_balanced_dataset(df, colname, random_state=42):

    # Count the positive samples.
    positive_count = df[df[colname] == 1].shape[0]
    
    # Check the precondition for negative sampling.
    if positive_count == 0:
        raise ValueError("The dataset contains no positive samples")
    
    # Randomly sample an equal number of negatives without replacement.
    negative_subset = df[df[colname] == 0].sample(n=positive_count, random_state=random_state)
    
    # Build and return the balanced dataset.
    return pd.concat([
        df[df[colname] == 1],  # All positive samples.
        negative_subset         # An equal number of negative samples.
    ]).sample(frac=1, random_state=random_state)  # Shuffle the rows.



def bootstrap_by_entry(dataframe, n_bootstrap=1, random_state=None):
    """
    Bootstrap the dataset by Entry.
    
    Args:
        dataframe: Input DataFrame; it must contain an 'Entry' column.
        n_bootstrap: Number of resamples. Defaults to 1.
        random_state: Random seed for reproducibility.
        
    Returns:
        List of resampled DataFrames, or a single DataFrame if n_bootstrap=1.
    """
    # Get the unique protein IDs.
    unique_entries = dataframe['Entry'].unique()
    
    # Set the random seed.
    if random_state is not None:
        np.random.seed(random_state)
    
    bootstrap_results = []
    
    for i in range(n_bootstrap):
        # Sample with replacement, drawing as many IDs as there are unique protein IDs.
        sampled_entries = np.random.choice(unique_entries, 
                                          size=len(unique_entries), 
                                          replace=True)
        
        # Collect all rows matching the sampled protein IDs.
        sampled_data = pd.DataFrame()
        for entry in sampled_entries:
            entry_data = dataframe[dataframe['Entry'] == entry]
            sampled_data = pd.concat([sampled_data, entry_data], ignore_index=True)
        
        bootstrap_results.append(sampled_data)
    
    # Return a DataFrame rather than a list if only one resample was requested.
    if n_bootstrap == 1:
        return bootstrap_results[0]
    else:
        return bootstrap_results


def split_by_entry(dataframe, n_groups=5, random_state=None):
    """
    Split the data into groups by Entry.
    
    Args:
        dataframe: Input DataFrame; it must contain an 'Entry' column.
        n_groups: Number of groups. Defaults to 5.
        random_state: Random seed for reproducibility.
        
    Returns:
        List of DataFrames, one per group.
    """
    # Get the unique protein IDs.
    unique_entries = dataframe['Entry'].unique()
    
    # Set the random seed.
    if random_state is not None:
        np.random.seed(random_state)
    
    # Shuffle the protein IDs before assigning them to groups.
    shuffled_entries = np.random.permutation(unique_entries)
    
    # Calculate the approximate size of each group.
    group_size = len(unique_entries) // n_groups
    remainder = len(unique_entries) % n_groups
    
    # Initialize the list of groups.
    split_results = []
    start = 0
    
    for i in range(n_groups):
        # Calculate the protein count for this group; the first remainder groups each get one extra protein.
        current_size = group_size + 1 if i < remainder else group_size
        
        # Get the protein IDs for this group.
        group_entries = shuffled_entries[start:start + current_size]
        start += current_size
        
        # Collect all rows matching this group's protein IDs.
        group_data = dataframe[dataframe['Entry'].isin(group_entries)]
        split_results.append(group_data)
    
    return split_results