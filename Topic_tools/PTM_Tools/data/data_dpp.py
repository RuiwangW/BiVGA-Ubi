# Import necessary libraries and modules
import os
import subprocess
import pandas as pd
from tqdm import tqdm


# Generate unmodified lysine (K) positions for each group.
def process_group(group):
    # Read Sequence and the other fixed columns from the first row of the group.
    first_row = group.iloc[0]
    sequence = first_row['Sequence']
    
    # Find all lysine (K) positions using 1-based indexing.
    k_positions = [i + 1 for i, char in enumerate(sequence) if char == 'K']
    
    # Get the existing Position values in this group.
    existing_positions = set(group['Position'])
    
    # Generate rows for the unmodified positions.
    new_rows = []
    for pos in k_positions:
        if pos not in existing_positions:
            new_row = first_row.copy()
            new_row['Position'] = pos
            new_row['Modification'] = 'Unmodified'
            new_rows.append(new_row)
    
    # Combine the existing group with the new rows.
    return pd.concat([group, pd.DataFrame(new_rows)], ignore_index=True)


def process_unmodified_lysines(data_file, selected_columns=["CPLM_ID", "Gene", "Entry", "Sequence", "Position", "Modification", "Species"]):
    df = pd.read_csv(data_file, 
                     sep="\t", header=None, names=["CPLM_ID", "Entry", "Position", "Modification", "Gene", "Species", "Sequence", "Evidence_Type", "PubMed_IDs"],
                     dtype={"Position": int} 
    )    

    # Group by the unique identifier and process each group.
    result_df = df.groupby(['CPLM_ID', 'Entry', 'Sequence'], group_keys=False).apply(process_group)
    result_df = result_df.sort_values(by=['CPLM_ID', 'Position']).reset_index(drop=True)
    
    return result_df[selected_columns]



def clean_sequence_data(df, reset_index=True):
    """
    Clean the protein sequence data:
    1. Convert Sequence to strings and fill missing values with empty strings.
    2. Drop rows where Position is 0 or exceeds the sequence length.
    3. Optionally reset the index.

    :param df: Protein sequence DataFrame with 'Sequence' and 'Position' columns.
    :param reset_index: Whether to reset the index. Defaults to True.
    :return: A new, cleaned DataFrame.
    """
    # Copy the input to avoid modifying it.
    df = df.copy()
    
    # Normalize the Sequence column.
    df['Sequence'] = df['Sequence'].fillna('').astype(str)
    sequence_lengths = df['Sequence'].str.len()
    
    # Build the filter condition.
    mask = (df['Position'] != 0) & (df['Position'] <= sequence_lengths)
    
    # Apply the filter.
    cleaned_df = df[mask].copy()
    
    # Reset the index if requested.
    if reset_index:
        cleaned_df.reset_index(drop=True, inplace=True)
    
    return cleaned_df



def filter_by_entry_sequence(
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    entry_col: str = 'Entry',
    sequence_col: str = 'Sequence',
    show_progress: bool = True
) -> pd.DataFrame:
    """
    Keep rows in source_df whose Entry and Sequence values exactly match a row in target_df.
    
    Parameters:
        source_df: DataFrame to filter; must contain the Entry and Sequence columns.
        target_df: DataFrame to match against; must contain the Entry and Sequence columns.
        entry_col: Entry column name (default: 'Entry').
        sequence_col: Sequence column name (default: 'Sequence').
        show_progress: Whether to show a progress bar (default: True).
    
    Returns:
        The filtered DataFrame.
    """
    # Build a set for fast membership checks.
    existing_pairs = set(zip(target_df[entry_col], target_df[sequence_col]))
    
    # Build the Boolean mask.
    masks = []
    iterable = zip(source_df[entry_col], source_df[sequence_col])
    
    # Show the progress bar only if requested.
    if show_progress:
        iterable = tqdm(iterable, total=len(source_df), desc="Matching Progress")
    
    for entry, seq in iterable:
        masks.append((entry, seq) in existing_pairs)
    
    # Apply the mask.
    mask_series = pd.Series(masks, index=source_df.index)
    return source_df[mask_series]



def dataframe_to_fasta(df, output_file, 
                       header_col='Entry', 
                       sequence_col='Sequence',
                       header_prefix='>'):
    """
    Write a DataFrame to a FASTA file using configurable column names.
    
    Parameters:
        df (pd.DataFrame): Input DataFrame.
        output_file (str): Output FASTA file path.
        header_col (str): Column used for the FASTA header (default: 'Entry').
        sequence_col (str): Column used for the sequence (default: 'Sequence').
        header_prefix (str): FASTA header prefix (default: '>').
    """
    # Check that the columns exist.
    if header_col not in df.columns:
        raise KeyError(f"Header column '{header_col}' is missing from the DataFrame.")
    if sequence_col not in df.columns:
        raise KeyError(f"Sequence column '{sequence_col}' is missing from the DataFrame.")

    with open(output_file, 'w') as f:
        for _, row in df.iterrows():
            # Build the FASTA entry.
            header = f"{header_prefix}{row[header_col]}"
            sequence = row[sequence_col]
            f.write(f"{header}\n{sequence}\n")



def fasta_to_dataframe(file_path, 
                       header_col='Entry', 
                       sequence_col='Sequence', 
                       header_prefix='>',
                       parse_header_func=None):
    """
    Read a FASTA file into a DataFrame, supporting custom columns and multiline sequences.
    
    Parameters:
        file_path (str): FASTA file path.
        header_col (str): Header column name (default: 'Entry').
        sequence_col (str): Sequence column name (default: 'Sequence').
        header_prefix (str): FASTA header prefix (default: '>').
        parse_header_func (function): Optional custom header parser that returns a dictionary.
    
    Returns:
        pd.DataFrame: The parsed records.
    """
    entries = []
    sequences = []
    
    with open(file_path, 'r') as f:
        current_entry = None
        current_sequence = []
        
        for line in f:
            line = line.strip()
            
            # Detect the header line.
            if line.startswith(header_prefix):
                # Save the preceding entry.
                if current_entry is not None:
                    entries.append(current_entry)
                    sequences.append(''.join(current_sequence))
                
                # Parse the new header.
                header_content = line[len(header_prefix):].strip()
                
                # Apply the custom header parser.
                if parse_header_func:
                    parsed_data = parse_header_func(header_content)
                    current_entry = parsed_data
                else:
                    current_entry = {header_col: header_content}
                
                current_sequence = []
                
            else:
                # Accumulate nonempty sequence lines.
                if line:
                    current_sequence.append(line)
        
        # Add the final entry.
        if current_entry is not None:
            entries.append(current_entry)
            sequences.append(''.join(current_sequence))
    
    # Build the DataFrame.
    df_data = entries
    for entry in df_data:
        entry[sequence_col] = sequences.pop(0)
    
    return pd.DataFrame(df_data)


def extract_window(row, window_size=5):
    """
    Extract a subsequence of Sequence centered at Position.
    Parameters:
        row: A row from the DataFrame.
        window_size: Window size (default: 5).
    Returns:
        The subsequence as a string.
    """
    sequence = row["Sequence"]
    site = row["Position"]
    len_seq = len(sequence)
    
    # Calculate the window bounds using 1-based indexing.
    half_window = (window_size - 1) // 2
    window_start = max(site - half_window, 1)           # Left edge of the window, no lower than 1.
    window_end = min(site + half_window, len_seq)        # Right edge of the window, no greater than the sequence length.
    
    # Generate indices for the window (1-based to 0-based).
    window_indices = list(range(window_start, window_end + 1))
    zero_based_indices = [i - 1 for i in window_indices]
    
    # Extract the subsequence.
    sub_sequence = "".join([sequence[i] for i in zero_based_indices if i < len(sequence)])
    return sub_sequence



def compress_with_zip(source_dir, zip_filename='ziped_file.zip'):
    """
    Compress the directory with the system zip command and delete the originals, leaving the ZIP archive.
    """
    output_path = source_dir
    zip_file_path = os.path.join(output_path, zip_filename)
    
    # Build the zip command.
    cmd = f'zip -r "{zip_file_path}" ./*'
    
    # Run the command in the target directory to avoid relative-path issues.
    proc = subprocess.Popen(cmd, shell=True, cwd=output_path)
    proc.communicate()
    
    if proc.returncode == 0:
        print(f"Compression succeeded. Archive: {zip_file_path}")
        # Deleting the originals is irreversible; verify before uncommenting.
        # List all files and directories except zip_file_path.
        all_files = [os.path.join(root, f) for root, dirs, files in os.walk(output_path) for f in files]
        all_dirs = [d for d in os.walk(output_path)]  # Collect all directories.
        # Remove the ZIP archive from the file list so it is not deleted.
        files_to_delete = [f for f in all_files if f != zip_file_path]
        
        # Delete the files first, then the empty directories.
        for file_path in files_to_delete:
            os.remove(file_path)
            print(f"{file_path} was compressed and the original was deleted.")
        for dir_path in reversed(all_dirs):  # Walk in reverse order to delete empty directories safely.
            try:
                os.rmdir(dir_path[0])  # dir_path is a tuple whose first element is the directory path.
                print(f"Empty directory {dir_path} was removed.")
            except OSError:  # A nonempty directory raises an error; ignore it and continue.
                pass
                
    else:
        print("An error occurred during compression.")

# # Call the function
# zip_filename = "Acid_feature.zip"
# compress_with_zip(output_path, zip_filename)