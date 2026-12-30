import pathlib
import subprocess
import pandas as pd
from collections import OrderedDict


# Reference maximum accessible surface areas (ASA) for amino acids, in Å², from DSSP.
MAX_ASA = {
    'ALA': 106.0, 'ARG': 248.0, 'ASN': 157.0, 'ASP': 163.0, 
    'CYS': 135.0, 'GLN': 198.0, 'GLU': 194.0, 'GLY': 84.0, 
    'HIS': 184.0, 'ILE': 169.0, 'LEU': 164.0, 'LYS': 205.0, 
    'MET': 188.0, 'PHE': 197.0, 'PRO': 136.0, 'SER': 130.0, 
    'THR': 142.0, 'TRP': 227.0, 'TYR': 222.0, 'VAL': 142.0
}
AA_ABBREV = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP',
    'C': 'CYS', 'Q': 'GLN', 'E': 'GLU', 'G': 'GLY',
    'H': 'HIS', 'I': 'ILE', 'L': 'LEU', 'K': 'LYS',
    'M': 'MET', 'F': 'PHE', 'P': 'PRO', 'S': 'SER',
    'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}
AA_REVERSE = {v: k for k, v in AA_ABBREV.items()}

# Map secondary structures to one-hot encodings.
SS_TO_ONEHOT = {
    'H': [1, 0, 0],  # α-helix
    'G': [1, 0, 0],  # 3_10 helix
    'I': [1, 0, 0],  # π-helix
    'E': [0, 1, 0],  # β-strand
    'B': [0, 1, 0],  # isolated β-bridge
    'T': [0, 0, 1],  # Turn
    'S': [0, 0, 1],  # Bend
    'C': [0, 0, 1]   # Coil
}


# Check whether a value is an uppercase English letter.
def is_uppercase_letter(value):
    if pd.isna(value):  # Return False for a missing value.
        return False
    return isinstance(value, str) and value.isupper() and value.isalpha()


# Convert a DSSP file to a DataFrame.
def read_dssp_file(file_path):
    """
    Read and parse a DSSP file into a DataFrame.

    Parameters:
    file_path (str): Path to the DSSP file.

    Returns:
    pd.DataFrame: The parsed data.
    """
    # Define field offsets using the fixed-width DSSP format.
    col_specs = [
        (0, 5),      # Row index
        (6, 10),     # RESIDUE number
        (11, 12),    # Chain identifier (Chain)
        (13, 14),    # Amino acid type (AA)
        (15, 17),    # Secondary structure (STRUCTURE), fifth column
        (26, 30),    # BP1
        (31, 34),    # BP2
        (36, 38),    # ACC
        (39, 50),    # First N-H-->O field
        (51, 61),    # First O-->H-N field
        (62, 72),    # Second N-H-->O field
        (73, 83),    # Second O-->H-N field
        (84, 91),    # TCO
        (92, 97),    # KAPPA
        (98, 103),    # ALPHA
        (104, 109),    # PHI
        (110, 115),    # PSI
        (116, 122),   # X-CA
        (123, 129),  # Y-CA
        (130, 136)   # Z-CA
    ]

    # Define the DataFrame column names.
    columns = [
        'index', 'RESIDUE', 'Chain', 'AA', 'STRUCTURE',
        'BP1', 'BP2', 'ACC',
        'N-H-->O_1', 'O-->H-N_1',
        'N-H-->O_2', 'O-->H-N_2',
        'TCO', 'KAPPA', 'ALPHA', 'PHI', 'PSI',
        'X-CA', 'Y-CA', 'Z-CA'
    ]

    data = []

    with open(file_path, 'r') as f:
        in_data = False
        for line in f:
            if line.startswith('  #  RESIDUE AA STRUCTURE'):
                in_data = True
                continue
            if in_data:
                if not line.strip():
                    continue
                row = {}
                for i, (start, end) in enumerate(col_specs):
                    val = line[start:end].strip()
                    # Handle each column's value type and missing values.
                    if i == 0:  # Convert the row index to an integer.
                        row[columns[i]] = int(val) if val else 0
                    elif i == 1:  # Convert RESIDUE, BP1, and BP2 to integers.
                        row[columns[i]] = int(val) if val else 0
                    elif i == 7:  # Convert ACC to an integer.
                        row[columns[i]] = int(val) if val else 0
                    elif i == 4:  # Replace a missing value in the fifth column (STRUCTURE) with '-'.
                        row[columns[i]] = val if val else '-'
                    else:  # Keep the remaining columns as strings or floats.
                        # Try converting to a float; keep the string if conversion fails.
                        try:
                            row[columns[i]] = float(val) if val else None
                        except ValueError:
                            row[columns[i]] = val
                data.append(row)

    # Create the DataFrame.
    df = pd.DataFrame(data)
    df = df[df['AA'].apply(is_uppercase_letter)].reset_index(drop=True)
    return df



def get_asa(key, default=1.0):
    """Look up the maximum ASA using a one-letter or three-letter amino acid code."""
    full_name = AA_ABBREV.get(key, key)  # Map single-letter codes and leave other keys unchanged.
    return MAX_ASA.get(full_name, default)



# Reformat the PDB file for DSSP.
def process_protein_pdb(input_pdb):
    # Build the CRYST1 record.
    cryst_record = (
        f"CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1 \n"
    )
    
    # Process the generated PDB file.
    with open(input_pdb, "r") as f:
        lines = f.readlines()
    
    # Separate the header lines from the remaining records.
    title_lines = []
    other_lines = []
    for line in lines:
        if line.startswith("TITLE"):
            title_lines.append(line)
        else:
            other_lines.append(line)
    
    # Remove PARENT records and the original CRYST1 record.
    processed_other = [
        line for line in other_lines
        if not (line.startswith("PARENT") or line.startswith("CRYST1"))
    ]
    
    # Combine the header, the new CRYST1 record, and the remaining records.
    new_lines = title_lines + [cryst_record] + processed_other
    
    # Write the modified PDB file.
    with open(input_pdb, "w") as f:
        f.writelines(new_lines)
    
    return input_pdb



def extracted_dssp_df(pdb_file, out_dir=None):
    """
    Generate extracted_df from a PDB file and its DSSP data.
    :param pdb_file: Path to the PDB file.
    :param out_dir: Optional DSSP output directory; defaults to the PDB file's directory.
    :return: The DataFrame with the requested columns.
    """
    # Normalize the input path.
    pdb_path = pathlib.Path(pdb_file)
    
    # Determine the output directory.
    if out_dir is not None:
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)  # Create the directory if needed.
        dssp_file = out_dir / f"{pdb_path.stem}.dssp"
    else:
        dssp_file = pdb_path.with_suffix(".dssp")
    
    # Generate the DSSP file if needed.
    if not dssp_file.exists():
        print(f"Generating DSSP file at: {dssp_file}")
        processed_pdb = process_protein_pdb(pdb_path)
        subprocess.run(
            ["mkdssp", "-i", str(processed_pdb), "-o", str(dssp_file)],
            check=True
        )
    # else:
    #     print(f"Using existing DSSP file: {dssp_file}")

    # Parse the DSSP data.
    dssp_df = read_dssp_file(str(dssp_file))
    dssp_df['Max_ACC'] = dssp_df['AA'].apply(get_asa)
    dssp_df[['Helix', 'Beta', 'Coil']] = dssp_df['STRUCTURE'].apply(
        lambda ss: pd.Series(SS_TO_ONEHOT.get(ss, [0, 0, 1]))
    )
    
    return dssp_df[
        ['AA', 'Helix', 'Beta', 'Coil', 'Max_ACC', 
         'ACC', 'TCO', 'KAPPA', 'ALPHA', 'PHI', 'PSI',
         'X-CA', 'Y-CA', 'Z-CA']
    ]
