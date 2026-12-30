# Import necessary libraries and modules
import os
import re
import shutil
import pandas as pd
from pathlib import Path
from Bio.PDB import PDBParser
from collections import OrderedDict
import biotite.structure.io as bsio
from ..running import run_command_pro


# List residues in the order in which they occur.
def get_ordered_residues(struct):
    seen = set()
    ordered = []
    for atom in struct:
        key = (atom.chain_id, atom.res_id, atom.res_name)
        if key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered



# Extract backbone coordinates.
def extract_backbone_coordinates(struct):
    # Build the ordered residue list and a dictionary keyed by residue.
    residue_order = get_ordered_residues(struct)
    residue_dict = OrderedDict()
    
    # Initialize the record for each residue.
    for key in residue_order:
        residue_dict[key] = {
            "N": None,
            "CA": None,
            "C": None,
            "O": None,
            "atoms": []
        }
    
    # Populate the atomic coordinates.
    for atom in struct:
        key = (atom.chain_id, atom.res_id, atom.res_name)
        if key not in residue_dict:
            continue  # Skip nonstandard residues.
        
        residue = residue_dict[key]
        if atom.atom_name in ["N", "CA", "C", "O"]:
            # Convert the NumPy array to a plain list for serialization.
            residue[atom.atom_name] = atom.coord.tolist()  
        residue["atoms"].append(atom)
    
    # Assemble the result.
    result = []
    required = ["N", "CA", "C", "O"]
    
    for key in residue_order:
        data = {name: residue_dict[key][name] for name in required}
        # Check that all required atoms are present.
        if all(v is not None for v in data.values()):
            result.append(data)
        else:
            missing = [k for k, v in data.items() if v is None]
            print(f"Warning: residue {key} is missing the following atoms: {missing}")
    
    return result



def get_plddt(pdb_path):
    """Read the PDB file and calculate mean pLDDT.
    
    Parameters:
        pdb_path (str): Path to the PDB file.
        
    Returns:
        float: Mean pLDDT; 0 if the file is missing, or None if processing fails.
    """
    # Check whether the file exists.
    if not os.path.exists(pdb_path):
        return 0
    
    try:
        # Read the b_factor field, which stores the pLDDT values in these files.
        struct = bsio.load_structure(pdb_path, extra_fields=["b_factor"])
        # Return the mean pLDDT.
        return struct.b_factor.mean()
    except Exception as e:
        # Handle processing errors, such as an invalid file format.
        print(f"Error processing {pdb_path}: {str(e)}")
        return None



# Initialize the PDB parser and amino acid code mapping.
PDB_PARSER = PDBParser(QUIET=True)
AA_ABBREV = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP',
    'C': 'CYS', 'Q': 'GLN', 'E': 'GLU', 'G': 'GLY',
    'H': 'HIS', 'I': 'ILE', 'L': 'LEU', 'K': 'LYS',
    'M': 'MET', 'F': 'PHE', 'P': 'PRO', 'S': 'SER',
    'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}
AA_REVERSE = {v: k for k, v in AA_ABBREV.items()}



def find_pdb_files(protein_name, pdb_folder):
    """Find the PDB files for the given protein."""
    pattern = f"{protein_name}.pdb"
    pdb_files = sorted(Path(pdb_folder).glob(pattern), key=lambda x: x.name)
    return [(PDB_PARSER.get_structure(f.stem, str(f)), f) for f in pdb_files]



def extract_chain_sequences(structure):
    """Extract each chain's sequence from the structure."""
    chain_seqs = {}
    try:
        model = next(structure.get_models())  # Use only the first model.
        for chain in model:
            residues = []
            for residue in chain:
                if residue.resname.strip() in AA_REVERSE:
                    code = AA_REVERSE[residue.resname.strip()]
                    residues.append(code)
            chain_seqs[chain.id] = ''.join(residues)
    except StopIteration:
        pass
    return chain_seqs



def filter_pdb_by_sequence(protein_name, target_sequence, pdb_folder, output_folder):
    """
    Filter PDB files for an exact match to the target sequence.
    Args:
        protein_name: Target protein name (UniProt ID).
        target_sequence: Target protein sequence in one-letter notation.
        pdb_folder: Directory containing the PDB files.
        output_folder: Destination directory for matching files.
    Returns:
        list: Paths to the matching files.
    """
    # Read the candidate PDB structures.
    structures = find_pdb_files(protein_name, pdb_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    matched_files = []
    for structure, file_path in structures:
        chain_seqs = extract_chain_sequences(structure)
        for seq in chain_seqs.values():
            if seq == target_sequence:
                dest = output_path / f"{protein_name}.pdb"
                if not dest.exists():
                    shutil.copy(str(file_path), str(dest))
                matched_files.append(file_path)
                break
    
    # print(f"Found {len(matched_files)} matching PDB files")
    return matched_files



def parse_tmscore_result(result):
    """
    Extract the key fields from the TM-score output.
    
    Parameters:
    result (str): Text containing the TM-score output.
    
    Returns:
    dict: A single record containing the extracted fields.
    """
    # Extract the fields with regular expressions.
    chain1_match = re.search(r'Name of Chain_1: .*/([^/]+)\.pdb', result)
    chain2_match = re.search(r'Name of Chain_2: .*/([^/]+)\.pdb', result)
    rmsd_match = re.search(r'RMSD=\s+([0-9.]+)', result)
    seq_id_match = re.search(r'Seq_ID=.*= ([0-9.]+)', result)
    tm1_match = re.search(r'TM-score=\s+([0-9.]+)\s+\(if normalized by length of Chain_1', result)
    tm2_match = re.search(r'TM-score=\s+([0-9.]+)\s+\(if normalized by length of Chain_2', result)
    
    # Read each match if present.
    chain1_entry = chain1_match.group(1) if chain1_match else None
    chain2_entry = chain2_match.group(1) if chain2_match else None
    rmsd = float(rmsd_match.group(1)) if rmsd_match else None
    seq_id = float(seq_id_match.group(1)) if seq_id_match else None
    tm1 = float(tm1_match.group(1)) if tm1_match else None
    tm2 = float(tm2_match.group(1)) if tm2_match else None
    
    return {
        'Chain1_Entry': chain1_entry,
        'Chain2_Entry': chain2_entry,
        'RMSD': rmsd,
        'Seq_ID': seq_id,
        'Chain1_TMscore': tm1,
        'Chain2_TMscore': tm2
    }

def create_zero_df():
    """Build a placeholder result with zero-valued metrics."""
    return {
        'Chain1_Entry': '--',
        'Chain2_Entry': '--',
        'RMSD': 0,
        'Seq_ID': 0,
        'Chain1_TMscore': 0,
        'Chain2_TMscore': 0
    }

def run_tmalign_safe(file_alpha, file_normal, conda_env = "foldseek_env"):
    """
    Run TM-align when both PDB files exist; otherwise return a zero-valued result.
    
    Parameters:
        file_alpha (str): Path to the first PDB file.
        file_normal (str): Path to the second PDB file.
        
    Returns:
        dict: The parsed TM-align result or a placeholder with zero-valued metrics.
    """
    # Check that both files exist.
    if os.path.exists(file_alpha) and os.path.exists(file_normal):
        try:
            # Run the TMalign command.
            TM_result = run_command_pro(["TMalign", file_alpha, file_normal], conda_env=conda_env)
            
            # Parse the result.
            return parse_tmscore_result(TM_result)
        except Exception as e:
            #print(f"Error running TMalign on {plddt_alpha} and {plddt_normal}: {str(e)}")
            return create_zero_df()
    else:
        return create_zero_df()



def generate_confidence_report(
    df: pd.DataFrame,
    af_threshold = 0.7,
    ef_threshold = 0.7,
    save_path = 'confidence_report.txt',
    species = 'Unknown Species'
) -> pd.DataFrame:
    """
    Filter high-confidence records by pLDDT and save a summary report.

    Parameters:
        df (pd.DataFrame): Input data with 'plddt_alphafold' and 'plddt_esmfold' columns.
        af_threshold (float): AlphaFold pLDDT threshold.
        ef_threshold (float): ESMFold pLDDT threshold.
        save_path (str): Output file path for the report.
        species (str): Optional species name for the report.

    Returns:
        pd.DataFrame: The summary statistics.
    """
    total_records = len(df)

    # Select high-confidence AlphaFold records.
    af_valid = df[df['plddt_alphafold'] >= af_threshold]
    count_af = len(af_valid)

    # Select high-confidence ESMFold records from the remaining rows.
    remaining = df.drop(af_valid.index)
    ef_valid = remaining[remaining['plddt_esmfold'] >= ef_threshold]
    count_ef = len(ef_valid)

    # Calculate the counts of retained and excluded records.
    total_valid = count_af + count_ef
    data_loss = total_records - total_valid

    # Build the report text.
    report_content = f"""
数据处理报告:
物种：{species}
原始数据总记录数: {total_records}
{"=" * 40}
AlphaFold高置信度记录 (pLDDT >= {af_threshold}): {count_af}
剩余数据中ESMFold高置信度记录 (pLDDT >= {ef_threshold}): {count_ef}
{"-" * 40}
有效数据总量: {total_valid}
数据损失量: {data_loss}
数据保留率: {total_valid / total_records:.2%}
"""

    # Build the summary DataFrame.
    results_df = pd.DataFrame({
        '统计项': ['原始数据', 'AlphaFold有效', 'ESMFold有效', '总计有效', '数据损失'],
        '数量': [total_records, count_af, count_ef, total_valid, data_loss],
        '百分比': [
            f'{100:.2f}%',
            f'{(count_af / total_records) * 100:.2f}%',
            f'{(count_ef / total_records) * 100:.2f}%',
            f'{(total_valid / total_records) * 100:.2f}%',
            f'{(data_loss / total_records) * 100:.2f}%'
        ]
    })

    # Save the report at the specified path.
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(report_content.strip())
        f.write("\n\n统计摘要:\n")
        f.write(results_df.to_string(index=False))

    return results_df