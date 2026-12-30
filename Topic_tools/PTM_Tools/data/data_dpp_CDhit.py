


def get_cluster_sequences(clstr_file):
    """Extract the list of sequence IDs for each cluster."""
    clusters = {}
    current_cluster = None
    
    with open(clstr_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>Cluster'):
                current_cluster = line
                clusters[current_cluster] = []
            elif line and current_cluster is not None:
                # Extract the sequence ID (for example, ">A0A075B6H9_69...").
                seq_id = line.split(',')[1].split('...')[0].strip()
                clusters[current_cluster].append(seq_id)
    
    return clusters