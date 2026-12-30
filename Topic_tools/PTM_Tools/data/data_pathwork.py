import os



def create_dirs(*paths):
    """
    Create the requested directories. Report which paths already exist;
    create any missing directories and report when they have been created.
    
    Parameters:
        *paths (str): Any number of directory paths.
    """
    for path in paths:
        if os.path.exists(path):
            print(f"[OO] Directory already exists: {path}")
        else:
            os.makedirs(path)
            print(f"[OK] Directory did not exist and was created: {path}")