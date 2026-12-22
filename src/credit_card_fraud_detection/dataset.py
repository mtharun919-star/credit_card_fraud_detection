import zipfile
from pathlib import Path
import pandas as pd

# A function to load and extract zip file.
def load_data(file_path: str):
    """Gives the zip file, extract and returns the extracted dataset."""
    
    # Initializing the path for the extracted dataset.
    extracted_path = Path("data/raw")
    
    # Checks the given file is a zip file, if True then extract it.
    if not zipfile.is_zipfile(file_path):
        raise ValueError("The provided file is not a .zip file.")
    
    extracted_path.mkdir(parents=True, exists_ok=True)
    
    with zipfile.ZipFile(file_path, "r") as zip_ref:
        zip_ref.extractall("extracted_path")
        
    # List of the extracted data inside the given zip file.
    extracted_files = list(extracted_path.glob("*.csv"))
    
    # Initialzing file path for training and testing set.
    train_file = None
    test_file = None
    
    # Identify and store in the correct variable.
    for file in extracted_files:

        if "train" in file.lower():
            train_file = file
            
        elif "test" in file.lower():
            test_file = file

    if train_file is None or test_file is None:
        raise FileNotFoundError("Train or test dataset not found.")
    
    # Loading and returning both datasets.
    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)
    
    return train, test






if __name__ == "__main__":
    extract_and_load_dataset("data/archive (23).zip")