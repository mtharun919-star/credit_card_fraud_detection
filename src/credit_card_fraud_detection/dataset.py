import zipfile
from pathlib import Path

def extract_and_load_dataset(data_path: str):
    
    """Load the zip file, extract it and store it 
       into the data/raw path.
    """
    
    # path for the extracted data.
    raw_data_dir = Path("data/raw")
    
    # If don't exist create one.
    raw_data_dir.mkdir(parents=True, exist_ok=True)
    
    # Extracting the zip files.
    with zipfile.ZipFile(data_path, "r") as zip_ref:
        zip_ref.extractall(raw_data_dir)

    # Find all the CSV files.
    csv_files = list(raw_data_dir.rglob('*.csv'))
    
    # Check if csv files exists.
    if not csv_files:
        raise FileNotFoundError("No CSV files found.")
    
    return csv_files

if __name__ == "__main__":
    extract_and_load_dataset("data/archive (23).zip")