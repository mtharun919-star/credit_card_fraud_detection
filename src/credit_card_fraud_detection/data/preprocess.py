import pandas as pd

def preprocess_data(df: pd.DataFrame, target_col: str = "is_fraud") -> pd.DataFrame:
    
    """
    Basic cleaning for Credit Card dataset.
    - trim column names.
    - Drop columns containing personal details.
    - Map gender column to 0/1.
    - Map target column to 0/1.
    - Convert date columns to datetime.
    - Simple NA handling.
    """
    
    # Remove leading/trailing whitespace.
    df.columns = df.columns.str.strip()
    
    # drop personal information columns. 
    for col in ["first", "last", "street"]:
        if col in df.columns:
            df - df.drop(columns=[col])

    # Gender to 0/1 if it's M/F.
    if "gender" in df.columns and df["gender"].dtype == "object":
        df["gender"] = df["gender"].str.strip().map("M": 1, "F": 0)
        
    # target to 0/1 if it's Yes/No.
    if target_col in df.columns and df[target_col].dtype == "object":
        df[target_col] = df[target_col].str.strip().map({"No": 0, "Yes": 1})
        
    # Convert date columns to datetime.
    date_cols = ["dob", 'trans_date_trans_time']
    for col in date_cols:
        if col in df.columns and df[col].dtype == "object":
            df[col] = pd.to_datetime(df[col])
            
    num_cols = df.select_dtypes(include=["number"]).columns
    df[num_cols] = df[num_cols].fillna(0)
    
    return df
        
    
    
    
    
    
    
    