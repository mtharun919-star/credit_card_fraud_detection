import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def build_features(df: pd.DataFrame, target_col: str = "is_fraud") -> pd.DataFrame:
    """
    Apply complete feature engineering pipeline.
    
    This is the main feature engineering function that transforms raw data into ML-ready features.
    
    Drop: 
     - trans_date_trans_time
     - dob
     - merchant
     - category
    """
    
    df = df.copy()
    
    # Building date features.
    if ("trans_date_trans_time" in df.columns and "dob" in df.columns) and df["trans_date_trans_time"].dtype == '<M8[ns]':
        df['hour'] = df['trans_date_trans_time'].dt.hour
        df['dayofweek'] = df['trans_date_trans_time'].dt.dayofweek
        df['age'] = (df['trans_date_trans_time'] - df['dob']).dt.days // 365
        df['month'] = df['trans_date_trans_time'].dt.month
        df['day'] = df['trans_date_trans_time'].dt.day
        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
        
    # One hot encode "category" column.
    col = "category"
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if col in df.columns and df[col].dtype == "object":
        one_hot_encoded = encoder.fit_transform(df[["category"]])
        
    one_hot_encoded_df = pd.DataFrame(one_hot_encoded)
    one_hot_encoded_df.columns = encoder.get_feature_names_out()
    
    # Combining it with the original dataframe
    df = pd.concat([df, one_hot_encoded_df], axis=1)
    
    # Drop irrelevant columns. 
    cols = ["first", "last", "street", "trans_num", "cc_num",
                "unix_time", "state", "city","job", "trans_date_trans_time", 
                "dob", "merchant", "category", "zip", 'city_pop', 
                "lat", "long", "merch_long", "merch_lat"]
    
    for col in cols:
        if col in df.columns and df[col] == "object":
            df = df.drop(columns=[col])
        
    return df