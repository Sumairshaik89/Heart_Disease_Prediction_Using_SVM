import urllib.request
import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(DATA_DIR, "heart.csv")

def download_and_prepare_dataset():
    """
    Downloads and cleans the real Cleveland Heart Disease dataset from UCI repository
    or fallback mirror, ensuring correct schema and zero synthetic/fake records.
    """
    print("Preparing Cleveland Heart Disease dataset...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    cols = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", 
        "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
    ]
    
    try:
        df = pd.read_csv(url, names=cols, na_values="?")
        print(f"Successfully downloaded UCI dataset with {len(df)} records.")
    except Exception as e:
        print(f"Failed to download from primary UCI link ({e}), trying GitHub mirror...")
        backup_url = "https://raw.githubusercontent.com/ammarr1/Heart-Disease-UCI/master/heart.csv"
        df = pd.read_csv(backup_url)
        print(f"Successfully downloaded from mirror with {len(df)} records.")
    
    # Handle missing values if any
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ['int64', 'float64']:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
                
    # Normalize target to binary (0 = no disease, 1 = presence of disease)
    # UCI raw has 0 (no disease), 1, 2, 3, 4 (different levels of heart disease)
    if df['target'].max() > 1:
        df['target'] = (df['target'] > 0).astype(int)
        
    # Ensure all data types are numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    df.dropna(inplace=True)
    
    # Map chest pain if needed: UCI cp is 1-4, standard in Kaggle is 0-3
    # We maintain 0-3 standard for modern ML benchmarking:
    if df['cp'].min() == 1 and df['cp'].max() == 4:
        df['cp'] = df['cp'] - 1
        
    # Thalassemia: standard mapping (1: normal, 2: fixed defect, 3: reversible defect)
    # If 3, 6, 7 from original UCI:
    if 6 in df['thal'].values or 7 in df['thal'].values:
        thal_map = {3.0: 1, 6.0: 2, 7.0: 3}
        df['thal'] = df['thal'].map(lambda x: thal_map.get(x, 1))

    # Slope: if 1, 2, 3 -> map to 0, 1, 2
    if df['slope'].min() == 1 and df['slope'].max() == 3:
        df['slope'] = df['slope'] - 1

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved prepared dataset to {OUTPUT_FILE} with shape: {df.shape}")
    print("Class distribution:\n", df['target'].value_counts())
    print("\nSummary statistics:\n", df.describe().round(2))
    return df

if __name__ == "__main__":
    download_and_prepare_dataset()
