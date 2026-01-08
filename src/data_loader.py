from sklearn.datasets import fetch_openml
import pandas as pd

def load_german_credit_data():
    """
    Fetches the German Credit dataset from OpenML.
    Target: 'class' (good vs bad credit risk).
    """
    print("Downloading German Credit dataset (this may take a moment)...")
    # version=1 is the standard version
    dataset = fetch_openml(name='credit-g', version=1, as_frame=True)
    
    df = dataset.frame
    
    # Rename target for clarity
    # The dataset uses 'class' with values 'good'/'bad'
    df = df.rename(columns={'class': 'credit_risk'})
    
    print(f"Dataset loaded. Shape: {df.shape}")
    return df