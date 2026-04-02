import pandas as pd

def load_data(path):
    """
    Load dataset from CSV file
    """
    df = pd.read_csv(path)
    return df


def preprocess_data(df):
    """
    Basic preprocessing:
    - Convert Date column
    - Sort values
    - Handle missing values
    """
    
    # Convert Date column to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Sort by date (VERY IMPORTANT for time series)
    df = df.sort_values('Date')
    
    # Fill missing values
    df = df.ffill()
    
    return df