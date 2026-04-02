import pandas as pd

def create_features(df):
    """
    Create time-based and lag features
    """

    # Date features
    df['day'] = df['Date'].dt.day
    df['month'] = df['Date'].dt.month
    df['weekday'] = df['Date'].dt.weekday

    # Lag feature (previous day's sales)
    df['lag_1'] = df['Sales'].shift(1)
    df['lag_2'] = df['Sales'].shift(2)
    df['lag_3'] = df['Sales'].shift(3)

    # Drop rows with NaN values (caused by lag)
    df = df.dropna()

    return df