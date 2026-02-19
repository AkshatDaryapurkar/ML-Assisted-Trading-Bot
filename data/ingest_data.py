import yfinance as yf
import pandas as pd
import os
from datetime import datetime

def download_data(symbol="SPY", start="2015-01-01", end=None):
    """
    Downloads historical OHLCV data using yfinance.
    """
    if end is None:
        end = datetime.now().strftime('%Y-%m-%d')
    
    print(f"Downloading data for {symbol} from {start} to {end}...")
    df = yf.download(symbol, start=start, end=end)
    
    if df.empty:
        raise ValueError(f"No data found for symbol {symbol}")
        
    # Ensure strict time ordering and no future leaks
    df.sort_index(inplace=True)
    
    # Save to data directory
    os.makedirs("data", exist_ok=True)
    file_path = os.path.join("data", f"{symbol}_raw.csv")
    df.to_csv(file_path)
    print(f"Data saved to {file_path}")
    return file_path

def load_and_preprocess(file_path):
    """
    Loads data from CSV and ensures strict time ordering.
    """
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    df.sort_index(inplace=True)
    
    # Check for missing values
    if df.isnull().values.any():
        print("Warning: Missing values detected. Filling with forward fill.")
        df.fillna(method='ffill', inplace=True)
        
    return df

if __name__ == "__main__":
    download_data("SPY")
