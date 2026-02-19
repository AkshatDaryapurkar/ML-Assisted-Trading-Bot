import pandas as pd
import numpy as np

class FeatureEngine:
    """
    Engine for creating interpretable, time-windowed features.
    """
    def __init__(self, df):
        # Handle MultiIndex if present (yfinance 0.2.x)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        self.df = df.copy()
        # Ensure Close is numeric
        self.df['Close'] = pd.to_numeric(self.df['Close'], errors='coerce')
        
    def add_returns(self):
        """Adds log returns."""
        self.df['log_return'] = np.log(self.df['Close'] / self.df['Close'].shift(1))
        return self
    
    def add_volatility(self, windows=[10, 20, 50]):
        """Adds rolling volatility for multiple horizons."""
        for w in windows:
            self.df[f'vol_{w}'] = self.df['log_return'].rolling(window=w).std() * np.sqrt(252)
        return self
    
    def add_momentum(self, windows=[10, 20, 50]):
        """Adds RSI and SMA ratios."""
        # SMA Ratios
        for w in windows:
            self.df[f'sma_{w}'] = self.df['Close'].rolling(window=w).mean()
        
        self.df['sma_20_50_ratio'] = self.df['sma_20'] / self.df['sma_50']
        
        # RSI
        delta = self.df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        self.df['rsi'] = 100 - (100 / (1 + rs))
        
        return self
    
    def add_drawdown(self, window=252):
        """Adds drawdown and recovery metrics."""
        rolling_max = self.df['Close'].rolling(window=window, min_periods=1).max()
        self.df['drawdown'] = (self.df['Close'] - rolling_max) / rolling_max
        return self

    def add_trend_strength(self, window=20):
        """Adds ADX-like trend strength if possible, or simple slope."""
        # Simple trend proxy: distance from SMA
        self.df['dist_from_sma_20'] = (self.df['Close'] - self.df['sma_20']) / self.df['sma_20']
        return self

    def build(self):
        """Executes all feature additions and cleans up."""
        self.add_returns()
        self.add_volatility()
        self.add_momentum()
        self.add_drawdown()
        self.add_trend_strength()
        
        # Drop rows with NaN from rolling windows
        self.df.dropna(inplace=True)
        return self.df

if __name__ == "__main__":
    import os
    # For testing if data exists
    if os.path.exists("data/SPY_raw.csv"):
        df = pd.read_csv("data/SPY_raw.csv", index_col=0, parse_dates=True)
        engine = FeatureEngine(df)
        features_df = engine.build()
        features_df.to_csv("features/SPY_features.csv")
        print("Features built and saved.")
