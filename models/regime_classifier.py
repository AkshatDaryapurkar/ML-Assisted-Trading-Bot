import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import os

class RegimeClassifier:
    """
    Classifies market regimes based on volatility and trend indicators.
    """
    def __init__(self, df):
        self.df = df.copy()
        
    def create_labels(self):
        """
        Creates heuristic labels for market regimes:
        - 0: Low Vol, Bullish (Quiet Bull)
        - 1: Low Vol, Bearish (Quiet Bear)
        - 2: High Vol (Volatile / Uncertain)
        """
        vol_threshold = self.df['vol_20'].median()
        
        conditions = [
            (self.df['vol_20'] <= vol_threshold) & (self.df['Close'] > self.df['sma_50']),
            (self.df['vol_20'] <= vol_threshold) & (self.df['Close'] <= self.df['sma_50']),
            (self.df['vol_20'] > vol_threshold)
        ]
        choices = ['Bullish', 'Bearish', 'Volatile']
        self.df['regime_label'] = np.select(conditions, choices, default='Volatile')
        return self

    def train_model(self):
        """
        Trains a Random Forest classifier to predict the regime based on current features.
        """
        features = ['log_return', 'vol_10', 'vol_20', 'vol_50', 'sma_20_50_ratio', 'rsi', 'drawdown', 'dist_from_sma_20']
        X = self.df[features]
        y = self.df['regime_label']
        
        # Split data chronologically to avoid lookahead bias
        split_idx = int(len(self.df) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)
        
        self.df['predicted_regime'] = clf.predict(X)
        self.feature_importances = pd.Series(clf.feature_importances_, index=features)
        
        print(f"Model Training Accuracy (Train): {clf.score(X_train, y_train):.2f}")
        print(f"Model Training Accuracy (Test): {clf.score(X_test, y_test):.2f}")
        return clf

    def visualize_regimes(self, output_path="evaluation/regimes.png"):
        """Visualizes predicted regimes on the price chart."""
        plt.figure(figsize=(15, 7))
        colors = {'Bullish': 'green', 'Bearish': 'red', 'Volatile': 'orange'}
        
        for regime, color in colors.items():
            mask = self.df['predicted_regime'] == regime
            plt.scatter(self.df.index[mask], self.df['Close'][mask], c=color, label=regime, s=10)
            
        plt.title("Market Regimes Classification")
        plt.legend()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path)
        print(f"Regime visualization saved to {output_path}")

if __name__ == "__main__":
    if os.path.exists("features/SPY_features.csv"):
        df = pd.read_csv("features/SPY_features.csv", index_col=0, parse_dates=True)
        rc = RegimeClassifier(df)
        rc.create_labels()
        rc.train_model()
        rc.visualize_regimes()
        rc.df.to_csv("models/SPY_with_regimes.csv")
        print("Regime classification complete.")
