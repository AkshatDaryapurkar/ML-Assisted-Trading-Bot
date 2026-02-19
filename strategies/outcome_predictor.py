import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import os

class TradeOutcomePredictor:
    """
    Trains a classifier to predict the success of a trade signal from a base strategy.
    """
    def __init__(self, df):
        self.df = df.copy()
        
    def implement_strategy(self):
        """Implement a simple MA Crossover strategy (20/50)."""
        self.df['signal'] = 0
        self.df.loc[self.df['sma_20'] > self.df['sma_50'], 'signal'] = 1
        # Entries are transitions from 0/ -1 to 1
        self.df['entry_signal'] = (self.df['signal'] == 1) & (self.df['signal'].shift(1) == 0)
        return self

    def create_outcome_labels(self, horizon=5):
        """
        Creates labels: 1 if price is higher in 'horizon' days, else 0.
        Only labels rows where an entry signal exists.
        """
        self.df['future_return'] = self.df['Close'].shift(-horizon) / self.df['Close'] - 1
        self.df['outcome'] = (self.df['future_return'] > 0).astype(int)
        return self

    def train_predictor(self):
        """Trains a classifier to filter trade signals."""
        # We only train on rows where we have an entry signal
        features = ['log_return', 'vol_20', 'rsi', 'sma_20_50_ratio', 'dist_from_sma_20', 'regime_label']
        
        # Convert regime_label to dummy variables
        df_ml = pd.get_dummies(self.df[self.df['entry_signal']], columns=['regime_label'])
        
        # Ensure target is present and shift target correctly if needed (handled in create_outcome_labels)
        df_ml = df_ml.dropna(subset=['outcome'])
        
        if len(df_ml) < 20:
            print(f"Warning: Not enough trade samples ({len(df_ml)}) for training.")
            return None

        # Re-identify features after dummies
        ml_features = [c for c in df_ml.columns if any(f in c for f in features) and c != 'outcome']
        
        X = df_ml[ml_features]
        y = df_ml['outcome']
        
        split_idx = int(len(df_ml) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)
        
        print("Trade Outcome Prediction Metrics (Test Set):")
        y_pred = clf.predict(X_test)
        print(classification_report(y_test, y_pred))
        
        # Save model or use it to filter all signals
        # For the backtester, we want a 'prob_success' column
        # But we must apply dummies to the whole dataframe first
        df_all_ml = pd.get_dummies(self.df, columns=['regime_label'])
        # Handle cases where some regimes might not be in training but in all
        missing_cols = set(X.columns) - set(df_all_ml.columns)
        for c in missing_cols:
            df_all_ml[c] = 0
            
        self.df['prob_success'] = clf.predict_proba(df_all_ml[X.columns])[:, 1]
        return clf

if __name__ == "__main__":
    import os
    if os.path.exists("models/SPY_with_regimes.csv"):
        df = pd.read_csv("models/SPY_with_regimes.csv", index_col=0, parse_dates=True)
        top = TradeOutcomePredictor(df)
        top.implement_strategy()
        top.create_outcome_labels()
        top.train_predictor()
        top.df.to_csv("strategies/SPY_with_predictions.csv")
        print("Trade outcome prediction complete.")
