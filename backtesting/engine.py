import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

class Backtester:
    """
    Realistic backtesting engine with costs and slippage.
    """
    def __init__(self, df, tc=0.001, slippage=0.0005, initial_capital=100000):
        self.df = df.copy()
        self.tc = tc
        self.slippage = slippage
        self.initial_capital = initial_capital
        
    def run_backtest(self, signals_col='signal', weight=1.0):
        """
        Runs backtest. signals_col should be 1 for long, 0 for flat.
        """
        self.df['position'] = self.df[signals_col].shift(1).fillna(0)
        
        # Calculate trades (0 to 1 or 1 to 0)
        self.df['trade'] = self.df['position'].diff().fillna(0).abs()
        
        # Gross returns
        self.df['daily_ret'] = self.df['Close'].pct_change()
        self.df['strategy_ret_gross'] = self.df['position'] * self.df['daily_ret']
        
        # Costs: TC + Slippage on every trade (entry and exit)
        self.df['costs'] = self.df['trade'] * (self.tc + self.slippage)
        self.df['strategy_ret_net'] = self.df['strategy_ret_gross'] - self.df['costs']
        
        # Equity Curve
        self.df['cum_ret_gross'] = (1 + self.df['strategy_ret_gross']).cumprod()
        self.df['cum_ret_net'] = (1 + self.df['strategy_ret_net']).cumprod()
        self.df['equity'] = self.initial_capital * self.df['cum_ret_net']
        
        return self.df

    def calculate_metrics(self, df):
        """Calculates performance metrics."""
        returns = df['strategy_ret_net']
        sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() != 0 else 0
        
        equity = df['equity']
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max
        max_dd = drawdown.min()
        
        final_return = (equity.iloc[-1] / equity.iloc[0]) - 1
        
        return {
            'Sharpe': sharpe,
            'Max Drawdown': max_dd,
            'Total Return': final_return,
            'Final Equity': equity.iloc[-1]
        }

if __name__ == "__main__":
    if os.path.exists("strategies/SPY_with_predictions.csv"):
        df = pd.read_csv("strategies/SPY_with_predictions.csv", index_col=0, parse_dates=True)
        
        # 1. Baseline: Buy & Hold
        df['buy_and_hold'] = 1 # Always in
        bt_bh = Backtester(df)
        df_bh = bt_bh.run_backtest(signals_col='buy_and_hold')
        df_bh = bt_bh.run_backtest(signals_col='buy_and_hold')
        
        # 2. Pure Strategy: MA Crossover
        bt_base = Backtester(df)
        df_base = bt_base.run_backtest(signals_col='signal')
        
        # 3. ML Assisted: Filter by probability
        df['ml_signal'] = ((df['signal'] == 1) & (df['prob_success'] > 0.55)).astype(int)
        # Carry signal forward until exit (when MA cross back)
        # Actually simplification: if MA > MA and ML says yes, Stay In. If MA < MA, Stay Out.
        bt_ml = Backtester(df)
        df_ml = bt_ml.run_backtest(signals_col='ml_signal')
        
        metrics_bh = bt_bh.calculate_metrics(df_bh)
        metrics_ma = bt_base.calculate_metrics(df_base)
        metrics_ml = bt_ml.calculate_metrics(df_ml)
        
        print("Metrics Comparison:")
        print("Buy & Hold:", metrics_bh)
        print("Base Strategy:", metrics_ma)
        print("ML Assisted:", metrics_ml)
        
        # Visualize
        plt.figure(figsize=(12,6))
        plt.plot(df_bh['cum_ret_net'], label='Buy & Hold')
        plt.plot(df_base['cum_ret_net'], label='Base Strategy')
        plt.plot(df_ml['cum_ret_net'], label='ML Assisted')
        plt.title("Backtest Comparison")
        plt.legend()
        # 4. Save visualization
        plt.tight_layout()
        os.makedirs("evaluation", exist_ok=True)
        plt.savefig("evaluation/backtest_comparison.png")
        plt.close()
        
        print("\n=== FINAL RESULTS SUMMARY ===")
        print(f"B&H Sharpe: {metrics_bh['Sharpe']:.3f}, MaxDD: {metrics_bh['Max Drawdown']:.3f}, Return: {metrics_bh['Total Return']:.3f}")
        print(f"MA Sharpe: {metrics_ma['Sharpe']:.3f}, MaxDD: {metrics_ma['Max Drawdown']:.3f}, Return: {metrics_ma['Total Return']:.3f}")
        print(f"ML Sharpe: {metrics_ml['Sharpe']:.3f}, MaxDD: {metrics_ml['Max Drawdown']:.3f}, Return: {metrics_ml['Total Return']:.3f}")
        print("=============================")
        print(f"Backtest comparison saved to evaluation/backtest_comparison.png")

