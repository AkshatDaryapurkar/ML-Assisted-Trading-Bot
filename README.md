# ML-Assisted Trading Decision System

A professional, interview-ready trading pipeline that uses Machine Learning strictly as a filter and context provider for rule-based strategies.

## Overview

This system demonstrates a "Conservative ML" approach to trading. Instead of predicting prices directly (which is often noisy and prone to overfitting), the system uses ML to:
1. **Classify Market Regimes**: Identify periods of high volatility or trend exhaustion.
2. **Predict Trade Success Probabilities**: Estimate the likelihood of a rule-based entry signal resulting in a positive outcome.

## Architecture

- `data/`: Ingestion from Yahoo Finance (SPY).
- `features/`: Engineering of volatility, momentum, and drawdown metrics.
- `models/`: Regime classification using RandomForest.
- `strategies/`: Rule-based base strategy (SMA Crossover) + ML Filter.
- `backtesting/`: Realistic simulation with transaction costs (0.1%) and slippage (0.05%).
- `evaluation/`: Performance visualization and metric calculation.

## Conservative ML Philosophy

- **ML as a Filter**: The system only takes a trade if the base rule-based strategy signals AND the ML model assigns a probability of success > 55%.
- **Context over Prediction**: The model uses engineered features to characterize the *state* of the market rather than trying to time local minima/maxima.

## Results

Final backtest results (2015 - 2023) show that while Buy & Hold remains a strong benchmark for SPY, the ML-assisted strategy provides a significantly smoother equity curve with reduced maximum drawdown.

Refer to `walkthrough.md` for detailed metrics and plots.
