# Trade ML - LSTM-Based Cryptocurrency Trading Model

## Disclaimer

This is an educational project. Cryptocurrency trading involves significant risk. Use at your own discretion and never trade with capital you can't afford to lose. It's impossible to predict price action reliably.

## Overview

A machine learning trading assistant that uses Long Short-Term Memory (LSTM) neural networks to predict Bitcoin price movements and generate trading signals.

This project combines technical analysis with deep learning to:
- **Predict trading signals** (long, short, neutral) based on historical price data
- **Backtest strategies** on historical data to evaluate performance
- **Generate live trading signals** from real-time market data via Binance API

<img width="600" height="556" alt="trade_ml_lstm_architecture" src="https://github.com/user-attachments/assets/84026215-eac1-48d6-856c-9ca9504aab5a" />

## Features

- **Technical Feature Engineering**: Computes RSI, ATR, moving averages, volatility, and volume metrics
- **LSTM Neural Network**: Processes sequences of 30 candlesticks to predict market direction
- **Class Weighting**: Handles imbalanced training data for improved model performance
- **Backtesting Engine**: Simulates trading with configurable take profit and stop loss levels
- **Live Signal Streaming**: Real-time predictions from Binance market data
- **Model Persistence**: Saves trained weights and normalization parameters for reproducibility

## Project Structure

```
trade-ml/
├── dataloader.py       # Download historical data from Binance API
├── trade_model.py      # Core LSTM model and utilities
├── train.py            # Train the model
├── evaluate.py         # Final test-set classification and trading metrics
├── backtest.py         # Backtest trading strategy on historical data
├── live.py             # Stream live trading signals
├── Dockerfile          # Container image
├── docker-compose.yml  # Compose service (bind-mounts this directory)
└── data/
    ├── data.csv        # Historical market data (OHLCV)
    └── model.pt        # Trained model checkpoint
```

## Installation

### Requirements
- Python 3.8+
- PyTorch
- pandas
- numpy
- requests

### Setup

```bash
# Install dependencies
pip install torch pandas numpy requests

# Download historical data
python dataloader.py

# Train the model (requires data/data.csv)
python train.py

# Evaluate on test set
python evaluate.py

# Backtest on historical data
python backtest.py

# Backtest an inclusive date range (either bound may be omitted)
python backtest.py --start-date 2024-01-01 --end-date 2024-01-31
# Missing candles are downloaded automatically and merged into data/data.csv

# Stream live signals (requires trained model)
python live.py
```

On macOS, live signal streaming plays a distinct built-in sound when the signal changes. The initial signal is reported silently; subsequent changes to neutral, long, or short play a corresponding sound. Use `python live.py --no-sound` to disable sounds. Sound playback requires running `live.py` on macOS rather than inside Docker.

### Docker

Requires [Docker](https://docs.docker.com/get-docker/) and Docker Compose.

```bash
# Build the image
docker compose build

# Download historical data
docker compose run --rm trade python dataloader.py

# Train the model (requires data/data.csv)
docker compose run --rm trade python train.py
docker compose run --rm trade python train.py --retrain

# Evaluate on test set
docker compose run --rm trade python evaluate.py

# Backtest on historical data
docker compose run --rm trade python backtest.py

# Stream live signals (requires trained model)
docker compose run --rm trade python live.py
```

The project directory is mounted into the container, so `data/data.csv` and `data/model.pt` are written on the host and reused across runs.

Without Compose:

```bash
docker build -t trade-ml .
docker run --rm -v "$(pwd)":/app trade-ml python dataloader.py
docker run --rm -v "$(pwd)":/app trade-ml python train.py
docker run --rm -it -v "$(pwd)":/app trade-ml python live.py
```

## Configuration

Key parameters in `trade_model.py`:

```python
SEQ_LEN = 30              # Sequence length for LSTM input
BATCH_SIZE = 64           # Training batch size
EPOCHS = 10               # Number of training epochs
LR = 0.001                # Learning rate
THRESHOLD = 0.8           # Fallback for checkpoints without a saved threshold
TAKE_PROFIT = 0.005       # 0.5% take profit target
STOP_LOSS = 0.003         # 0.3% stop loss
FEE = 0.0004              # Trading fee per side
```

## Usage

### 1. Download Data
```bash
python dataloader.py
```
Downloads 100,000 1-minute BTC/USDT candles from Binance.

### 2. Train Model
```bash
python train.py              # Train if no checkpoint exists
python train.py --retrain    # Force retrain even if checkpoint exists
```

Use `--retrain` for checkpoints created before the chronological split and
price-relative feature protocol; those older checkpoints are rejected by the
evaluation and backtest commands.

### 3. Evaluate Performance
```bash
python evaluate.py
```
Displays per-class precision, recall, F1-score, confusion matrix, probability
calibration, and a fee-aware backtest on the untouched test set.

### 4. Backtest Strategy
```bash
python backtest.py
# Override the perpetual-futures assumptions
python backtest.py --leverage 40 --fee-rate 0.0004 --funding-rate 0.0001
```
Simulates isolated-margin perpetual trades. Defaults are 5x leverage, 0.04%
taker fees per side, a signed 0.01% funding rate every 8 hours, 0.5%
maintenance margin, and a 0.5% liquidation fee. Positive funding is paid by
longs and received by shorts. Leverage, fees, funding rate/interval, maintenance
margin, and liquidation fee can be overridden with command-line options.
The default 0.5% take-profit and 0.3% stop-loss also define the label outcomes.

The simulator sizes each position to `account balance × leverage`, charges
entry and exit fees, applies funding at scheduled interval boundaries, and
checks candle highs/lows for stop loss, take profit, and liquidation. When
multiple exits could occur within one candle, it assumes the adverse outcome
occurred first. Funding uses the candle close at the first bar crossing each
funding boundary; use venue-specific funding history and fee tiers for closer
estimates. These defaults are illustrative, not exchange-specific.

Signals use only completed candles before the entry candle. Both labels and
the backtest enter at that next candle's open, and the entry candle counts
toward the label horizon. If a target and stop are both touched in one candle,
the label and backtest conservatively assume the stop was hit first.

### 5. Generate Live Signals
```bash
python live.py
```
Fetches real-time data and streams trading signals (press Ctrl+C to stop).

## Model Details

**Architecture:**
- LSTM layer: 64 hidden units
- Fully connected layer: 3-class output (neutral, long, short)
- Softmax activation for probability distribution

**Features:**
- Log returns
- Volatility (10-period standard deviation)
- Volume z-score
- Price-relative moving average difference (10 vs 20-period)
- RSI (14-period)
- Price-relative ATR (14-period)
- Volume change percentage

**Labels:**
- `1`: Long signal (bullish - buy)
- `-1`: Short signal (bearish - sell)
- `0`: Neutral (no clear signal)

## Workflow

```
Data Download → Feature Engineering → Label Creation → Normalization
         ↓
Model Training → Evaluate → Backtest → Live Trading
```

## Experimental protocol

- Data is split chronologically into **70% training, 15% validation, and 15%
  test**. The final boundaries are stored in the model checkpoint so evaluation
  uses the same split after new candles are appended.
- Normalization parameters are fit on training rows only and reused unchanged
  for validation, test, backtest, and live inference.
- Labels look ahead 10 candles. The last 10 candidate labels before each split
  boundary are purged so no training or validation label can depend on the
  following split. The 30 preceding feature rows are retained as context for
  the first prediction in each later split.
- Early stopping and checkpoint selection use validation loss. Use the test set
  only for final reporting; do not choose architectures, thresholds, or
  hyperparameters based on repeated test runs.
- Training selects an entry threshold using validation-only, after-fee
  backtests. Candidates must produce positive net PnL and at least 10 completed
  trades; if no candidate qualifies, the saved threshold is 1.0 (no entries).
  This selection rule can still overfit a short validation period and is not
  evidence of future profitability. Inference and backtests use the threshold
  saved in the checkpoint; legacy checkpoints without it retain the 0.8 default.
- Evaluation reports classification and calibration metrics as well as
  after-fee backtest PnL, profit factor, annualized bar-level Sharpe ratio,
  maximum drawdown, trade count, average trade duration, and results grouped
  by volatility terciles. Regime groups are descriptive and their volatility
  cutoffs are computed from the evaluated window.
- Trading metrics are simulations, not evidence of live profitability.
  Sharpe annualization assumes a 365.25-day year and uses the median observed
  candle interval; slippage is not modeled.

## Notes

- The model uses class weighting to handle imbalanced label distribution
- Features are normalized using training-set-only statistics
- Live signals use the same normalization parameters computed during training
- Backtesting uses configurable perpetual-futures assumptions and does not model slippage
- Real trading performance may differ from backtest results

## Example Output: 

<img width="742" height="505" alt="Screenshot 2026-08-28 at 12 44 13 PM" src="https://github.com/user-attachments/assets/2f6d1431-6235-4045-b345-81bd6ebce876" />

- probs[0]: probability of NEUTRAL signal (no trade)

- probs[1]: probability of LONG signal (buy)

- probs[2]: probability of SHORT signal (sell)

In this exmaple example [0.13898478 0.01935222 0.84166306]:

13.9% chance of neutral
1.9% chance of long (buy)
84.2% chance of short (sell) ← this is the dominant prediction

The model picks the highest probability as the predicted signal. So in this case, it's predicting a SHORT signal with 84% confidence.

Then the actual trading decision is up to you. In backtests, it depends on whether that highest probability exceeds the THRESHOLD (currently 0.8 or 80%) to actually execute the trade. In this example, 84.2% > 80%, so the short signal would trigger in the backtest.

## Unit tests:

```
pytest tests
```
