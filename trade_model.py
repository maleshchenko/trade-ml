"""Trade ML Model

A machine learning model for cryptocurrency trading using LSTM neural networks.
Predicts market signals (long/short/neutral) based on technical features and
implements backtesting and live trading capabilities.
"""

import logging
import os
import requests
import subprocess
import pandas as pd
import numpy as np
import time
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from config import MODEL_PATH  # noqa: F401 – re-exported for train.py / evaluate.py

logger = logging.getLogger(__name__)

# =====================
# CONFIG
# =====================
# Configuration parameters for model training, trading, and data processing
# Sequence length for LSTM input
SEQ_LEN = 30
# Batch size for training
BATCH_SIZE = 64
# Number of training epochs
EPOCHS = 10
# Learning rate for optimizer
LR = 0.001
# Probability threshold for entering trades
THRESHOLD = 0.8
# Take profit percentage
TAKE_PROFIT = 0.095 # 0.015
# Stop loss percentage (0.005 = 0.5% adverse price move)
STOP_LOSS = 0.1 # 0.005
# Trading fee per side
FEE = 0.0004
# Perpetual futures backtest assumptions
DEFAULT_LEVERAGE = 5.0
DEFAULT_FUNDING_RATE = 0.0001
DEFAULT_FUNDING_INTERVAL_HOURS = 8.0
DEFAULT_MAINTENANCE_MARGIN_RATE = 0.005
DEFAULT_LIQUIDATION_FEE_RATE = 0.005
INITIAL_BALANCE = 1000.0

# Live signal configuration
BASE_URL = "https://api.binance.com/api/v3/klines"
REALTIME_SYMBOL = "BTCUSDT"
REALTIME_INTERVAL = "1m"
REALTIME_UPDATES = 5
REALTIME_SLEEP = 60
SIGNAL_SOUNDS = {
    "neutral": "/System/Library/Sounds/Ping.aiff",
    "long": "/System/Library/Sounds/Hero.aiff",
    "short": "/System/Library/Sounds/Basso.aiff",
}

# Feature columns used by the model
FEATURE_COLS = [
    "return",
    "volatility",
    "volume_z",
    "ma_diff",
    "rsi",
    "atr",
    "volume_change",
]

# =====================
# FEATURE ENGINEERING
# =====================
# Functions to compute technical indicators and normalize features

def compute_rsi(series, period=14):
    """Calculate Relative Strength Index (RSI) indicator."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_atr(df, period=14):
    """Calculate Average True Range (ATR) volatility indicator."""
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def add_features(df):
    """Compute technical features used by the model.
    
    Creates log returns, volatility, volume metrics, moving averages, RSI, and ATR.
    """
    df = df.copy()
    # Log returns for capturing percentage price changes
    df["return"] = np.log(df["close"] / df["close"].shift(1))
    # Volatility of returns over 10 periods
    df["volatility"] = df["return"].rolling(10).std()
    # Standardized volume (z-score)
    df["volume_z"] = (df["volume"] - df["volume"].rolling(20).mean()) / (
        df["volume"].rolling(20).std() + 1e-9
    )
    # Moving averages and their difference (trend indicator)
    df["ma10"] = df["close"].rolling(10).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma_diff"] = df["ma10"] - df["ma20"]
    # Volume change percentage
    df["volume_change"] = df["volume"].pct_change().replace([np.inf, -np.inf], 0.0)
    # Technical indicators
    df["rsi"] = compute_rsi(df["close"], period=14)
    df["atr"] = compute_atr(df, period=14)
    df = df.dropna().reset_index(drop=True)
    return df


def normalize_features(df, means=None, stds=None):
    """Normalize features to zero mean and unit variance.
    
    Uses provided normalization parameters or computes them from data.
    """
    df = df.copy()
    if means is None or stds is None:
        means = {col: df[col].mean() for col in FEATURE_COLS}
        stds = {col: df[col].std() + 1e-9 for col in FEATURE_COLS}

    for col in FEATURE_COLS:
        df[col] = (df[col] - means[col]) / stds[col]

    return df


def compute_normalization_params(df):
    """Compute mean and std deviation for each feature."""
    means = {col: df[col].mean() for col in FEATURE_COLS}
    stds = {col: df[col].std() + 1e-9 for col in FEATURE_COLS}
    return means, stds


def save_checkpoint(model, means, stds, path=None):
    """Save model weights and normalization parameters to disk."""
    if path is None:
        path = MODEL_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "means": means,
        "stds": stds,
    }
    torch.save(checkpoint, path)
    logger.info(f"Saved model checkpoint to {path}")


def load_checkpoint(model, path=None):
    """Load model weights and normalization parameters from disk."""
    if path is None:
        path = MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model checkpoint not found at {path}")
    try:
        checkpoint = torch.load(path, map_location=torch.device("cpu"), weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=torch.device("cpu"))
    model.load_state_dict(checkpoint["model_state"])
    logger.info(f"Loaded model checkpoint from {path}")
    return checkpoint["means"], checkpoint["stds"]

# =====================
# LABELING
# =====================
# Functions to create trading labels for supervised learning

def create_labels(df, horizon=10, target=0.005, stop=0.003):
    """Create labels based on future price movements.
    
    Labels are assigned as: 1 (long signal), -1 (short signal), 0 (neutral).
    A signal is generated only if the target profit is reached BEFORE the stop
    loss within the next `horizon` bars. The future bars are walked in order;
    if the target and stop are both touched inside the same bar, the stop is
    assumed to have been hit first (conservative). The last `horizon` rows
    have an incomplete lookahead window and are dropped.
    """
    df = df.copy()
    n = len(df)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    entry = df["close"].to_numpy(dtype=float)

    # Outcome per entry: 0 = undecided, 1 = target hit first, -1 = stop hit first
    long_state = np.zeros(n, dtype=int)
    short_state = np.zeros(n, dtype=int)

    for k in range(1, horizon + 1):
        # Bar i + k aligned to row i (NaN where it does not exist)
        future_high = np.full(n, np.nan)
        future_low = np.full(n, np.nan)
        future_high[: n - k] = highs[k:]
        future_low[: n - k] = lows[k:]

        with np.errstate(invalid="ignore"):
            up_move = (future_high - entry) / entry
            down_move = (entry - future_low) / entry
            # Long: profit on the way up, loss on the way down
            long_target = up_move > target
            long_stop = down_move >= stop
            # Short: profit on the way down, loss on the way up
            short_target = down_move > target
            short_stop = up_move >= stop

        undecided = long_state == 0
        long_state[undecided & long_stop] = -1
        long_state[undecided & ~long_stop & long_target] = 1

        undecided = short_state == 0
        short_state[undecided & short_stop] = -1
        short_state[undecided & ~short_stop & short_target] = 1

    df["label"] = 0
    df.loc[long_state == 1, "label"] = 1
    # If both sides resolved as a win (very large bars), keep neutral
    df.loc[(short_state == 1) & (long_state != 1), "label"] = -1

    # Drop rows whose lookahead window is incomplete
    df = df.iloc[: max(n - horizon, 0)]
    df = df.dropna().reset_index(drop=True)
    return df

# =====================
# DATASET
# =====================
# PyTorch Dataset class for loading training data

class TradingDataset(Dataset):
    """Dataset for LSTM trading model.
    
    Each sample consists of SEQ_LEN time steps of features and a label.
    Labels are converted to 3 classes: 0=neutral, 1=long, 2=short.
    """
    def __init__(self, df):
        self.features = df[FEATURE_COLS].values
        self.labels = df["label"].values

    def __len__(self):
        return len(self.features) - SEQ_LEN

    def __getitem__(self, idx):
        # Extract a sequence of SEQ_LEN time steps
        x = self.features[idx : idx + SEQ_LEN]
        y = self.labels[idx + SEQ_LEN]
        # Convert labels: 0=neutral, 1=long, 2=short
        y_class = 0 if y == 0 else (1 if y == 1 else 2)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y_class, dtype=torch.long)

# =====================
# MODEL
# =====================
# LSTM neural network for trading signal prediction

class LSTMModel(nn.Module):
    """LSTM model for predicting market signals.
    
    Architecture:
    - LSTM layer: processes sequences of technical features
    - Fully connected layer: maps LSTM output to 3 class logits

    forward() returns raw logits, which is what nn.CrossEntropyLoss expects
    (it applies log-softmax internally). Use predict_proba() at inference
    time to get a probability distribution over classes.
    """
    def __init__(self, input_size=len(FEATURE_COLS), hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 3)  # 3 classes: neutral, long, short

    def forward(self, x):
        # LSTM processes the entire sequence
        out, _ = self.lstm(x)
        # Use only the last output of the sequence
        out = out[:, -1, :]
        # Fully connected layer produces raw class logits
        return self.fc(out)

    def predict_proba(self, x):
        """Return softmax probabilities (neutral, long, short) for inference."""
        return torch.softmax(self.forward(x), dim=1)

# =====================
# TRAIN
# =====================
# Training functions and utilities

def compute_class_weights(labels):
    """Compute weights to handle class imbalance.
    
    Gives higher weight to underrepresented classes.
    """
    class_ids = np.array([0 if y == 0 else 1 if y == 1 else 2 for y in labels])
    counts = np.bincount(class_ids, minlength=3)
    weights = np.array([len(class_ids) / (count + 1e-9) for count in counts], dtype=np.float32)
    return torch.tensor(weights, dtype=torch.float32)


def train_model(model, dataloader, class_weights=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(weight=class_weights) if class_weights is not None else nn.CrossEntropyLoss()
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0
        for x, y in dataloader:
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        logger.info(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")


def label_to_class(labels):
    """Convert raw labels to class indices (0, 1, 2)."""
    return np.array([0 if y == 0 else 1 if y == 1 else 2 for y in labels], dtype=int)


def predict_dataset(model, df):
    """Generate predictions for an entire dataset.
    
    Returns true labels and predicted class indices.
    """
    model.eval()
    features = df[FEATURE_COLS].values
    y_true = label_to_class(df["label"].values[SEQ_LEN:])
    predictions = []

    with torch.no_grad():
        # Make predictions for each position in the dataset
        for i in range(SEQ_LEN, len(df)):
            x = torch.tensor(features[i - SEQ_LEN : i], dtype=torch.float32).unsqueeze(0)
            probs = model.predict_proba(x)[0].detach().numpy()
            # Take the class with highest probability
            predictions.append(int(np.argmax(probs)))

    return y_true, np.array(predictions)


def classification_report(y_true, y_pred):
    """Generate precision, recall, and F1 scores for each class.
    
    Returns confusion matrix and per-class metrics.
    """
    num_classes = 3
    labels = ["neutral", "long", "short"]
    # Build confusion matrix
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    # Calculate metrics for each class
    report = []
    for i in range(num_classes):
        tp = cm[i, i]  # True positives
        fp = cm[:, i].sum() - tp  # False positives
        fn = cm[i, :].sum() - tp  # False negatives
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        support = cm[i, :].sum()
        report.append((labels[i], precision, recall, f1, support))

    return cm, report

# =====================
# BACKTEST
# =====================
# Functions for historical performance evaluation

def backtest(
    model,
    df,
    leverage=DEFAULT_LEVERAGE,
    fee_rate=FEE,
    funding_rate=DEFAULT_FUNDING_RATE,
    funding_interval_hours=DEFAULT_FUNDING_INTERVAL_HOURS,
    maintenance_margin_rate=DEFAULT_MAINTENANCE_MARGIN_RATE,
    liquidation_fee_rate=DEFAULT_LIQUIDATION_FEE_RATE,
    initial_balance=INITIAL_BALANCE,
):
    """Simulate isolated-margin perpetual trades with fees, funding, and liquidation."""
    numeric_settings = (
        leverage,
        fee_rate,
        funding_rate,
        funding_interval_hours,
        maintenance_margin_rate,
        liquidation_fee_rate,
        initial_balance,
    )
    if not all(np.isfinite(value) for value in numeric_settings):
        raise ValueError("backtest settings must be finite")
    if leverage <= 0:
        raise ValueError("leverage must be positive")
    if fee_rate < 0 or liquidation_fee_rate < 0:
        raise ValueError("fee rates must be non-negative")
    if leverage * fee_rate >= 1:
        raise ValueError("entry fee at the selected leverage must be below initial margin")
    if funding_interval_hours <= 0:
        raise ValueError("funding_interval_hours must be positive")
    if not 0 <= maintenance_margin_rate < 1:
        raise ValueError("maintenance_margin_rate must be in [0, 1)")
    if initial_balance <= 0:
        raise ValueError("initial_balance must be positive")

    required_columns = {"timestamp", "open", "high", "low", "close", *FEATURE_COLS}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"backtest data missing columns: {sorted(missing_columns)}")
    if len(df) <= SEQ_LEN:
        raise ValueError(f"backtest data must contain more than {SEQ_LEN} rows")

    model.eval()
    features = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    if not all(np.isfinite(values).all() for values in (opens, highs, lows, closes)):
        raise ValueError("backtest OHLC prices must be finite")
    if any((values <= 0).any() for values in (opens, highs, lows, closes)):
        raise ValueError("backtest OHLC prices must be positive")
    if (highs < np.maximum.reduce((opens, lows, closes))).any():
        raise ValueError("backtest high prices must be at least open, low, and close")
    if (lows > np.minimum.reduce((opens, highs, closes))).any():
        raise ValueError("backtest low prices must be at most open, high, and close")
    if not np.isfinite(features).all():
        raise ValueError("backtest features must be finite")

    timestamps = df["timestamp"]
    if pd.api.types.is_numeric_dtype(timestamps):
        timestamp_seconds = pd.to_numeric(timestamps, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(timestamp_seconds).all():
            raise ValueError("backtest timestamps must be valid")
        if np.max(np.abs(timestamp_seconds)) > 1e11:
            timestamp_seconds /= 1000.0
    else:
        parsed_timestamps = pd.to_datetime(timestamps, utc=True, errors="coerce")
        if parsed_timestamps.isna().any():
            raise ValueError("backtest timestamps must be valid")
        timestamp_seconds = parsed_timestamps.astype("int64").to_numpy(dtype=float) / 1e9
    if (np.diff(timestamp_seconds) <= 0).any():
        raise ValueError("backtest timestamps must be strictly increasing")

    balance = float(initial_balance)
    side = 0
    quantity = 0.0
    entry_price = 0.0
    position_start_balance = 0.0
    next_funding_time = 0.0
    trades = []
    liquidations = 0
    funding_interval_seconds = funding_interval_hours * 3600.0

    def finish_trade(exit_price, reason):
        nonlocal balance, side, quantity, entry_price, position_start_balance
        nonlocal liquidations
        if reason == "liquidation":
            equity_at_liquidation = balance + side * quantity * (
                exit_price - entry_price
            )
            liquidation_fee = quantity * exit_price * liquidation_fee_rate
            balance = max(0.0, equity_at_liquidation - liquidation_fee)
            liquidations += 1
        else:
            gross_pnl = side * quantity * (exit_price - entry_price)
            exit_fee = quantity * exit_price * fee_rate
            balance += gross_pnl - exit_fee
        trades.append((balance - position_start_balance) / position_start_balance)
        side = 0
        quantity = 0.0
        entry_price = 0.0
        position_start_balance = 0.0

    for i in range(SEQ_LEN, len(df)):
        was_flat = side == 0
        if not was_flat:
            while next_funding_time <= timestamp_seconds[i]:
                funding_payment = (
                    side * quantity * closes[i] * funding_rate
                )
                balance -= funding_payment
                next_funding_time += funding_interval_seconds

            if side == 1:
                liquidation_price = (
                    quantity * entry_price - balance
                ) / (quantity * (1 - maintenance_margin_rate))
                stop_price = entry_price * (1 - STOP_LOSS)
                target_price = entry_price * (1 + TAKE_PROFIT)
                if liquidation_price > 0 and lows[i] <= liquidation_price:
                    finish_trade(min(opens[i], liquidation_price), "liquidation")
                elif lows[i] <= stop_price:
                    finish_trade(min(opens[i], stop_price), "stop_loss")
                elif highs[i] >= target_price:
                    finish_trade(max(opens[i], target_price), "take_profit")
            else:
                liquidation_price = (
                    balance + quantity * entry_price
                ) / (quantity * (1 + maintenance_margin_rate))
                stop_price = entry_price * (1 + STOP_LOSS)
                target_price = entry_price * (1 - TAKE_PROFIT)
                if highs[i] >= liquidation_price:
                    finish_trade(max(opens[i], liquidation_price), "liquidation")
                elif highs[i] >= stop_price:
                    finish_trade(max(opens[i], stop_price), "stop_loss")
                elif lows[i] <= target_price:
                    finish_trade(min(opens[i], target_price), "take_profit")

        if was_flat and side == 0 and i < len(df) - 1 and balance > 0:
            x = torch.tensor(
                features[i - SEQ_LEN : i], dtype=torch.float32
            ).unsqueeze(0)
            with torch.no_grad():
                probs = model.predict_proba(x)[0].detach().cpu().numpy()
            long_prob, short_prob = probs[1], probs[2]
            if long_prob > THRESHOLD and long_prob > short_prob:
                side = 1
            elif short_prob > THRESHOLD and short_prob > long_prob:
                side = -1
            if side:
                entry_price = closes[i]
                position_start_balance = balance
                quantity = balance * leverage / entry_price
                balance -= quantity * entry_price * fee_rate
                next_funding_time = (
                    np.floor(timestamp_seconds[i] / funding_interval_seconds) + 1
                ) * funding_interval_seconds

    if side:
        finish_trade(closes[-1], "close")

    result = {
        "final_balance": balance,
        "total_return": balance / initial_balance - 1,
        "trades": len(trades),
        "average_trade_return": float(np.mean(trades)) if trades else 0.0,
        "win_rate": float(np.mean(np.asarray(trades) > 0)) if trades else 0.0,
        "liquidations": liquidations,
    }
    logger.info("Final balance: %.2f", result["final_balance"])
    logger.info("Total return: %.2f%%", result["total_return"] * 100)
    logger.info("Trades: %d (liquidations: %d)", result["trades"], liquidations)
    if trades:
        logger.info("Avg trade return: %.2f%%", result["average_trade_return"] * 100)
        logger.info("Win rate: %.2f", result["win_rate"])
    return result

# =====================
# LIVE SIGNALS
# =====================
# Functions for real-time trading signal generation

def fetch_latest_klines(symbol, interval, limit=SEQ_LEN + 1):
    """Fetch candlestick data from Binance API."""
    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": limit,
    }
    response = requests.get(BASE_URL, params=params, timeout=10)
    data = response.json()
    if isinstance(data, dict) and "code" in data:
        raise RuntimeError(f"Binance API error: {data}")
    return data


def format_klines(raw):
    """Parse and format Binance kline data into DataFrame."""
    df = pd.DataFrame(raw, columns=[
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "qav",
        "num_trades",
        "taker_base_vol",
        "taker_quote_vol",
        "ignore",
    ])
    # Keep only the columns we need
    df = df[["open_time", "open", "high", "low", "close", "volume"]]
    df.columns = ["timestamp", "open", "high", "low", "close", "volume"]
    # Convert timestamp from milliseconds to seconds
    df["timestamp"] = (df["timestamp"] // 1000).astype(int)
    # Convert price and volume to float
    df[["open", "high", "low", "close", "volume"]] = df[
        ["open", "high", "low", "close", "volume"]
    ].astype(float)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def normalize_live_features(df, means, stds):
    """Normalize live features using precomputed statistics."""
    return normalize_features(df, means, stds)


def decode_signal(probs):
    """Convert probability array to signal string."""
    idx = int(np.argmax(probs))
    return ["neutral", "long", "short"][idx]


def play_signal_change_sound(signal):
    """Play the macOS sound assigned to a trading signal."""
    if os.uname().sysname != "Darwin":
        raise OSError("Signal change sounds are supported only on macOS.")
    subprocess.run(["afplay", SIGNAL_SOUNDS[signal]], check=True)


def stream_live_signals(
    model,
    means,
    stds,
    symbol=REALTIME_SYMBOL,
    interval=REALTIME_INTERVAL,
    sleep_seconds=REALTIME_SLEEP,
    sound_enabled=True,
):
    """Stream live trading signals from Binance market data.
    
    Fetches latest candles, computes features, and generates trading signals periodically.
    Plays a sound for each signal change when sound_enabled is True.
    """
    logger.info(f"Starting live signal stream for {symbol} on {interval} interval")
    logger.info("Press Ctrl+C to stop.")
    update = 0
    previous_signal = None
    while True:
        try:
            # Fetch latest market data from Binance
            raw = fetch_latest_klines(symbol, interval, limit=100)
            live_df = format_klines(raw)
            live_df = add_features(live_df)
            live_df = normalize_live_features(live_df, means, stds)

            if len(live_df) < SEQ_LEN:
                logger.warning("Not enough live data to generate a signal yet.")
                time.sleep(sleep_seconds)
                continue

            # Generate prediction using latest sequence
            x = torch.tensor(
                live_df[FEATURE_COLS].iloc[-SEQ_LEN:].values,
                dtype=torch.float32,
            ).unsqueeze(0)
            model.eval()
            with torch.no_grad():
                probs = model.predict_proba(x)[0].numpy()
            signal = decode_signal(probs)
            if sound_enabled and previous_signal is not None and signal != previous_signal:
                play_signal_change_sound(signal)
            previous_signal = signal
            last_price = live_df["close"].iloc[-1]
            update += 1
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            logger.warning(f"[{current_time}] [{update}] Price: {last_price:.2f}, Signal: {signal}, probs: {probs}")
            time.sleep(sleep_seconds)
        except KeyboardInterrupt:
            logger.info("\nLive signal stream interrupted.")
            break

    logger.info("Live signal stream complete.")