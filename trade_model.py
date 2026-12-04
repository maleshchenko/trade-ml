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
import copy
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
LABEL_HORIZON = 10
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
PIPELINE_VERSION = 2
# Batch size for training
BATCH_SIZE = 64
# Number of training epochs
EPOCHS = 10
EARLY_STOPPING_PATIENCE = 3
# Learning rate for optimizer
LR = 0.001
# Probability threshold for entering trades
THRESHOLD = 0.8
THRESHOLD_CANDIDATES = tuple(
    float(value) for value in np.round(np.arange(0.3, 0.801, 0.025), 3)
)
MIN_CALIBRATION_TRADES = 10
# Take profit percentage
TAKE_PROFIT = 0.005
# Stop loss percentage
STOP_LOSS = 0.003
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
    df["ma_diff"] = (df["ma10"] - df["ma20"]) / df["close"]
    # Volume change percentage
    df["volume_change"] = df["volume"].pct_change().replace([np.inf, -np.inf], 0.0)
    # Technical indicators
    df["rsi"] = compute_rsi(df["close"], period=14)
    df["atr"] = compute_atr(df, period=14) / df["close"]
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


def save_checkpoint(model, means, stds, path=None, metadata=None):
    """Save model weights and normalization parameters to disk."""
    if path is None:
        path = MODEL_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "means": means,
        "stds": stds,
        "metadata": metadata or {},
    }
    torch.save(checkpoint, path)
    logger.info(f"Saved model checkpoint to {path}")


def load_checkpoint(model, path=None, return_metadata=False):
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
    if return_metadata:
        return checkpoint["means"], checkpoint["stds"], checkpoint.get("metadata", {})
    return checkpoint["means"], checkpoint["stds"]

# =====================
# LABELING
# =====================
# Functions to create trading labels for supervised learning

def create_labels(
    df,
    horizon=LABEL_HORIZON,
    target=TAKE_PROFIT,
    stop=STOP_LOSS,
):
    """Create labels based on future price movements.

    Labels are assigned as: 1 (long signal), -1 (short signal), 0 (neutral).
    Entry is at the next candle's open. A signal is generated only if the
    target profit is reached BEFORE the stop loss within the entry candle and
    the following `horizon - 1` bars. The bars are walked in order;
    if the target and stop are both touched inside the same bar, the stop is
    assumed to have been hit first (conservative). Rows without a full
    entry-and-outcome window are dropped.
    """
    df = df.copy()
    n = len(df)
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if horizon > n:
        df["label"] = pd.Series(index=df.index, dtype=int)
        return df.iloc[:0].reset_index(drop=True)

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    entry = df["open"].to_numpy(dtype=float)

    # Outcome per entry: 0 = undecided, 1 = target hit first, -1 = stop hit first
    long_state = np.zeros(n, dtype=int)
    short_state = np.zeros(n, dtype=int)

    for k in range(horizon):
        # Entry candle + subsequent bars aligned to the entry row.
        future_high = np.full(n, np.nan)
        future_low = np.full(n, np.nan)
        future_high[: n - k] = highs[k:]
        future_low[: n - k] = lows[k:]

        with np.errstate(invalid="ignore"):
            up_move = (future_high - entry) / entry
            down_move = (entry - future_low) / entry
            # Long: profit on the way up, loss on the way down
            long_target = up_move >= target
            long_stop = down_move >= stop
            # Short: profit on the way down, loss on the way up
            short_target = down_move >= target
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

    # Keep rows with a full horizon including the entry candle.
    df = df.iloc[: max(n - horizon + 1, 0)]
    df = df.dropna().reset_index(drop=True)
    return df


def prepare_temporal_splits(
    df,
    means=None,
    stds=None,
    split_indices=None,
    horizon=LABEL_HORIZON,
):
    """Create chronological train/validation/test data with purged labels.

    Validation and test frames include the preceding ``SEQ_LEN`` feature rows
    as model context, but their labels begin only at their respective split.
    Normalization is fit on train rows only.
    """
    if (means is None) != (stds is None):
        raise ValueError("means and stds must either both be provided or both be omitted")
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    df = df.copy()
    if "timestamp" in df:
        timestamps = df["timestamp"]
        if pd.api.types.is_numeric_dtype(timestamps):
            unit = "ms" if timestamps.abs().max() > 1e11 else "s"
            timestamps = pd.to_datetime(timestamps, unit=unit, utc=True, errors="coerce")
        else:
            timestamps = pd.to_datetime(timestamps, utc=True, errors="coerce")
        if timestamps.isna().any():
            raise ValueError("training timestamps must be valid")
        df = df.assign(_sort_timestamp=timestamps).sort_values(
            "_sort_timestamp", kind="stable"
        ).drop(columns="_sort_timestamp").reset_index(drop=True)

    labeled = create_labels(add_features(df), horizon=horizon)
    if split_indices is None:
        train_boundary = int(len(labeled) * TRAIN_FRACTION)
        validation_boundary = int(
            len(labeled) * (TRAIN_FRACTION + VALIDATION_FRACTION)
        )
    else:
        train_boundary = int(split_indices["train_boundary"])
        validation_boundary = int(split_indices["validation_boundary"])
        if split_indices.get("horizon", horizon) != horizon:
            raise ValueError("checkpoint label horizon does not match requested horizon")

    train_end = train_boundary - horizon
    validation_end = validation_boundary - horizon
    if (
        train_end <= SEQ_LEN
        or validation_boundary <= train_boundary
        or validation_end <= train_boundary
        or len(labeled) <= validation_boundary
    ):
        raise ValueError("not enough labeled data for chronological train/validation/test splits")

    train_rows = labeled.iloc[:train_end].copy()
    if means is None:
        means, stds = compute_normalization_params(train_rows)
    normalized = normalize_features(labeled, means, stds)

    train_df = normalized.iloc[:train_end].copy()
    validation_df = normalized.iloc[
        max(0, train_boundary - SEQ_LEN) : validation_end
    ].copy()
    test_df = normalized.iloc[
        max(0, validation_boundary - SEQ_LEN) :
    ].copy()
    return train_df, validation_df, test_df, means, stds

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
    - Softmax layer: converts logits to class probabilities
    """
    def __init__(self, input_size=len(FEATURE_COLS), hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 3)  # 3 classes: neutral, long, short
        self.softmax = nn.Softmax(dim=1)

    def forward_logits(self, x):
        # LSTM processes the entire sequence
        out, _ = self.lstm(x)
        # Use only the last output of the sequence
        out = out[:, -1, :]
        # Fully connected layer produces raw class logits
        return self.fc(out)

    def forward(self, x):
        return self.softmax(self.forward_logits(x))

    def predict_proba(self, x):
        """Return softmax probabilities (neutral, long, short) for inference."""
        return self(x)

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


def train_model(
    model,
    dataloader,
    class_weights=None,
    validation_dataloader=None,
    patience=EARLY_STOPPING_PATIENCE,
):
    if validation_dataloader is not None and patience <= 0:
        raise ValueError("patience must be positive when validation is enabled")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(weight=class_weights) if class_weights is not None else nn.CrossEntropyLoss()
    validation_criterion = nn.CrossEntropyLoss()
    history = []
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        sample_count = 0
        for x, y in dataloader:
            optimizer.zero_grad()
            preds = model.forward_logits(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            sample_count += len(y)

        if sample_count == 0:
            raise ValueError("training dataloader must contain at least one batch")
        epoch_metrics = {"train_loss": total_loss / sample_count}
        log_message = f"Epoch {epoch + 1}, Train loss: {epoch_metrics['train_loss']:.4f}"

        if validation_dataloader is not None:
            model.eval()
            validation_loss = 0.0
            validation_count = 0
            with torch.no_grad():
                for x, y in validation_dataloader:
                    loss = validation_criterion(model.forward_logits(x), y)
                    validation_loss += loss.item() * len(y)
                    validation_count += len(y)
            if validation_count == 0:
                raise ValueError("validation dataloader must contain at least one batch")
            epoch_metrics["validation_loss"] = validation_loss / validation_count
            log_message += f", Validation loss: {epoch_metrics['validation_loss']:.4f}"

            if epoch_metrics["validation_loss"] < best_loss:
                best_loss = epoch_metrics["validation_loss"]
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        history.append(epoch_metrics)
        logger.info(log_message)
        if (
            validation_dataloader is not None
            and epochs_without_improvement >= patience
        ):
            logger.info("Early stopping after epoch %d", epoch + 1)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        history[best_epoch - 1]["selected"] = True
    return history


def label_to_class(labels):
    """Convert raw labels to class indices (0, 1, 2)."""
    return np.array([0 if y == 0 else 1 if y == 1 else 2 for y in labels], dtype=int)


def predict_dataset(model, df, return_probabilities=False):
    """Generate predictions for an entire dataset.
    
    Returns true labels and predicted class indices.
    """
    model.eval()
    features = df[FEATURE_COLS].values
    y_true = label_to_class(df["label"].values[SEQ_LEN:])
    predictions = []
    probabilities = []

    with torch.no_grad():
        # Make predictions for each position in the dataset
        for i in range(SEQ_LEN, len(df)):
            x = torch.tensor(features[i - SEQ_LEN : i], dtype=torch.float32).unsqueeze(0)
            probs = model(x)[0].detach().numpy()
            # Take the class with highest probability
            predictions.append(int(np.argmax(probs)))
            probabilities.append(probs)

    if return_probabilities:
        return y_true, np.array(predictions), np.asarray(probabilities)
    return y_true, np.array(predictions)


def calibrate_entry_threshold(
    model,
    validation_df,
    thresholds=THRESHOLD_CANDIDATES,
    min_trades=MIN_CALIBRATION_TRADES,
    fee_rate=FEE,
):
    """Choose a probability threshold by validation net PnL after fees.

    Thresholds with fewer than ``min_trades`` completed validation trades are
    excluded. If no threshold yields positive net PnL with enough trades,
    return 1.0, which disables entries under the strict ``>`` comparison.
    """
    if min_trades <= 0:
        raise ValueError("min_trades must be positive")
    thresholds = tuple(float(value) for value in thresholds)
    if not thresholds or not all(
        np.isfinite(value) and 0 <= value <= 1 for value in thresholds
    ):
        raise ValueError("thresholds must be non-empty values between 0 and 1")
    if not np.isfinite(fee_rate) or fee_rate < 0:
        raise ValueError("fee_rate must be finite and non-negative")

    _, _, probabilities = predict_dataset(
        model, validation_df, return_probabilities=True
    )
    results = []
    for threshold in thresholds:
        metrics = backtest(
            model,
            validation_df,
            threshold=threshold,
            probabilities=probabilities,
            fee_rate=fee_rate,
        )
        results.append((threshold, metrics))

    eligible = [
        (threshold, metrics)
        for threshold, metrics in results
        if metrics["trades"] >= min_trades and metrics["net_pnl"] > 0
    ]
    if not eligible:
        logger.warning(
            "No entry threshold achieved positive validation PnL with at least "
            "%d completed trades; disabling entries until recalibration.",
            min_trades,
        )
        return {
            "threshold": 1.0,
            "trades": 0,
            "net_pnl": 0.0,
            "profit_factor": None,
            "max_drawdown": 0.0,
            "fee_rate": float(fee_rate),
        }

    threshold, selected = max(
        eligible,
        key=lambda item: (
            item[1]["net_pnl"],
            -item[1]["max_drawdown"],
            item[0],
        ),
    )
    return {
        "threshold": float(threshold),
        "trades": int(selected["trades"]),
        "net_pnl": float(selected["net_pnl"]),
        "profit_factor": (
            float(selected["profit_factor"])
            if selected["profit_factor"] is not None
            else None
        ),
        "max_drawdown": float(selected["max_drawdown"]),
        "fee_rate": float(fee_rate),
    }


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


def expected_calibration_error(y_true, probabilities, n_bins=10):
    """Return top-label expected calibration error for multiclass predictions."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape != (len(y_true), 3):
        raise ValueError("probabilities must have shape (len(y_true), 3)")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    if len(y_true) == 0:
        raise ValueError("calibration metrics require at least one prediction")

    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y_true
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for bin_index in range(n_bins):
        in_bin = (confidence >= bin_edges[bin_index]) & (
            confidence < bin_edges[bin_index + 1]
        )
        if bin_index == n_bins - 1:
            in_bin |= confidence == bin_edges[-1]
        if in_bin.any():
            error += in_bin.mean() * abs(
                correct[in_bin].mean() - confidence[in_bin].mean()
            )
    return float(error)


def multiclass_brier_score(y_true, probabilities):
    """Return the mean multiclass Brier score (lower is better)."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape != (len(y_true), 3):
        raise ValueError("probabilities must have shape (len(y_true), 3)")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if len(y_true) == 0:
        raise ValueError("calibration metrics require at least one prediction")
    one_hot = np.eye(3)[y_true]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))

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
    threshold=THRESHOLD,
    probabilities=None,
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
        threshold,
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
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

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
    if probabilities is not None:
        probabilities = np.asarray(probabilities, dtype=float)
        expected_shape = (len(df) - SEQ_LEN, 3)
        if probabilities.shape != expected_shape:
            raise ValueError(
                f"backtest probabilities must have shape {expected_shape}"
            )
        if not np.isfinite(probabilities).all():
            raise ValueError("backtest probabilities must be finite")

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
    trade_returns = []
    trade_pnls = []
    trade_durations = []
    trade_regimes = []
    current_regime = None
    liquidations = 0
    funding_interval_seconds = funding_interval_hours * 3600.0
    test_volatility = df["volatility"].to_numpy(dtype=float)[SEQ_LEN:]
    volatility_terciles = np.quantile(test_volatility, [1 / 3, 2 / 3])
    equity_curve = [balance]

    def finish_trade(exit_price, reason, exit_index):
        nonlocal balance, side, quantity, entry_price, position_start_balance
        nonlocal liquidations, current_regime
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
        trade_pnl = balance - position_start_balance
        trade_pnls.append(trade_pnl)
        trade_returns.append(trade_pnl / position_start_balance)
        trade_durations.append(
            timestamp_seconds[exit_index] - timestamp_seconds[entry_index]
        )
        trade_regimes.append(current_regime)
        side = 0
        quantity = 0.0
        entry_price = 0.0
        position_start_balance = 0.0
        current_regime = None

    def check_exit(i):
        if side == 1:
            liquidation_price = (
                quantity * entry_price - balance
            ) / (quantity * (1 - maintenance_margin_rate))
            stop_price = entry_price * (1 - STOP_LOSS)
            target_price = entry_price * (1 + TAKE_PROFIT)
            if liquidation_price > 0 and lows[i] <= liquidation_price:
                finish_trade(min(opens[i], liquidation_price), "liquidation", i)
            elif lows[i] <= stop_price:
                finish_trade(min(opens[i], stop_price), "stop_loss", i)
            elif highs[i] >= target_price:
                finish_trade(max(opens[i], target_price), "take_profit", i)
        elif side == -1:
            liquidation_price = (
                balance + quantity * entry_price
            ) / (quantity * (1 + maintenance_margin_rate))
            stop_price = entry_price * (1 + STOP_LOSS)
            target_price = entry_price * (1 - TAKE_PROFIT)
            if highs[i] >= liquidation_price:
                finish_trade(max(opens[i], liquidation_price), "liquidation", i)
            elif highs[i] >= stop_price:
                finish_trade(max(opens[i], stop_price), "stop_loss", i)
            elif lows[i] <= target_price:
                finish_trade(min(opens[i], target_price), "take_profit", i)

    for i in range(SEQ_LEN, len(df)):
        was_flat = side == 0
        if not was_flat:
            while next_funding_time <= timestamp_seconds[i]:
                funding_payment = (
                    side * quantity * closes[i] * funding_rate
                )
                balance -= funding_payment
                next_funding_time += funding_interval_seconds
            check_exit(i)

        if was_flat and side == 0 and i < len(df) - 1 and balance > 0:
            if probabilities is None:
                x = torch.tensor(
                    features[i - SEQ_LEN : i], dtype=torch.float32
                ).unsqueeze(0)
                with torch.no_grad():
                    probs = model(x)[0].detach().cpu().numpy()
            else:
                probs = probabilities[i - SEQ_LEN]
            long_prob, short_prob = probs[1], probs[2]
            if long_prob > threshold and long_prob > short_prob:
                side = 1
            elif short_prob > threshold and short_prob > long_prob:
                side = -1
            if side:
                volatility = df["volatility"].iloc[i]
                if volatility <= volatility_terciles[0]:
                    current_regime = "low_volatility"
                elif volatility <= volatility_terciles[1]:
                    current_regime = "medium_volatility"
                else:
                    current_regime = "high_volatility"
                entry_price = opens[i]
                entry_index = i
                position_start_balance = balance
                quantity = balance * leverage / entry_price
                balance -= quantity * entry_price * fee_rate
                next_funding_time = (
                    np.floor(timestamp_seconds[i] / funding_interval_seconds) + 1
                ) * funding_interval_seconds
                check_exit(i)

        equity = balance
        if side:
            equity += side * quantity * (closes[i] - entry_price)
        equity_curve.append(equity)

    if side:
        finish_trade(closes[-1], "close", len(df) - 1)
        equity_curve[-1] = balance

    trade_returns_array = np.asarray(trade_returns, dtype=float)
    trade_pnls_array = np.asarray(trade_pnls, dtype=float)
    equity_array = np.asarray(equity_curve, dtype=float)
    equity_returns = np.divide(
        np.diff(equity_array),
        equity_array[:-1],
        out=np.zeros(len(equity_array) - 1, dtype=float),
        where=equity_array[:-1] > 0,
    )
    periods_per_year = 365.25 * 24 * 60 * 60 / np.median(np.diff(timestamp_seconds))
    return_std = np.std(equity_returns, ddof=1) if len(equity_returns) > 1 else 0.0
    sharpe_ratio = (
        float(np.mean(equity_returns) / return_std * np.sqrt(periods_per_year))
        if return_std > 0
        else 0.0
    )
    running_peak = np.maximum.accumulate(equity_array)
    drawdowns = np.divide(
        running_peak - equity_array,
        running_peak,
        out=np.zeros_like(equity_array),
        where=running_peak > 0,
    )
    regime_performance = {}
    for regime in ("low_volatility", "medium_volatility", "high_volatility"):
        regime_pnls = np.asarray(
            [
                pnl
                for pnl, trade_regime in zip(trade_pnls, trade_regimes)
                if trade_regime == regime
            ],
            dtype=float,
        )
        if not len(regime_pnls):
            continue
        regime_wins = regime_pnls[regime_pnls > 0].sum()
        regime_losses = regime_pnls[regime_pnls < 0].sum()
        regime_performance[regime] = {
            "trades": int(len(regime_pnls)),
            "net_pnl": float(regime_pnls.sum()),
            "win_rate": float(np.mean(regime_pnls > 0)),
            "profit_factor": (
                float(regime_wins / abs(regime_losses))
                if regime_losses < 0
                else (float("inf") if regime_wins > 0 else None)
            ),
        }

    result = {
        "final_balance": balance,
        "total_return": balance / initial_balance - 1,
        "net_pnl": balance - initial_balance,
        "trades": len(trade_returns),
        "average_trade_return": float(np.mean(trade_returns_array)) if len(trade_returns) else 0.0,
        "win_rate": float(np.mean(trade_returns_array > 0)) if len(trade_returns) else 0.0,
        "profit_factor": (
            float(trade_pnls_array[trade_pnls_array > 0].sum()
                  / abs(trade_pnls_array[trade_pnls_array < 0].sum()))
            if (trade_pnls_array < 0).any()
            else (
                float("inf")
                if (trade_pnls_array > 0).any()
                else None
            )
        ),
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": float(drawdowns.max()),
        "average_trade_duration_seconds": (
            float(np.mean(trade_durations)) if trade_durations else 0.0
        ),
        "regime_performance": regime_performance,
        "liquidations": liquidations,
    }
    logger.info("Final balance: %.2f", result["final_balance"])
    logger.info("Total return: %.2f%%", result["total_return"] * 100)
    logger.info("Trades: %d (liquidations: %d)", result["trades"], liquidations)
    if trade_returns:
        logger.info("Avg trade return: %.2f%%", result["average_trade_return"] * 100)
        logger.info("Win rate: %.2f", result["win_rate"])
        logger.info("Profit factor: %s", result["profit_factor"])
        logger.info("Sharpe ratio: %.3f", result["sharpe_ratio"])
        logger.info("Maximum drawdown: %.2f%%", result["max_drawdown"] * 100)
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
                probs = model(x)[0].numpy()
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