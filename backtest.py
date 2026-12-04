"""Run backtest on the trained model to evaluate trading performance.

This script:
1. Loads the trained model and normalization parameters
2. Runs a simulation on historical test data
3. Reports final balance, number of trades, average trade PnL, and win rate
4. Assumes fixed take profit and stop loss levels

Usage:
    python backtest.py
    python backtest.py --start-date 2024-01-01 --end-date 2024-01-31
"""

import argparse
import logging
import numpy as np
import pandas as pd
from config import DATA_CSV
from dataloader import INTERVAL, SYMBOL, download_date_range, format_to_dataframe
from trade_model import (
    LSTMModel,
    add_features,
    create_labels,
    normalize_features,
    load_checkpoint,
    backtest,
    prepare_temporal_splits,
    SEQ_LEN,
    DEFAULT_LEVERAGE,
    DEFAULT_FUNDING_RATE,
    DEFAULT_FUNDING_INTERVAL_HOURS,
    DEFAULT_MAINTENANCE_MARGIN_RATE,
    DEFAULT_LIQUIDATION_FEE_RATE,
    FEE,
    THRESHOLD,
    PIPELINE_VERSION,
)


def inclusive_end_date(value):
    """Treat a date-only end bound as the end of that calendar day."""
    timestamp = pd.Timestamp(value)
    if isinstance(value, str) and len(value) == 10:
        timestamp += pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    return timestamp


def filter_date_range(df, start_date=None, end_date=None, context_rows=0):
    """Return a date range with optional preceding rows for model context."""
    if start_date is None and end_date is None:
        return df

    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        timestamps = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
    else:
        timestamps = pd.to_datetime(df["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Data contains invalid timestamps")

    start = pd.Timestamp(start_date) if start_date else timestamps.min()
    end = inclusive_end_date(end_date) if end_date else timestamps.max()
    if start > end:
        raise ValueError("start date must be before or equal to end date")

    mask = timestamps.ge(start) & timestamps.le(end)
    selected_positions = np.flatnonzero(mask.to_numpy())
    if len(selected_positions) <= SEQ_LEN:
        raise ValueError(f"date range must contain more than {SEQ_LEN} rows for backtesting")
    if context_rows < 0:
        raise ValueError("context_rows must be non-negative")
    first_position = selected_positions[0]
    start_position = max(0, first_position - context_rows)
    return df.iloc[start_position : selected_positions[-1] + 1].copy().reset_index(
        drop=True
    )


def main(
    start_date=None,
    end_date=None,
    leverage=DEFAULT_LEVERAGE,
    fee_rate=FEE,
    funding_rate=DEFAULT_FUNDING_RATE,
    funding_interval_hours=DEFAULT_FUNDING_INTERVAL_HOURS,
    maintenance_margin_rate=DEFAULT_MAINTENANCE_MARGIN_RATE,
    liquidation_fee_rate=DEFAULT_LIQUIDATION_FEE_RATE,
    threshold=None,
):
    """Run backtest on test set."""
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Load raw data and fetch the requested window when it is missing locally.
    df = pd.read_csv(DATA_CSV)
    if start_date or end_date:
        timestamps = pd.to_datetime(df["timestamp"], unit="s")
        start = pd.Timestamp(start_date) if start_date else timestamps.min()
        end = inclusive_end_date(end_date) if end_date else timestamps.max()
        if ((timestamps >= start) & (timestamps <= end)).sum() <= SEQ_LEN:
            logger.info("Requested data is missing locally; downloading it from Binance...")
            downloaded = download_date_range(SYMBOL, INTERVAL, start, end)
            if not downloaded:
                raise ValueError("Binance returned no data for the requested date range")
            downloaded_df = format_to_dataframe(downloaded)
            df = pd.concat([df, downloaded_df], ignore_index=True)
            df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
            df.to_csv(DATA_CSV, index=False)

    # Initialize model and load trained weights
    model = LSTMModel()
    means, stds, split_metadata = load_checkpoint(model, return_metadata=True)
    if split_metadata.get("pipeline_version") != PIPELINE_VERSION:
        raise RuntimeError(
            "This checkpoint predates the leakage-safe training protocol; "
            "retrain it with `python train.py --retrain` before backtesting."
        )
    entry_threshold = (
        float(split_metadata.get("entry_threshold", THRESHOLD))
        if threshold is None
        else threshold
    )
    
    if start_date or end_date:
        # Date-range backtests keep their explicit requested window.
        df = add_features(df)
        df = create_labels(df)
        df = normalize_features(df, means, stds)
        test_df = filter_date_range(
            df, start_date, end_date, context_rows=SEQ_LEN
        )
        logger.info("Backtesting date range from %s to %s", start_date or "start", end_date or "end")
    else:
        _, _, test_df, _, _ = prepare_temporal_splits(
            df,
            means=means,
            stds=stds,
            split_indices=split_metadata or None,
        )

    # Run backtest on test set
    logger.info("Backtesting loaded model on test data...")
    backtest(
        model,
        test_df,
        leverage=leverage,
        fee_rate=fee_rate,
        funding_rate=funding_rate,
        funding_interval_hours=funding_interval_hours,
        maintenance_margin_rate=maintenance_margin_rate,
        liquidation_fee_rate=liquidation_fee_rate,
        threshold=entry_threshold,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest the trading model.")
    parser.add_argument("--start-date", help="Inclusive start date (YYYY-MM-DD or timestamp).")
    parser.add_argument("--end-date", help="Inclusive end date (YYYY-MM-DD or timestamp).")
    parser.add_argument("--leverage", type=float, default=DEFAULT_LEVERAGE)
    parser.add_argument("--fee-rate", type=float, default=FEE, help="Fee per side.")
    parser.add_argument(
        "--funding-rate",
        type=float,
        default=DEFAULT_FUNDING_RATE,
        help="Signed funding rate charged at each funding interval.",
    )
    parser.add_argument(
        "--funding-interval-hours",
        type=float,
        default=DEFAULT_FUNDING_INTERVAL_HOURS,
    )
    parser.add_argument(
        "--maintenance-margin-rate",
        type=float,
        default=DEFAULT_MAINTENANCE_MARGIN_RATE,
    )
    parser.add_argument(
        "--liquidation-fee-rate",
        type=float,
        default=DEFAULT_LIQUIDATION_FEE_RATE,
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Override the checkpoint's calibrated entry threshold.",
    )
    args = parser.parse_args()
    main(
        start_date=args.start_date,
        end_date=args.end_date,
        leverage=args.leverage,
        fee_rate=args.fee_rate,
        funding_rate=args.funding_rate,
        funding_interval_hours=args.funding_interval_hours,
        maintenance_margin_rate=args.maintenance_margin_rate,
        liquidation_fee_rate=args.liquidation_fee_rate,
        threshold=args.threshold,
    )
