"""Train the LSTM trading model on historical data.

This script:
1. Loads historical market data
2. Computes technical features
3. Creates training labels
4. Trains the LSTM model with class weighting for imbalanced data
5. Saves the trained model and normalization parameters

Usage:
    python train.py              # Train (skip if checkpoint exists)
    python train.py --retrain    # Force retrain even if checkpoint exists
"""

import argparse
import logging
import os
import pandas as pd
from torch.utils.data import DataLoader
from trade_model import (
    BATCH_SIZE,
    TradingDataset,
    LSTMModel,
    prepare_temporal_splits,
    train_model,
    calibrate_entry_threshold,
    save_checkpoint,
    compute_class_weights,
    MODEL_PATH,
    SEQ_LEN,
    LABEL_HORIZON,
    PIPELINE_VERSION,
)
from config import DATA_CSV


def main(retrain: bool = False):
    """Train the trading model.
    
    Args:
        retrain: If True, retrain even if checkpoint exists.
    """
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Load raw historical data
    df = pd.read_csv(DATA_CSV)

    train_df, validation_df, test_df, means, stds = prepare_temporal_splits(df)

    # Initialize model
    model = LSTMModel()

    # Check if model already exists
    if os.path.exists(MODEL_PATH) and not retrain:
        logger.warning(f"Model checkpoint already exists at {MODEL_PATH}.")
        logger.warning("Use --retrain to force training or remove the checkpoint file.")
        return

    # Create dataset and data loader for training
    train_dataset = TradingDataset(train_df)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_dataset = TradingDataset(validation_df)
    validation_loader = DataLoader(
        validation_dataset, batch_size=BATCH_SIZE, shuffle=False
    )
    
    # Compute class weights to handle imbalanced labels
    class_weights = compute_class_weights(train_df["label"].values)

    # Train the model
    history = train_model(
        model,
        train_loader,
        class_weights=class_weights,
        validation_dataloader=validation_loader,
    )

    calibration = calibrate_entry_threshold(model, validation_df)
    logger.info(
        "Validation entry threshold %.3f selected from %d trades "
        "(net PnL=%.2f, profit factor=%s)",
        calibration["threshold"],
        calibration["trades"],
        calibration["net_pnl"],
        calibration["profit_factor"],
    )
    
    # Save trained model and normalization parameters
    split_metadata = {
        "train_boundary": int(validation_df.index[SEQ_LEN]),
        "validation_boundary": int(test_df.index[SEQ_LEN]),
        "horizon": LABEL_HORIZON,
        "pipeline_version": PIPELINE_VERSION,
        "best_epoch": next(
            (index + 1 for index, metrics in enumerate(history) if metrics.get("selected")),
            len(history),
        ),
        "entry_threshold": calibration["threshold"],
        "threshold_calibration": {
            key: value for key, value in calibration.items() if key != "threshold"
        },
    }
    save_checkpoint(model, means, stds, metadata=split_metadata)


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Train the trading model.")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain the model even if a saved checkpoint exists.",
    )
    args = parser.parse_args()
    main(retrain=args.retrain)