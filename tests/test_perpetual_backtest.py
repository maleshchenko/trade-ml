"""Tests for leveraged perpetual-futures backtest accounting."""

import numpy as np
import pandas as pd
import pytest
import torch

import trade_model


class _ScriptedModel:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def eval(self):
        return self

    def __call__(self, _model_input):
        return torch.tensor([next(self.outputs)], dtype=torch.float32)


def _data(timestamps, opens=None, highs=None, lows=None, closes=None):
    count = len(timestamps)
    closes = np.asarray(closes if closes is not None else [100.0] * count)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": opens if opens is not None else closes,
            "high": highs if highs is not None else closes * 1.001,
            "low": lows if lows is not None else closes * 0.999,
            "close": closes,
            **{column: np.zeros(count) for column in trade_model.FEATURE_COLS},
        }
    )


def _long_once():
    return _ScriptedModel([[0.05, 0.9, 0.05], [0.9, 0.05, 0.05]])


def test_backtest_sizes_position_by_leverage_and_charges_fees(monkeypatch):
    monkeypatch.setattr(trade_model, "SEQ_LEN", 1)
    monkeypatch.setattr(trade_model, "TAKE_PROFIT", 0.01)
    monkeypatch.setattr(trade_model, "STOP_LOSS", 0.5)
    df = _data(
        np.arange(4) * 60,
        opens=[100, 100, 100, 100],
        highs=[100, 100, 102, 100],
        lows=[100, 100, 99, 100],
        closes=[100, 100, 101, 100],
    )

    result = trade_model.backtest(
        _long_once(),
        df,
        leverage=2,
        fee_rate=0.001,
        funding_rate=0,
        maintenance_margin_rate=0.005,
        liquidation_fee_rate=0,
        threshold=0.85,
    )

    assert result["trades"] == 1
    assert result["final_balance"] == pytest.approx(1015.98)
    assert result["total_return"] == pytest.approx(0.01598)
    assert result["net_pnl"] == pytest.approx(15.98)
    assert result["profit_factor"] > 0
    assert np.isfinite(result["sharpe_ratio"])
    assert 0 <= result["max_drawdown"] <= 1
    assert result["average_trade_duration_seconds"] == pytest.approx(60)
    assert result["regime_performance"]["low_volatility"]["trades"] == 1


def test_backtest_enters_at_next_candle_open(monkeypatch):
    monkeypatch.setattr(trade_model, "SEQ_LEN", 1)
    monkeypatch.setattr(trade_model, "TAKE_PROFIT", 0.01)
    monkeypatch.setattr(trade_model, "STOP_LOSS", 0.5)
    df = _data(
        np.arange(4) * 60,
        opens=[100, 100, 105, 105],
        highs=[100, 105, 105, 105],
        lows=[100, 100, 104, 104],
        closes=[100, 105, 105, 105],
    )

    result = trade_model.backtest(
        _long_once(),
        df,
        leverage=2,
        fee_rate=0.001,
        funding_rate=0,
        maintenance_margin_rate=0.005,
        liquidation_fee_rate=0,
    )

    assert result["final_balance"] == pytest.approx(1015.98)
    assert result["average_trade_duration_seconds"] == 0


def test_backtest_charges_funding_at_interval_boundary(monkeypatch):
    monkeypatch.setattr(trade_model, "SEQ_LEN", 1)
    monkeypatch.setattr(trade_model, "TAKE_PROFIT", 0.5)
    monkeypatch.setattr(trade_model, "STOP_LOSS", 0.5)
    df = _data(np.arange(11) * 3600)

    result = trade_model.backtest(
        _long_once(),
        df,
        leverage=2,
        fee_rate=0,
        funding_rate=0.01,
        funding_interval_hours=8,
        maintenance_margin_rate=0.005,
        liquidation_fee_rate=0,
    )

    assert result["trades"] == 1
    assert result["final_balance"] == pytest.approx(980)


def test_backtest_short_receives_positive_funding(monkeypatch):
    monkeypatch.setattr(trade_model, "SEQ_LEN", 1)
    monkeypatch.setattr(trade_model, "TAKE_PROFIT", 0.5)
    monkeypatch.setattr(trade_model, "STOP_LOSS", 0.5)
    model = _ScriptedModel([[0.05, 0.05, 0.9], [0.9, 0.05, 0.05]])

    result = trade_model.backtest(
        model,
        _data(np.arange(11) * 3600),
        leverage=2,
        fee_rate=0,
        funding_rate=0.01,
        funding_interval_hours=8,
        maintenance_margin_rate=0.005,
        liquidation_fee_rate=0,
    )

    assert result["final_balance"] == pytest.approx(1020)


def test_backtest_liquidates_when_adverse_candle_crosses_margin_price(monkeypatch):
    monkeypatch.setattr(trade_model, "SEQ_LEN", 1)
    monkeypatch.setattr(trade_model, "TAKE_PROFIT", 0.5)
    monkeypatch.setattr(trade_model, "STOP_LOSS", 0.5)
    df = _data(
        np.arange(4) * 60,
        opens=[100, 100, 100, 100],
        highs=[100, 100, 101, 101],
        lows=[100, 100, 97, 99],
        closes=[100, 100, 99, 100],
    )

    result = trade_model.backtest(
        _long_once(),
        df,
        leverage=40,
        fee_rate=0.0004,
        funding_rate=0,
        maintenance_margin_rate=0.005,
        liquidation_fee_rate=0.005,
    )

    assert result["trades"] == 1
    assert result["liquidations"] == 1
    assert 0 < result["final_balance"] < 250


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"leverage": 0}, "leverage"),
        ({"maintenance_margin_rate": 1}, "maintenance_margin_rate"),
        ({"funding_interval_hours": 0}, "funding_interval_hours"),
    ],
)
def test_backtest_rejects_invalid_cost_or_margin_settings(monkeypatch, kwargs, message):
    monkeypatch.setattr(trade_model, "SEQ_LEN", 1)
    with pytest.raises(ValueError, match=message):
        trade_model.backtest(
            _long_once(),
            _data(np.arange(3) * 60),
            **kwargs,
        )
