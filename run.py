"""
MLOps Task 0 — Minimal batch job.

CLI:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log

Reads an OHLCV CSV, computes a rolling mean on `close`, generates a binary
signal (1 if close > rolling_mean else 0), and writes machine-readable
metrics plus detailed logs. metrics.json is ALWAYS written — on success
and on failure — matching the exact key schema required by the assignment.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml

REQUIRED_CONFIG_KEYS = ("seed", "window", "version")
CLOSE_COLUMN = "close"
METRIC_NAME = "signal_rate"


# --------------------------------------------------------------------------- #
# CLI + logging
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLOps batch job — rolling-mean signal.")
    parser.add_argument("--input", required=True, help="Path to input CSV (OHLCV).")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--output", required=True, help="Path to write metrics.json.")
    parser.add_argument("--log-file", required=True, help="Path to write run.log.")
    return parser.parse_args()


def setup_logging(log_file: str) -> logging.Logger:
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    fh = logging.FileHandler(log_file, mode="w")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def load_config(path: str, logger: logging.Logger) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with p.open("r") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a YAML mapping at the top level.")
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")
    if not isinstance(cfg["seed"], int) or isinstance(cfg["seed"], bool):
        raise ValueError("Config field `seed` must be an integer.")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError("Config field `window` must be a positive integer.")
    if not isinstance(cfg["version"], str) or not cfg["version"]:
        raise ValueError("Config field `version` must be a non-empty string.")
    logger.info("Loaded config: %s", cfg)
    return cfg


def load_dataset(path: str, logger: logging.Logger) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    if p.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {path}")
    try:
        df = pd.read_csv(p)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Input CSV has no data: {exc}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Input is not a valid CSV: {exc}") from exc
    if df.empty:
        raise ValueError("Input CSV parsed but contains zero rows.")
    if CLOSE_COLUMN not in df.columns:
        raise ValueError(
            f"Input CSV missing required column `{CLOSE_COLUMN}`. "
            f"Columns found: {list(df.columns)}"
        )
    logger.info("Loaded dataset: rows=%d columns=%s", len(df), list(df.columns))
    return df


# --------------------------------------------------------------------------- #
# Core computation
# --------------------------------------------------------------------------- #
def compute_signal(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    """
    Rolling mean on `close`; signal = 1 if close > rolling_mean else 0.

    First `window - 1` rows have NaN rolling mean and are forced to
    signal = 0 (no full window ⇒ no confirmation). Those rows are still
    counted in `rows_processed`.
    """
    out = df[[CLOSE_COLUMN]].copy()
    out["rolling_mean"] = out[CLOSE_COLUMN].rolling(window=window, min_periods=window).mean()
    out["signal"] = np.where(
        out["rolling_mean"].notna() & (out[CLOSE_COLUMN] > out["rolling_mean"]),
        1,
        0,
    ).astype(int)
    warmup = min(window - 1, len(out))
    logger.info(
        "Computed rolling mean (window=%d). Warm-up rows forced to signal=0: %d",
        window,
        warmup,
    )
    positive_signals = int(out["signal"].sum())
    logger.info(
        "Generated binary signal column. Positive signals: %d/%d",
        positive_signals,
        len(out),
    )
    return out


# --------------------------------------------------------------------------- #
# Metrics — EXACT schemas required by the assignment
# --------------------------------------------------------------------------- #
def build_success_metrics(
    result: pd.DataFrame,
    cfg: Dict[str, Any],
    latency_ms: float,
) -> Dict[str, Any]:
    return {
        "version": str(cfg["version"]),
        "rows_processed": int(len(result)),
        "metric": METRIC_NAME,
        "value": round(float(result["signal"].mean()), 4) if len(result) else 0.0,
        "latency_ms": round(float(latency_ms), 3),
        "seed": int(cfg["seed"]),
        "status": "success",
    }


def build_error_metrics(cfg: Dict[str, Any], error_message: str) -> Dict[str, Any]:
    # Version defaults to "unknown" if the failure happened before config loaded.
    return {
        "version": str(cfg.get("version", "unknown")),
        "status": "error",
        "error_message": error_message,
    }


def write_metrics(metrics: Dict[str, Any], path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        json.dump(metrics, f, indent=2)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    args = parse_args()
    logger = setup_logging(args.log_file)
    start = time.perf_counter()

    cfg: Dict[str, Any] = {}

    try:
        logger.info("Run started.")
        cfg = load_config(args.config, logger)

        np.random.seed(cfg["seed"])
        logger.info("Deterministic seed set to %d.", cfg["seed"])

        df = load_dataset(args.input, logger)
        result = compute_signal(df, cfg["window"], logger)

        latency_ms = (time.perf_counter() - start) * 1000.0
        metrics = build_success_metrics(result, cfg, latency_ms)
        write_metrics(metrics, args.output)

        logger.info("Metrics summary: %s", metrics)
        logger.info("Run succeeded in %.3f ms. status=success", latency_ms)
        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:  # noqa: BLE001 — top-level guard: always write metrics
        # Collapse any embedded newlines/extra whitespace (e.g. multi-line YAML
        # parser errors) so metrics.json carries one clean, single-line message.
        # The full traceback is still preserved in run.log via logger.exception.
        error_detail = " ".join(str(exc).split())
        error_message = f"{type(exc).__name__}: {error_detail}"
        logger.exception("Run failed: %s", error_message)
        metrics = build_error_metrics(cfg, error_message)
        try:
            write_metrics(metrics, args.output)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to write metrics.json during error handling.")
        logger.info("Run ended. status=error")
        print(json.dumps(metrics, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
