"""Anomaly / extreme-weather detection against seasonal norms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import seasonal_climatology


def detect_anomalies(
    df: pd.DataFrame,
    column: str = "meantemp",
    z_threshold: float = 2.0,
) -> pd.DataFrame:
    """Flag days that deviate sharply from their day-of-year seasonal norm.

    For each day we look up the climatological mean for its day-of-year (the
    seasonal norm) and measure the deviation from it. The deviation is
    standardised by the global standard deviation of all deviations, giving a
    z-score. Rows with ``|z| >= z_threshold`` are marked as anomalies.

    Returns a copy of ``df`` with added columns:
    ``seasonal_norm``, ``deviation``, ``zscore``, ``is_anomaly``, ``anomaly_type``.
    """
    out = df.sort_values("date").copy()
    doy = out["date"].dt.dayofyear

    norm = seasonal_climatology(out, column)
    out["seasonal_norm"] = doy.map(norm).to_numpy()
    out["deviation"] = out[column] - out["seasonal_norm"]

    dev_std = out["deviation"].std()
    dev_std = dev_std if dev_std and not np.isnan(dev_std) else 1.0
    out["zscore"] = out["deviation"] / dev_std
    out["is_anomaly"] = out["zscore"].abs() >= z_threshold
    out["anomaly_type"] = np.where(
        ~out["is_anomaly"],
        "normal",
        np.where(out["deviation"] > 0, "unusually high", "unusually low"),
    )
    return out.reset_index(drop=True)


def anomaly_summary(flagged: pd.DataFrame) -> dict[str, int]:
    """Quick counts of detected anomalies by type."""
    counts = flagged["anomaly_type"].value_counts().to_dict()
    return {
        "total": int(flagged["is_anomaly"].sum()),
        "high": int(counts.get("unusually high", 0)),
        "low": int(counts.get("unusually low", 0)),
    }
