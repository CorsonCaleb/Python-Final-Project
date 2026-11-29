"""Load and analyze Endeavor-style SYNTHETIC telemetry."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .numerical_methods import (
    fill_short_interior_gaps, least_squares_linear, power_from_irradiance,
    prediction_metrics, trapezoidal_energy_kwh,
)

IRRADIANCE = "Solar_Irradiance_Wm2"
POWER = "PV_Power_W"


def read_telemetry(csv_path):
    """Validate CSV before analysis; timestamps increase per controller.

    Repeated timestamps between distinct controllers are correct; repeated
    or out-of-order timestamps within one controller are not.
    """
    df = pd.read_csv(csv_path)
    needed = {"timestamp", IRRADIANCE}
    if not needed.issubset(df.columns):
        raise ValueError(f"Missing required CSV columns: {sorted(needed - set(df.columns))}")
    if "controller" not in df:
        df["controller"] = "sample"
    if df["controller"].isna().any():
        raise ValueError("Missing controller labels")
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid timestamp in CSV") from exc
    if df["timestamp"].isna().any():
        raise ValueError("Invalid or missing timestamp in CSV")
    for controller, part in df.groupby("controller", sort=False):
        if not part["timestamp"].is_monotonic_increasing or part["timestamp"].duplicated().any():
            raise ValueError(f"Timestamps for {controller} must be strictly increasing")
    for name in (IRRADIANCE, POWER):
        if name not in df:
            df[name] = np.nan
        original = df[name]
        numeric = pd.to_numeric(original, errors="coerce")
        if ((original.notna()) & (original.astype(str).str.strip() != "") & numeric.isna()).any():
            raise ValueError(f"Invalid numeric value in {name}")
        df[name] = numeric.astype(float)
        if (df[name].dropna() < 0).any():
            raise ValueError(f"Negative values not allowed in {name}")
    if (df[IRRADIANCE].dropna() > 1500).any():
        raise ValueError("Irradiance > 1500 W/m2 is outside input bounds")
    return df


def analyze_controller(df, controller, area_m2, efficiency, interval_minutes=5, test_start="2026-10-13"):
    """Return completed time series and a result summary for one controller.

    Demo's 'measured' PV power is synthetic, stage-limited extracted power.
    Regression is trained on eligible BulkMppt records before test_start;
    later eligible records are held out for independent synthetic testing.
    Predictions are shown only for eligible BulkMppt records, not for Absorb/Float.
    The split is by local calendar date within each controller; only original
    (non-interpolated) irradiance and power values are used in the fit and metrics.
    """
    subset = df.loc[df["controller"].eq(controller)].copy()
    if subset.empty:
        raise ValueError(f"No samples for controller: {controller}")
    subset = subset.set_index("timestamp").sort_index()
    regular = pd.date_range(subset.index.min(), subset.index.max(), freq=f"{interval_minutes}min")
    if not subset.index.isin(regular).all():
        raise ValueError("Timestamps must align with selected sample interval")
    source_count = len(subset)
    subset = subset.reindex(regular)
    subset.index.name = "timestamp"
    subset["irradiance_filled_wm2"] = np.clip(
        fill_short_interior_gaps(subset[IRRADIANCE].to_numpy(), max_gap_samples=2),
        0, 1500,
    )
    # Original research schema duplicates the same weather reference across
    # controller streams. This is NOT actual plane-of-array irradiance.
    subset["modeled_power_w"] = power_from_irradiance(
        subset["irradiance_filled_wm2"].to_numpy(), area_m2, efficiency)
    times = (subset.index - subset.index[0]).total_seconds().to_numpy() / 3600.0
    valid_model = np.isfinite(subset["modeled_power_w"].to_numpy())
    if not valid_model.all():
        raise ValueError("Long irradiance gaps remain: cannot calculate complete modeled energy")
    energy = trapezoidal_energy_kwh(times, subset["modeled_power_w"].to_numpy())

    try:
        from datetime import datetime
        cutoff = pd.Timestamp(datetime.strptime(test_start, "%Y-%m-%d"))
    except (TypeError, ValueError) as exc:
        raise ValueError("test_start must be a date in YYYY-MM-DD format") from exc

    eligible = subset[POWER].notna() & subset[IRRADIANCE].notna() & (subset[IRRADIANCE] >= 40)
    if "Charge_Stage" in subset:
        eligible &= subset["Charge_Stage"].astype(str).str.strip().str.lower().eq("bulkmppt")
    if "Current_Limited" in subset:
        flags = subset["Current_Limited"].astype(str).str.strip().str.lower()
        eligible &= flags.isin(("0", "0.0", "false", "no", "off"))
    train = eligible & (subset.index < cutoff)
    test = eligible & (subset.index >= cutoff)
    subset["regression_partition"] = "excluded"
    subset.loc[train, "regression_partition"] = "train"
    subset.loc[test, "regression_partition"] = "test"
    regression = {"slope_w_per_wm2": None, "intercept_w": None,
                  "training_rmse_w": None, "training_r2": None,
                  "test_rmse_w": None, "test_r2": None,
                  "training_points": int(train.sum()), "test_points": int(test.sum()),
                  "test_start": test_start, "status": "insufficient_training_data"}
    subset["regression_power_w"] = np.nan
    if train.sum() >= 2:
        g_train = subset.loc[train, IRRADIANCE].to_numpy()
        y_train = subset.loc[train, POWER].to_numpy()
        slope, intercept = least_squares_linear(g_train, y_train)
        train_pred = slope * g_train + intercept
        train_rmse, train_r2 = prediction_metrics(y_train, train_pred)
        g_eligible = subset.loc[eligible, IRRADIANCE].to_numpy()
        subset.loc[eligible, "regression_power_w"] = slope * g_eligible + intercept
        regression.update({"slope_w_per_wm2": slope, "intercept_w": intercept,
                           "training_rmse_w": train_rmse, "training_r2": train_r2,
                           "status": "no_test_samples"})
        if test.sum() >= 2:
            g_test = subset.loc[test, IRRADIANCE].to_numpy()
            y_test = subset.loc[test, POWER].to_numpy()
            test_pred = slope * g_test + intercept
            test_rmse, test_r2 = prediction_metrics(y_test, test_pred)
            regression.update({"test_rmse_w": test_rmse, "test_r2": test_r2,
                               "status": "tested_on_later_dates"})

    summary = {
        "controller": controller, "data_source": "SYNTHETIC, not actual Endeavor telemetry",
        "begin": str(subset.index.min()), "end": str(subset.index.max()),
        "original_records": source_count,
        "missing_timestamp_records": int(len(subset) - source_count),
        "interpolated_irradiance_records": int((subset[IRRADIANCE].isna() & subset["irradiance_filled_wm2"].notna()).sum()),
        "assumed_panel_area_m2": area_m2, "assumed_panel_efficiency": efficiency,
        "peak_modeled_power_w": float(subset["modeled_power_w"].max()),
        "modeled_energy_kwh": energy, "regression": regression,
    }
    return subset.reset_index(), summary
