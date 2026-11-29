"""Publication-ready labeled plots for the synthetic solar data."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from .numerical_methods import cumulative_trapezoidal_energy_kwh


def plot_day(series: pd.DataFrame, controller: str, date: str, output_dir: Path):
    day = series.loc[series["timestamp"].dt.strftime("%Y-%m-%d").eq(date)]
    if day.empty:
        raise ValueError(f"No samples on {date} for {controller}")
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.4]})
    axes[0].plot(day["timestamp"], day["irradiance_filled_wm2"], label="Synthetic irradiance reference")
    axes[0].set_ylabel("Irradiance (W/m²)")
    axes[0].set_title("Simulated weather-reference irradiance (not measured panel irradiance)")
    axes[0].legend()
    axes[1].plot(day["timestamp"], day["modeled_power_w"], label="Modeled power: P = ηAG")
    if day["PV_Power_W"].notna().any():
        axes[1].plot(day["timestamp"], day["PV_Power_W"], label="Synthetic extracted PV power", alpha=0.8)
    if day["regression_power_w"].notna().any():
        axes[1].plot(day["timestamp"], day["regression_power_w"], "--", label="Bulk-only regression (qualified samples)")
    axes[1].set_ylabel("Power (W)")
    axes[1].set_xlabel("Local sample time (America/Chicago)")
    axes[1].set_title("Modeled and synthetic extracted PV power")
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.2)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.suptitle(f"SYNTHETIC Endeavor-style PV analysis | {controller} | {date}", fontweight="bold")
    fig.tight_layout()
    destination = output_dir / f"{controller}_{date}.png"
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destination


def plot_regression_validation(series: pd.DataFrame, regression: dict,
                               controller: str, output_dir: Path):
    """Show fit versus holdout predictions only on qualifying BulkMppt rows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1]})
    qualifying = series["regression_partition"].isin(("train", "test"))
    points = series.loc[qualifying & series["regression_power_w"].notna()].copy()
    if points.empty:
        axes[0].text(0.5, 0.5, "No regression fit: insufficient training data",
                     transform=axes[0].transAxes, ha="center", va="center")
    else:
        for kind, label in (("train", "Training dates"), ("test", "Held-out test dates")):
            part = points.loc[points["regression_partition"].eq(kind)]
            if part.empty:
                continue
            axes[0].scatter(part["Solar_Irradiance_Wm2"], part["PV_Power_W"],
                            s=9, alpha=0.36, label=f"{label}: observed synthetic power")
            axes[1].scatter(part["Solar_Irradiance_Wm2"],
                            part["PV_Power_W"] - part["regression_power_w"],
                            s=9, alpha=0.36, label=label)
        ordered = points.sort_values("Solar_Irradiance_Wm2")
        axes[0].plot(ordered["Solar_Irradiance_Wm2"], ordered["regression_power_w"],
                     "k-", linewidth=1.4, label="Training-only least-squares fit")
    axes[0].set_ylabel("Extracted PV power (W)")
    axes[0].set_title("Fit on training dates; comparison against held-out dates")
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_ylabel("Observed - prediction (W)")
    axes[1].set_xlabel("Synthetic weather-reference irradiance (W/m²)")
    axes[1].set_title("Residuals on qualifying BulkMppt samples")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=9)
    train_rmse = regression["training_rmse_w"]
    test_rmse = regression["test_rmse_w"]
    train_text = f"train RMSE: {train_rmse:.2f} W" if train_rmse is not None else "train: unavailable"
    test_text = f"test RMSE: {test_rmse:.2f} W" if test_rmse is not None else "test: unavailable"
    fig.suptitle(f"SYNTHETIC | {controller} | Holdout begins {regression['test_start']} | "
                 f"{train_text}; {test_text}", fontweight="bold", fontsize=11)
    fig.tight_layout()
    destination = output_dir / f"{controller}_regression_validation.png"
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destination


def plot_cumulative_energy(series_by_controller: dict[str, pd.DataFrame], output_dir: Path):
    """Plot modeled power and accumulated energy across the entire simulation."""
    if not series_by_controller:
        raise ValueError("At least one controller is required")
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.4]})
    first_times = None
    combined_power = None
    for i, (name, series) in enumerate(series_by_controller.items()):
        times = pd.to_datetime(series["timestamp"])
        elapsed = (times - times.iloc[0]).dt.total_seconds().to_numpy() / 3600
        power = series["modeled_power_w"].to_numpy(dtype=float)
        cumulative = cumulative_trapezoidal_energy_kwh(elapsed, power)
        style = "-" if i == 0 else "--"
        axes[1].plot(times, cumulative, linestyle=style, linewidth=1.6,
                     label=f"{name}: {cumulative[-1]:.3f} kWh")
        if first_times is None:
            first_times = times.reset_index(drop=True)
            combined_power = power.copy()
        else:
            if not first_times.equals(times.reset_index(drop=True)):
                plt.close(fig)
                raise ValueError("Controller time grids must match for combined energy")
            combined_power += power

    combined_elapsed = (first_times - first_times.iloc[0]).dt.total_seconds().to_numpy() / 3600
    combined_energy = cumulative_trapezoidal_energy_kwh(combined_elapsed, combined_power)
    label = "Combined" if len(series_by_controller) > 1 else next(iter(series_by_controller))
    axes[0].plot(first_times, combined_power, label=f"{label} modeled power")
    if len(series_by_controller) > 1:
        axes[1].plot(first_times, combined_energy, linewidth=2.5,
                     label=f"Combined: {combined_energy[-1]:.3f} kWh")
    axes[0].set_title("Modeled photovoltaic power across the synthetic dataset")
    axes[0].set_ylabel("Power (W)")
    axes[1].set_title("Cumulative modeled energy (composite trapezoidal rule)")
    axes[1].set_ylabel("Energy (kWh)")
    axes[1].set_xlabel("Synthetic local sample date (America/Chicago)")
    axes[1].xaxis.set_major_locator(mdates.DayLocator(interval=2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[0].legend()
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("SYNTHETIC | Modeled PV energy accumulation, not actual Endeavor generation",
                 fontweight="bold")
    fig.tight_layout()
    destination = output_dir / "cumulative_modeled_energy.png"
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destination
