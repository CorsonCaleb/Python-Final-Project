"""ECEN 4293 final project: synthetic solar-panel power and energy analysis.

Example:
    python main.py --date 2026-10-14
    python main.py --controller meter31 --date 2026-10-14 --area 20 --efficiency 0.174

The default area and efficiency are illustrative, chosen so that
area * efficiency * 1000 W/m2 = 3480 W per controller. They are NOT
verified physical dimensions or efficiency of the Endeavor array.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analysis import analyze_controller, read_telemetry
from src.plots import plot_day, plot_regression_validation, plot_cumulative_energy

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data/endeavor_synthetic_telemetry.csv")
    parser.add_argument("--controller", choices=("meter31", "meter33", "both"), default="both")
    parser.add_argument("--date", default="2026-10-14", help="Local YYYY-MM-DD for the graph")
    parser.add_argument("--area", type=float, default=20.0,
                        help="Assumed effective panel area per controller (m2); demo default 20")
    parser.add_argument("--efficiency", type=float, default=0.174,
                        help="Assumed panel efficiency (fraction); demo default 0.174")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--test-start", default="2026-10-13",
                        help="First date in chronological held-out test set (YYYY-MM-DD)")
    args = parser.parse_args()

    df = read_telemetry(args.csv)
    controllers = ["meter31", "meter33"] if args.controller == "both" else [args.controller]
    summaries = {}
    all_series = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in controllers:
        series, summary = analyze_controller(df, name, args.area, args.efficiency, test_start=args.test_start)
        plot_path = plot_day(series, name, args.date, args.output_dir)
        validation_path = plot_regression_validation(series, summary["regression"], name, args.output_dir)
        summaries[name] = summary
        all_series[name] = series
        print(f"\n=== {name} (SYNTHETIC DATA) ===")
        print(f"Records: {summary['original_records']}, missing timestamps: {summary['missing_timestamp_records']}")
        print(f"Interpolated irradiance points: {summary['interpolated_irradiance_records']}")
        print(f"Peak modeled power: {summary['peak_modeled_power_w']:.2f} W")
        print(f"Modeled energy: {summary['modeled_energy_kwh']:.3f} kWh over dataset period")
        reg = summary["regression"]
        if reg["training_rmse_w"] is not None:
            print(f"BulkMppt fit: P = {reg['slope_w_per_wm2']:.4f} * G + {reg['intercept_w']:.2f}")
            print(f"Training ({reg['training_points']} points): RMSE {reg['training_rmse_w']:.2f} W; R² {reg['training_r2']:.3f}")
            if reg["test_rmse_w"] is not None:
                print(f"Holdout ({reg['test_points']} points; from {reg['test_start']}): "
                      f"RMSE {reg['test_rmse_w']:.2f} W; R² {reg['test_r2']:.3f}")
            else:
                print(f"Holdout not evaluated: {reg['status']} "
                      f"({reg['test_points']} eligible points after {reg['test_start']})")
        print(f"Saved daily plot: {plot_path}")
        print(f"Saved regression validation plot: {validation_path}")
    if len(summaries) == 2:
        print("\nCombined modeled energy (both controllers): "
              f"{sum(s['modeled_energy_kwh'] for s in summaries.values()):.3f} kWh")
    cumulative_path = plot_cumulative_energy(all_series, args.output_dir)
    print(f"Saved cumulative energy plot: {cumulative_path}")
    output_json = args.output_dir / "analysis_summary.json"
    output_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"Saved summary: {output_json}")
    print("NOTE: All telemetry is SYNTHETIC. Holdout metrics evaluate unseen synthetic dates, not real-site accuracy.")


if __name__ == "__main__":
    main()
