"""Tests aligned with the eight measurable proposal requirements.

Run with: python -m unittest discover -s tests -v
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import analyze_controller, read_telemetry
from src.numerical_methods import (
    cumulative_trapezoidal_energy_kwh, fill_short_interior_gaps, least_squares_linear, natural_cubic_spline,
    power_from_irradiance, prediction_metrics, trapezoidal_energy_kwh,
)
from src.plots import plot_day, plot_regression_validation, plot_cumulative_energy


class NumericalMethodsTests(unittest.TestCase):
    def test_spline_linear_exact(self):
        x = [0, 1, 2, 3, 4]
        y = [4, 6, 8, 10, 12]
        self.assertAlmostEqual(natural_cubic_spline(x, y, [1.5])[0], 7, delta=1e-6)

    def test_fill_interior_linear_missing(self):
        actual = fill_short_interior_gaps([0, 100, np.nan, 300, 400])
        self.assertAlmostEqual(actual[2], 200, delta=1e-6)

    def test_do_not_fill_long_or_edge_missing(self):
        values = fill_short_interior_gaps([np.nan, 20, np.nan, np.nan, np.nan, 70, np.nan])
        self.assertTrue(np.isnan(values[[0, 2, 3, 4, 6]]).all())

    def test_power_exact_proposal_example(self):
        result = power_from_irradiance([1000], area_m2=5, efficiency=0.20)
        self.assertAlmostEqual(result[0], 1000, delta=1e-6)

    def test_energy_exact_proposal_example(self):
        self.assertAlmostEqual(trapezoidal_energy_kwh([0, 1, 2], [1000, 1000, 1000]),
                               2.0, delta=0.01)

    def test_cumulative_energy_known_series(self):
        result = cumulative_trapezoidal_energy_kwh([0, 1, 2], [0, 1000, 2000])
        np.testing.assert_allclose(result, [0, 0.5, 2.0], atol=1e-12)
        self.assertAlmostEqual(result[-1], trapezoidal_energy_kwh([0, 1, 2], [0, 1000, 2000]))

    def test_cumulative_energy_rejects_invalid_time(self):
        with self.assertRaises(ValueError):
            cumulative_trapezoidal_energy_kwh([0, 1, 1], [0, 100, 200])

    def test_regression_exact_proposal_example(self):
        x = np.array([100, 200, 400, 600, 850], dtype=float)
        slope, intercept = least_squares_linear(x, 0.35 * x + 20)
        self.assertAlmostEqual(slope, 0.35, delta=0.0035)
        self.assertAlmostEqual(intercept, 20, delta=0.20)
        rmse, r2 = prediction_metrics(0.35 * x + 20, slope * x + intercept)
        self.assertAlmostEqual(rmse, 0, places=10)
        self.assertAlmostEqual(r2, 1, places=10)

    def test_spline_reject_unsorted_x(self):
        with self.assertRaises(ValueError):
            natural_cubic_spline([0, 2, 1], [1, 2, 3], [1])

    def test_reject_invalid_efficiency(self):
        with self.assertRaises(ValueError):
            power_from_irradiance([100], 20, 1.2)

    def test_energy_rejects_unfilled_gap(self):
        with self.assertRaises(ValueError):
            trapezoidal_energy_kwh([0, 1, 2], [1000, np.nan, 1000])


class DatasetTests(unittest.TestCase):
    def _write(self, contents):
        folder = tempfile.TemporaryDirectory()
        path = Path(folder.name) / "input.csv"
        path.write_text(contents, encoding="utf-8")
        self.addCleanup(folder.cleanup)
        return path

    def test_reject_invalid_timestamp(self):
        path = self._write("timestamp,Solar_Irradiance_Wm2\ninvalid,400\n")
        with self.assertRaisesRegex(ValueError, "timestamp"):
            read_telemetry(path)

    def test_reject_repeated_timestamp_in_same_controller(self):
        path = self._write("timestamp,controller,Solar_Irradiance_Wm2\n"
                           "2026-10-14 11:00,meter31,400\n"
                           "2026-10-14 11:00,meter31,500\n")
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            read_telemetry(path)

    def test_reject_out_of_order_time(self):
        path = self._write("timestamp,Solar_Irradiance_Wm2\n"
                           "2026-10-14 12:00,500\n2026-10-14 11:55,400\n")
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            read_telemetry(path)

    def test_allow_same_timestamp_for_two_controllers(self):
        path = self._write("timestamp,controller,Solar_Irradiance_Wm2\n"
                           "2026-10-14 12:00,meter31,500\n"
                           "2026-10-14 12:00,meter33,500\n")
        self.assertEqual(len(read_telemetry(path)), 2)

    def test_analyze_known_small_series_and_graph(self):
        path = self._write("timestamp,controller,Solar_Irradiance_Wm2,PV_Power_W,Charge_Stage,Current_Limited\n"
                           "2026-10-14 12:00,meter31,500,1000,BulkMppt,0\n"
                           "2026-10-14 12:05,meter31,600,1200,BulkMppt,0\n"
                           "2026-10-14 12:15,meter31,800,1600,BulkMppt,0\n"
                           "2026-10-14 12:20,meter31,900,1800,BulkMppt,0\n")
        df = read_telemetry(path)
        series, summary = analyze_controller(df, "meter31", 5, 0.20, test_start="2026-10-15")
        self.assertEqual(summary["missing_timestamp_records"], 1)
        self.assertEqual(summary["interpolated_irradiance_records"], 1)
        self.assertAlmostEqual(series.loc[2, "irradiance_filled_wm2"], 700, delta=5)
        self.assertGreater(summary["modeled_energy_kwh"], 0)
        self.assertEqual(summary["regression"]["training_points"], 4)
        with tempfile.TemporaryDirectory() as directory:
            png = plot_day(series, "meter31", "2026-10-14", Path(directory))
            self.assertTrue(png.exists())
            self.assertGreater(png.stat().st_size, 5000)

    def test_full_synthetic_energy_plot_matches_summary(self):
        path = Path(__file__).resolve().parents[1] / "data" / "endeavor_synthetic_telemetry.csv"
        if not path.exists():
            self.skipTest("Bundled synthetic CSV absent")
        df = read_telemetry(path)
        series_by_controller = {}
        total_energy = 0.0
        for name in ("meter31", "meter33"):
            series, summary = analyze_controller(df, name, 20, 0.174)
            times = (series["timestamp"] - series["timestamp"].iloc[0]).dt.total_seconds() / 3600
            cumulative = cumulative_trapezoidal_energy_kwh(times.to_numpy(), series["modeled_power_w"].to_numpy())
            self.assertAlmostEqual(cumulative[-1], summary["modeled_energy_kwh"], places=8)
            self.assertTrue((np.diff(cumulative) >= -1e-12).all())
            series_by_controller[name] = series
            total_energy += cumulative[-1]
        self.assertAlmostEqual(total_energy, 506.143, delta=0.01)
        with tempfile.TemporaryDirectory() as directory:
            png = plot_cumulative_energy(series_by_controller, Path(directory))
            self.assertTrue(png.exists())
            self.assertGreater(png.stat().st_size, 5000)

    def test_realistic_synthetic_file_is_readable(self):
        path = Path(__file__).resolve().parents[1] / "data" / "endeavor_synthetic_telemetry.csv"
        if not path.exists():
            self.skipTest("Bundled demonstration CSV absent")
        df = read_telemetry(path)
        self.assertEqual(set(df["controller"].unique()), {"meter31", "meter33"})
        self.assertGreater(len(df), 8000)


class RegressionValidationTests(unittest.TestCase):
    def _dataset(self):
        dates = pd.date_range("2026-10-12 00:00", "2026-10-13 23:55", freq="5min")
        hour = dates.hour.to_numpy() + dates.minute.to_numpy() / 60
        g = np.maximum(0, 600 * np.sin((hour - 6) * np.pi / 12))
        g = np.where((hour < 6) | (hour > 18), 0.0, g)
        values = 2 * g + 10
        return pd.DataFrame({"timestamp": dates, "controller": ["meter31"] * len(dates),
                             "Solar_Irradiance_Wm2": g, "PV_Power_W": values,
                             "Charge_Stage": ["BulkMppt"] * len(dates),
                             "Current_Limited": [0] * len(dates)})

    def test_holdout_metrics_and_train_test_counts(self):
        # Create a complete 5-minute interval, including nighttime gaps, to
        # match the regular-grid assumptions in the analysis pipeline.
        frame = self._dataset()
        series, result = analyze_controller(frame, "meter31", 5, 0.2,
                                            interval_minutes=5, test_start="2026-10-13")
        reg = result["regression"]
        self.assertGreater(reg["training_points"], 50)
        self.assertGreater(reg["test_points"], 50)
        self.assertAlmostEqual(reg["slope_w_per_wm2"], 2, places=10)
        self.assertAlmostEqual(reg["intercept_w"], 10, places=10)
        self.assertAlmostEqual(reg["test_rmse_w"], 0, places=10)
        self.assertEqual(reg["status"], "tested_on_later_dates")
        self.assertEqual(set(series.loc[series["regression_partition"].eq("test"),
                                        "timestamp"].dt.strftime("%Y-%m-%d")), {"2026-10-13"})
        with tempfile.TemporaryDirectory() as folder:
            plot = plot_regression_validation(series, reg, "meter31", Path(folder))
            self.assertGreater(plot.stat().st_size, 5000)

    def test_changing_test_targets_does_not_change_training_fit(self):
        data = self._dataset()
        _, baseline = analyze_controller(data, "meter31", 5, 0.2,
                                         test_start="2026-10-13")
        other = data.copy()
        other.loc[other["timestamp"].ge(pd.Timestamp("2026-10-13")), "PV_Power_W"] += 100
        _, perturbed = analyze_controller(other, "meter31", 5, 0.2,
                                          test_start="2026-10-13")
        a, b = baseline["regression"], perturbed["regression"]
        self.assertAlmostEqual(a["slope_w_per_wm2"], b["slope_w_per_wm2"], places=12)
        self.assertAlmostEqual(a["intercept_w"], b["intercept_w"], places=12)
        self.assertGreater(b["test_rmse_w"], a["test_rmse_w"] + 90)

    def test_single_day_still_runs_without_holdout(self):
        one_day = self._dataset().iloc[:288]
        _, result = analyze_controller(one_day, "meter31", 5, 0.2)
        self.assertEqual(result["regression"]["status"], "no_test_samples")
        self.assertIsNone(result["regression"]["test_rmse_w"])

    def test_invalid_cutoff_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
            analyze_controller(self._dataset(), "meter31", 5, 0.2,
                               test_start="October 13")


if __name__ == "__main__":
    unittest.main()
