# ECEN 4293 - Solar Panel Power Estimation and Energy Analysis

An individually submitted Python numerical-methods project, developed using **only synthetic data** patterned after the telemetry fields in the earlier OSU Endeavor solar research. The included CSV is **not actual Endeavor Building solar production or panel-plane irradiance**.

## Quick start (Windows PowerShell / VS Code)

Open the `ECEN4293_Solar_Final_Project` folder in VS Code, then run these commands in a **PowerShell terminal in this folder**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --date 2026-10-14
python -m unittest discover -s tests -v
```

If PowerShell blocks virtual-environment activation, run the Python executable directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --date 2026-10-14
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Or, with dependencies already installed, simply run `python main.py --date 2026-10-14` from this folder.

## Folder structure

```text
ECEN4293_Solar_Final_Project/
|-- data/
|   `-- endeavor_synthetic_telemetry.csv
|-- src/
|   |-- __init__.py
|   |-- analysis.py              # CSV validation, missing data, summary
|   |-- numerical_methods.py     # own spline, integration, regression
|   `-- plots.py                # labeled figures
|-- tests/
|   `-- test_project.py          # standard-library unittest suite
|-- outputs/                    # generated PNGs and JSON summary
|-- reports/
|   `-- proposal.tex
|-- scripts/
|   `-- create_endeavor_sample.py  # earlier research-matched generator
|-- main.py
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Usage and numeric assumptions

```powershell
python main.py --controller meter31 --date 2026-10-14 --area 20 --efficiency 0.174
python main.py --controller meter33 --date 2026-10-10 --area 20 --efficiency 0.174
python main.py --controller both --date 2026-10-14
python main.py --date 2026-10-14 --test-start 2026-10-13
```

`--area` (m²) and `--efficiency` (fraction) are **assumed user inputs**, not verified physical specifications from the Endeavor system. The demonstration defaults, 20 m² and 0.174, give `1000 * 20 * 0.174 = 3480 W` per controller at 1000 W/m², matching the **provisional** 3.48 kW per-controller nominal rating in the earlier research code. Actual module dimensions/efficiency have not been verified. The power model is an idealized baseline `P = ηAG` and **does not** apply temperature derating; the synthetic extracted PV power *does* include temperature effects, shading, and charge-stage reductions from the research-style generator. Therefore, modeled and extracted powers are not expected to match perfectly.

The class project intentionally does not infer battery state or grid takeover. `Solar_Irradiance_Wm2` is a **simulated shared weather reference**, not a true measured plane-of-array irradiance sensor.

## Numerical methods

1. **Natural cubic spline:** solve the tridiagonal second-derivative system with the Thomas algorithm and impose natural boundary conditions, `S''(first)=S''(last)=0`. Fill only interior gaps up to two five-minute samples; never extrapolate or fabricate long outages.
2. **Trapezoidal energy integration:** `E_kWh = sum((P[i]+P[i+1])/2 * delta_hours) / 1000`. Reject unfilled data instead of silently counting missing values as zero.
3. **Least-squares linear regression:** calculate slope and intercept for synthetic `PV_Power_W` versus weather-reference irradiance. Train using only `BulkMppt` and explicitly non-current-limited records with valid positive irradiance to reduce stage-related bias. Report **training** and **chronologically held-out testing** RMSE and R². Only eligible BulkMppt rows are used for both evaluation sets; these are not estimates of real-world site accuracy.

## Cumulative modeled energy plot (new)

The full run now saves `outputs/cumulative_modeled_energy.png`. The upper panel
shows the modeled power (W) over all 15 simulated days; the lower panel shows
cumulative energy (kWh), with a line for each controller and their sum.

The cumulative curve uses the **same from-scratch composite trapezoidal rule**
as the final energy calculation. At each interval the program adds
`(power[i-1] + power[i]) / 2 * delta_hours / 1000` kWh.
The ending values must match the console energy summaries. This graph uses
**modeled available power** `P = efficiency * area * irradiance` and does NOT
represent measured or synthetic extracted energy after controller limits.

Example output (the figure below is generated from synthetic data):

![Cumulative modeled PV energy](reports/figures/cumulative_modeled_energy.png)

## Regression holdout validation (update)

The original regression evaluation used the same observations for fitting and scoring. It now fits the slope and intercept on **qualifying observations before October 13, 2026** and independently evaluates on qualifying observations **October 13-16, 2026**. The split can be changed with `--test-start YYYY-MM-DD`.

Only original (non-interpolated) observations with valid irradiance and synthetic extracted power, `BulkMppt` charge stage, and an explicitly false current-limiting flag are eligible. Ineligible `Absorb`, `FloatMppt`, and `Resting` records are **excluded** from the regression fitting, test metrics, and dashed prediction line. The idealized `P = ηAG` baseline remains plotted across the whole day.

The program now writes an additional `outputs/meter31_regression_validation.png` (and `meter33` counterpart) with training/held-out scatter and signed residuals, plus `test_rmse_w`, `test_r2`, `training_points`, and `test_points` in `analysis_summary.json`. No real data is involved. The holdout represents synthetic unseen dates only, not proven real-world performance. When there are fewer than two qualifying observations after the cutoff, test metrics remain unavailable instead of being invented.

## Proposal requirements: how to verify

| # | Requirement | Verification |
|---|-------------|-------------|
| 1 | Read CSV; reject bad/non-increasing timestamps | `test_reject_invalid_timestamp`, `test_reject_out_of_order_time` |
| 2 | Own spline fills interior gaps; linear error <= 1e-6 W/m² | `test_fill_interior_linear_missing` |
| 3 | P = ηAG; example 1000 W | `test_power_exact_proposal_example` |
| 4 | 1000 W for two hours gives 2.00 kWh | `test_energy_exact_proposal_example` |
| 5 | Regression recovers `P = 0.35G + 20` within 1% | `test_regression_exact_proposal_example` |
| 6 | Labeled irradiance and power graphs | `test_analyze_known_small_series_and_graph`, `test_holdout_metrics_and_train_test_counts`, and `outputs/*.png` |
| 7 | Print peak W, energy kWh, RMSE | `main.py` console and `outputs/analysis_summary.json` (training and holdout metrics) |
| 8 | Entire demo runs without building-specific instruments | `python main.py --date 2026-10-14` |

Optional extension: `test_full_synthetic_energy_plot_matches_summary` verifies the full-data cumulative curve and its consistency with the final energy total.

## Data provenance

The CSV contains 8,484 synthetic controller records at approximately five-minute intervals spanning October 2–16, 2026, with missing records to simulate telemetry gaps. The original research-matched generator is provided in `scripts/create_endeavor_sample.py` for transparency. Data columns are the earlier research `gpg_export` fields: `timestamp`, `controller`, `PV_Voltage_V`, `PV_Current_A`, `PV_Power_W`, `Solar_Irradiance_Wm2`, `Air_Temp_C`, `Charge_Stage`, `Current_Limited`, `PV_Partial_Shade`, and `logger_version`.

## Academic assistance disclosure

This is planned as an individual class project. ChatGPT assisted in drafting the project proposal, designing and generating the demonstration implementation and tests, and documenting the work. The student is able to personally run, review, understand, and test all submitted code, and disclose additional collaboration as required by the instructor.
