"""Generate *synthetic* OSU Endeavor-style PV telemetry for numerical-methods practice.

Matches the column names and assumptions in the earlier Solar Panel Research
endeavor_irradiance_model.py demo data; not real measurements. No claim about
actual grid-takeover events, actual measured POA, or validated module thermal specs.
"""
from __future__ import annotations

import csv
import math
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

CONTROLLERS = ("meter31", "meter33")
STC_POWER_PER_CONTROLLER_W = 3480.0  # 12 x 290 W; research layout pending confirmation
GAMMA_PER_C = -0.00394  # provisional from research code
NOCT_C = 45.0  # provisional from research code
LATITUDE_DEG = 36.1156
LONGITUDE_DEG = -97.0584
LOCAL_TZ = ZoneInfo("America/Chicago")
START = datetime(2026, 10, 2, 0, 0)
END = datetime(2026, 10, 16, 23, 55)
INTERVAL_MINUTES = 5
SEED = 20261023

FIELDS = (
    "timestamp", "controller", "PV_Voltage_V", "PV_Current_A", "PV_Power_W",
    "Solar_Irradiance_Wm2", "Air_Temp_C", "Charge_Stage", "Current_Limited",
    "PV_Partial_Shade", "logger_version",
)


def solar_elevation_deg(local_timestamp: datetime) -> float:
    """Approximate solar altitude using the NOAA fractional-year formulation."""
    t = local_timestamp.replace(tzinfo=LOCAL_TZ)
    doy = t.timetuple().tm_yday
    hour = t.hour + t.minute / 60
    fraction_year = 2 * math.pi / 365.0 * (doy - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(fraction_year)
                       - 0.032077 * math.sin(fraction_year)
                       - 0.014615 * math.cos(2 * fraction_year)
                       - 0.040849 * math.sin(2 * fraction_year))
    dec = (0.006918 - 0.399912 * math.cos(fraction_year)
           + 0.070257 * math.sin(fraction_year)
           - 0.006758 * math.cos(2 * fraction_year)
           + 0.000907 * math.sin(2 * fraction_year)
           - 0.002697 * math.cos(3 * fraction_year)
           + 0.00148 * math.sin(3 * fraction_year))
    tz_hours = t.utcoffset().total_seconds() / 3600
    solar_minutes = hour * 60 + eqtime + 4 * LONGITUDE_DEG - 60 * tz_hours
    hour_angle = math.radians(solar_minutes / 4 - 180)
    lat = math.radians(LATITUDE_DEG)
    sin_elevation = (math.sin(lat) * math.sin(dec)
                     + math.cos(lat) * math.cos(dec) * math.cos(hour_angle))
    return math.degrees(math.asin(max(-1, min(1, sin_elevation))))


def forward_power(irradiance_wm2: float, ambient_c: float) -> float:
    """Research model: STC rating, irradiance scaling, cell-temperature derate."""
    g = max(irradiance_wm2, 0)
    cell_temp = ambient_c + (NOCT_C - 20) / 800 * g
    correction = max(1 + GAMMA_PER_C * (cell_temp - 25), 0.05)
    return STC_POWER_PER_CONTROLLER_W * g / 1000 * correction


def generate_records():
    rng = random.Random(SEED)
    day_factors = [rng.uniform(0.62, 1.0) for _ in range(15)]
    times = []
    t = START
    while t <= END:
        times.append(t)
        t += timedelta(minutes=INTERVAL_MINUTES)

    env = []
    for i, t in enumerate(times):
        solar = max(0.0, math.sin(math.radians(solar_elevation_deg(t))))
        cloudy = max(0.45, min(1.08, 1 + 0.13 * math.sin(i / 6.5)))
        irradiance = max(0.0, 1120 * solar * day_factors[(t.date() - START.date()).days] * cloudy)
        ambient = 18 + 7 * solar + 3 * math.sin(i / 60)
        env.append((irradiance, ambient))

    records = []
    for controller_index, controller in enumerate(CONTROLLERS):
        for t, (weather, ambient) in zip(times, env):
            if rng.random() < 0.018:  # emulate occasional telemetry gaps as in research demo
                continue
            hour = t.hour + t.minute / 60
            shade = max(0.1, min(1.0,
                    1 - (0.22 if controller_index else 0.09)
                    * math.exp(-((hour - 9) / 1.5) ** 2)))
            effective_g = weather * shade * (0.94 if controller_index == 0 else 0.90)
            max_power = forward_power(effective_g, ambient)
            if weather < 10:
                stage = "Resting"
            elif 13.5 <= hour <= 16:
                stage = "Absorb"
            elif 16 < hour <= 18:
                stage = "FloatMppt"
            else:
                stage = "BulkMppt"
            stage_factor = 0.45 if stage == "Absorb" else 0.17 if stage == "FloatMppt" else 1.0
            measured = max_power * stage_factor * max(0.93, min(1.07, 1 + rng.gauss(0, 0.016)))
            voltage = 83.0 if weather > 15 else 5.0
            current = measured / voltage
            row = (
                t.strftime("%Y-%m-%d %H:%M:%S"), controller,
                round(voltage, 4), round(current, 6), round(measured, 5),
                round(weather, 5), round(ambient, 4), stage,
                0, int(shade < 0.85), "1.2",
            )
            records.append(row)
    records.sort(key=lambda r: (r[0], r[1]))
    return records


def main():
    folder = Path(__file__).resolve().parent
    records = generate_records()
    csv_path = folder / "endeavor_synthetic_telemetry.csv"
    db_path = folder / "endeavor_synthetic_gpg_export.db"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        writer.writerows(records)
    with sqlite3.connect(db_path) as con:
        con.execute("DROP TABLE IF EXISTS gpg_export")
        con.execute("""CREATE TABLE gpg_export(
            timestamp TEXT, controller TEXT, PV_Voltage_V REAL, PV_Current_A REAL,
            PV_Power_W REAL, Solar_Irradiance_Wm2 REAL, Air_Temp_C REAL,
            Charge_Stage TEXT, Current_Limited INTEGER, PV_Partial_Shade INTEGER,
            logger_version TEXT)""")
        con.executemany("INSERT INTO gpg_export VALUES (?,?,?,?,?,?,?,?,?,?,?)", records)
    print(f"Created {len(records)} clearly synthetic rows, CSV and SQLite.")
    print(csv_path)
    print(db_path)

if __name__ == "__main__":
    main()
