"""Weather forecast check: gold district forecasts vs gold reanalysis.

Compares district-hour forecasts with lead_hours < 24 (the same-day
00 UTC run, lead 0-23h) against district-hour reanalysis at the same
valid time, and writes outputs/forecast_error_by_hour.csv with MAE and
bias for temperature and GHI by hour of day (UTC and IST columns).

Sign convention: bias = forecast minus actual (reanalysis), so a
positive bias means the forecast ran hot / bright. MAE is the mean
absolute error in the same units (deg C for temperature, W/m2 for GHI).

Also printed: daytime GHI error over hours where actual GHI > 20 W/m2,
and a time-shift check for GHI (forecast at valid time t compared with
reanalysis at t + shift, shift in -2..+2 hours) so any timestamp
misalignment would show up as a better score at a non-zero shift.
No cause is claimed for any pattern found; this script only measures.

Usage: python src/weather_check.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAX_LEAD_HOURS = 24        # keep forecasts with lead_hours below this
DAYTIME_GHI_MIN = 20.0     # W/m2; daytime := actual GHI above this
SHIFTS_HOURS = range(-2, 3)


def _ist_label(hour_utc):
    """IST clock label for a UTC hour (IST = UTC+5:30)."""
    minutes = (hour_utc * 60 + 330) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def main():
    fc = pd.read_csv(ROOT / "data/gold/district_hour_forecast.csv.gz",
                     parse_dates=["valid_time_utc", "run_time_utc"])
    rea = pd.read_csv(ROOT / "data/gold/district_hour_reanalysis.csv.gz",
                      parse_dates=["valid_time_utc"])
    fc = fc[fc.lead_hours < MAX_LEAD_HOURS].copy()
    if fc.duplicated(["state_code", "district", "valid_time_utc"]).any():
        raise ValueError("more than one forecast per district-hour below "
                         f"{MAX_LEAD_HOURS}h lead; cannot pair unambiguously")

    keys = ["state_code", "district", "valid_time_utc"]
    m = fc.merge(rea, on=keys, suffixes=("_fc", "_rea"), validate="one_to_one")
    if len(m) != len(fc):
        raise ValueError(f"only {len(m)} of {len(fc)} short-lead forecasts "
                         "matched a reanalysis row")
    for var in ("temp_c", "ghi_w_m2"):
        m[var + "_err"] = m[var + "_fc"] - m[var + "_rea"]   # forecast - actual
    m["hour_utc"] = m.valid_time_utc.dt.hour

    by_hour = m.groupby("hour_utc").agg(
        n=("temp_c_err", "size"),
        temp_mae_c=("temp_c_err", lambda e: e.abs().mean()),
        temp_bias_forecast_minus_actual_c=("temp_c_err", "mean"),
        temp_forecast_mean_c=("temp_c_fc", "mean"),
        temp_actual_mean_c=("temp_c_rea", "mean"),
        ghi_mae_w_m2=("ghi_w_m2_err", lambda e: e.abs().mean()),
        ghi_bias_forecast_minus_actual_w_m2=("ghi_w_m2_err", "mean"),
        ghi_forecast_mean_w_m2=("ghi_w_m2_fc", "mean"),
        ghi_actual_mean_w_m2=("ghi_w_m2_rea", "mean"),
    ).reset_index()
    by_hour.insert(1, "hour_ist", by_hour.hour_utc.map(_ist_label))
    by_hour.insert(2, "ist_day_offset",
                   ((by_hour.hour_utc * 60 + 330) // (24 * 60)).astype(int))
    out_path = ROOT / "outputs/forecast_error_by_hour.csv"
    by_hour.to_csv(out_path, index=False)

    print(f"Weather forecast check: {len(m)} district-hours, forecasts with "
          f"lead_hours < {MAX_LEAD_HOURS} (runs "
          f"{fc.run_time_utc.min():%Y-%m-%d} to {fc.run_time_utc.max():%Y-%m-%d} 00 UTC) "
          f"vs reanalysis, valid {m.valid_time_utc.min():%Y-%m-%d %H:%M} to "
          f"{m.valid_time_utc.max():%Y-%m-%d %H:%M} UTC.")
    print("Bias = forecast - actual throughout.")
    print(by_hour.round(3).to_string(index=False))

    hot = by_hour.loc[by_hour.temp_bias_forecast_minus_actual_c.idxmax()]
    cold = by_hour.loc[by_hour.temp_bias_forecast_minus_actual_c.idxmin()]
    print(f"Largest positive temperature bias: {hot.temp_bias_forecast_minus_actual_c:+.2f} C "
          f"at {int(hot.hour_utc):02d} UTC ({hot.hour_ist} IST); largest negative: "
          f"{cold.temp_bias_forecast_minus_actual_c:+.2f} C at {int(cold.hour_utc):02d} UTC "
          f"({cold.hour_ist} IST).")

    day = m[m.ghi_w_m2_rea > DAYTIME_GHI_MIN]
    print(f"Daytime GHI (actual GHI > {DAYTIME_GHI_MIN:g} W/m2, n={len(day)}): "
          f"MAE {day.ghi_w_m2_err.abs().mean():.1f} W/m2, "
          f"bias {day.ghi_w_m2_err.mean():+.1f} W/m2, against daytime actual mean "
          f"{day.ghi_w_m2_rea.mean():.1f} W/m2 (forecast mean {day.ghi_w_m2_fc.mean():.1f} W/m2).")

    # Time-shift check: pair forecast(t) with reanalysis(t + shift). A
    # timestamp misalignment would score best at a non-zero shift.
    print("GHI time-shift check (forecast at t vs reanalysis at t + shift):")
    shift_rows = []
    for shift in SHIFTS_HOURS:
        shifted = rea[keys + ["ghi_w_m2"]].copy()
        shifted["valid_time_utc"] = shifted.valid_time_utc - pd.Timedelta(hours=shift)
        paired = fc[keys + ["ghi_w_m2"]].merge(
            shifted, on=keys, suffixes=("_fc", "_rea"), validate="one_to_one")
        err = paired.ghi_w_m2_fc - paired.ghi_w_m2_rea
        corr = paired.ghi_w_m2_fc.corr(paired.ghi_w_m2_rea)
        shift_rows.append((shift, len(paired), err.abs().mean(), err.mean(), corr))
        print(f"  shift {shift:+d}h: n={len(paired)}, GHI MAE {err.abs().mean():.1f} W/m2, "
              f"bias {err.mean():+.1f} W/m2, correlation {corr:.4f}")
    best_mae = min(shift_rows, key=lambda r: r[2])
    best_corr = max(shift_rows, key=lambda r: r[4])
    if best_mae[0] == 0 and best_corr[0] == 0:
        print("Conclusion: solar (GHI) lines up best with no time shift - "
              "lowest MAE and highest correlation both at shift 0h, so the "
              "forecast and reanalysis timestamps align for GHI.")
    else:
        print(f"Conclusion: GHI does NOT line up best at zero shift - lowest MAE "
              f"at shift {best_mae[0]:+d}h, highest correlation at shift "
              f"{best_corr[0]:+d}h; investigate timestamp alignment before "
              "interpreting the hourly errors.")
    print(f"Wrote {out_path.relative_to(ROOT)} ({len(by_hour)} rows).")
    return by_hour


if __name__ == "__main__":
    main()
