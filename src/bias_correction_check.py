#!/usr/bin/env python3
"""Post-hoc quick test: can the hourly temperature bias be corrected?

Done after the main results were frozen; not part of the original
pipeline and it changes no gold table or headline number. It answers
one question: if we learn each hour-of-day's usual forecast error
(forecast minus ERA5 actual) from earlier days only, and subtract it
from later forecasts, how much does the temperature miss fall?

Method (no leakage): forecasts with lead < 24 h (each day's own
00 UTC GFS run) are scored against ERA5 district-hour actuals.
14-16 Dec 2026 are only ever used for learning. For each day
17-20 Dec, the correction for an hour is the mean error at that
hour over all earlier days in the week; the corrected days never
contribute to their own correction. In a live system ERA5 arrives
about five days late, so the learning days would be older still.

Writes outputs/bias_correction_check.csv (one row per UTC hour,
scored on 17-20 Dec) and prints the summary. Stdlib only.
"""
import csv
import gzip
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEARN_UNTIL = "2026-12-17"  # correct this day onwards, learn before it


def load_errors():
    actual = {}
    with gzip.open(ROOT / "data/gold/district_hour_reanalysis.csv.gz",
                   "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            actual[(r["district"], r["valid_time_utc"])] = float(r["temp_c"])
    rows = []  # (day, hour_utc, forecast - actual)
    with gzip.open(ROOT / "data/gold/district_hour_forecast.csv.gz",
                   "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            if float(r["lead_hours"]) >= 24:
                continue
            a = actual.get((r["district"], r["valid_time_utc"]))
            if a is not None:
                rows.append((r["valid_time_utc"][:10],
                             int(r["valid_time_utc"][11:13]),
                             float(r["temp_c"]) - a))
    return rows


def main():
    rows = load_errors()
    corrected = []
    for day, hour, err in rows:
        if day < LEARN_UNTIL:
            continue
        past = [e for d, h, e in rows if h == hour and d < day]
        corrected.append((day, hour, err, err - statistics.mean(past)))

    by_hour = defaultdict(list)
    for day, hour, err, corr in corrected:
        by_hour[hour].append((err, corr))

    out = ROOT / "outputs/bias_correction_check.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["hour_utc", "hour_ist", "n_district_hours",
                    "mae_before_c", "bias_before_c", "mae_after_c",
                    "bias_after_c", "scope"])
        for hour in range(24):
            vals = by_hour[hour]
            w.writerow([hour, f"{(hour + 5) % 24:02d}:30", len(vals),
                        f"{statistics.mean(abs(e) for e, _ in vals):.3f}",
                        f"{statistics.mean(e for e, _ in vals):.3f}",
                        f"{statistics.mean(abs(c) for _, c in vals):.3f}",
                        f"{statistics.mean(c for _, c in vals):.3f}",
                        "17-20 Dec 2026, corrected from earlier days only"])

    before = statistics.mean(abs(e) for _, _, e, _ in corrected)
    after = statistics.mean(abs(c) for _, _, _, c in corrected)
    evening = by_hour[13]  # 13 UTC = 18:30 IST
    hours_over = lambda idx: sum(
        1 for vals in by_hour.values()
        if statistics.mean(abs(v[idx]) for v in vals) > 2)
    print(f"scored {len(corrected)} district-hours, 17-20 Dec 2026 "
          f"(correction learned from earlier days only)")
    print(f"average temperature miss: {before:.2f} -> {after:.2f} C")
    print(f"18:30 IST miss: "
          f"{statistics.mean(abs(e) for e, _ in evening):.2f} -> "
          f"{statistics.mean(abs(c) for _, c in evening):.2f} C")
    print(f"hours with miss above 2 C: {hours_over(0)} -> {hours_over(1)} "
          f"of 24")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
