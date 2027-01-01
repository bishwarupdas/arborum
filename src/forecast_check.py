"""Price-result robustness check from saved predictions only (no retraining).

Reads outputs/mcp_predictions.csv and writes outputs/mcp_robustness.csv.

Columns in the input are in Rs/kWh: mcp_rs_kwh is the actual price,
persistence and quantile_gbm are point predictions, and q10/q90 are the
lower/upper bounds of the quantile GBM's 80% range. MAEs below are
converted to paise/kWh (x100).

A block is "capped" when the actual price is at the Rs 10/kWh cap
(mcp_rs_kwh >= 10) and "uncapped" otherwise. The split matters because
at the cap the actual price cannot go higher, so errors there are
one-sided and not comparable with errors on uncapped blocks.

Also reported: days won by each model (lower daily MAE) and the mean
daily MAE gap (quantile GBM minus persistence) with a 95% range from
resampling whole days with replacement (bootstrap over days, so the
within-day correlation of blocks is preserved), fixed seed.

Usage: python src/forecast_check.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAP_RS_KWH = 10.0          # market cap; capped := actual price >= cap
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42


def main():
    df = pd.read_csv(ROOT / "outputs/mcp_predictions.csv", parse_dates=["date"])
    needed = ["date", "mcp_rs_kwh", "persistence", "quantile_gbm", "q10", "q90"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"mcp_predictions.csv is missing columns {missing}")
    if df[needed].isna().any().any():
        raise ValueError("mcp_predictions.csv has nulls in the columns this check uses")
    # Quantile crossing (q10 > q90) is reported, not fatal: such a block
    # simply cannot be inside its own range, so coverage counts it out.
    crossed = df.q10 > df.q90

    df["err_persistence_paise"] = (df.persistence - df.mcp_rs_kwh).abs() * 100
    df["err_quantile_gbm_paise"] = (df.quantile_gbm - df.mcp_rs_kwh).abs() * 100
    df["in_range"] = (df.mcp_rs_kwh >= df.q10) & (df.mcp_rs_kwh <= df.q90)
    df["segment"] = np.where(df.mcp_rs_kwh >= CAP_RS_KWH, "capped", "uncapped")

    rows = []

    def add(metric, segment, model, value, unit, n, detail=""):
        rows.append({"metric": metric, "segment": segment, "model": model,
                     "value": value, "unit": unit, "n": n, "detail": detail})

    segments = {"capped": df[df.segment == "capped"],
                "uncapped": df[df.segment == "uncapped"],
                "all": df}
    for segment, sub in segments.items():
        detail = (f"actual price >= Rs {CAP_RS_KWH:g}/kWh" if segment == "capped"
                  else f"actual price < Rs {CAP_RS_KWH:g}/kWh" if segment == "uncapped"
                  else "all blocks")
        add("block_count", segment, "none", len(sub), "blocks", len(df), detail)
        add("block_share", segment, "none", 100 * len(sub) / len(df), "pct_of_blocks",
            len(df), detail)
        add("mae", segment, "persistence", sub.err_persistence_paise.mean(),
            "paise_per_kwh", len(sub), detail)
        add("mae", segment, "quantile_gbm", sub.err_quantile_gbm_paise.mean(),
            "paise_per_kwh", len(sub), detail)
        add("range_coverage", segment, "quantile_gbm_q10_q90",
            100 * sub.in_range.mean(), "pct_of_blocks", len(sub),
            "share of blocks with q10 <= actual <= q90; " + detail)

    add("quantile_crossing_count", "all", "quantile_gbm_q10_q90",
        int(crossed.sum()), "blocks", len(df),
        "blocks with q10 > q90 (crossed quantiles); counted as outside the range")

    # Days won: lower daily MAE wins the day.
    daily = df.groupby("date").agg(
        mae_persistence=("err_persistence_paise", "mean"),
        mae_quantile_gbm=("err_quantile_gbm_paise", "mean"),
        blocks=("mcp_rs_kwh", "size"))
    n_days = len(daily)
    add("days_won", "all", "persistence",
        int((daily.mae_persistence < daily.mae_quantile_gbm).sum()),
        "days", n_days, "days with lower daily MAE than quantile GBM")
    add("days_won", "all", "quantile_gbm",
        int((daily.mae_quantile_gbm < daily.mae_persistence).sum()),
        "days", n_days, "days with lower daily MAE than persistence")
    add("days_tied", "all", "none",
        int((daily.mae_quantile_gbm == daily.mae_persistence).sum()),
        "days", n_days, "days with equal daily MAE")

    # Mean daily MAE gap with a whole-day bootstrap 95% range.
    gap = (daily.mae_quantile_gbm - daily.mae_persistence).to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resampled = rng.choice(gap, size=(BOOTSTRAP_RESAMPLES, n_days), replace=True)
    boot_means = resampled.mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    boot_detail = (f"whole-day bootstrap, {BOOTSTRAP_RESAMPLES} resamples of "
                   f"{n_days} days with replacement, seed {BOOTSTRAP_SEED}; "
                   "gap = quantile GBM daily MAE - persistence daily MAE")
    add("daily_mae_gap_mean", "all", "quantile_gbm_minus_persistence",
        gap.mean(), "paise_per_kwh", n_days, boot_detail)
    add("daily_mae_gap_ci95_low", "all", "quantile_gbm_minus_persistence",
        lo, "paise_per_kwh", n_days, boot_detail)
    add("daily_mae_gap_ci95_high", "all", "quantile_gbm_minus_persistence",
        hi, "paise_per_kwh", n_days, boot_detail)

    out = pd.DataFrame(rows, columns=["metric", "segment", "model", "value",
                                      "unit", "n", "detail"])
    out_path = ROOT / "outputs/mcp_robustness.csv"
    out.to_csv(out_path, index=False)

    def val(metric, segment, model):
        return float(out[(out.metric == metric) & (out.segment == segment)
                         & (out.model == model)].value.iloc[0])

    print(f"Price robustness check: {len(df)} blocks over {n_days} days "
          f"({df.date.min().date()} to {df.date.max().date()}), saved predictions only.")
    print(f"Capped blocks (actual >= Rs {CAP_RS_KWH:g}/kWh): "
          f"{int(val('block_count', 'capped', 'none'))} of {len(df)} "
          f"({val('block_share', 'capped', 'none'):.1f}%).")
    for segment in ("capped", "uncapped", "all"):
        print(f"  {segment:>8}: persistence MAE {val('mae', segment, 'persistence'):.1f} paise, "
              f"quantile GBM MAE {val('mae', segment, 'quantile_gbm'):.1f} paise, "
              f"80% range coverage {val('range_coverage', segment, 'quantile_gbm_q10_q90'):.1f}% "
              f"(n={int(val('block_count', segment, 'none'))})")
    print(f"Quantile crossing (q10 > q90): {int(crossed.sum())} block(s), "
          "counted as outside the range.")
    print(f"Days won (lower daily MAE): quantile GBM "
          f"{int(val('days_won', 'all', 'quantile_gbm'))} of {n_days}, persistence "
          f"{int(val('days_won', 'all', 'persistence'))} of {n_days}, tied "
          f"{int(val('days_tied', 'all', 'none'))}.")
    print(f"Mean daily MAE gap (quantile GBM - persistence): "
          f"{val('daily_mae_gap_mean', 'all', 'quantile_gbm_minus_persistence'):.2f} paise, "
          f"95% whole-day bootstrap range "
          f"[{val('daily_mae_gap_ci95_low', 'all', 'quantile_gbm_minus_persistence'):.2f}, "
          f"{val('daily_mae_gap_ci95_high', 'all', 'quantile_gbm_minus_persistence'):.2f}] paise "
          f"({BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED}).")
    print(f"Wrote {out_path.relative_to(ROOT)} ({len(out)} rows).")
    return out


if __name__ == "__main__":
    main()
