"""Optional gold-only Q&A script (deterministic lookups, not an agent):
answers over gold tables with provenance/quality caveats, never from raw.
Usage: python src/agent.py "hottest district" """
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

def answer(q):
    d = pd.read_csv(ROOT/"data/gold/district_hour_reanalysis.csv.gz")
    s = pd.read_csv(ROOT/"outputs/district_summary.csv")
    fva = pd.read_csv(ROOT/"outputs/forecast_vs_actual.csv")
    q = q.lower()
    fallback_names = ", ".join(
        f"{r.district} ({r.state_code})" for r in d[d.fallback_cells > 0]
        [["state_code", "district"]].drop_duplicates()
        .sort_values(["state_code", "district"]).itertuples()) or "none"
    caveat = ("Source: ERA5 reanalysis via Open-Meteo (models=era5), 14-20 Dec 2026 UTC, "
              "grid-cell-weighted 0.25deg cells; centroid-fallback districts in the "
              f"data: {fallback_names}, trust lower there. Gold contains no synthetic "
              "values and no corrected rows (the synthetic correction demo is "
              "a test fixture only).")
    if "hot" in q or "temperature" in q:
        r = s.loc[s.temp_max_c.idxmax()]; print(f"Hottest district-hour: {r.district} ({r.state_code}) max {r.temp_max_c:.1f}C, mean {r.temp_mean_c:.1f}C.")
    elif "rain" in q or "precip" in q:
        r = s.loc[s.precip_total_mm.idxmax()]; print(f"Wettest district: {r.district} ({r.state_code}) {r.precip_total_mm:.1f} mm over 7 days.")
    elif "solar" in q or "ghi" in q:
        r = s.loc[s.ghi_mean_w_m2.idxmax()]; print(f"Highest mean GHI: {r.district} ({r.state_code}) {r.ghi_mean_w_m2:.0f} W/m2 (24h mean incl. night).")
    elif "wind" in q:
        r = s.loc[s.wind100_mean_kmh.idxmax()]; print(f"Windiest at 100m: {r.district} ({r.state_code}) mean {r.wind100_mean_kmh:.1f} km/h.")
    elif "forecast" in q and ("accur" in q or "error" in q or "trust" in q):
        t = fva[fva.variable=="temp_c"]; print("Temp forecast MAE by lead:\n", t.to_string(index=False))
    elif "goa" in q:
        print(s[s.state_code=="GA"].to_string(index=False))
    else:
        st = pd.read_csv(ROOT/"data/gold/state_hour_reanalysis.csv")
        print(st.groupby("state_code").agg(temp_mean_c=("temp_c","mean"),
              ghi_mean_w_m2=("ghi_w_m2","mean"), precip_total_mm=("precip_mm_h","sum")).round(2).to_string())
    print(caveat)

if __name__ == "__main__": answer(" ".join(sys.argv[1:]) or "summary")
