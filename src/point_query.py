"""Point query: weather for any lat/lon (solar park, city) — nearest grid
cell for reanalysis + latest forecast run, containing district, distance,
provenance and trust caveats. Usage: python src/point_query.py 19.076 72.878 [hour_iso]"""
import json, math, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from geometry import load_regions, in_geom
ROOT = Path(__file__).resolve().parents[1]

def query(lat, lon, hour="2026-12-17T12:00"):
    districts = load_regions()
    containing = next((d for d in districts if in_geom(lon, lat, d["geometry"])), None)
    grid = pd.read_csv(ROOT/"data/silver/grid_hour_reanalysis.csv.gz")
    cells = grid[["lat","lon","district","state_code","fallback"]].drop_duplicates()
    cells["dist_km"] = ((cells.lat-lat)*111)**2 + ((cells.lon-lon)*111*math.cos(math.radians(lat)))**2
    cell = cells.nsmallest(1, "dist_km").iloc[0]; cell["dist_km"] = math.sqrt(cell.dist_km)
    t = pd.Timestamp(hour, tz="UTC")
    rea = grid[(grid.lat==cell.lat)&(grid.lon==cell.lon)&(grid.valid_time_utc.astype(str).str.startswith(str(t)[:13]))]
    if "version" in rea.columns: rea = rea.sort_values("version").tail(1)  # corrected version wins
    fc = pd.read_csv(ROOT/"data/gold/district_hour_forecast.csv.gz")
    fc = fc[(fc.district==cell.district)&(fc.valid_time_utc.astype(str).str.startswith(str(t)[:13]))]
    print(f"point {lat},{lon}  containing district: "
          f"{containing['district']+', '+containing['state'] if containing else 'outside scope states'}")
    print(f"nearest cell {cell.lat},{cell.lon} ({cell.district}) {cell.dist_km:.1f} km"
          f"{' [centroid fallback]' if cell.fallback else ''}")
    cols = ["temp_c","dewpoint_c","wind10_kmh","wind100_kmh","precip_mm_h","cloud_pct","ghi_w_m2"]
    if len(rea): print("reanalysis", hour, {c: round(float(rea[c].iloc[0]),2) for c in cols}, "| source era5_openmeteo_archive (models=era5)")
    if len(fc):
        latest = fc.sort_values("run_time_utc").iloc[-1]
        print(f"forecast run {latest.run_time_utc} lead {latest.lead_hours:.0f}h",
              {c: round(float(latest[c]),2) for c in cols}, "| source gfs_single_run_openmeteo (grid-cell-weighted district value)")
    fallback_names = ", ".join(
        f"{r.district} ({r.state_code})" for r in cells[cells.fallback.astype(bool)]
        [["state_code", "district"]].drop_duplicates()
        .sort_values(["state_code", "district"]).itertuples()) or "none"
    print(f"trust: ERA5 0.25deg (~25km) grid, coastal/small districts lower "
          f"(centroid-fallback districts in the data: {fallback_names}; their cells are "
          f"snapped to the ERA5 grid); forecast is GFS, compare lead buckets in "
          f"outputs/forecast_vs_actual.csv")
    return cell

if __name__ == "__main__":
    query(float(sys.argv[1]), float(sys.argv[2]), sys.argv[3] if len(sys.argv)>3 else "2026-12-17T12:00")
