"""Bronze -> silver -> gold weather pipeline (offline, from data/raw).

Before any processing, every file in data/raw is checked against
manifest.csv (SHA-256 + size); a missing, extra or mismatched file stops
the run. Bronze: byte-identical raw + manifest (copied, never edited;
stale bronze files from an earlier period are removed first).
Silver: tidy grid-hour rows (reanalysis) and district-hour forecast rows,
        unit-normalised, with source/run/ingested_at provenance. Corrections
        in data/raw/corrections/*.json supersede by version, both retained.
Gold:   district-hour + state-hour reanalysis (with version + corrected
        flag), district/state-hour forecast (every run x valid hour in
        period), forecast-vs-actual, DQ report.
Aggregation: grid-cell-weighted mean (weight = cos(lat), ~cell area) of
0.25deg cell centres inside the district polygon; precip/GHI are means
over cells (mm/h, W/m2), not sums. State reanalysis AND state forecast
use the identical method and weights over all state cells (not a mean of
district means). Fallback centroid cells (districts with no grid centre
inside their boundary polygon) are included with their cos(lat) weight
and flagged; the expected number is computed from the boundaries and
grid step (expected_fallback_districts), never typed in.
Run arrival: each GFS run's ingested_at comes from manifest.csv (assumed
availability run+6h in the sample; a late-arriving run is recorded with
its real, later ingested_at and never displaces a newer run — see
forecast_asof and tests/test_pipeline.py)."""
import csv, hashlib, json, math, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import STATES, START, END, RUN_DATES, VARS, OUT_VARS, GRID_DEG
from geometry import load_regions, grid_points, in_geom, rings
ROOT = Path(__file__).resolve().parents[1]
RAW, BRONZE, SILVER, GOLD, OUT = (ROOT/"data/raw", ROOT/"data/bronze", ROOT/"data/silver",
                                  ROOT/"data/gold", ROOT/"outputs")
PERIOD = pd.date_range(f"{START}T00:00", f"{END}T23:00", freq="h", tz="UTC")

def verify_manifest(raw):
    """SHA-256-check every manifest row before processing; stop on any
    missing/mismatched file, and on unmanifested top-level raw files
    (corrections/ is a separate, audited input). Returns {file: row}."""
    raw = Path(raw)
    with open(raw/"manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    manifest = {}
    for r in rows:
        f = raw/r["file"]
        if not f.is_file():
            raise ValueError(f"manifest check failed: {r['file']} listed but missing in {raw}")
        data = f.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != r["sha256"] or len(data) != int(r["bytes"]):
            raise ValueError(f"manifest check failed: SHA-256/size mismatch for {r['file']} "
                             f"(manifest {r['sha256'][:12]}..., actual {digest[:12]}...); stopping")
        manifest[r["file"]] = r
    extra = sorted(f.name for f in raw.iterdir()
                   if f.is_file() and f.name != "manifest.csv" and f.name not in manifest)
    if extra:
        raise ValueError(f"manifest check failed: unmanifested raw files {extra}; stopping")
    return manifest

def _load_batches(raw, pattern):
    """Return (grid points, location dicts) from batch json files in order."""
    pts = json.loads((Path(raw)/"grid_points.json").read_text())
    locs = []
    for f in sorted(Path(raw).glob(pattern)):
        data = json.loads(f.read_text())
        locs += data if isinstance(data, list) else [data]
    assert len(locs) == len(pts), f"{pattern}: {len(locs)} locations vs {len(pts)} grid points"
    return pts, locs

def _tidy(pts, locs, source, run=None):
    frames = []
    for p, loc in zip(pts, locs):
        h = loc["hourly"]
        df = pd.DataFrame({"valid_time_utc": pd.to_datetime(h["time"], utc=True)})
        for v in VARS: df[OUT_VARS[v]] = h[v]
        df["state_code"], df["district"] = p["state_code"], p["district"]
        df["lat"], df["lon"], df["weight"], df["fallback"] = p["lat"], p["lon"], p["weight"], p["fallback"]
        df["grid_lat"], df["grid_lon"] = loc["latitude"], loc["longitude"]  # snapped cell
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["source"] = source
    if run: df["run_time_utc"] = pd.Timestamp(run, tz="UTC")
    return df

def aggregate(df, keys):
    """Grid-cell-weighted (cos-lat) mean per keys; keeps n_cells, fallback
    count, and version/corrected when the input carries a version."""
    cols = list(OUT_VARS.values())
    tmp = df[keys + cols + ["weight","lat","lon","fallback"]].copy()
    for c in cols: tmp[c] = tmp[c] * tmp["weight"]
    g = tmp.groupby(keys, as_index=False)
    out = g[cols].sum(); wsum = g["weight"].sum()["weight"]
    for c in cols: out[c] = out[c] / wsum
    cells = df.groupby(keys)[["lat","lon"]].apply(lambda x: len(x.drop_duplicates())).rename("n_cells")
    fb = df.drop_duplicates(keys+["lat","lon"]).groupby(keys)["fallback"].sum().rename("fallback_cells")
    out = out.merge(cells, on=keys).merge(fb, on=keys)
    if "version" in df.columns:
        ver = df.groupby(keys)["version"].max().rename("version")
        out = out.merge(ver, on=keys)
        out["corrected"] = out["version"] > 1
    return out

def apply_corrections(silver, raw):
    """data/raw/corrections/*.json: {district, date, variable,
    hourly_values_utc (24 distinct values, UTC hours 00-23), version,
    published_at, reason, synthetic} — preliminary reanalysis replaced by
    final. Silver retains both versions; gold uses highest. Audit returned."""
    audit = []
    silver = silver.copy(); silver["version"] = 1
    corr_dir = Path(raw)/"corrections"
    for f in sorted(corr_dir.glob("*.json")) if corr_dir.exists() else []:
        c = json.loads(f.read_text())
        values = c["hourly_values_utc"]
        assert len(values) == 24 and len(set(values)) == 24, \
            f"{f.name}: hourly_values_utc must be 24 distinct hourly values"
        mask = (silver.district == c["district"]) & (silver.valid_time_utc.dt.date.astype(str) == c["date"])
        old = silver.loc[mask, c["variable"]].mean()
        new_rows = silver[mask].copy()
        new_rows[c["variable"]] = new_rows.valid_time_utc.dt.hour.map(dict(enumerate(values)))
        new_rows["version"] = c["version"]
        new_rows["source"] = "correction:" + f.name
        silver = pd.concat([silver, new_rows], ignore_index=True)
        audit.append({"file": f.name, "synthetic": bool(c.get("synthetic", False)),
                      "district": c["district"], "date": c["date"], "variable": c["variable"],
                      "version": c["version"], "published_at": c["published_at"],
                      "reason": c["reason"], "old_district_day_mean": round(float(old), 3),
                      "new_district_day_mean": round(float(np.mean(values)), 3),
                      "rows_superseded": int(mask.sum())})
    # Header row even when no correction was applied (empty audit).
    return silver, pd.DataFrame(audit, columns=[
        "file", "synthetic", "district", "date", "variable", "version",
        "published_at", "reason", "old_district_day_mean",
        "new_district_day_mean", "rows_superseded"])

def latest_version(df):
    idx = df.sort_values("version").groupby(
        ["state_code","district","lat","lon","valid_time_utc"], as_index=False).tail(1).index
    return df.loc[idx]

def forecast_asof(fc, asof):
    """Best forecast known at `asof`: newest run with run_time<=asof AND
    ingested_at<=asof. A late-arriving older run never displaces a newer run."""
    asof = pd.Timestamp(asof, tz="UTC")
    run = pd.to_datetime(fc.run_time_utc, utc=True)
    known = fc[(run <= asof) & (pd.to_datetime(fc.ingested_at, utc=True) <= asof)]
    known = known.assign(_run=pd.to_datetime(known.run_time_utc, utc=True))
    if known.empty: return known
    return known[known._run == known._run.max()].drop(columns="_run")

def expected_fallback_districts(districts, grid_deg=GRID_DEG):
    """Districts expected to need a centroid fallback cell, computed from
    the boundary polygons and the grid step alone: a district qualifies
    when no grid-lattice point (lat/lon at multiples of grid_deg, the
    ERA5 cell-centre alignment) falls inside its polygon. This is the
    DQ expectation, derived independently of the observed fallback
    flags, so adding a state updates it automatically. Only lattice
    points inside each district's bounding box are tested.
    Returns ["District (ST)", ...] sorted by state then district."""
    def lattice(lo, hi):
        v = math.ceil(lo / grid_deg - 1e-9) * grid_deg
        while v <= hi + 1e-9:
            yield round(v, 10)
            v += grid_deg
    expected = []
    for d in districts:
        xs = [p[0] for r in rings(d["geometry"]) for p in r]
        ys = [p[1] for r in rings(d["geometry"]) for p in r]
        if not any(in_geom(lon, lat, d["geometry"])
                   for lat in lattice(min(ys), max(ys))
                   for lon in lattice(min(xs), max(xs))):
            expected.append(f"{d['district']} ({d['state_code']})")
    return sorted(expected)

def validate_era5(rea):
    """Fail the run if any ERA5 snapped point is off the 0.25deg grid or
    any value is null — the two symptoms of a mislabelled archive series."""
    cells = rea[["grid_lat","grid_lon"]].drop_duplicates()
    off = cells[(abs(cells.grid_lat*4 - (cells.grid_lat*4).round()) > 1e-4) |
                (abs(cells.grid_lon*4 - (cells.grid_lon*4).round()) > 1e-4)]
    if len(off):
        raise ValueError(f"ERA5 validation failed: {len(off)} snapped points off the 0.25deg grid, "
                         f"e.g. {off.iloc[0].tolist()}; stopping")
    nulls = int(rea[list(OUT_VARS.values())].isna().sum().sum())
    if nulls:
        raise ValueError(f"ERA5 validation failed: {nulls} null values; stopping")
    return len(cells)

def main(raw=None, bronze=None, silver=None, gold=None, out=None):
    raw, bronze, silver, gold, out = (Path(p) if p else d for p, d in
        [(raw, RAW), (bronze, BRONZE), (silver, SILVER), (gold, GOLD), (out, OUT)])
    manifest = verify_manifest(raw)          # hash check before any processing
    print(f"manifest verified: {len(manifest)} files SHA-256 OK")
    for d in [bronze, silver, gold, out]: d.mkdir(parents=True, exist_ok=True)
    for f in bronze.rglob("*"):              # drop stale bronze from earlier periods
        if f.is_file(): f.unlink()
    for f in raw.rglob("*"):
        if f.is_file():
            dest = bronze/f.relative_to(raw); dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dest)
    districts = load_regions(raw)
    pd.DataFrame([{k:v for k,v in d.items() if k != "geometry"} for d in districts]) \
        .to_csv(gold/"districts.csv", index=False)

    # --- reanalysis (ERA5 via Open-Meteo archive, models=era5) ---
    pts, locs = _load_batches(raw, "era5_archive_batch*.json")
    rea = _tidy(pts, locs, "era5_openmeteo_archive")
    rea = rea[rea.valid_time_utc.isin(PERIOD)]
    n_cells_checked = validate_era5(rea)
    era5_ingested = max((r.get("ingested_at") or "" for n, r in manifest.items()
                         if n.startswith("era5_archive_")), default="")
    rea["ingested_at"] = era5_ingested or "2026-12-30T00:00:00Z"
    rea, audit = apply_corrections(rea, raw)
    rea.to_csv(silver/"grid_hour_reanalysis.csv.gz", index=False)
    audit.to_csv(out/"correction_audit.csv", index=False)
    rea_gold_src = latest_version(rea)
    d_hour = aggregate(rea_gold_src, ["state_code","district","valid_time_utc"])
    s_hour = aggregate(rea_gold_src, ["state_code","valid_time_utc"])
    for df in (d_hour, s_hour):
        df["valid_time_ist"] = (df.valid_time_utc + pd.Timedelta(hours=5, minutes=30)).dt.tz_localize(None)
        df["source"] = "era5_openmeteo_archive"
        df["quality_flags"] = [";".join(
            (["centroid_fallback_cell"] if fb > 0 else []) +
            (["corrected"] if corr else []))
            for fb, corr in zip(df.fallback_cells, df.corrected)]
    d_hour.to_csv(gold/"district_hour_reanalysis.csv.gz", index=False)
    s_hour.to_csv(gold/"state_hour_reanalysis.csv", index=False)

    # --- forecast runs (GFS single runs, 00 UTC, 10 runs) ---
    fc_d_frames, fc_s_frames = [], []
    for run in RUN_DATES:
        if not list(raw.glob(f"gfs_run{run}_batch*.json")):
            print(f"forecast run {run}: no files yet (not arrived), skipping")
            continue  # a run that has not arrived is absent, not an error;
                      # a partially-arrived run still fails the count assert
        pts, locs = _load_batches(raw, f"gfs_run{run}_batch*.json")
        fc = _tidy(pts, locs, "gfs_single_run_openmeteo", run=f"{run}T00:00")
        fc = fc[fc.valid_time_utc.isin(PERIOD)]           # clip to 7-day period
        fc["lead_hours"] = (fc.valid_time_utc - fc.run_time_utc).dt.total_seconds()/3600
        # Arrival time from the manifest (real late arrival if recorded there);
        # fall back to assumed run+6h availability.
        arrived = [r.get("ingested_at") for n, r in manifest.items()
                   if n.startswith(f"gfs_run{run}_") and r.get("ingested_at")]
        fc["ingested_at"] = max(arrived) if arrived else f"{run}T06:00:00Z"
        fc_d_frames.append(aggregate(fc, ["state_code","district","valid_time_utc",
                                          "run_time_utc","lead_hours","ingested_at"]))
        # State forecast: same grid-cell weights over all state cells as the
        # state reanalysis above (not a mean of district means).
        fc_s_frames.append(aggregate(fc, ["state_code","valid_time_utc",
                                          "run_time_utc","lead_hours","ingested_at"]))
    fc_d = pd.concat(fc_d_frames, ignore_index=True); fc_d["source"] = "gfs_single_run_openmeteo"
    fc_d["version"], fc_d["corrected"] = 1, False
    fc_d.to_csv(silver/"district_hour_forecast.csv.gz", index=False)
    fc_d.to_csv(gold/"district_hour_forecast.csv.gz", index=False)
    fc_s = pd.concat(fc_s_frames, ignore_index=True); fc_s["source"] = "gfs_single_run_openmeteo"
    fc_s["version"], fc_s["corrected"] = 1, False
    fc_s.to_csv(gold/"state_hour_forecast.csv.gz", index=False)

    # --- forecast vs actual (district, by lead bucket) ---
    m = fc_d.merge(d_hour, on=["state_code","district","valid_time_utc"], suffixes=("_fc","_rea"))
    m["lead_bucket"] = pd.cut(m.lead_hours, [-1,24,48,72,200], labels=["0-24h","24-48h","48-72h",">72h"])
    rows = []
    for (bucket, var) in [(b,v) for b in m.lead_bucket.cat.categories for v in OUT_VARS.values()]:
        sub = m[m.lead_bucket == bucket]; err = sub[f"{var}_fc"] - sub[f"{var}_rea"]
        rows.append({"lead_bucket": bucket, "variable": var, "n": len(sub),
                     "mae": round(err.abs().mean(),3), "bias": round(err.mean(),3)})
    fva = pd.DataFrame(rows); fva.to_csv(out/"forecast_vs_actual.csv", index=False)

    # --- DQ report ---
    exp_d, exp_s = len(districts)*len(PERIOD), len(STATES)*len(PERIOD)
    dq = [
        ("manifest files SHA-256 verified", len(manifest), len(manifest)),
        ("district_hour_reanalysis rows", len(d_hour), exp_d),
        ("state_hour_reanalysis rows", len(s_hour), exp_s),
        ("forecast runs", fc_d.run_time_utc.nunique(), len(RUN_DATES)),
        ("district_hour_forecast rows", len(fc_d), None),
        ("state_hour_forecast rows", len(fc_s), None),
        ("ERA5 snapped cells on 0.25deg grid", n_cells_checked, n_cells_checked),
        ("reanalysis null cells (all vars)", int(rea_gold_src[list(OUT_VARS.values())].isna().sum().sum()), 0),
        ("forecast null cells (all vars)", int(fc_d[list(OUT_VARS.values())].isna().sum().sum()), 0),
        ("corrected district-hours (version>1)", int(d_hour.corrected.sum()), None),
        ("temp range C", f"{d_hour.temp_c.min():.1f}..{d_hour.temp_c.max():.1f}", "plausible"),
        ("GHI max W/m2", round(d_hour.ghi_w_m2.max(),1), "<=1200"),
        ("precip max mm/h", round(d_hour.precip_mm_h.max(),2), ">=0"),
        ("dewpoint>temp rows", int((d_hour.dewpoint_c > d_hour.temp_c+0.5).sum()), 0),
        ("fallback districts", int((d_hour.fallback_cells>0).groupby(
            [d_hour.state_code, d_hour.district]).any().sum()),
         len(expected_fallback_districts(districts))),
    ]
    pd.DataFrame(dq, columns=["check","observed","expected"]).to_csv(out/"dq_report.csv", index=False)

    # --- analytical summary ---
    summ = d_hour.groupby(["state_code","district"]).agg(
        temp_mean_c=("temp_c","mean"), temp_max_c=("temp_c","max"),
        ghi_mean_w_m2=("ghi_w_m2","mean"), precip_total_mm=("precip_mm_h","sum"),
        wind100_mean_kmh=("wind100_kmh","mean"), n_cells=("n_cells","first")).round(2).reset_index()
    summ.to_csv(out/"district_summary.csv", index=False)
    # State headline = grid-cell-weighted state-hour table, not district means.
    print(s_hour.groupby("state_code").agg(
          temp_mean_c=("temp_c","mean"), ghi_mean_w_m2=("ghi_w_m2","mean"),
          precip_total_mm=("precip_mm_h","sum"), n_cells=("n_cells","first")).round(2).to_string())
    print(fva[fva.variable.isin(["temp_c","dewpoint_c","ghi_w_m2","wind100_kmh"])].to_string(index=False))
    gold_hash = hashlib.sha256(pd.util.hash_pandas_object(
        d_hour.sort_values(["state_code","district","valid_time_utc"]).reset_index(drop=True)).values.tobytes()).hexdigest()[:16]
    print(f"gold district-hour {len(d_hour)}/{exp_d}  state-hour {len(s_hour)}/{exp_s}  "
          f"forecast rows {len(fc_d)}  gold_checksum {gold_hash}")
    return d_hour, s_hour, fc_d

if __name__ == "__main__": main()
