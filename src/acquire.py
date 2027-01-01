"""Download real public data into data/raw + manifest.csv
(file, url, bytes, sha256, ingested_at).
Sources: Open-Meteo archive with models=era5 (ERA5 reanalysis — the archive
default model is NOT ERA5, so the model is named explicitly), Open-Meteo
single-runs (GFS forecast runs as issued), Open-Meteo previous-runs
(previous_day2 MCP weather: district grid points + one city per state),
IEX DAM files copied from the power project folder (same public API; if that folder
is missing, IEX files already in data/raw are kept and manifested),
geoBoundaries ADM1/ADM2 simplified. The boundary files in data/raw are cut
to the states in config.py; if a config state is missing from them (or the
files are absent), the all-India files are downloaded from the geoBoundaries
API (simplifiedGeometryGeoJSON) and cut to config states, keeping the same
file names/format so pipeline.py still runs offline from data/raw.
Resume: a file already in raw is reused only if its full request URL matches
the URL recorded for it in the existing manifest.csv (and it still parses /
covers the expected period); otherwise it is re-downloaded, so a grid or
config change never silently reuses old batches.
ingested_at: actual retrieval time, except GFS runs where it records the
assumed operational availability (run + 6 h) used by the as-of logic — the
sample files themselves were retrieved later, in one batch. A reused file
keeps the ingested_at already recorded in the manifest.
Automation in production: same URLs on a schedule (archive T+5d, forecast
run 00 UTC daily), hash-check, skip unchanged, quarantine schema drift."""
import csv, gzip, hashlib, json, shutil, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from config import STATES, CITIES, START, END, RUN_DATES, FORECAST_DAYS, VARS, MODEL, PRICE_START, PRICE_END
from geometry import load_regions, grid_points, centroid_area, in_geom
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT/"data/raw"; RAW.mkdir(parents=True, exist_ok=True)
HOURLY = ",".join(VARS); BATCH = 170; GRID_BATCH = 100
PREVDAY2 = ("temperature_2m_previous_day2,shortwave_radiation_previous_day2,"
            "wind_speed_100m_previous_day2")
ADM1_FILE = "geoboundaries_ind_adm1_simplified.geojson"
ADM2_FILE = "geoboundaries_ind_adm2_simplified.geojson"
GEOBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen/IND/ADM{level}/"

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "weather-data-product/1.0",
                                                 "Accept-Encoding": "gzip"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = b"".join(iter(lambda: resp.read(1 << 16), b""))
                return gzip.decompress(data) if resp.headers.get("Content-Encoding") == "gzip" else data
        except urllib.error.HTTPError as e:
            if attempt == 7: raise
            time.sleep(60 if e.code == 429 else 5*(attempt+1))  # respect rate limit
        except Exception:  # incl. IncompleteRead on large batch responses
            if attempt == 7: raise
            time.sleep(5*(attempt+1))

def read_manifest(raw=RAW):
    """Existing manifest.csv as {file: row}; {} if absent/unreadable."""
    path = Path(raw)/"manifest.csv"
    if not path.is_file():
        return {}
    try:
        with open(path, newline="") as fh:
            return {r["file"]: r for r in csv.DictReader(fh)}
    except Exception:
        return {}

def _valid_existing(name, data, url, manifest):
    """Resume support: reuse a file already in raw ONLY if the full request
    URL matches the URL recorded for that file in manifest.csv (a grid/config
    change changes the URL, so old batches are re-downloaded, never silently
    kept) AND the file parses and covers the expected period."""
    row = (manifest or {}).get(name)
    if not row or row.get("url") != url:
        return False
    try:
        d = json.loads(data); loc = d[0] if isinstance(d, list) else d
        t0, t1 = loc["hourly"]["time"][0], loc["hourly"]["time"][-1]
    except Exception:
        return False
    if name.startswith("era5_archive_"):
        return t0 == f"{START}T00:00" and t1 == f"{END}T23:00" and all(
            abs(loc[c]*4 - round(loc[c]*4)) < 1e-6 for c in ("latitude", "longitude"))
    if name.startswith("gfs_run"):
        run = name[len("gfs_run"):len("gfs_run")+10]
        return t0 == f"{run}T00:00"
    if name.startswith("openmeteo_prevday2_"):
        return t0 == f"{PRICE_START}T00:00" and t1 == f"{PRICE_END}T23:00"
    return False

def batches(pts, size=BATCH):
    for i in range(0, len(pts), size): yield i//size, pts[i:i+size]

def make_job(manifest, raw=RAW):
    def job(args):
        name, url, ingested_at = args
        existing = Path(raw)/name
        if existing.is_file() and _valid_existing(name, existing.read_bytes(), url, manifest):
            data = existing.read_bytes()  # URL matches manifest: skip unchanged
            kept = (manifest.get(name) or {}).get("ingested_at")
            ingested_at = ingested_at or kept
        else:
            data = fetch(url); (Path(raw)/name).write_bytes(data)
        return {"file": name, "url": url, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "ingested_at": ingested_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    return job

def ensure_boundaries(raw=RAW, states=None, fetch_fn=None):
    """Make sure the ADM1/ADM2 files in raw cover every state in config.

    The shipped files are cut to the config states only. If a config state
    is missing from them (e.g. a state was just added to config.py), or the
    files are absent/unparseable, download the all-India simplified files
    from the geoBoundaries API and cut them: ADM1 to the config states,
    ADM2 to districts whose centroid lies in those states (the same
    spatial join load_regions uses). File names and GeoJSON format are
    unchanged, so pipeline.py keeps running offline from data/raw.
    Returns {file: source_url} for files (re)written, {} if already fine."""
    raw = Path(raw); raw.mkdir(parents=True, exist_ok=True)
    states = states or STATES
    fetch_fn = fetch_fn or fetch
    try:
        districts = load_regions(raw, states)
        if all(any(d["state_code"] == code for d in districts) for code in states):
            return {}  # current cut already covers every config state
    except Exception:
        pass  # missing/incomplete cut: fall through to all-India download
    wanted = set(states.values())
    written, state_feats = {}, None
    for level, name in ((1, ADM1_FILE), (2, ADM2_FILE)):
        meta = json.loads(fetch_fn(GEOBOUNDARIES_API.format(level=level)))
        url = meta["simplifiedGeometryGeoJSON"]
        doc = json.loads(fetch_fn(url))
        if level == 1:
            state_feats = [f for f in doc["features"]
                           if f["properties"]["shapeName"] in wanted]
            found = {f["properties"]["shapeName"] for f in state_feats}
            if found != wanted:
                raise ValueError(
                    f"geoBoundaries ADM1 has no state(s) {sorted(wanted - found)} "
                    f"from config.py STATES (names must match geoBoundaries "
                    f"shapeName exactly; all-India ADM1 has: "
                    f"{sorted(f['properties']['shapeName'] for f in doc['features'])})")
            keep = state_feats
        else:
            keep = []
            for f in doc["features"]:
                cx, cy, _ = centroid_area(f["geometry"])
                if any(in_geom(cx, cy, s["geometry"]) for s in state_feats):
                    keep.append(f)
            if not keep:
                raise ValueError("geoBoundaries ADM2 cut produced no districts "
                                 f"for states {sorted(wanted)}; stopping")
        cut = {k: doc[k] for k in ("type", "name", "crs") if k in doc}
        cut["features"] = keep
        (raw/name).write_text(json.dumps(cut))
        written[name] = url
        print(f"boundaries: downloaded all-India ADM{level} ({url}), "
              f"cut to {len(keep)} feature(s) for {sorted(wanted)} -> {name}")
    # The cut must now satisfy the same check the pipeline applies.
    districts = load_regions(raw, states)
    print(f"boundaries: {len(districts)} districts across "
          f"{sorted({d['state_code'] for d in districts})}")
    return written

def iex_rows(raw=RAW, src=None, now=None, manifest=None):
    """Manifest rows for the IEX DAM files. Copy from the power project folder when
    available; if that folder/files are missing, keep the IEX files already
    in data/raw and list those in the manifest instead of dropping them."""
    raw = Path(raw)
    src = Path(src) if src else ROOT.parent/"submission/data/raw"
    now = now or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = manifest or {}
    rows = []
    src_files = sorted(src.glob("iex_dam_*.json")) if src.is_dir() else []
    if src_files:
        for f in src_files:
            shutil.copy(f, raw/f.name); data = f.read_bytes()
            rows.append({"file": f.name, "url": "copied from the power project folder (IEX DAM public API, see design.md)",
                         "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "ingested_at": now})
        return rows
    kept = sorted(raw.glob("iex_dam_*.json"))
    if not kept:
        raise ValueError(
            f"IEX DAM files not found in the power project folder ({src}) or in {raw}; "
            "the MCP module needs them. Restore submission/data/raw or place "
            "iex_dam_*.json files in data/raw, then rerun acquire.py.")
    print(f"IEX: the power project folder not found at {src}; keeping "
          f"{len(kept)} IEX file(s) already in {raw}")
    for f in kept:
        data = f.read_bytes()
        prev = manifest.get(f.name) or {}
        rows.append({"file": f.name,
                     "url": prev.get("url") or "kept from existing data/raw (IEX DAM public API, see design.md)",
                     "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                     "ingested_at": prev.get("ingested_at") or now})
    return rows

def probe_era5(pt):
    """Before the full download: one point with models=era5 must return all
    7 fields, no nulls, snapped onto the 0.25deg ERA5 grid."""
    url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={pt['lat']}&longitude={pt['lon']}"
           f"&start_date={START}&end_date={END}&hourly={HOURLY}&timezone=UTC&models=era5")
    d = json.loads(fetch(url)); h = d["hourly"]
    for v in VARS:
        assert v in h and len(h[v]) == len(h["time"]) and all(x is not None for x in h[v]), \
            f"ERA5 probe: field {v} missing/short/null"
    for coord in ("latitude", "longitude"):
        assert abs(d[coord]*4 - round(d[coord]*4)) < 1e-6, f"ERA5 probe: {coord}={d[coord]} off 0.25 grid"
    print(f"ERA5 probe OK: {pt['lat']},{pt['lon']} -> snapped {d['latitude']},{d['longitude']}, "
          f"all {len(VARS)} fields, {len(h['time'])} h, no nulls")

def main():
    manifest = read_manifest(RAW)
    boundary_urls = ensure_boundaries(RAW)  # all-India fetch+cut if a state is missing
    pts = grid_points(load_regions())
    (RAW/"grid_points.json").write_text(json.dumps(pts, indent=1))
    probe_era5(pts[0])
    jobs = []
    for i, b in batches(pts):
        lat = ",".join(str(p["lat"]) for p in b); lon = ",".join(str(p["lon"]) for p in b)
        jobs.append((f"era5_archive_batch{i}.json",
            f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
            f"&start_date={START}&end_date={END}&hourly={HOURLY}&timezone=UTC&models=era5", None))
        for run in RUN_DATES:
            jobs.append((f"gfs_run{run}_batch{i}.json",
                f"https://single-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                f"&hourly={HOURLY}&run={run}T00:00&forecast_days={FORECAST_DAYS}&timezone=UTC&models={MODEL}",
                f"{run}T06:00:00Z"))  # assumed availability, see module docstring
    # MCP weather, previous_day2 (issued 2 days before valid time, so known
    # before the IEX DAM bidding window opens 10:00 IST on D-1; see design.md).
    # Main variant: every district grid point, grouped by state in forecast_mcp.
    for i, b in batches(pts, GRID_BATCH):
        lat = ",".join(str(p["lat"]) for p in b); lon = ",".join(str(p["lon"]) for p in b)
        jobs.append((f"openmeteo_prevday2_grid_batch{i}.json",
            f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            f"&start_date={PRICE_START}&end_date={PRICE_END}&hourly={PREVDAY2}"
            f"&timezone=Asia%2FKolkata", None))
    # Comparison variant: one demand city per state (config CITIES), same fields.
    missing_cities = [code for code in STATES if code not in CITIES]
    if missing_cities:
        raise ValueError(f"no city in config.py CITIES for state(s) {missing_cities}; "
                         "add one city per state (name, lat, lon) and rerun acquire.py")
    for code in STATES:
        city, lat, lon = CITIES[code]
        jobs.append((f"openmeteo_prevday2_{code}.json",
            f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            f"&start_date={PRICE_START}&end_date={PRICE_END}&hourly={PREVDAY2}"
            f"&timezone=Asia%2FKolkata", None))
    # Remove stale downloads from a previous period/config so the bundle is
    # coherent (geoboundaries, IEX and corrections/ are kept).
    planned = {name for name, _, _ in jobs}
    for f in RAW.iterdir():
        if f.is_file() and f.name not in planned and (
                f.name.startswith(("era5_archive_", "gfs_run", "openmeteo_prevday"))):
            f.unlink(); print(f"removed stale {f.name}")
    print(f"{len(pts)} grid points, {len(jobs)} downloads")
    with ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(make_job(manifest, RAW), jobs))
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # IEX DAM history reused from the power project (same source, documented there);
    # if that folder is missing, keep + manifest the IEX files already here.
    rows += iex_rows(RAW, now=now, manifest=manifest)
    for name in [ADM1_FILE, ADM2_FILE, "grid_points.json"]:
        data = (RAW/name).read_bytes()
        if name in boundary_urls:
            url = boundary_urls[name] + " (all-India file, cut to config states)"
        elif name.startswith("geo"):
            url = (manifest.get(name) or {}).get("url") or "geoBoundaries gbOpen IND (see design.md)"
        else:
            url = "derived: 0.25deg centres in ADM2 polygons"
        rows.append({"file": name, "url": url,
                     "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "ingested_at": now})
    with open(RAW/"manifest.csv","w",newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file","url","bytes","sha256","ingested_at"])
        w.writeheader(); w.writerows(sorted(rows, key=lambda r: r["file"]))
    print(f"manifest: {len(rows)} files, {sum(r['bytes'] for r in rows)/1e6:.1f} MB")

if __name__ == "__main__": main()
