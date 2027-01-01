"""Minimal polygon geometry (no shapely dependency): point-in-polygon,
centroid/area (shoelace, degrees^2 approx), district assignment, grid sampling."""
import json, math
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).parent))
from config import STATES, BBOX, GRID_DEG
ROOT = Path(__file__).resolve().parents[1]

def rings(geom):
    if geom["type"] == "Polygon": return [geom["coordinates"][0]]
    if geom["type"] == "MultiPolygon": return [p[0] for p in geom["coordinates"]]
    return []

def _pip(x, y, ring):
    inside, j = False, len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][:2]; xj, yj = ring[j][:2]
        if ((yi > y) != (yj > y)) and (x < (xj-xi)*(y-yi)/(yj-yi) + xi):
            inside = not inside
        j = i
    return inside

def in_geom(x, y, geom): return any(_pip(x, y, r) for r in rings(geom))

def centroid_area(geom):
    A = Cx = Cy = 0.0
    for r in rings(geom):
        a = cx = cy = 0.0
        for i in range(len(r)-1):
            x1,y1 = r[i][:2]; x2,y2 = r[i+1][:2]; cr = x1*y2 - x2*y1
            a += cr; cx += (x1+x2)*cr; cy += (y1+y2)*cr
        a /= 2
        if a: cx /= 6*a; cy /= 6*a
        A += abs(a); Cx += cx*abs(a); Cy += cy*abs(a)
    return (Cx/A, Cy/A, A) if A else (0,0,0)

def load_regions(raw=None, states=None):
    """Districts (ADM2 2021) assigned to states (ADM1) by centroid-in-state.
    ADM2 file has no state field, hence the spatial join. Returns list of dicts.
    Stops with a clear message if a config state is absent from the boundary
    files (run acquire.py, which downloads all-India boundaries and cuts
    them to the states in config.py)."""
    states = states or STATES
    raw = Path(raw or ROOT/"data/raw")
    adm1 = json.loads((raw/"geoboundaries_ind_adm1_simplified.geojson").read_text())["features"]
    adm2 = json.loads((raw/"geoboundaries_ind_adm2_simplified.geojson").read_text())["features"]
    inv = {v:k for k,v in states.items()}
    present = {f["properties"]["shapeName"] for f in adm1}
    missing = [f"{code} ({name})" for code, name in states.items() if name not in present]
    if missing:
        raise ValueError(
            f"boundary files in {raw} do not contain state(s) {', '.join(missing)} "
            f"from config.py STATES (ADM1 file has: {sorted(present)}). "
            "Run src/acquire.py: it downloads the all-India geoBoundaries "
            "ADM1/ADM2 files and cuts them to the states in config.py.")
    state_feats = [f for f in adm1 if f["properties"]["shapeName"] in inv]
    districts = []
    for f in adm2:
        cx, cy, area = centroid_area(f["geometry"])
        for s in state_feats:
            if in_geom(cx, cy, s["geometry"]):
                code = inv[s["properties"]["shapeName"]]
                districts.append({"state_code": code, "state": states[code],
                    "district": f["properties"]["shapeName"], "shape_id": f["properties"]["shapeID"],
                    "centroid_lon": round(cx,4), "centroid_lat": round(cy,4),
                    "area_deg2": round(area,4), "geometry": f["geometry"]})
                break
    districts = sorted(districts, key=lambda d:(d["state_code"], d["district"]))
    no_districts = [f"{code} ({name})" for code, name in states.items()
                    if not any(d["state_code"] == code for d in districts)]
    if no_districts:
        raise ValueError(
            f"no ADM2 districts found for state(s) {', '.join(no_districts)} in "
            f"{raw}: the boundary cut is incomplete. Run src/acquire.py to "
            "re-download the all-India geoBoundaries files and re-cut them "
            "to the states in config.py.")
    return districts

def grid_points(districts):
    """0.25deg cell centres inside a district polygon. Districts with no centre
    inside their polygon (smaller than a cell) get their centroid as a
    flagged fallback point. Weight = cos(lat) ~ cell area.
    Stops if any district centroid lies outside BBOX (a district outside the
    box would silently get no/fallback-only cells): widen BBOX in config.py."""
    lat_min, lat_max, lon_min, lon_max = BBOX
    outside = [f"{d['district']} ({d['state_code']}, centroid "
               f"{d['centroid_lat']},{d['centroid_lon']})" for d in districts
               if not (lat_min <= d["centroid_lat"] <= lat_max
                       and lon_min <= d["centroid_lon"] <= lon_max)]
    if outside:
        raise ValueError(
            f"district(s) outside BBOX (lat {lat_min}..{lat_max}, "
            f"lon {lon_min}..{lon_max}): {'; '.join(outside)}. "
            "Widen BBOX in src/config.py to cover every district of the "
            "states in STATES, then rerun acquire.py.")
    pts, covered = [], set()
    lat = lat_min
    while lat <= lat_max + 1e-9:
        lon = lon_min
        while lon <= lon_max + 1e-9:
            for d in districts:
                if in_geom(lon, lat, d["geometry"]):
                    pts.append({"state_code": d["state_code"], "district": d["district"],
                                "lat": round(lat,2), "lon": round(lon,2),
                                "weight": round(math.cos(math.radians(lat)),4), "fallback": 0})
                    covered.add((d["state_code"], d["district"])); break
            lon = round(lon + GRID_DEG, 2)
        lat = round(lat + GRID_DEG, 2)
    for d in districts:
        if (d["state_code"], d["district"]) not in covered:
            pts.append({"state_code": d["state_code"], "district": d["district"],
                        "lat": d["centroid_lat"], "lon": d["centroid_lon"],
                        "weight": round(math.cos(math.radians(d["centroid_lat"])),4), "fallback": 1})
    return sorted(pts, key=lambda p:(p["state_code"], p["district"], p["lat"], p["lon"]))
