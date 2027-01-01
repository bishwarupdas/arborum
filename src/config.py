"""Scope settings: states, cities, period, grid and variables."""
STATES = {"MH": "Maharashtra", "GA": "Goa", "KA": "Karnataka"}  # MH: Mumbai coastal; GA: small/coastal
# One demand city per state for the one-city-per-state MCP weather comparison variant.
# Adding a state: add it to STATES and CITIES here, widen BBOX if needed,
# then rerun acquire.py (it fetches all-India boundaries and cuts them).
CITIES = {"MH": ("Mumbai", 19.076, 72.8777),
          "KA": ("Bengaluru", 12.9716, 77.5946),
          "GA": ("Panaji", 15.4909, 73.8278)}
START, END = "2026-12-14", "2026-12-20"          # 7 days, hourly, UTC grain (IST = UTC+5:30)
# Period ends 20 Dec so ERA5 (published ~5 days late) is available on 30 Dec;
# an ERA5-labelled series running to 27 Dec on 29 Dec cannot be ERA5.
RUN_DATES = [f"2026-12-{d:02d}" for d in range(11, 21)]  # 00 UTC runs, 3d before .. last day
FORECAST_DAYS = 4                                  # each run reaches >=3 days ahead
GRID_DEG = 0.25
BBOX = (11.5, 22.0, 72.5, 80.75)                   # lat_min, lat_max, lon_min, lon_max
VARS = ["temperature_2m","dew_point_2m","wind_speed_10m","wind_speed_100m",
        "precipitation","cloud_cover","shortwave_radiation"]  # last = GHI W/m2
OUT_VARS = {"temperature_2m":"temp_c","dew_point_2m":"dewpoint_c","wind_speed_10m":"wind10_kmh",
            "wind_speed_100m":"wind100_kmh","precipitation":"precip_mm_h",
            "cloud_cover":"cloud_pct","shortwave_radiation":"ghi_w_m2"}
MODEL = "gfs_global"                               # single-runs forecast model
MCP_CAP_RS_KWH = 10.0
PRICE_START, PRICE_END = "2026-09-29", "2026-12-29"  # IEX DAM history / MCP weather
