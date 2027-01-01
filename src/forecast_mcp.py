"""MCP forecasting module: next-day IEX DAM MCP (Rs/kWh), 96 blocks.
Origin: before the DAM bidding window opens (10:00 IST on D-1; bids close
12:00 IST — IEX, https://www.iexindia.com/products). Weather features are
therefore previous_day2 forecasts (issued 2 days before the valid time, so
known before bidding opens for every block), never reanalysis and never
previous_day1, whose afternoon/evening values can be issued after the
auction has closed. Same-day bids/MCV excluded (post-auction), lags only.
Main weather variant: state averages built from all 682 district grid
points (grid-cell-weighted, cos(lat), same weights as the weather
product), grouped by state. Comparison variants: the same previous_day2
fields at one demand city per state (config CITIES: Mumbai/Bengaluru/
Panaji), and a no-weather variant (every weather input removed, incl.
evening_x_temp and solar_x_ghi; calendar + price lags only) so what the
weather adds is measured, not assumed. All variants are scored on the
same 21 test days; see outputs/mcp_weather_comparison.csv. The three
state series are combined into temp_mean/ghi_mean/wind100_mean weighted
by each state's number of grid cells (MH 424, KA 253, GA 5 of 682), not
equally — equal weighting gave Goa (5 cells) the same say as Maharashtra
(424 cells). The same state weights apply to the one-city-per-state variant, where
each city stands for its state. See design.md.
Models: persistence, seasonal-naive D-7, ridge (numpy, standardised),
GBM, small MLP (32,16), quantile GBM (tau 0.1/0.5/0.9; median = point
forecast, q10-q90 = 80% interval, coverage reported).
Walk-forward expanding window. Metrics MAE paise/kWh + WAPE (weighted by
price level: sum|error| / sum(MCP), not by volume) by regime."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import MCP_CAP_RS_KWH, STATES, CITIES
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[1]; RAW, OUT = ROOT/"data/raw", ROOT/"outputs"
PREVDAY2_FIELDS = {"temp": "temperature_2m_previous_day2",
                   "ghi": "shortwave_radiation_previous_day2",
                   "wind100": "wind_speed_100m_previous_day2"}

def load_iex():
    rows = []
    for f in sorted(RAW.glob("iex_dam_*.json")):
        data = json.loads(f.read_text()); rows += data["data"] if isinstance(data, dict) else data
    df = pd.DataFrame(rows); df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
    df["block"] = df.groupby("date").cumcount()
    for c in ["purchase_bid","sell_bid","mcv","mcp"]: df[c] = pd.to_numeric(df[c], errors="coerce")
    df["mcp_rs_kwh"] = df["mcp"]/1000.0
    return df.sort_values(["date","block"]).reset_index(drop=True)

def state_weights():
    """Weight of each config state in temp_mean/ghi_mean/wind100_mean:
    its share of the district grid cells in data/raw/grid_points.json
    (MH 424/682, KA 253/682, GA 5/682), so a 5-cell state no longer
    counts as much as a 424-cell state. Same weights for the district
    and one-city-per-state variants (each city stands for its state)."""
    pts = json.loads((RAW/"grid_points.json").read_text())
    counts = {code: sum(1 for p in pts if p["state_code"] == code) for code in STATES}
    missing = [code for code, n in counts.items() if n == 0]
    if missing:
        raise ValueError(f"no grid points for state(s) {missing} in "
                         "data/raw/grid_points.json; rerun src/acquire.py "
                         "after adding the state to config.py")
    total = sum(counts.values())
    return {code: n/total for code, n in counts.items()}

def load_weather_cities():
    """Comparison variant: previous_day2 at one city per config state
    (config CITIES: Mumbai/Bengaluru/Panaji)."""
    frames = []
    for code in STATES:
        if code not in CITIES:
            raise ValueError(f"no city in config.py CITIES for state {code}; "
                             "add one city per state and rerun src/acquire.py")
        h = json.loads((RAW/f"openmeteo_prevday2_{code}.json").read_text())["hourly"]
        frames.append(pd.DataFrame({"time": pd.to_datetime(h["time"]),
            **{f"{v}_{code}": h[field] for v, field in PREVDAY2_FIELDS.items()}}).set_index("time"))
    w = pd.concat(frames, axis=1).reset_index()
    w["date"] = w.time.dt.normalize(); w["hour"] = w.time.dt.hour
    return w

def load_weather_districts():
    """Main variant: previous_day2 at all district grid points,
    grid-cell-weighted (cos(lat), incl. any centroid-fallback cells) into
    state averages — the same weighting as state reanalysis/forecast."""
    pts = json.loads((RAW/"grid_points.json").read_text())
    locs = []
    for f in sorted(RAW.glob("openmeteo_prevday2_grid_batch*.json")):
        data = json.loads(f.read_text()); locs += data if isinstance(data, list) else [data]
    assert len(locs) == len(pts), f"prevday2 grid: {len(locs)} locations vs {len(pts)} grid points"
    times = pd.to_datetime(locs[0]["hourly"]["time"])
    w = pd.DataFrame({"time": times})
    for code in STATES:
        idx = [i for i, p in enumerate(pts) if p["state_code"] == code]
        weights = np.array([pts[i]["weight"] for i in idx])
        for v, field in PREVDAY2_FIELDS.items():
            arr = np.array([locs[i]["hourly"][field] for i in idx], dtype=float)
            assert not np.isnan(arr).any(), f"prevday2 grid nulls in {field} ({code})"
            w[f"{v}_{code}"] = (arr * weights[:, None]).sum(axis=0) / weights.sum()
    w["date"] = w.time.dt.normalize(); w["hour"] = w.time.dt.hour
    return w

def features(df, weather):
    """weather=None builds the no-weather variant: no weather columns at
    all (no temp/ghi/wind means, no evening_x_temp / solar_x_ghi), only
    calendar + price/bid lags, on the same rows/test days."""
    df = df.copy(); df["hour"] = df.block//4
    if weather is not None:
        df = df.merge(weather.drop(columns="time"), on=["date","hour"], how="left")
        weights = state_weights()
        for v in ["temp","ghi","wind100"]:
            df[f"{v}_mean"] = sum(weights[c]*df[f"{v}_{c}"] for c in STATES)
    g = df.groupby("block")["mcp_rs_kwh"]
    df["lag1"], df["lag2"], df["lag7"] = g.shift(1), g.shift(2), g.shift(7)
    df["roll7_mean"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["roll28_mean"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
    for c in ["purchase_bid","sell_bid","mcv"]: df[c+"_lag1"] = df.groupby("block")[c].shift(1)
    df["bid_spread_lag1"] = df.purchase_bid_lag1 - df.sell_bid_lag1
    df["dow"] = df.date.dt.weekday; df["weekend"] = (df.dow>=5).astype(int)
    df["block_sin"] = np.sin(2*np.pi*df.block/96); df["block_cos"] = np.cos(2*np.pi*df.block/96)
    df["evening"] = ((df.hour>=18)&(df.hour<23)).astype(int)
    if weather is not None:
        df["evening_x_temp"] = df.evening*df.temp_mean
        df["solar_x_ghi"] = ((df.hour>=6)&(df.hour<18)).astype(int)*df.ghi_mean
    return df.dropna().reset_index(drop=True)

FEATS = ["block","block_sin","block_cos","dow","weekend","lag1","lag2","lag7","roll7_mean",
         "roll28_mean","purchase_bid_lag1","sell_bid_lag1","mcv_lag1","bid_spread_lag1",
         "temp_mean","ghi_mean","wind100_mean","evening","evening_x_temp","solar_x_ghi"]
# No-weather variant: every weather input removed (incl. the interactions);
# calendar (block/dow/weekend/evening) + price/bid lags only.
FEATS_NO_WEATHER = [f for f in FEATS if f not in
                    ("temp_mean","ghi_mean","wind100_mean","evening_x_temp","solar_x_ghi")]
MODELS = ["persistence","seasonal_naive","ridge","gbm","mlp","quantile_gbm"]

def ridge_fit(X, y, alpha=10.0):
    mu, sd = X.mean(0), X.std(0)+1e-9; Xs = (X-mu)/sd
    beta = np.linalg.solve(Xs.T@Xs + alpha*np.eye(X.shape[1]), Xs.T@(y-y.mean()))
    return mu, sd, beta, y.mean()

def ridge_pred(model, X):
    mu, sd, beta, ym = model; return ym + ((X-mu)/sd)@beta

def metrics(y, p):
    return {"mae_paise": round(100*np.mean(np.abs(y-p)),1),
            "wape_pct": round(100*np.sum(np.abs(y-p))/np.sum(y),2),  # weighted by price, not volume
            "bias_paise": round(100*np.mean(p-y),1)}

def run_variant(iex, weather, variant, test_days=21, feats=None):
    feats = feats or FEATS
    df = features(iex, weather)
    dates = sorted(df.date.unique()); preds = []
    for d in dates[-test_days:]:
        tr, te = df[df.date<d], df[df.date==d]
        model = ridge_fit(tr[feats].values, tr.mcp_rs_kwh.values)
        gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
              max_depth=4, random_state=42).fit(tr[feats], tr.mcp_rs_kwh)
        mlp = make_pipeline(StandardScaler(),
              MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=500,
              random_state=42)).fit(tr[feats], tr.mcp_rs_kwh)
        qgbm = {tau: HistGradientBoostingRegressor(loss="quantile", quantile=tau,
              max_iter=300, learning_rate=0.06, max_depth=4, random_state=42
              ).fit(tr[feats], tr.mcp_rs_kwh) for tau in (0.1, 0.5, 0.9)}
        preds.append(te.assign(persistence=te.lag1, seasonal_naive=te.lag7,
            ridge=np.clip(ridge_pred(model, te[feats].values), 0, MCP_CAP_RS_KWH),
            gbm=np.clip(gbm.predict(te[feats]), 0, MCP_CAP_RS_KWH),
            mlp=np.clip(mlp.predict(te[feats]), 0, MCP_CAP_RS_KWH),
            quantile_gbm=np.clip(qgbm[0.5].predict(te[feats]), 0, MCP_CAP_RS_KWH),
            q10=np.clip(qgbm[0.1].predict(te[feats]), 0, MCP_CAP_RS_KWH),
            q90=np.clip(qgbm[0.9].predict(te[feats]), 0, MCP_CAP_RS_KWH)))
    p = pd.concat(preds)
    p["regime"] = np.select([p.hour.between(6,17), p.hour.between(18,22)],
                            ["solar_06_18","evening_18_23"], "night")
    rows = []
    for model in MODELS:
        rows.append({"weather_variant": variant, "model": model, "regime": "all",
                     **metrics(p.mcp_rs_kwh, p[model])})
        for regime, sub in p.groupby("regime"):
            rows.append({"weather_variant": variant, "model": model, "regime": regime,
                         **metrics(sub.mcp_rs_kwh, sub[model])})
    cov = ((p.mcp_rs_kwh >= p.q10) & (p.mcp_rs_kwh <= p.q90)).mean()*100
    width = 100*(p.q90-p.q10).mean()
    return pd.DataFrame(rows), p, cov, width

def main(test_days=21):
    OUT.mkdir(exist_ok=True)
    iex = load_iex()
    print("state weights (grid-cell share):",
          {k: round(v, 4) for k, v in state_weights().items()})
    # Main forecast uses district-grid state averages (kept as main whatever
    # the comparison scores); one-city-per-state and no-weather are comparisons on the
    # same models / same test days.
    m_dist, p, cov, width = run_variant(iex, load_weather_districts(), "district_grid_state_avg", test_days)
    m_city, p_city, cov_c, width_c = run_variant(iex, load_weather_cities(), "one_city_per_state", test_days)
    m_none, p_none, cov_n, width_n = run_variant(iex, None, "no_weather", test_days,
                                                 feats=FEATS_NO_WEATHER)
    assert sorted(p.date.unique()) == sorted(p_city.date.unique()) == sorted(p_none.date.unique()), \
        "variants must score the same test days"
    comparison = pd.concat([m_dist, m_city, m_none], ignore_index=True)
    comparison.to_csv(OUT/"mcp_weather_comparison.csv", index=False)
    m_dist.to_csv(OUT/"mcp_metrics.csv", index=False)
    p = p.assign(weather_variant="district_grid_state_avg")
    p[["date","block","hour","mcp_rs_kwh","persistence","seasonal_naive","ridge","gbm","mlp",
       "quantile_gbm","q10","q90","regime","weather_variant"]] \
        .to_csv(OUT/"mcp_predictions.csv", index=False)
    print(f"IEX test {p.date.min().date()}..{p.date.max().date()} "
          f"capped {(p.mcp_rs_kwh>=MCP_CAP_RS_KWH).mean()*100:.1f}%  weather=previous_day2")
    print("district-grid state averages (main):")
    print(m_dist[m_dist.regime=="all"].to_string(index=False))
    print(f"quantile GBM 80% interval coverage: {cov:.1f}%  mean width: {width:.0f} paise")
    print("one-city-per-state comparison (same test days, same models):")
    print(m_city[m_city.regime=="all"].to_string(index=False))
    print(f"quantile GBM 80% interval coverage: {cov_c:.1f}%  mean width: {width_c:.0f} paise")
    print("no-weather comparison (same test days, same models, calendar+price only):")
    print(m_none[m_none.regime=="all"].to_string(index=False))
    print(f"quantile GBM 80% interval coverage: {cov_n:.1f}%  mean width: {width_n:.0f} paise")
    return comparison

if __name__ == "__main__": main()
