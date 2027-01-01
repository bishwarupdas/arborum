# Weather data product for Indian districts and states

Bishwarup Das · Product Lead assignment for Arborum Labs · Assignment 2 (weather)

I built hourly weather for all 68 districts of Maharashtra, Goa and Karnataka, 14 to 20 December 2026 (UTC). It holds what happened (ERA5) and what was forecast at the time (10 GFS runs), plus a module to forecast the next day's electricity price (MCP).

**Open the page:** https://bishwarupdas.github.io/arborum/

Please start with `design.pdf`, where I explain my choices, results and limits.

## Run it

Needs Python 3.10 or newer. After the packages are installed it works offline, because I've included the downloaded samples.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/pipeline.py          # builds the dataset, about 1 minute
python tests/test_pipeline.py   # rerun, correction and late-forecast demos, about 4 minutes
python src/forecast_mcp.py      # retrains the price models, about 10 minutes
```

I've saved the price results in `outputs/`, so the last step is optional.

Ask for any place, or ask a question:

```bash
python src/point_query.py 19.076 72.878 2026-12-17T12:00   # latitude, longitude, UTC hour
python src/agent.py "hottest district"
```

## Main results

| What | Result |
|---|---|
| District-hours filled | 11,424 of 11,424 |
| State-hours filled | 504 of 504 |
| Temperature forecast, average miss | 1.64 °C |
| Temperature forecast, worst hour (6:30 PM IST) | 3.60 °C |
| Price: copying yesterday | 44.0 paise/kWh average miss |
| Price: best trained model | 45.9 paise/kWh average miss |

## The required demonstrations

In `tests/test_pipeline.py` I run the real pipeline and show that:

1. running it twice gives the same table, with no duplicates
2. a corrected value replaces the old one, and both versions are kept
3. a late forecast run doesn't displace a newer one
4. a changed raw file stops the run

For the correction I use a made-up file, labelled SYNTHETIC, on a temporary copy. My delivered data has no made-up values.

## Folders

| Path | What it holds |
|---|---|
| `index.html` | The page: results and a district explorer |
| `design.pdf`, `design.md` | Design note (same text) |
| `src/config.py` | States, dates and grid. Change this to add a state |
| `src/acquire.py` | Downloads the weather data again (needs internet). Keeps the saved IEX price files |
| `src/pipeline.py` | Raw files to final tables |
| `src/forecast_mcp.py` | Price forecast |
| `src/point_query.py`, `src/agent.py` | Place lookup and simple questions |
| `src/*_check.py` | Extra checks on the forecast results |
| `data/raw` | Downloaded samples, with source links and fingerprints in `manifest.csv` |
| `data/silver`, `data/gold` | Cleaned and final tables |
| `outputs` | Results and data-quality report |

`data/bronze` is an exact copy of `data/raw`, so I left it out. The pipeline creates it on the first run.
