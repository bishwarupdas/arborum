# Design note: weather data product

Bishwarup Das · Assignment 2 (weather)

## 1. The problem

Teams that forecast power demand and prices need hourly weather for any district, state or place. They need to know what happened, what was forecast at the time, and how far to trust each number. Public sources are scattered, get revised, and come as grid squares instead of districts.

The brief sets no targets, so I set these six.

| Measure | Target | Result |
|---|---|---|
| Complete | Every district has every hour | Met: 11,424 of 11,424 |
| Traceable | Every row names its source and any warning | Met |
| No peeking | Price tests use only what was known before bidding | Met by design |
| Safe updates | Reruns, corrections and late files don't damage data | Met: tests pass |
| Accurate | Temperature within 2 °C on average at every hour | Not met: 3.6 °C at 6:30 PM |
| Useful for price | Smaller error than copying yesterday's price | Not met: 45.9 against 44.0 paise |

## 2. Sources

| Source | Used for | Main limit |
|---|---|---|
| ERA5, through Open-Meteo | What happened | About 5 days late. A model estimate, not a station reading |
| GFS single runs, through Open-Meteo | What was forecast | One forecast model only |
| Open-Meteo previous runs | Weather inputs for the price model | I didn't name a model in the request, so Open-Meteo chose it. It may not be GFS |
| geoBoundaries (districts 2021, states 2011) | Boundaries | Karnataka shows 30 districts, because Vijayanagara is missing |
| IEX day-ahead market | Prices | Undocumented web endpoint |

Licences: Open-Meteo is CC BY 4.0, and its free service is for non-commercial use. District boundaries are ODbL 1.0 and state boundaries CC BY 2.5 IN. IEX data belongs to IEX and is included only as a sample.

I chose Open-Meteo because it gives hourly data, needs no account and keeps past forecast runs. It also converts units and accumulated rain and radiation to hourly values. The period ends on 20 December because later ERA5 data wasn't out when I downloaded it.

## 3. Data model

- **Actual weather:** I keep one row per district (or state) and hour.
- **Forecast weather:** the same, plus the forecast run. I keep all overlapping runs.
- **Time:** I store it in UTC, with IST alongside for actuals.
- **Units:** °C, km/h, mm per hour, % cloud, W/m² sunlight.
- **Trust columns:** source, number of grid cells, borrowed cells and version. Forecasts also carry their arrival time.

I kept each field's meaning from source to final table. For example, `temperature_2m` becomes `temp_c` and `shortwave_radiation` becomes `ghi_w_m2`.

**Layers.** I used three. Bronze is an exact copy of my downloads, silver is the cleaned data, and gold is the final district and state tables.

## 4. From grid squares to districts

For each district, I average the 0.25° grid points inside it, weighted by cell area. I do the same for states, using all their grid points.

Mumbai and Mumbai Suburban are too small to contain a grid point, so I use the nearest one for each and mark it with a warning. Coastal cells mix land and sea, so trust is lower there.

I treat each point as fully inside or outside a district. Exact overlap would be better. I also didn't weight by population, which would suit demand better.

## 5. Quality, reruns and corrections

- **Checks:** I compare every raw file with its saved fingerprint (SHA-256). The run stops on a changed file, an empty ERA5 value or a point off the ERA5 grid. Row counts, empty forecast values and ranges go into `outputs/dq_report.csv`.
- **Rerun:** I get the same table with no duplicates.
- **Correction:** I use the new version, keep the old one and log the change.
- **Late forecast:** I record when each run arrived. A query "as of" a time uses the newest run that had arrived by then.
- **Failure:** a partly downloaded forecast run stops the pipeline. A missing run is skipped and reported.

I assumed each GFS run arrived 6 hours after it started, because I downloaded all the runs together.

To automate it, I'd schedule `acquire.py` daily for forecasts and about five days later for ERA5, then run the pipeline. I downloaded the IEX prices separately, so I still need to add that step to the script.

## 6. How good is the weather forecast?

I compared the forecasts with ERA5. The average temperature miss is 1.64 °C in the first 24 hours and 1.71 °C after 72. The average hides a daily pattern: 2.7 °C too warm at 9:30 AM and 3.6 °C too cold at 6:30 PM, when evening demand matters.

*Chart in design.pdf: Temperature forecast error by hour, first 24 hours of each run.*

Dewpoint is about 5 °C too low at every lead time, so I'd correct it before using it. The week was almost dry, so I couldn't test rain.

As a quick test, I learned each hour's usual error from earlier days and removed it. On 17 to 20 December the average miss fell from 1.62 to 1.14 °C. Four days is too few to prove it.

## 7. Price forecast

I forecast all 96 blocks of the next day. Bidding opens at 10 AM the day before, so I use weather forecasts made 48 hours before each hour.

I compared two simple rules (copy yesterday, copy last week) with four trained models: ridge regression, gradient boosting, a small neural network, and quantile gradient boosting, which also gives a range. I tested 21 days, 9 to 29 December, retraining each day on past days only.

*Chart in design.pdf: Average price error over 21 test days.*

- **Copying yesterday had the lowest error,** 44.0 paise against 45.9. The gap is too small to be sure over 21 days: its 95% range is -6.8 to +13.5 paise.
- **I found no clear gain from weather.** The same model without weather missed by 46.0.
- **The 80% range held 78.9% of prices,** but 94% at the Rs 10 price cap and only 72% elsewhere.

I think more data would help: a longer history, weather weighted by population, expected solar and wind output, and plant outages.

## 8. Limits and next steps

I didn't finish population weighting, a second forecast model, or checks against weather stations. I'd do these next:

1. Add more history, then judge the price model again.
2. Weight weather by where people live.
3. Correct temperature by hour of day.
4. Adjust the price range by hour of day.

To add a state, I edit its name, city and map box in `src/config.py`, then rerun. I tested this with Kerala in a separate copy, and every hour was filled.
