# Brooklyn Fair Rent

**Is this apartment fairly priced?** Enter a Brooklyn address, the unit's size and amenities, and the
asking rent. The app estimates a fair market-rate range, explains what drives it, shows comparable
listings, and flags buildings that likely contain rent-stabilized units. A second mode compares several
apartments and ranks them by how good a deal each is *relative to its own fair price*.

![Brooklyn Rent Evaluator: fair-rent range, drivers and building facts for a 2-bedroom on Hart St](docs/screenshot.png)

| | |
|---|---|
| **Data** | 22,530 rental listings across 8,552 buildings in all 38 Brooklyn ZIP codes, joined to 11 public datasets |
| **Model** | Quantile gradient boosting (P25 / P50 / P75), weighted by building, calibrated on building-grouped cross-validation |
| **Accuracy** | Middle estimate off by **$522 (12.4%)** on buildings the model never saw, vs. $647 for a ZIP × bedroom median |
| **Stack** | Python, pandas, scikit-learn, SHAP, Streamlit, Altair, pydeck |

---

## What it does

**Evaluate an apartment**
- **Fair-rent range.** The middle 50% of likely asking rents for this unit, and a verdict on the asking
  rent (below market, within range, above market).
- **Why.** A SHAP breakdown of what raises or lowers the estimate: location, size, building age and
  renovation, violations, subway access, noise, crime, and the amenities you select.
- **Building facts.** Year built, last major work, housing-code violations per unit, subway distance, and
  noise and crime ranked against all Brooklyn buildings.
- **Rent-stabilization flag.** Buildings on the 2025 Rent Guidelines Board list get a warning, since a
  stabilized unit's legal rent may be below market.
- **Comparable listings.** The 10 most similar nearby listings, on a map.
- **Neighborhood context.** StreetEasy median rent, share of listings with price cuts, inventory, and a
  5-year trend.
- **True monthly cost.** Free months, broker fees and monthly fees spread over the lease.

**Compare apartments**
- Enter several apartments in a table. Each one is scored by how far its **effective cost** sits below
  **its own** fair estimate, so a pricier apartment can still be the better deal.
- Results show a ranked table, a chart of each apartment's fair range against its cost, a map, and a
  drill-down into any one of them. Gaps smaller than the model's error are called out as ties.

## Results

Evaluated with 5-fold cross-validation **grouped by building**: units from the same building never sit in
both training and test data, which would otherwise flatter the score.

| Metric | Building-grouped CV | Newest 20% of listings |
|---|---|---|
| Mean absolute error (middle estimate) | $522 | $567 |
| Mean absolute % error | 12.4% | 11.6% |
| % error for a typical building (each building weighted once) | 14.3% | 15.3% |
| Actual prices inside the P25–P75 range (target 50%) | 51% | 48% |
| Below range / above range (target 25% / 25%) | 24% / 25% | 25% / 27% |
| Typical range width | $677 | $762 |
| Baseline: ZIP × bedroom median | $647 MAE | — |

**External check against StreetEasy.** For the 32 neighborhoods with at least 30 recent listings, the
building-weighted median of the training data falls within 6% of StreetEasy's published median in 24 of
them; the median gap is 2.6%.

## How it works

```
Rentcast listings ─┐
NYC PLUTO ─────────┤                      ┌─► quantile GBM (P25/P50/P75) ─► calibrated range
HPD violations ────┤                      │        weighted 1/√(listings per building)
DOB filings ───────┼─► clean ─► match to ─┤
RGB stabilized ────┤   & join   building  ├─► SHAP explanations
MTA · parks ───────┤            (BBL)     ├─► nearest comparable listings
311 noise · NYPD ──┤                      └─► StreetEasy sanity check
StreetEasy · ZORI ─┘
```

1. **Listings.** Asking rents from the Rentcast API, pulled one ZIP code at a time and cached per month
   to stay within the free tier (about 50 calls a month). Room shares and implausible square footage are
   cleaned out.
2. **Matching to buildings.** Each address is geocoded with NYC Planning's GeoSearch to a tax-lot ID
   (BBL), falling back to the nearest lot.
3. **Building and location features:**
   - building age, last major alteration, size and type (PLUTO, DOB NOW filings)
   - class B and C housing-code violations per unit (HPD)
   - rent-stabilized and 421-a status (Rent Guidelines Board list, parsed from PDF)
   - subway distance and lines within 800 m
   - distance to parks
   - 311 noise complaints within 150 m and NYPD felonies within 400 m
   - distance to Manhattan job centers
   - the StreetEasy neighborhood median
4. **Time adjustment.** Older listings are scaled to today's market using the Zillow Observed Rent Index
   for their ZIP.
5. **Model.** Three scikit-learn `HistGradientBoostingRegressor` models with quantile loss, trained on
   log rent:
   - Bedrooms, bathrooms and square footage are constrained so more space can never lower the estimate.
   - Listings are weighted by 1/√(listings in the same building).
   - The low and high sides of the range are stretched separately until out-of-fold coverage is 25% on
     each side.
6. **Amenities.** The listing data has no amenity fields, so amenities are applied as transparent,
   user-adjustable premiums on top of the model. Defaults are anchored to published NYC estimates where
   they exist (washer/dryer, dishwasher, doorman), discounted for bundling and for what the model already
   prices. The rest are labelled rules of thumb, and each slider shows its source. Laundry and outdoor
   space are single choices, so their premiums can't stack.

## What the experiments showed

Every candidate change was tested with the same building-grouped cross-validation
(`scripts/feature_test.py`) before going in.

| Change | Result | Decision |
|---|---|---|
| **Down-weight large buildings** (1/√n) | 36% of listings came from just 20 new lease-up buildings, skewing estimates. Weighting narrowed the range by 11% and moved Crown Heights from +15% to −2% vs. StreetEasy | ✅ Kept |
| **Calibrate the range per side** | Raw quantile models covered only 35–42% of prices, and lopsidedly. Per-side calibration gives 25% / 25% | ✅ Kept |
| **Location features + StreetEasy median** (all of Brooklyn) | None helped alone; together, error 12.9% → 12.5% and range $711 → $672 | ✅ Kept |
| StreetEasy median with only 8 ZIPs of data | Made the range *wider*: with about 5 neighborhoods there was nothing to learn | ❌ Then; ✅ once all of Brooklyn was pulled |
| Median rent of the nearest similar listings as a feature | Slightly worse (latitude/longitude already capture it) | ❌ |
| Floor number parsed from the unit number | Better on average but no better for a typical building, and a wider range | ❌ |
| Assessed value per square foot | No gain | ❌ |
| Dropping stale listings (on market > 180 days) | No gain | ❌ |
| 4× more listings in the same ZIPs (learning curve) | MAE $582 → $544: diminishing returns | More data mainly helps *coverage* |
| Fit amenity premiums from the Census American Housing Survey (NY metro) | Only 390 market-rate renters; ranges of ±15–30 points; location bias (dishwasher +38%, washer/dryer −3%) | ❌ Defaults anchored to published StreetEasy/Priceonomics figures instead |

**Takeaway.** Most of the remaining error comes from unit-level details no free dataset records:
condition, light, layout, renovation quality. The biggest remaining improvement would come from
labelled amenity and condition data, not more listings.

## Engineering notes

- **Exact explanations.** SHAP's tree explainer gave non-additive results with scikit-learn's native
  categorical splits, so categoricals are one-hot encoded. The contributions now sum exactly to each
  prediction.
- **Geocoder guardrail.** GeoSearch always returns *something* ("123 Nowhere Lane" → "123 Evers Lane"),
  and its confidence scores don't separate good matches from bad. Matches are verified independently:
  the house number must be equal and the street name must closely match after normalizing abbreviations.
- **API budget.** Every Rentcast response is cached by month and page, so re-running never spends calls
  twice. Dry runs show the cost before any call.
- **Data licensing.** Rentcast's terms allow derivative works and displaying data to app users, but not
  clearly republishing the raw data. So the trained model and the public datasets are committed here,
  while the raw listings live in a private repo that the deployed app downloads at startup.

## Limitations

- Estimates are of **asking** rents, not signed rents. Concessions and negotiation aren't captured beyond
  what you enter.
- Amenity premiums are anchored to published estimates or rules of thumb, not fitted to this data.
- A building on the stabilized list doesn't mean every unit is stabilized. Only DHCR can confirm a
  unit's status.
- The model reflects the market when the data was pulled (November 2026) until it's refreshed.

---

## Running it yourself

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env            # add RENTCAST_API_KEY (and optionally SOCRATA_APP_TOKEN)
.venv/bin/streamlit run app.py  # reads only data/app/; never calls Rentcast
```

### Refreshing the data
```bash
.venv/bin/python -m src.ingest.rentcast --all --dry-run   # shows how many API calls a pull would use
.venv/bin/python -m scripts.refresh --all                 # pull all 38 ZIPs, rebuild features, retrain
.venv/bin/python -m scripts.refresh --skip-rentcast --city-data   # refresh only the NYC open data
.venv/bin/python -m scripts.feature_test                  # compare candidate feature sets
.venv/bin/python -m scripts.publish_data                  # upload listings to the private data repo
```
StreetEasy has no API. Download the Rentals "All" files from the
[StreetEasy Data Dashboard](https://streeteasy.com/blog/data-dashboard) into `data/raw/All/` first.

### Deployment (Streamlit Community Cloud)
1. **Create app** → this repo, branch `main`, file `app.py`. In Advanced settings, choose Python 3.14
   (3.11 or newer works).
2. Add secrets so the app can fetch the private listings:
   ```toml
   DATA_REPO = "willfisher27/rent_price_evaluator_data"
   DATA_REPO_TOKEN = "github_pat_..."   # fine-grained, read-only Contents on the data repo only
   ```
   Without them the app still runs; only comparable listings are hidden.
3. Settings → Sharing → restrict viewers by email if you want it private.
4. **Reboot after changing anything outside `app.py`.** Streamlit Cloud picks up each push, but it only
   re-runs `app.py`: modules it has already imported (everything in `src/`) and `.streamlit/config.toml`
   (the theme) can stay at their old versions, which shows up as an `ImportError` or old styling. After a
   push that touches those files, open the app → **Manage app** → **⋮** → **Reboot app**.

### Layout
```
app.py                   Streamlit dashboard (two tabs)
src/ingest/              one downloader per data source -> data/raw/ (git-ignored)
src/geocode.py           GeoSearch wrapper + match verification
src/features.py          cleaning, building matching, feature engineering -> data/app/
src/model.py             quantile models, building weights, calibration, evaluation, SHAP, comps
src/pricing.py           amenity premiums, net-effective cost, deal scoring
scripts/refresh.py       monthly pipeline
scripts/feature_test.py  building-grouped CV comparison of feature sets
scripts/publish_data.py  upload listings to the private data repo
data/app/                files the app reads (committed, except listings.parquet)
```

## Data sources

[Rentcast](https://developers.rentcast.io) (listings) ·
[NYC PLUTO](https://data.cityofnewyork.us/d/64uk-42ks) ·
[HPD violations](https://data.cityofnewyork.us/d/wvxf-dwi5) ·
[DOB NOW job filings](https://data.cityofnewyork.us/d/w9ak-ipjd) ·
[Rent Guidelines Board stabilized building lists](https://rentguidelinesboard.cityofnewyork.us/resources/rent-stabilized-building-lists/) ·
[MTA subway stations](https://data.ny.gov/d/39hk-dx4f) ·
[NYC Parks properties](https://data.cityofnewyork.us/d/enfh-gkve) ·
[311 service requests](https://data.cityofnewyork.us/d/erm2-nwe9) ·
[NYPD complaint data](https://data.cityofnewyork.us/d/5uac-w243) ·
[NYC Planning GeoSearch](https://geosearch.planninglabs.nyc/) ·
[StreetEasy Data Dashboard](https://streeteasy.com/blog/data-dashboard) ·
[Zillow Observed Rent Index](https://www.zillow.com/research/data/)
