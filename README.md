# Brooklyn Fair Rent

A dashboard that estimates a fair market-rate rent range for a Brooklyn apartment from its
address, size and amenities, and compares it with the asking rent.

## How it works
- **Listings:** Rentcast long-term rental listings (asking rents), pulled monthly per ZIP and cached.
- **Building data:** NYC PLUTO (age, size, building type), HPD class B/C violations (last 3 years),
  DOB NOW new-building and major-alteration filings, and the Rent Guidelines Board's 2025 list of
  buildings with rent-stabilized units.
- **Location:** NYC Planning GeoSearch (address → building), MTA subway stations (distance and
  lines within 800 m), distance to parks (NYC Parks), 311 noise complaints within 150 m, NYPD felonies
  within 400 m, and distance to Manhattan job centers.
- **Time adjustment:** Zillow Observed Rent Index by ZIP.
- **Neighborhood context:** StreetEasy Data Dashboard (median asking rent, share of listings with price
  cuts, inventory). The neighborhood median is a model input. The rest is shown in the dashboard, and
  training reports how our listing medians compare with StreetEasy's.
- **Feature selection:** `python -m scripts.feature_test` compares candidate feature sets with
  building-grouped CV. Location + StreetEasy features were kept because, together, they cut error from
  12.9% to 12.5% and narrowed the range from $711 to $672 across all Brooklyn ZIPs.
- **Model:** scikit-learn gradient boosting with quantile loss (P25/P50/P75). Listings are weighted by
  1/√(listings in the same building) so big new lease-up buildings don't dominate. The range is calibrated
  on out-of-fold predictions grouped by building, so ~25% of prices fall on each side. SHAP explains
  each estimate. Comparable listings are shown alongside.
- **Amenities** aren't in the listing data, so they're applied as adjustable % premiums (`src/pricing.py`).

## Setup
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # add RENTCAST_API_KEY (and optionally SOCRATA_APP_TOKEN)
```

## Run the dashboard
```bash
.venv/bin/streamlit run app.py
```
The app reads only `data/app/` and never calls Rentcast.

## StreetEasy data (manual download)
StreetEasy has no API. From https://streeteasy.com/blog/data-dashboard download the Rentals "All" files
(`medianAskingRent_All`, `discountShare_All`, `rentalInventory_All`, `rentalIndex_All`) into
`data/raw/All/`, then run `python -m src.ingest.streeteasy` (or `scripts.refresh --city-data`).

## Refresh data (monthly)
```bash
.venv/bin/python -m scripts.refresh                 # re-pull ZIPs already in the dataset, rebuild, retrain
.venv/bin/python -m scripts.refresh --zips 11215 11238
.venv/bin/python -m scripts.refresh --all           # all 38 Brooklyn ZIPs (~38 of ~50 free calls)
.venv/bin/python -m scripts.refresh --skip-rentcast --city-data
```
The Rentcast free plan allows ~50 calls/month; each ZIP costs 1 call (up to 500 listings) and is
cached per month. Dry-run first with `python -m src.ingest.rentcast --all --dry-run`.

## Layout
```
app.py                 Streamlit dashboard
src/ingest/            one downloader per data source -> data/raw/ (git-ignored)
src/geocode.py         GeoSearch wrapper
src/features.py        cleaning, joins, feature engineering -> data/app/
src/model.py           quantile model, evaluation, SHAP, comps
src/pricing.py         amenity premiums, net-effective cost
scripts/refresh.py     monthly pipeline
scripts/publish_data.py  upload listings to the private data repo
scripts/feature_test.py  compare candidate feature sets
data/app/              files the deployed app reads (committed, except listings.parquet)
```

## Deployment (Streamlit Community Cloud)
This repo is public. The Rentcast-derived listings (`data/app/listings.parquet`) are **not** committed:
Rentcast's terms allow derivative works and showing data to app users, but republishing the raw dataset
isn't clearly allowed. They live in a private repo, and the deployed app downloads them at startup.

1. After each refresh, upload the listings: `python -m scripts.publish_data` (private repo
   `willfisher27/rent_price_evaluator_data`).
2. On https://share.streamlit.io: **Create app** → this repo, branch `main`, main file `app.py`.
   Under **Advanced settings**, pick Python 3.14 if offered, otherwise the newest version available.
3. Add secrets (Advanced settings → Secrets):
   ```toml
   DATA_REPO = "willfisher27/rent_price_evaluator_data"
   DATA_REPO_TOKEN = "github_pat_..."   # fine-grained token: read-only "Contents" on the data repo only
   ```
4. To share with friends only: app **Settings → Sharing** → "Only specific people can view this app" and
   invite by email.

Without the secrets the app still runs; only the comparable-listings section is hidden.
