"""Feature engineering shared by training (build step) and the dashboard (inference).

Build step (python -m src.features) reads data/raw/* and writes the small files
the app needs into data/app/:
  listings.parquet   cleaned, feature-complete training listings
  buildings.parquet  Brooklyn building attributes keyed by BBL (PLUTO + HPD + DOB + stabilized)
  subway.parquet     subway stations
  zori.parquet       ZIP rent index (Brooklyn)
  streeteasy.parquet StreetEasy neighborhood medians / rent-cut share / inventory (context + sanity check)
"""
from __future__ import annotations

import glob
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.common import APP, RAW

EARTH_M = 6_371_000
CURRENT_YEAR = pd.Timestamp.today().year

NUMERIC_FEATURES = [
    "lat", "lon", "bedrooms", "bathrooms", "sqft", "year_built", "years_since_work",
    "units_res", "num_floors", "hpd_per_unit", "subway_m", "routes_800m",
    "stabilized", "tax_421a", "new_construction",
]
# Location context computed for every building (src.ingest.location). Only those listed in
# MODEL_LOCATION_FEATURES go into the model: each was kept only if it improved grouped CV.
LOCATION_FEATURES = ["park_m", "big_park_m", "noise_150m", "felony_400m", "manhattan_km"]
# Kept after scripts/feature_test on all Brooklyn ZIPs (22.5k listings): individually ~no gain,
# together with StreetEasy: error 12.9% -> 12.5%, typical-building error 14.9% -> 14.3%, range $711 -> $672.
MODEL_LOCATION_FEATURES: list[str] = LOCATION_FEATURES
# StreetEasy 3-month median asking rent for the listing's neighborhood (all unit sizes).
NEIGHBORHOOD_FEATURES = ["se_median"]
PROPERTY_TYPES = ["Apartment", "Condo", "Multi-Family", "Single Family", "Townhouse"]
# PLUTO building class letter: A 1-fam, B 2-fam, C walk-up, D elevator, R condo, S mixed-use.
BLDG_CLASSES = ["A", "B", "C", "D", "R", "S"]
# One-hot encoded (not native categoricals) so SHAP TreeExplainer stays exact.
MODEL_NUMERIC = NUMERIC_FEATURES + MODEL_LOCATION_FEATURES + NEIGHBORHOOD_FEATURES
FEATURES = (MODEL_NUMERIC + [f"type_{t}" for t in PROPERTY_TYPES]
            + [f"class_{c}" for c in BLDG_CLASSES])
MANHATTAN_HUBS = [(40.7075, -74.0113), (40.7549, -73.9840)]  # Financial District, Midtown


# ---------------------------------------------------------------- reference data
def build_buildings() -> pd.DataFrame:
    pluto = pd.read_parquet(RAW / "pluto_bk.parquet")
    hpd = pd.read_parquet(RAW / "hpd_bk.parquet")
    dob = pd.read_parquet(RAW / "dob_bk.parquet")
    stab = pd.read_parquet(RAW / "stabilized_bk.parquet")[["bbl", "tax_421a"]].assign(stabilized=1)

    b = (pluto.merge(hpd, on="bbl", how="left")
              .merge(dob, on="bbl", how="left")
              .merge(stab, on="bbl", how="left"))
    b = b.dropna(subset=["latitude", "longitude"])
    b = b[b["unitsres"].fillna(0) > 0]  # residential lots only
    last_work = b[["yearalter1", "yearalter2", "dob_major_year"]].max(axis=1)
    out = pd.DataFrame({
        "bbl": b["bbl"],
        "address": b["address"],
        "zip": b["zipcode"].astype("Int64").astype(str),
        "lat": b["latitude"], "lon": b["longitude"],
        "year_built": b["yearbuilt"],
        "last_work_year": last_work,
        "units_res": b["unitsres"],
        "num_floors": b["numfloors"],
        "bldg_class": b["bldgclass"].str[0],
        "hpd_bc": b[["hpd_b", "hpd_c"]].fillna(0).sum(axis=1),
        "stabilized": b["stabilized"].fillna(0).astype(int),
        "tax_421a": b["tax_421a"].fillna(False).astype(int),
        "dob_new_building": b["dob_new_building"].fillna(False).astype(bool),
    }).reset_index(drop=True)
    loc = location_features(out["lat"].to_numpy(), out["lon"].to_numpy())
    return pd.concat([out, loc], axis=1)


def _haversine_m(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_M * np.arcsin(np.sqrt(a))


def location_features(lat: np.ndarray, lon: np.ndarray) -> pd.DataFrame:
    """Parks, noise, crime and Manhattan distance for each point."""
    pts = np.radians(np.column_stack([lat, lon]))
    parks = pd.read_parquet(RAW / "parks_bk.parquet")
    out = {}
    for col, min_acres in [("park_m", 3), ("big_park_m", 30)]:
        p = parks[parks["acres"] >= min_acres]
        d, _ = BallTree(np.radians(p[["lat", "lon"]].to_numpy()), metric="haversine").query(pts, k=1)
        out[col] = d[:, 0] * EARTH_M
    for col, file, radius in [("noise_150m", "noise_bk.parquet", 150), ("felony_400m", "crime_bk.parquet", 400)]:
        p = pd.read_parquet(RAW / file)
        tree = BallTree(np.radians(p[["lat", "lon"]].to_numpy()), metric="haversine")
        out[col] = tree.query_radius(pts, r=radius / EARTH_M, count_only=True).astype(float)
    out["manhattan_km"] = np.min([_haversine_m(lat, lon, h[0], h[1]) for h in MANHATTAN_HUBS], axis=0) / 1000
    return pd.DataFrame(out)


class BuildingIndex:
    """Look up building attributes by BBL, falling back to the nearest lot."""

    def __init__(self, buildings: pd.DataFrame):
        self.df = buildings.reset_index(drop=True)
        self.by_bbl = {b: i for i, b in enumerate(self.df["bbl"])}
        self.tree = BallTree(np.radians(self.df[["lat", "lon"]].to_numpy()), metric="haversine")

    def lookup(self, lat: float, lon: float, bbl: str | None = None, max_m: float = 60) -> pd.Series | None:
        if bbl and bbl in self.by_bbl:
            return self.df.iloc[self.by_bbl[bbl]]
        dist, idx = self.tree.query(np.radians([[lat, lon]]), k=1)
        if dist[0][0] * EARTH_M <= max_m:
            return self.df.iloc[idx[0][0]]
        return None


class SubwayIndex:
    def __init__(self, stations: pd.DataFrame):
        self.df = stations.reset_index(drop=True)
        self.tree = BallTree(np.radians(self.df[["lat", "lon"]].to_numpy()), metric="haversine")

    def features(self, lat: np.ndarray, lon: np.ndarray, radius_m: float = 800) -> pd.DataFrame:
        pts = np.radians(np.column_stack([lat, lon]))
        dist, _ = self.tree.query(pts, k=1)
        idxs = self.tree.query_radius(pts, r=radius_m / EARTH_M)
        routes = []
        for ix in idxs:
            rs = set()
            for r in self.df.loc[ix, "daytime_routes"].dropna():
                rs.update(r.split())
            routes.append(len(rs))
        return pd.DataFrame({"subway_m": dist[:, 0] * EARTH_M, "routes_800m": routes})


def building_features(bld: pd.Series | None) -> dict:
    """Map a building row to model features (NaN when unknown)."""
    if bld is None:
        return {k: np.nan for k in ["year_built", "years_since_work", "units_res", "num_floors",
                                    "hpd_per_unit", "stabilized", "tax_421a", "bldg_class",
                                    *LOCATION_FEATURES]} | {"bbl": None}
    ref_year = bld["last_work_year"] if pd.notna(bld["last_work_year"]) else bld["year_built"]
    return {
        "bbl": bld["bbl"],
        "year_built": bld["year_built"],
        "years_since_work": CURRENT_YEAR - ref_year if pd.notna(ref_year) else np.nan,
        "units_res": bld["units_res"],
        "num_floors": bld["num_floors"],
        "hpd_per_unit": bld["hpd_bc"] / max(bld["units_res"], 1),
        "stabilized": bld["stabilized"],
        "tax_421a": bld["tax_421a"],
        "bldg_class": bld["bldg_class"],
        **{k: bld[k] for k in LOCATION_FEATURES},
    }


def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric model matrix with columns in FEATURES order."""
    X = pd.DataFrame(index=df.index)
    for c in MODEL_NUMERIC:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for t in PROPERTY_TYPES:
        X[f"type_{t}"] = (df["property_type"] == t).astype(float)
    for c in BLDG_CLASSES:
        X[f"class_{c}"] = (df["bldg_class"] == c).astype(float)
    return X[FEATURES]


# ---------------------------------------------------------------- listings
def load_raw_listings() -> pd.DataFrame:
    recs = []
    for f in sorted(glob.glob(str(RAW / "rentcast" / "*" / "*.json"))):
        recs.extend(json.loads(open(f).read()))
    df = pd.DataFrame(recs)
    df["event_date"] = pd.to_datetime(df["removedDate"].fillna(df["lastSeenDate"]), utc=True).dt.tz_localize(None)
    # Same listing can appear in several monthly pulls: keep the latest observation.
    return df.sort_values("event_date").drop_duplicates("id", keep="last")


def clean_listings(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["county"].eq("Kings") & df["propertyType"].isin(PROPERTY_TYPES)].copy()
    df = df.dropna(subset=["price", "bedrooms", "latitude", "longitude"])
    df = df[(df["price"] >= 1000) & (df["price"] <= 25_000)]
    # Room shares: many bedrooms at a single-room price, or tiny "units".
    room_share = ((df["bedrooms"] >= 3) & (df["price"] / df["bedrooms"] < 900)) | (df["squareFootage"] < 120)
    df = df[~room_share]
    df = df[df["bedrooms"] <= 6]
    # Implausible square footage -> unknown rather than dropping the listing.
    sqft = df["squareFootage"]
    bad = (sqft < 200) | (sqft > 4000) | (sqft / (df["bedrooms"].clip(lower=0) + 1) < 150)
    df.loc[bad, "squareFootage"] = np.nan
    return df


def _geocode_all(df: pd.DataFrame) -> dict[str, dict]:
    """Geocode each listing's building address once -> {key: {'bbl','neighborhood',...}}."""
    from src.geocode import geocode, save_cache
    keys = (df["addressLine1"] + ", Brooklyn, NY " + df["zipCode"]).unique().tolist()
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(geocode, keys))
    save_cache()
    return {k: (r or {}) for k, r in zip(keys, results)}


def streeteasy_median(se: pd.DataFrame, areas, months) -> np.ndarray:
    """StreetEasy 3-month rolling median asking rent for each (area, month); latest month if later."""
    se = se.sort_values("month").copy()
    se["med3"] = se.groupby("area")["median_rent"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    months = pd.to_datetime(pd.Series(months)).dt.to_period("M").dt.to_timestamp()
    months = months.clip(upper=se["month"].max())
    q = pd.DataFrame({"area": list(areas), "month": months.to_numpy()})
    return q.merge(se[["area", "month", "med3"]], on=["area", "month"], how="left")["med3"].to_numpy()


def time_adjust(df: pd.DataFrame, zori: pd.DataFrame) -> pd.Series:
    """Scale each price to the latest ZORI month for its ZIP (borough median if ZIP missing)."""
    piv = zori.pivot(index="month", columns="zip", values="zori").sort_index()
    piv["_bk"] = piv.median(axis=1)
    latest = piv.ffill().iloc[-1]
    months = df["event_date"].dt.to_period("M").dt.to_timestamp().clip(upper=piv.index.max(), lower=piv.index.min())
    factors = []
    for z, m in zip(df["zip"], months):
        col = z if z in piv.columns else "_bk"
        then = piv[col].asof(m)
        factors.append(latest[col] / then if pd.notna(then) and then > 0 else 1.0)
    return df["price"] * np.array(factors)


def build() -> None:
    APP.mkdir(parents=True, exist_ok=True)
    buildings = build_buildings()
    stations = pd.read_parquet(RAW / "subway_stations.parquet")
    zori = pd.read_parquet(RAW / "zori_bk.parquet")
    streeteasy = pd.read_parquet(RAW / "streeteasy_bk.parquet")

    raw = load_raw_listings()
    df = clean_listings(raw)
    print(f"Listings: {len(raw):,} raw -> {len(df):,} after cleaning")

    from src.ingest.streeteasy import to_area
    se_areas = set(streeteasy["area"])
    geo = _geocode_all(df)
    bidx = BuildingIndex(buildings)
    feats, areas = [], []
    matched = 0
    for row in df.itertuples():
        g = geo.get(f"{row.addressLine1}, Brooklyn, NY {row.zipCode}", {})
        bld = bidx.lookup(row.latitude, row.longitude, g.get("bbl"))
        matched += bld is not None
        feats.append(building_features(bld))
        areas.append(to_area(g.get("neighborhood"), se_areas))
    print(f"Matched {matched:,}/{len(df):,} listings to a building record")
    bf = pd.DataFrame(feats, index=df.index)

    out = pd.DataFrame({
        "id": df["id"], "address": df["formattedAddress"], "zip": df["zipCode"],
        "lat": df["latitude"], "lon": df["longitude"],
        "bedrooms": df["bedrooms"], "bathrooms": df["bathrooms"], "sqft": df["squareFootage"],
        "property_type": df["propertyType"],
        "new_construction": df["listingType"].eq("New Construction").astype(int),
        "status": df["status"], "event_date": df["event_date"], "price": df["price"],
        "se_area": areas,
    }).join(bf)
    # Rentcast's yearBuilt fills gaps where no building record matched.
    out["year_built"] = out["year_built"].fillna(df["yearBuilt"])
    out = out.join(SubwayIndex(stations).features(out["lat"].to_numpy(), out["lon"].to_numpy()).set_index(out.index))
    out["price_adj"] = time_adjust(out, zori).round(0)
    out["se_median"] = streeteasy_median(streeteasy, out["se_area"], out["event_date"])

    out.reset_index(drop=True).to_parquet(APP / "listings.parquet", index=False)
    buildings.to_parquet(APP / "buildings.parquet", index=False)
    stations.to_parquet(APP / "subway.parquet", index=False)
    zori.to_parquet(APP / "zori.parquet", index=False)
    streeteasy.to_parquet(APP / "streeteasy.parquet", index=False)
    print(f"Wrote {len(out):,} listings and {len(buildings):,} buildings to {APP}")


if __name__ == "__main__":
    build()
