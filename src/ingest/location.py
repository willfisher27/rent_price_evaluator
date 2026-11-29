"""Location context: parks, 311 noise complaints, NYPD felonies (Brooklyn).

Writes point sets to data/raw/:
  parks_bk.parquet   boundary points of parks >= 3 acres (with acres), for distance-to-park
  noise_bk.parquet   311 noise complaints, last 12 months (lat, lon)
  crime_bk.parquet   NYPD felony complaints, current year to date (lat, lon)
Run: python -m src.ingest.location
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.common import RAW, socrata_all

PARKS_URL = "https://data.cityofnewyork.us/resource/enfh-gkve.json"
NOISE_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
CRIME_URL = "https://data.cityofnewyork.us/resource/5uac-w243.json"  # NYPD Complaint Data Current (YTD)
NOISE_TYPES = ["Noise - Residential", "Noise - Street/Sidewalk", "Noise - Commercial", "Noise - Vehicle", "Noise"]
MIN_PARK_ACRES = 3
STEP_DEG = 0.0002  # ~20 m: densify long straight park edges


def _densify(ring: list[list[float]]) -> list[tuple[float, float]]:
    pts = []
    for (x1, y1), (x2, y2) in zip(ring[:-1], ring[1:]):
        n = max(1, int(max(abs(x2 - x1), abs(y2 - y1)) / STEP_DEG))
        pts.extend((x1 + (x2 - x1) * t / n, y1 + (y2 - y1) * t / n) for t in range(n))
    return pts


def parks() -> pd.DataFrame:
    rows = socrata_all(PARKS_URL, {"$select": "name311,acres,multipolygon",
                                   "$where": f"borough='B' AND acres >= {MIN_PARK_ACRES}", "$order": "objectid"})
    recs = []
    for r in rows:
        geom = r.get("multipolygon")
        geom = json.loads(geom) if isinstance(geom, str) else geom
        if not geom:
            continue
        for poly in geom["coordinates"]:
            for lon, lat in _densify(poly[0]):  # outer ring only
                recs.append((r.get("name311"), float(r["acres"]), lat, lon))
    df = pd.DataFrame(recs, columns=["park", "acres", "lat", "lon"])
    df.to_parquet(RAW / "parks_bk.parquet", index=False)
    print(f"Parks: {df['park'].nunique()} parks >= {MIN_PARK_ACRES} acres, {len(df):,} boundary points")
    return df


def _points(url: str, where: str, lat: str, lon: str, out: str, label: str) -> pd.DataFrame:
    df = pd.DataFrame(socrata_all(url, {"$select": f"{lat} as lat,{lon} as lon", "$where": where}))
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df = df[df["lat"].between(40.55, 40.75) & df["lon"].between(-74.06, -73.83)]
    df.to_parquet(RAW / out, index=False)
    print(f"{label}: {len(df):,} points")
    return df


def noise() -> pd.DataFrame:
    since = (date.today() - timedelta(days=365)).isoformat()
    types = ",".join(f"'{t}'" for t in NOISE_TYPES)
    return _points(NOISE_URL, f"borough='BROOKLYN' AND created_date > '{since}' AND complaint_type in ({types})",
                   "latitude", "longitude", "noise_bk.parquet", "Noise complaints (12 mo)")


def crime() -> pd.DataFrame:
    return _points(CRIME_URL, f"boro_nm='BROOKLYN' AND law_cat_cd='FELONY' AND cmplnt_fr_dt >= '{date.today().year}-01-01'",
                   "latitude", "longitude", "crime_bk.parquet", "Felonies (YTD)")


def main() -> None:
    parks()
    noise()
    crime()


if __name__ == "__main__":
    main()
