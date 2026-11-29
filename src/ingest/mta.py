"""Download NYC subway stations (MTA, data.ny.gov).

Writes data/raw/subway_stations.parquet. Run: python -m src.ingest.mta
"""
from __future__ import annotations

import pandas as pd

from src.common import RAW, socrata_all

URL = "https://data.ny.gov/resource/39hk-dx4f.json"
OUT = RAW / "subway_stations.parquet"


def main() -> pd.DataFrame:
    rows = socrata_all(URL, {"$select": "complex_id,stop_name,borough,daytime_routes,gtfs_latitude,gtfs_longitude"})
    df = pd.DataFrame(rows).rename(columns={"gtfs_latitude": "lat", "gtfs_longitude": "lon"})
    df[["lat", "lon"]] = df[["lat", "lon"]].astype(float)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"Subway: {len(df)} stations -> {OUT}")
    return df


if __name__ == "__main__":
    main()
