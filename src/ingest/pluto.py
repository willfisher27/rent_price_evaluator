"""Download Brooklyn tax lots from PLUTO (building age, class, size, alterations).

Writes data/raw/pluto_bk.parquet. Run: python -m src.ingest.pluto
"""
from __future__ import annotations

import pandas as pd

from src.common import RAW, socrata_all

URL = "https://data.cityofnewyork.us/resource/64uk-42ks.json"
COLS = [
    "bbl", "address", "zipcode", "latitude", "longitude", "yearbuilt", "yearalter1",
    "yearalter2", "bldgclass", "unitsres", "unitstotal", "numfloors", "bldgarea", "lotarea",
]
NUMERIC = ["latitude", "longitude", "yearbuilt", "yearalter1", "yearalter2", "unitsres",
           "unitstotal", "numfloors", "bldgarea", "lotarea"]
OUT = RAW / "pluto_bk.parquet"


def main() -> pd.DataFrame:
    rows = socrata_all(URL, {"$select": ",".join(COLS), "$where": "borough='BK'", "$order": "bbl"})
    df = pd.DataFrame(rows)
    df["bbl"] = df["bbl"].str.split(".").str[0]
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["yearbuilt", "yearalter1", "yearalter2"]:
        df.loc[df[c] <= 0, c] = pd.NA
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"PLUTO: {len(df):,} Brooklyn lots -> {OUT}")
    return df


if __name__ == "__main__":
    main()
