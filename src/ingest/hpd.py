"""HPD housing-code violations per Brooklyn building (last 3 years, class B & C).

Class B = hazardous, class C = immediately hazardous. Aggregated client-side
because server-side GROUP BY on this dataset times out.
Writes data/raw/hpd_bk.parquet. Run: python -m src.ingest.hpd
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.common import RAW, make_bbl, socrata_all

URL = "https://data.cityofnewyork.us/resource/wvxf-dwi5.json"
OUT = RAW / "hpd_bk.parquet"
YEARS = 3


def main() -> pd.DataFrame:
    since = (date.today() - timedelta(days=365 * YEARS)).isoformat()
    rows = socrata_all(URL, {
        "$select": "block,lot,class",
        "$where": f"boroid='3' AND novissueddate > '{since}' AND class in ('B','C')",
        "$order": "violationid",
    })
    df = pd.DataFrame(rows).dropna(subset=["block", "lot"])
    df["bbl"] = [make_bbl(3, b, l) for b, l in zip(df["block"], df["lot"])]
    agg = (df.assign(b=df["class"].eq("B"), c=df["class"].eq("C"))
             .groupby("bbl").agg(hpd_b=("b", "sum"), hpd_c=("c", "sum")).reset_index())
    agg.to_parquet(OUT, index=False)
    print(f"HPD: {len(df):,} violations across {len(agg):,} buildings -> {OUT}")
    return agg


if __name__ == "__main__":
    main()
