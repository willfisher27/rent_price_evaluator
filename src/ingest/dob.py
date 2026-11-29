"""DOB NOW job filings: new buildings and major (CO-changing) alterations in Brooklyn.

Captures recent gut renovations / new construction that PLUTO's yearalter fields
may lag on. Writes data/raw/dob_bk.parquet with the latest such filing per BBL.
Run: python -m src.ingest.dob
"""
from __future__ import annotations

import pandas as pd

from src.common import RAW, make_bbl, socrata_all

URL = "https://data.cityofnewyork.us/resource/w9ak-ipjd.json"
OUT = RAW / "dob_bk.parquet"
MAJOR = ["New Building", "Alteration CO", "ALT-CO - New Building with Existing Elements to Remain"]


def main() -> pd.DataFrame:
    types = ",".join(f"'{t}'" for t in MAJOR)
    rows = socrata_all(URL, {
        "$select": "block,lot,job_type,filing_date",
        "$where": f"borough='Brooklyn' AND job_type in ({types})",
        "$order": "job_filing_number",
    })
    df = pd.DataFrame(rows).dropna(subset=["block", "lot", "filing_date"])
    df = df[df["block"].str.isdigit() & df["lot"].str.isdigit()]
    df["bbl"] = [make_bbl(3, b, l) for b, l in zip(df["block"], df["lot"])]
    df["year"] = pd.to_datetime(df["filing_date"], errors="coerce").dt.year
    df["is_nb"] = df["job_type"].eq("New Building")
    agg = df.groupby("bbl").agg(dob_major_year=("year", "max"), dob_new_building=("is_nb", "any")).reset_index()
    agg.to_parquet(OUT, index=False)
    print(f"DOB: {len(df):,} major filings across {len(agg):,} lots -> {OUT}")
    return agg


if __name__ == "__main__":
    main()
