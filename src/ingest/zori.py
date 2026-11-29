"""Zillow Observed Rent Index (ZORI) by ZIP, Brooklyn only.

Used to time-adjust older listings to today's market and for the trend chart.
Writes data/raw/zori_bk.parquet (long format: zip, month, zori).
Run: python -m src.ingest.zori
"""
from __future__ import annotations

import io

import pandas as pd
import requests

from src.common import RAW

URL = "https://files.zillowstatic.com/research/public_csvs/zori/Zip_zori_uc_sfrcondomfr_sm_month.csv"
OUT = RAW / "zori_bk.parquet"


def main() -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(requests.get(URL, timeout=120).content), dtype={"RegionName": str})
    bk = raw[(raw["State"] == "NY") & (raw["CountyName"] == "Kings County")]
    month_cols = [c for c in bk.columns if c[:2] in ("19", "20")]
    long = (bk.melt(id_vars=["RegionName"], value_vars=month_cols, var_name="month", value_name="zori")
              .rename(columns={"RegionName": "zip"}).dropna())
    long["month"] = pd.to_datetime(long["month"]).dt.to_period("M").dt.to_timestamp()
    long.to_parquet(OUT, index=False)
    print(f"ZORI: {long['zip'].nunique()} Brooklyn ZIPs, {long['month'].min():%Y-%m} to {long['month'].max():%Y-%m} -> {OUT}")
    return long


if __name__ == "__main__":
    main()
