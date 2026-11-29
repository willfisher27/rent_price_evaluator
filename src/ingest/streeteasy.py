"""StreetEasy Data Dashboard downloads (manual) -> tidy Brooklyn neighborhood series.

Download from https://streeteasy.com/blog/data-dashboard (Rentals, "All" unit types) and put the
zip files in data/raw/All/ (or the extracted CSVs in data/raw/streeteasy/):
  medianAskingRent_All, discountShare_All, rentalInventory_All, rentalIndex_All

Writes data/raw/streeteasy_bk.parquet with one row per (area, month):
  area, area_type, month, median_rent, discount_share, inventory
Run: python -m src.ingest.streeteasy
"""
from __future__ import annotations

import zipfile

import pandas as pd

from src.common import RAW

ZIP_DIR = RAW / "All"
CSV_DIR = RAW / "streeteasy"
OUT = RAW / "streeteasy_bk.parquet"
METRICS = {"medianAskingRent_All": "median_rent", "discountShare_All": "discount_share",
           "rentalInventory_All": "inventory"}

# GeoSearch (Who's On First) neighborhood names -> StreetEasy area names, where they differ.
# Anything unmapped and not a StreetEasy name falls back to the borough-wide "Brooklyn" series.
ALIASES = {
    "Prospect": "Prospect Lefferts Gardens",
    "Prospect-Lefferts Gardens": "Prospect Lefferts Gardens",
    "Cypres Hills": "East New York", "Cypress Hills": "East New York",
    "City Line": "East New York", "New Lots": "East New York", "Starrett City": "East New York",
    "Ocean Hill": "Bedford-Stuyvesant", "Stuyvesant Heights": "Bedford-Stuyvesant",
    "Weeksville": "Crown Heights", "Wingate": "East Flatbush", "Remsen Village": "East Flatbush",
    "South Slope": "Park Slope", "Vinegar Hill": "DUMBO", "Fort Hamilton": "Bay Ridge",
    "Homecrest": "Sheepshead Bay", "Madison": "Midwood", "Fiske Terrace": "Midwood",
    "Mapleton": "Bensonhurst", "Ocean Parkway": "Midwood", "Georgetown": "Bergen Beach",
    "Greenwood Heights": "Greenwood", "Columbia Street Waterfront District": "Columbia St Waterfront District",
    "Navy Yard": "Fort Greene", "East Williamsburg": "Williamsburg", "Sea Gate": "Seagate",
    "Gowanus Heights": "Gowanus", "Prospect Park": "Park Slope",
}


def _csv(name: str) -> pd.DataFrame:
    path = CSV_DIR / f"{name}.csv"
    if not path.exists():
        with zipfile.ZipFile(ZIP_DIR / f"{name}.zip") as z:
            z.extract(f"{name}.csv", CSV_DIR)
    return pd.read_csv(path)


def main() -> pd.DataFrame:
    frames = []
    for name, col in METRICS.items():
        wide = _csv(name)
        wide = wide[wide["Borough"].eq("Brooklyn")]
        months = [c for c in wide.columns if c[:2] == "20"]
        long = wide.melt(id_vars=["areaName", "areaType"], value_vars=months, var_name="month", value_name=col)
        frames.append(long.set_index(["areaName", "areaType", "month"]))
    df = pd.concat(frames, axis=1).reset_index().rename(columns={"areaName": "area", "areaType": "area_type"})
    df["month"] = pd.to_datetime(df["month"])
    df = df.dropna(subset=["median_rent"])
    df.to_parquet(OUT, index=False)
    print(f"StreetEasy: {df['area'].nunique()} Brooklyn areas, {df['month'].min():%Y-%m} to {df['month'].max():%Y-%m} -> {OUT}")
    return df


def to_area(neighborhood: str | None, known_areas: set[str]) -> str:
    """Map a GeoSearch neighborhood name to a StreetEasy area (borough fallback)."""
    if neighborhood in known_areas:
        return neighborhood
    alias = ALIASES.get(neighborhood or "")
    return alias if alias in known_areas else "Brooklyn"


if __name__ == "__main__":
    main()
