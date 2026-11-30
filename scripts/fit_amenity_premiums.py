"""Estimate amenity rent premiums from the Census American Housing Survey (2023 national PUF).

Sample: New York metro (CBSA 35620) renters paying market rent, i.e. no HUD assistance, no reported
subsidy/reduction, and not rent-controlled/stabilized. Model: weighted least squares of log(rent) on
amenity flags plus controls for bedrooms, bathrooms, unit size, building type, height and age.
Premium = exp(coef) - 1, with HC1 robust 95% CIs.

Data (not committed; ~840 MB): https://www2.census.gov/programs-surveys/ahs/2023/
  "AHS 2023 National PUF v1.1 Flat CSV.zip" -> data/raw/ahs/national/ahs2023n.csv
Codes from the official AHS codebook (census.gov/data-tools/demo/codebook/ahs).

Run: python -m scripts.fit_amenity_premiums   (writes data/raw/ahs/amenity_premiums.json)

Outcome (Nov 2026): NOT used for the app defaults. Only ~390 NY-metro market-rate renters remain after
excluding subsidized and rent-stabilized units, so 95% CIs span +/-15-30 points, and with no city/suburb
identifier in the public file the estimates are confounded by location (e.g. dishwasher +38%, in-unit
washer/dryer -3%). Kept as a record of the attempt; see src/pricing.py for the defaults actually used.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.common import RAW

AHS = RAW / "ahs" / "national" / "ahs2023n.csv"
COLS = ["OMB13CBSA", "TENURE", "RENT", "DISHWASH", "WASHER", "DRYER", "ACPRIMARY", "PORCH", "RENTCNTRL",
        "HUDSUB", "RENTSUB", "UNITSIZE", "BEDROOMS", "BATHROOMS", "YRBUILT", "BLD", "STORIES", "WEIGHT"]
AMENITIES = {  # AHS-derived flag -> label used in the app
    "wd_in_unit": "In-unit washer/dryer",
    "dishwasher": "Dishwasher",
    "central_air": "Central air",
    "outdoor": "Porch/deck/balcony/patio",
}


def load_sample() -> pd.DataFrame:
    d = pd.read_csv(AHS, usecols=COLS, dtype=str).apply(lambda s: s.str.strip("'"))
    d = d[(d["OMB13CBSA"] == "35620") & (d["TENURE"] == "2")]                 # NY metro renters
    d = d[(d["HUDSUB"] == "3") & (d["RENTSUB"] == "8") & (d["RENTCNTRL"] == "2")]  # market-rate only
    d = d.assign(rent=pd.to_numeric(d["RENT"], errors="coerce"), w=pd.to_numeric(d["WEIGHT"], errors="coerce"))
    d = d[(d["rent"] >= 500) & (d["rent"] < 29998) & d["BLD"].isin([f"{i:02d}" for i in range(2, 10)])]
    out = pd.DataFrame(index=d.index)
    out["log_rent"] = np.log(d["rent"])
    out["w"] = d["w"]
    out["dishwasher"] = (d["DISHWASH"] == "1").astype(float)
    out["wd_in_unit"] = ((d["WASHER"] == "1") & d["DRYER"].isin(["1", "2", "3", "4"])).astype(float)
    out["central_air"] = d["ACPRIMARY"].isin(["01", "02", "03", "04"]).astype(float)
    out["outdoor"] = (d["PORCH"] == "1").astype(float)
    out["bld"], out["unitsize"] = d["BLD"], d["UNITSIZE"]
    out["beds"] = pd.to_numeric(d["BEDROOMS"], errors="coerce").clip(upper=4).astype(int).astype(str)
    out["baths"] = d["BATHROOMS"].map({"01": "1", "02": "1.5", "03": "2+", "04": "2+", "05": "2+", "06": "2+"}).fillna("other")
    yb = pd.to_numeric(d["YRBUILT"], errors="coerce")
    out["age"] = pd.cut(yb, [0, 1939, 1969, 1999, 9999], labels=["pre1940", "1940-69", "1970-99", "2000+"]).astype(str)
    out["tall"] = (d["STORIES"] == "7").astype(float)
    return out


def wls_hc1(X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> tuple[pd.Series, pd.Series]:
    Xa, sw = X.to_numpy(float), np.sqrt(w / w.mean())
    Xw, yw = Xa * sw[:, None], y * sw
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ beta
    n, k = Xw.shape
    bread = np.linalg.pinv(Xw.T @ Xw)
    meat = (Xw * resid[:, None] ** 2).T @ Xw
    se = np.sqrt(np.diag(bread @ meat @ bread) * n / (n - k))
    return pd.Series(beta, X.columns), pd.Series(se, X.columns)


def fit(s: pd.DataFrame) -> dict:
    controls = pd.get_dummies(s[["bld", "unitsize", "beds", "baths", "age"]], drop_first=True, dtype=float)
    X = pd.concat([pd.Series(1.0, index=s.index, name="const"), s[list(AMENITIES)], s[["tall"]], controls], axis=1)
    b, se = wls_hc1(X, s["log_rent"].to_numpy(), s["w"].to_numpy())
    return {AMENITIES[a]: {"premium": float(np.exp(b[a]) - 1),
                           "ci95": [float(np.exp(b[a] - 1.96 * se[a]) - 1), float(np.exp(b[a] + 1.96 * se[a]) - 1)],
                           "share_with": float(s[a].mean())} for a in AMENITIES} | {"n": int(len(s))}


def main() -> None:
    s = load_sample()
    results = {"all_buildings": fit(s), "apartment_buildings_5plus": fit(s[s["bld"].isin(["06", "07", "08", "09"])])}
    for name, r in results.items():
        print(f"\n{name} (n={r['n']})")
        for a in AMENITIES.values():
            x = r[a]
            print(f"  {a:26s} {x['premium']:+6.1%}  95% CI [{x['ci95'][0]:+.1%}, {x['ci95'][1]:+.1%}]  ({x['share_with']:.0%} have it)")
    (RAW / "ahs" / "amenity_premiums.json").write_text(json.dumps(
        {"source": "Census American Housing Survey 2023 (national PUF), NY metro market-rate renters", **results}, indent=2))


if __name__ == "__main__":
    main()
