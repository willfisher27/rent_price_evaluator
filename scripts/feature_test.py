"""Compare candidate feature sets with building-grouped 5-fold CV (same setup as src.model.evaluate).

Run: python -m scripts.feature_test
Prints error (all listings and per building), calibrated P25-P75 width and coverage for each variant.
Use it to decide what goes in features.MODEL_LOCATION_FEATURES.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.common import APP
from src.features import streeteasy_median as _se_median, to_model_frame
from src.model import INCREASING, QUANTILES, _new_model, _widen, building_weights, calibrate_widen

ALL_LOCATION = ["manhattan_km", "park_m", "big_park_m", "noise_150m", "felony_400m"]


def streeteasy_median(df: pd.DataFrame) -> np.ndarray:
    return _se_median(pd.read_parquet(APP / "streeteasy.parquet"), df["se_area"], df["event_date"])


def run(df, X0, y, w, folds, extra: dict[str, np.ndarray]) -> dict:
    X = X0.copy()
    for k, v in extra.items():
        X[k] = v
    preds = np.zeros((len(df), 3))
    for tr, te in folds:
        models = []
        for q in QUANTILES:
            m = _new_model(q)
            m.set_params(monotonic_cst=[1 if c in INCREASING else 0 for c in X.columns])
            models.append(m.fit(X.iloc[tr], y[tr], sample_weight=w[tr]))
        preds[te] = np.sort(np.exp(np.column_stack([m.predict(X.iloc[te]) for m in models])), axis=1)
    yt = np.exp(y)
    p = _widen(preds, calibrate_widen(yt, preds))
    ape = np.abs(p[:, 1] - yt) / yt
    return {"mape": ape.mean(), "mape_bldg": np.average(ape, weights=w ** 2),
            "width": np.median(p[:, 2] - p[:, 0]), "coverage": np.mean((yt >= p[:, 0]) & (yt <= p[:, 2]))}


def main() -> None:
    df = pd.read_parquet(APP / "listings.parquet").reset_index(drop=True)
    # Baseline = model features minus the candidates, which each variant adds back.
    X0 = to_model_frame(df).drop(columns=ALL_LOCATION + ["se_median"], errors="ignore")
    y, w = np.log(df["price_adj"].to_numpy()), building_weights(df)
    folds = list(GroupKFold(5).split(X0, groups=df["bbl"].fillna(df["address"])))
    col = lambda *cs: {c: df[c].to_numpy() for c in cs}
    variants = {
        "base (no location/StreetEasy)": {},
        "+ Manhattan distance": col("manhattan_km"),
        "+ park distances": col("park_m", "big_park_m"),
        "+ noise complaints": col("noise_150m"),
        "+ felonies": col("felony_400m"),
        "+ all location": col(*ALL_LOCATION),
        "+ StreetEasy median": {"se_median": streeteasy_median(df)},
        "+ all location + StreetEasy": col(*ALL_LOCATION) | {"se_median": streeteasy_median(df)},
    }
    print(f"{len(df):,} listings, {df['bbl'].nunique():,} buildings")
    print(f"{'variant':32s} {'error':>7s} {'per-bldg':>9s} {'width':>7s} {'cover':>6s}")
    for name, extra in variants.items():
        r = run(df, X0, y, w, folds, extra)
        print(f"{name:32s} {r['mape']:7.1%} {r['mape_bldg']:9.1%} {r['width']:7.0f} {r['coverage']:6.0%}", flush=True)


if __name__ == "__main__":
    main()
