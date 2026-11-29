"""Fair-rent model: quantile gradient boosting (P25/P50/P75) + comps + SHAP.

Train:  python -m src.model          (reads data/app/listings.parquet, writes data/app/model.joblib)
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from src.common import APP
from src.features import EARTH_M, FEATURES, to_model_frame

QUANTILES = (0.25, 0.5, 0.75)
MODEL_PATH = APP / "model.joblib"
METRICS_PATH = APP / "metrics.json"
INCREASING = {"bedrooms", "bathrooms", "sqft"}

FEATURE_LABELS = {
    "lat": "Location", "lon": "Location", "subway_m": "Subway access", "routes_800m": "Subway access",
    "bedrooms": "Bedrooms", "bathrooms": "Bathrooms", "sqft": "Square footage",
    "year_built": "Building age & renovation", "years_since_work": "Building age & renovation",
    "new_construction": "Building age & renovation",
    "units_res": "Building size", "num_floors": "Building size",
    "hpd_per_unit": "Housing-code violations",
    "stabilized": "Rent stabilization / 421-a", "tax_421a": "Rent stabilization / 421-a",
    "manhattan_km": "Location", "park_m": "Parks nearby", "big_park_m": "Parks nearby",
    "noise_150m": "Street noise (311)", "felony_400m": "Crime nearby", "se_median": "Neighborhood rent level",
}


def _label(f: str) -> str:
    if f.startswith("type_"):
        return "Property type"
    if f.startswith("class_"):
        return "Building type"
    return FEATURE_LABELS.get(f, f)


def _new_model(q: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0, random_state=0,
        monotonic_cst=[1 if f in INCREASING else 0 for f in FEATURES],
    )


def building_weights(df: pd.DataFrame) -> np.ndarray:
    """1/sqrt(listings in the same building), so big lease-up buildings don't dominate."""
    groups = df["bbl"].fillna(df["address"])
    return (1 / np.sqrt(groups.map(groups.value_counts()))).to_numpy()


def _fit(X: pd.DataFrame, y: np.ndarray, w: np.ndarray | None = None) -> list[HistGradientBoostingRegressor]:
    return [_new_model(q).fit(X, y, sample_weight=w) for q in QUANTILES]


def _widen(preds: np.ndarray, w: tuple[float, float]) -> np.ndarray:
    """Stretch the lower/upper halves of the P25-P75 band around P50 by (w_lo, w_hi)."""
    p25, p50, p75 = preds.T
    return np.column_stack([p50 - (p50 - p25) * w[0], p50, p50 + (p75 - p50) * w[1]])


def _predict(models, X: pd.DataFrame, widen: tuple[float, float] = (1.0, 1.0)) -> np.ndarray:
    preds = np.sort(np.exp(np.column_stack([m.predict(X) for m in models])), axis=1)  # no crossing
    return _widen(preds, widen)


def calibrate_widen(y_true: np.ndarray, preds: np.ndarray) -> tuple[float, float]:
    """Per-side stretch so ~25% of out-of-fold prices fall below P25 and ~25% above P75."""
    grid = np.arange(0.5, 4.01, 0.05)
    p25, p50, p75 = preds.T
    w_lo = next((w for w in grid if np.mean(y_true < p50 - (p50 - p25) * w) <= 0.25), grid[-1])
    w_hi = next((w for w in grid if np.mean(y_true > p50 + (p75 - p50) * w) <= 0.25), grid[-1])
    return float(round(w_lo, 2)), float(round(w_hi, 2))


def _score(y_true: np.ndarray, preds: np.ndarray, n_bldg: np.ndarray | None = None) -> dict:
    p25, p50, p75 = preds.T
    ape = np.abs(p50 - y_true) / y_true
    return {
        "mae": float(np.mean(np.abs(p50 - y_true))),
        "mape": float(np.mean(ape)),
        # Each building counts once: closer to the error for a typical address you'd look up.
        "mape_per_building": float(np.average(ape, weights=1 / n_bldg)) if n_bldg is not None else None,
        "coverage_p25_p75": float(np.mean((y_true >= p25) & (y_true <= p75))),
        "share_below_p25": float(np.mean(y_true < p25)),
        "share_above_p75": float(np.mean(y_true > p75)),
        "median_range_width": float(np.median(p75 - p25)),
    }


def evaluate(df: pd.DataFrame) -> dict:
    X, y = to_model_frame(df), np.log(df["price_adj"].to_numpy())
    w = building_weights(df)
    n_bldg = 1 / w**2
    # 1) Time-based holdout: train on older 80%, test on newest 20%.
    order = df["event_date"].argsort().to_numpy()
    cut = int(len(df) * 0.8)
    tr, te_time = order[:cut], order[cut:]
    time_preds = _predict(_fit(X.iloc[tr], y[tr], w[tr]), X.iloc[te_time])
    time_split = _score(np.exp(y[te_time]), time_preds, n_bldg[te_time])
    # 2) 5-fold CV grouped by building, so units in one building never straddle train/test.
    preds = np.zeros((len(df), 3))
    for tr, te in GroupKFold(5).split(X, groups=df["bbl"].fillna(df["address"])):
        preds[te] = _predict(_fit(X.iloc[tr], y[tr], w[tr]), X.iloc[te])
    cv = _score(np.exp(y), preds, n_bldg)
    widen = calibrate_widen(np.exp(y), preds)
    cv_calibrated = _score(np.exp(y), _widen(preds, widen), n_bldg)
    time_cal = _score(np.exp(y[te_time]), _widen(time_preds, widen), n_bldg[te_time])
    # Baseline: median price for same ZIP x bedrooms (what a quick StreetEasy check gives you).
    base = df.groupby(["zip", "bedrooms"])["price_adj"].transform("median").to_numpy()
    baseline_mae = float(np.mean(np.abs(base - df["price_adj"])))
    return {"time_holdout": time_split, "time_holdout_calibrated": time_cal, "cv5_grouped": cv,
            "cv5_grouped_calibrated": cv_calibrated, "widen": widen,
            "baseline_zip_bed_median_mae": baseline_mae, "weighting": "1/sqrt(listings per building)",
            "streeteasy_check": streeteasy_check(df)}


def streeteasy_check(df: pd.DataFrame, min_listings: int = 30) -> list[dict]:
    """Sanity check: our recent (building-weighted) listing medians vs. StreetEasy's neighborhood median."""
    path = APP / "streeteasy.parquet"
    if not path.exists() or "se_area" not in df:
        return []
    se = pd.read_parquet(path)
    latest = se[se["month"] == se["month"].max()].set_index("area")
    recent = df[df["event_date"] >= df["event_date"].max() - pd.DateOffset(months=3)]
    recent = recent.assign(w=building_weights(recent))
    out = []
    for area, g in recent.groupby("se_area"):
        if len(g) >= min_listings and area in latest.index:
            # Building-weighted median, matching how the model weights the data.
            g = g.sort_values("price_adj")
            cum = g["w"].cumsum().to_numpy()
            ours = float(g["price_adj"].to_numpy()[np.searchsorted(cum, cum[-1] / 2)])
            theirs = float(latest.loc[area, "median_rent"])
            out.append({"area": area, "n": len(g), "our_median": ours, "streeteasy_median": theirs,
                        "diff_pct": ours / theirs - 1})
    return out


@dataclass
class FairRentModel:
    models: list
    explainer: shap.TreeExplainer
    train_zips: list[str]
    n_train: int
    date_range: tuple[str, str]
    metrics: dict

    @classmethod
    def train(cls, df: pd.DataFrame, metrics: dict | None = None) -> "FairRentModel":
        X, y = to_model_frame(df), np.log(df["price_adj"].to_numpy())
        models = _fit(X, y, building_weights(df))
        return cls(
            models=models, explainer=shap.TreeExplainer(models[1]),
            train_zips=sorted(df["zip"].unique()), n_train=len(df),
            date_range=(f"{df['event_date'].min():%Y-%m-%d}", f"{df['event_date'].max():%Y-%m-%d}"),
            metrics=metrics or {},
        )

    def predict(self, row: pd.DataFrame) -> np.ndarray:
        return _predict(self.models, to_model_frame(row), tuple(self.metrics.get("widen", (1.0, 1.0))))

    def explain(self, row: pd.DataFrame) -> tuple[float, pd.DataFrame]:
        """Dollar contributions (grouped) to the P50 estimate vs. the average listing.

        SHAP works in log-price space; contributions are rescaled so they add up
        exactly to (prediction - baseline) in dollars.
        """
        X = to_model_frame(row)
        sv = self.explainer.shap_values(X)[0]
        base = float(np.exp(np.ravel(self.explainer.expected_value)[0]))
        pred = float(np.exp(self.models[1].predict(X)[0]))
        total = sv.sum()
        dollars = sv / total * (pred - base) if abs(total) > 1e-9 else np.zeros_like(sv)
        out = (pd.DataFrame({"factor": [_label(f) for f in FEATURES], "dollars": dollars})
                 .groupby("factor", as_index=False)["dollars"].sum())
        out = out[out["dollars"].abs() >= 1].sort_values("dollars", key=np.abs, ascending=False)
        return base, out.reset_index(drop=True)

    def save(self, path=MODEL_PATH) -> None:
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path=MODEL_PATH) -> "FairRentModel":
        return joblib.load(path)


def find_comps(listings: pd.DataFrame, lat: float, lon: float, bedrooms: float, bathrooms: float,
               sqft: float | None = None, k: int = 10, max_m: float = 1200) -> pd.DataFrame:
    """Most similar listings nearby: same bedroom count, ranked by distance + bath/size gap."""
    c = listings[listings["bedrooms"] == bedrooms].copy()
    if c.empty:
        return c
    la1, lo1, la2, lo2 = map(np.radians, (lat, lon, c["lat"].to_numpy(), c["lon"].to_numpy()))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    c["distance_m"] = 2 * EARTH_M * np.arcsin(np.sqrt(a))
    c = c[c["distance_m"] <= max_m]
    score = c["distance_m"] / 400 + (c["bathrooms"] - bathrooms).abs() * 1.0
    if sqft:
        score += ((c["sqft"] - sqft).abs() / 250).fillna(0.5)
    c["similarity_score"] = score
    return c.nsmallest(k, "similarity_score")


def main() -> None:
    df = pd.read_parquet(APP / "listings.parquet")
    print(f"Training on {len(df):,} listings")
    metrics = evaluate(df)
    print(json.dumps(metrics, indent=2))
    FairRentModel.train(df, metrics).save()
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
