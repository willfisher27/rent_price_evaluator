"""Address -> BBL / lat-lon via NYC Planning Labs GeoSearch (free, no key).

Results are cached in data/raw/geocode_cache.json so each address is looked up
once. The deployed app uses `geocode()` live for user-entered addresses.
"""
from __future__ import annotations

import json
import threading

import requests

from src.common import RAW

URL = "https://geosearch.planninglabs.nyc/v2/search"
CACHE_PATH = RAW / "geocode_cache.json"
_lock = threading.Lock()
_cache: dict | None = None


def _load() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    return _cache


def save_cache() -> None:
    if _cache is not None:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(_cache))


def geocode(text: str, use_cache: bool = True) -> dict | None:
    """Return {'bbl','lat','lon','label','borough','zip','neighborhood'} or None if no match."""
    key = text.strip().lower()
    cache = _load() if use_cache else {}
    if key in cache and (cache[key] is None or "neighborhood" in cache[key]):
        return cache[key]
    try:
        resp = requests.get(URL, params={"text": text, "size": 1}, timeout=20)
        resp.raise_for_status()
        feats = resp.json().get("features", [])
    except requests.RequestException:
        return None  # don't cache transient failures
    result = None
    if feats:
        f = feats[0]
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"]
        result = {
            "bbl": (p.get("addendum") or {}).get("pad", {}).get("bbl"),
            "lat": lat, "lon": lon,
            "label": p.get("label"),
            "borough": p.get("borough"),
            "zip": p.get("postalcode"),
            "neighborhood": p.get("neighbourhood"),
        }
    if use_cache:
        with _lock:
            cache[key] = result
    return result


# ---------------------------------------------------------------- match checking
# GeoSearch always returns *something* (e.g. "123 Nowhere Lane" -> "123 EVERS LANE") and its
# confidence fields don't distinguish good from bad matches, so verify the match ourselves.
_ABBREV = {
    "ST": "STREET", "AVE": "AVENUE", "AV": "AVENUE", "PL": "PLACE", "RD": "ROAD", "BLVD": "BOULEVARD",
    "PKWY": "PARKWAY", "PKY": "PARKWAY", "DR": "DRIVE", "LN": "LANE", "CT": "COURT", "TER": "TERRACE",
    "HWY": "HIGHWAY", "SQ": "SQUARE", "N": "NORTH", "S": "SOUTH", "E": "EAST", "W": "WEST",
}
_UNIT_WORDS = r"\b(APT|APARTMENT|UNIT|FL|FLOOR|STE|SUITE|#)\b.*$"


def _norm_street(s: str) -> tuple[str | None, str]:
    """('200', 'HART STREET') from '200 Hart St Apt 3, Brooklyn, NY'."""
    import re
    s = s.upper().split(",")[0]
    s = re.sub(_UNIT_WORDS, "", s)
    s = re.sub(r"#.*$", "", s)
    s = re.sub(r"[^\w\s-]", " ", s)
    toks = s.split()
    number = toks[0] if toks and re.match(r"^\d+(-\d+)?[A-Z]?$", toks[0]) else None
    rest = toks[1:] if number else toks
    rest = [re.sub(r"^(\d+)(ST|ND|RD|TH)$", r"\1", _ABBREV.get(t, t)) for t in rest]
    return number, " ".join(rest)


def matches_input(text: str, label: str | None) -> bool:
    """True when the geocoded label has the same house number and a near-identical street."""
    from difflib import SequenceMatcher
    if not label:
        return False
    n_in, st_in = _norm_street(text)
    n_out, st_out = _norm_street(label)
    if not n_in or n_in != n_out:
        return False
    return st_in == st_out or st_in in st_out or SequenceMatcher(None, st_in, st_out).ratio() >= 0.8
