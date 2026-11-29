"""Shared paths and helpers."""
from __future__ import annotations

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
APP = ROOT / "data" / "app"

load_dotenv(ROOT / ".env")


def socrata_get(url: str, params: dict, timeout: int = 300) -> list[dict]:
    """GET a Socrata (NYC/NY Open Data) endpoint, with the app token if set."""
    headers = {}
    token = os.getenv("SOCRATA_APP_TOKEN", "").strip()
    if token:
        headers["X-App-Token"] = token
    resp = requests.get(url, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def socrata_all(url: str, params: dict, page: int = 50_000) -> list[dict]:
    """Page through a Socrata query until exhausted."""
    rows: list[dict] = []
    offset = 0
    while True:
        batch = socrata_get(url, {**params, "$limit": page, "$offset": offset})
        rows.extend(batch)
        if len(batch) < page:
            return rows
        offset += page


def make_bbl(boro: int | str, block: int | str, lot: int | str) -> str:
    return f"{int(boro)}{int(block):05d}{int(lot):04d}"
