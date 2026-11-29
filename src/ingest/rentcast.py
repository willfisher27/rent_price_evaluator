"""Rentcast long-term rental listings ingest.

The free plan allows ~50 requests/month, so every response is cached to
data/raw/rentcast/<YYYY-MM>/<zip>.json and a ZIP is never re-fetched in the
same month unless --force is passed. The dashboard never calls Rentcast.

Usage:
    python -m src.ingest.rentcast --zips 11211          # one ZIP (1 API call)
    python -m src.ingest.rentcast --all                 # all Brooklyn ZIPs
    python -m src.ingest.rentcast --all --dry-run       # show what would be fetched
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE_URL = "https://api.rentcast.io/v1"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "rentcast"
PAGE_LIMIT = 500  # Rentcast max per request

BROOKLYN_ZIPS = [
    "11201", "11203", "11204", "11205", "11206", "11207", "11208", "11209",
    "11210", "11211", "11212", "11213", "11214", "11215", "11216", "11217",
    "11218", "11219", "11220", "11221", "11222", "11223", "11224", "11225",
    "11226", "11228", "11229", "11230", "11231", "11232", "11233", "11234",
    "11235", "11236", "11237", "11238", "11239", "11249",
]


def _api_key() -> str:
    load_dotenv()
    key = os.getenv("RENTCAST_API_KEY", "").strip()
    if not key:
        sys.exit("RENTCAST_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key


def cache_path(zip_code: str, month: str | None = None, page: int = 0) -> Path:
    month = month or date.today().strftime("%Y-%m")
    return RAW_DIR / month / (f"{zip_code}.json" if page == 0 else f"{zip_code}_p{page + 1}.json")


def zip_of(path: str | Path) -> str:
    """ZIP code from a cache filename like 11206.json or 11206_p2.json."""
    return Path(path).stem.split("_")[0]


def last_quota_headers() -> dict:
    """Rate-limit/usage headers from the most recent API response (if Rentcast sends any)."""
    return dict(_LAST_HEADERS)


_LAST_HEADERS: dict = {}


def fetch_page(zip_code: str, page: int = 0, *, force: bool = False) -> list[dict]:
    """Fetch one page (one billed request) of listings for a ZIP, cached per month and page."""
    path = cache_path(zip_code, page=page)
    if path.exists() and not force:
        return json.loads(path.read_text())
    resp = requests.get(
        f"{BASE_URL}/listings/rental/long-term",
        headers={"X-Api-Key": _api_key(), "Accept": "application/json"},
        params={"zipCode": zip_code, "limit": PAGE_LIMIT, "offset": page * PAGE_LIMIT},
        timeout=60,
    )
    _LAST_HEADERS.clear()
    _LAST_HEADERS.update({k: v for k, v in resp.headers.items()
                          if any(t in k.lower() for t in ("limit", "remaining", "quota", "usage"))})
    if resp.status_code != 200:
        sys.exit(f"Rentcast error for {zip_code} page {page + 1}: HTTP {resp.status_code} {resp.text[:300]}")
    listings = resp.json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(listings, indent=1))
    return listings


def fetch_zip(zip_code: str, *, force: bool = False, max_pages: int = 1) -> list[dict]:
    """Fetch up to max_pages pages for one ZIP (each page = one billed request)."""
    listings: list[dict] = []
    for page in range(max_pages):
        batch = fetch_page(zip_code, page, force=force)
        listings.extend(batch)
        if len(batch) < PAGE_LIMIT:
            break
    else:
        print(f"  note: {zip_code} returned a full page ({PAGE_LIMIT}); more listings may exist")
    return listings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--zips", nargs="+", help="ZIP codes to fetch")
    group.add_argument("--all", action="store_true", help="fetch all Brooklyn ZIPs")
    parser.add_argument("--force", action="store_true", help="re-fetch even if cached this month")
    parser.add_argument("--max-pages", type=int, default=1, help="max billed requests per ZIP")
    parser.add_argument("--dry-run", action="store_true", help="list ZIPs that would hit the API")
    args = parser.parse_args()

    zips = BROOKLYN_ZIPS if args.all else args.zips
    to_fetch = [z for z in zips if args.force or not cache_path(z).exists()]
    print(f"{len(zips)} ZIPs requested, {len(to_fetch)} not cached this month "
          f"(up to {len(to_fetch) * args.max_pages} API calls)")
    if args.dry_run:
        print(" ".join(to_fetch))
        return

    total = 0
    for z in zips:
        n = len(fetch_zip(z, force=args.force, max_pages=args.max_pages))
        total += n
        print(f"  {z}: {n} listings")
    print(f"Done: {total} listings cached under {RAW_DIR}")


if __name__ == "__main__":
    main()
