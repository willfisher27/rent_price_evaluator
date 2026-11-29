"""Monthly refresh: pull Rentcast listings, refresh city data, rebuild features, retrain.

Usage (from the repo root):
    python -m scripts.refresh --zips 11206 11211 ...   # pull these ZIPs this month
    python -m scripts.refresh --all                    # pull all Brooklyn ZIPs (~38 API calls)
    python -m scripts.refresh --skip-rentcast          # rebuild/retrain from cached data only
    python -m scripts.refresh --city-data              # also re-download PLUTO/HPD/DOB/etc.
                                                       # (StreetEasy: download zips manually into data/raw/All/ first)

Rentcast pulls are cached per month, so re-running never double-spends calls.
Afterwards, commit data/app/ and push: Streamlit Community Cloud redeploys automatically.
"""
from __future__ import annotations

import argparse
import glob

from src import features, model
from src.ingest import dob, hpd, location, mta, pluto, rentcast, rgb_stabilized, streeteasy, zori


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--zips", nargs="+", help="Brooklyn ZIPs to pull from Rentcast")
    g.add_argument("--all", action="store_true", help="pull every Brooklyn ZIP")
    g.add_argument("--skip-rentcast", action="store_true", help="don't call Rentcast")
    p.add_argument("--city-data", action="store_true", help="re-download NYC open data sources")
    args = p.parse_args()

    if not args.skip_rentcast:
        if args.zips or args.all:
            zips = rentcast.BROOKLYN_ZIPS if args.all else args.zips
        else:
            # Default: refresh every ZIP that has ever been pulled.
            zips = sorted({rentcast.zip_of(f) for f in glob.glob(str(rentcast.RAW_DIR / "*" / "*.json"))})
        print(f"Rentcast: {len(zips)} ZIPs")
        for z in zips:
            print(f"  {z}: {len(rentcast.fetch_zip(z))} listings")

    if args.city_data:
        for mod in (pluto, hpd, dob, mta, zori, rgb_stabilized, streeteasy, location):
            mod.main()

    features.build()
    model.main()


if __name__ == "__main__":
    main()
