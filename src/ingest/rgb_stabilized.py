"""Parse the Rent Guidelines Board's list of Brooklyn buildings with stabilized units.

Source PDF (downloaded once into data/raw/rgb/):
https://rentguidelinesboard.cityofnewyork.us/resources/rent-stabilized-building-lists/
Each data line ends with BLOCK LOT; we also keep the program tags (421-A, J-51,
COOP/CONDO, ...). Writes data/raw/stabilized_bk.parquet.
Run: python -m src.ingest.rgb_stabilized
"""
from __future__ import annotations

import re

import pandas as pd
import pdfplumber
import requests

from src.common import RAW, make_bbl

PDF_URL = "https://rentguidelinesboard.cityofnewyork.us/wp-content/uploads/2026/11/2025-DHCR-Bldg-File-Brooklyn.pdf"
PDF_PATH = RAW / "rgb" / "2025-DHCR-Bldg-File-Brooklyn.pdf"
OUT = RAW / "stabilized_bk.parquet"
LINE = re.compile(r"^(?P<zip>1\d{4})\s+(?P<body>.+?)\s+(?P<block>\d{1,5})\s+(?P<lot>\d{1,4})$")


def main() -> pd.DataFrame:
    if not PDF_PATH.exists():
        PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
        PDF_PATH.write_bytes(requests.get(PDF_URL, timeout=120).content)

    recs = []
    with pdfplumber.open(PDF_PATH) as pdf:
        for page in pdf.pages:
            for line in (page.extract_text() or "").splitlines():
                m = LINE.match(line.strip())
                if m:
                    body = m["body"]
                    recs.append({
                        "bbl": make_bbl(3, m["block"], m["lot"]),
                        "zip": m["zip"],
                        "address": body.split(" BROOKLYN ")[0],
                        "tax_421a": "421-A" in body,
                        "j51": "J-51" in body,
                        "coop_condo": "COOP/CONDO" in body,
                    })
    df = pd.DataFrame(recs).drop_duplicates("bbl")
    df.to_parquet(OUT, index=False)
    print(f"Stabilized: {len(df):,} Brooklyn buildings -> {OUT}")
    return df


if __name__ == "__main__":
    main()
