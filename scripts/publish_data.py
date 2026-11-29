"""Upload data/app/listings.parquet to the private data repo used by the deployed app.

The Rentcast-derived listings stay out of the public code repo. Run after each refresh:
    python -m scripts.publish_data [--repo owner/name]
Requires the GitHub CLI (`gh`) logged in with access to the private repo.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
from datetime import date

from src.common import APP

DEFAULT_REPO = "willfisher27/rent_price_evaluator_data"
PATH = "listings.parquet"


def _gh(*args: str, input_json: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", "api", *args] + (["--input", "-"] if input_json else []),
                          input=json.dumps(input_json) if input_json else None,
                          capture_output=True, text=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default=DEFAULT_REPO)
    args = p.parse_args()

    content = base64.b64encode((APP / PATH).read_bytes()).decode()
    existing = _gh(f"repos/{args.repo}/contents/{PATH}", "--jq", ".sha")
    body = {"message": f"Update listings ({date.today():%Y-%m-%d})", "content": content}
    if existing.returncode == 0 and existing.stdout.strip():
        body["sha"] = existing.stdout.strip()  # required to overwrite an existing file
    res = _gh("-X", "PUT", f"repos/{args.repo}/contents/{PATH}", input_json=body)
    if res.returncode != 0:
        raise SystemExit(f"Upload failed: {res.stderr.strip() or res.stdout.strip()}")
    print(f"Uploaded {PATH} ({len(content) * 3 // 4 / 1e6:.1f} MB) to {args.repo}")


if __name__ == "__main__":
    main()
