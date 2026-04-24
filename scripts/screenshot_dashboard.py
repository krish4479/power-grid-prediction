"""Capture screenshots of the running Streamlit dashboard.

Launches a headless Chromium via Playwright, waits for Streamlit to finish
its initial render, and writes a full-page PNG. Useful for sharing a
visual preview of the dashboard in PR descriptions, reports, or when the
dashboard can't be opened interactively.

Usage::

    python scripts/screenshot_dashboard.py \
        --url http://localhost:8501 \
        --out outputs/dashboard_preview.png \
        --building 623
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    """Drive a headless browser and write a dashboard PNG."""
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8501")
    p.add_argument("--out", type=Path, default=Path("outputs/dashboard_preview.png"))
    p.add_argument("--building", type=int, default=None,
                   help="Optional building_id to pre-select on the page.")
    p.add_argument("--threshold", type=float, default=None,
                   help="Optional threshold to set on the slider.")
    p.add_argument("--wait-ms", type=int, default=4500,
                   help="Extra wait after networkidle for Streamlit charts "
                        "to finish rendering.")
    args = p.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright not installed. Run: pip install playwright "
              "&& python -m playwright install chromium", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1600, "height": 1400},
            device_scale_factor=1,
        )
        page = context.new_page()
        page.goto(args.url, wait_until="networkidle", timeout=45000)
        # Streamlit renders charts asynchronously — give them a beat.
        page.wait_for_timeout(args.wait_ms)

        page.screenshot(path=str(args.out), full_page=True)
        print(f"wrote {args.out}")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
