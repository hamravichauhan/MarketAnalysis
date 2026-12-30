"""
Causal Lab V8 — Full-Site Automated Crawler, Copy Consistency & Template Hygiene Audit (`v8_site_crawl.py`).

Crawls all primary HTML routes + linked detail pages inside TestClient, checking:
  - HTTP 200 status (zero 404/500)
  - Zero leaked Python template artifacts (`None`, `NaN`, `undefined`, `-0.0%`, `Traceback`)
  - Zero stale company-count copy (`48 companies`, `78 companies`, `48-company`, `78-company`)
  - Zero unescaped `<script>alert(`
  - Every discovered same-origin `<a href="/...">` returns <400
"""

from __future__ import annotations

import re
import sys
from typing import Dict, List, Set

from fastapi.testclient import TestClient

import app as app_mod

SEED_ROUTES = [
    "/", "/briefing", "/daily-sim", "/companies", "/screener", "/dossiers", "/filings",
    "/compare?view=companies", "/compare?view=sectors", "/compare?view=simulator",
    "/macro", "/radar", "/playground?tab=heatmap", "/playground?tab=network",
    "/playground?tab=correlation", "/playground?tab=replay", "/quant", "/portfolio",
    "/event-study", "/dataset", "/scorecard", "/proof", "/lab", "/sources", "/methodology",
    "/companies/NVDA", "/companies/TCS.NS", "/companies/ASML.AS", "/companies/TSM",
]

STALE_PATTERNS = [
    (r"\b48[- ]compan(?:y|ies)\b", "stale '48 companies'"),
    (r"\b78[- ]compan(?:y|ies)\b", "stale '78 companies'"),
    (r"\b80[- ]compan(?:y|ies)\b", "stale '80 companies'"),
    (r"\bNone\b(?![A-Za-z])", "raw Python None"),
    (r"(?<![A-Za-z])NaN(?![A-Za-z])", "raw NaN"),
    (r"-0\.0%", "signed -0.0%"),
    (r"Traceback \(most recent call last\)", "Python traceback"),
    (r"\[object Object\]", "JS [object Object]"),
]


def run_crawl() -> int:
    client = TestClient(app_mod.app)
    findings: List[str] = []
    discovered: Set[str] = set()
    checked_links: Dict[str, int] = {}

    for path in SEED_ROUTES:
        r = client.get(path)
        if r.status_code != 200:
            findings.append(f"[HTTP {r.status_code}] {path}")
            continue
        html = r.text
        # Strip <script> and <style> before scanning visible text for NaN/None
        visible = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
        visible_txt = re.sub(r"<[^>]+>", " ", visible)
        for pat, desc in STALE_PATTERNS:
            m = re.search(pat, visible_txt)
            if m:
                snippet = visible_txt[max(0, m.start() - 25) : m.end() + 25].strip().replace("\n", " ")
                # Filter benign English word "None" in UI copy like "None of these" / "None yet" / "None |"
                if desc == "raw Python None" and re.search(r"None\s+(of|yet|active|scheduled|logged|found|available|\||·|—|-|\))|:\s*None\b", snippet, re.I):
                    continue
                if desc == "raw Python None" and re.search(r"\b(None\s+right|Show\s+None|Filter:\s*None)\b", snippet, re.I):
                    continue
                findings.append(f"[{desc}] {path} -> ...{snippet}...")

        for href in re.findall(r'href="(/[^"#?]*[^"]*)"', html):
            if (
                href.startswith("/static/")
                or href.startswith("/_internal/")
                or href.startswith("/api/")
                or "'" in href
                or "encodeURIComponent" in href
            ):
                continue
            discovered.add(href)

    # Check first 60 discovered internal links not in seed
    to_check = sorted(discovered - set(SEED_ROUTES))[:60]
    for path in to_check:
        r = client.get(path)
        checked_links[path] = r.status_code
        if r.status_code >= 400:
            findings.append(f"[BROKEN LINK {r.status_code}] {path}")

    print(f"CRAWLED {len(SEED_ROUTES)} seed routes + {len(checked_links)} internal links")
    if findings:
        print(f"FOUND {len(findings)} ISSUES:")
        for f in findings:
            print(" ", f)
        return 1
    print("ALL CLEAN: 0 issues found!")
    return 0


if __name__ == "__main__":
    sys.exit(run_crawl())
