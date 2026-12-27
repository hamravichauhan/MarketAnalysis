"""
Causal Lab — Zero-Cost Static Site Exporter (`dist/`).

Builds a self-contained, zero-sleep static edition of Causal Lab ready for:
  - Free Hugging Face **Static Space** (`sdk: static`)
  - Free **Cloudflare Pages** / GitHub Pages

All interactive playgrounds (Search `/`, What-If Simulator, Supply-Chain Ripple Graph
with shock coloring, 3M/1Y/5Y Price Toggles, Drag-to-Zoom, 2-Point Measure Ruler,
Sector Time-Machine Replay, `$100` Race Chart, Heat Grid, Sorting, Watchlist) work
100% client-side with zero backend server!

Usage:
    .venv/bin/python build_static.py
    .venv/bin/python build_static.py --out dist
"""

import argparse
import json
import os
import re
import shutil
from collections import defaultdict
from typing import Any, Dict, List

from fastapi.testclient import TestClient

import config as _cfg
from db import get_db_connection, init_db
from playground import build_network_graph, build_sector_replay_frames


_ADAPTER_TAG = '<script src="/static/static-adapter.js?v=1" defer></script>\n</body>'


def _write_text(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)


def _inject_adapter(html: str) -> str:
    # Normalize static-friendly relative links for HF Static Space / Cloudflare Pages
    if "static-adapter.js" in html:
        return html
    if "</body>" in html:
        html = html.replace("</body>", _ADAPTER_TAG, 1)
    # Rewrite known query-string tab links at build time too for instant first paint
    html = re.sub(r'href="/compare\?view=sectors"', 'href="/compare/sectors/"', html)
    html = re.sub(r'href="/compare\?view=simulator"', 'href="/compare/simulator/"', html)
    html = re.sub(r'href="/compare\?view=sources"', 'href="/compare/sources/"', html)
    html = re.sub(r'href="/compare\?view=companies"', 'href="/compare/companies/"', html)
    html = re.sub(r'href="/compare\?view=thesis"', 'href="/compare/"', html)
    html = re.sub(r'href="/playground\?tab=network"', 'href="/playground/network/"', html)
    html = re.sub(r'href="/playground\?tab=correlation"', 'href="/playground/correlation/"', html)
    html = re.sub(r'href="/playground\?tab=replay"', 'href="/playground/replay/"', html)
    html = re.sub(r'href="/playground\?tab=heatmap"', 'href="/playground/"', html)
    return html


def build_static_site(out_dir: str = "dist", *, db_path: str = "") -> Dict[str, Any]:
    out_root = os.path.abspath(out_dir)
    if os.path.exists(out_root):
        shutil.rmtree(out_root)
    os.makedirs(out_root, exist_ok=True)

    # Ensure DB exists & seed clean reference tables if empty
    init_db(db_path)

    import app as app_mod

    client = TestClient(app_mod.app)

    # 1. Copy static assets
    static_src = os.path.join(_cfg.BASE_DIR, "static")
    static_dst = os.path.join(out_root, "static")
    shutil.copytree(static_src, static_dst)
    manifest_src = os.path.join(static_src, "manifest.json")
    if os.path.exists(manifest_src):
        shutil.copy2(manifest_src, os.path.join(out_root, "manifest.json"))

    # 2. Core HTML pages
    page_routes = [
        ("/", "index.html"),
        ("/briefing", "briefing/index.html"),
        ("/dossiers", "dossiers/index.html"),
        ("/scorecard", "scorecard/index.html"),
        ("/lab", "lab/index.html"),
        ("/proof", "proof/index.html"),
        ("/filings", "filings/index.html"),
        ("/sources", "sources/index.html"),
        ("/macro", "macro/index.html"),
        ("/companies", "companies/index.html"),
        ("/dataset", "dataset/index.html"),
        ("/methodology", "methodology/index.html"),
        ("/compare?view=thesis", "compare/index.html"),
        ("/compare?view=companies", "compare/companies/index.html"),
        ("/compare?view=sectors", "compare/sectors/index.html"),
        ("/compare?view=sources", "compare/sources/index.html"),
        ("/compare?view=simulator", "compare/simulator/index.html"),
        ("/playground?tab=heatmap", "playground/index.html"),
        ("/playground?tab=network", "playground/network/index.html"),
        ("/playground?tab=correlation", "playground/correlation/index.html"),
        ("/playground?tab=replay", "playground/replay/index.html"),
    ]
    pages_built = 0
    for route, rel_path in page_routes:
        resp = client.get(route)
        if resp.status_code == 200:
            _write_text(os.path.join(out_root, rel_path), _inject_adapter(resp.text))
            pages_built += 1

    # 3. Export companies, events, dossiers & compact JSON API snapshots
    conn = get_db_connection(db_path)
    try:
        companies = [
            dict(r)
            for r in conn.execute(
                """
                SELECT c.id, c.ticker, c.name, c.hub, c.sector, e.macro_sensitivities_json
                FROM companies c
                LEFT JOIN company_exposures e ON e.company_id = c.id
                WHERE c.active = 1
                ORDER BY c.ticker ASC
                """
            ).fetchall()
        ]
        top_events = [
            dict(r)
            for r in conn.execute(
                """
                SELECT slug, title, summary, event_date, market_impact_score
                FROM event_clusters
                WHERE status = 'active'
                ORDER BY market_impact_score DESC, event_date DESC
                LIMIT 200
                """
            ).fetchall()
        ]
        top_dossiers = [
            int(r[0])
            for r in conn.execute("SELECT id FROM causal_dossiers ORDER BY confluence_score DESC, id DESC LIMIT 50").fetchall()
        ]
        beta_rows = conn.execute(
            "SELECT company_id, macro_series_key, beta FROM company_macro_betas"
        ).fetchall()
        us10y_row = conn.execute(
            "SELECT value FROM macro_observations WHERE series_key = 'US10Y' AND value > 0 ORDER BY obs_date DESC LIMIT 1"
        ).fetchone()
        us10y_level = round(float(us10y_row["value"]), 3) if us10y_row else 4.2
    finally:
        conn.close()

    betas_by_co: Dict[int, Dict[str, float]] = defaultdict(dict)
    for br in beta_rows:
        betas_by_co[int(br["company_id"])][str(br["macro_series_key"])] = round(float(br["beta"]), 4)

    betas_payload_cos = []
    for c in companies:
        try:
            sens = json.loads(str(c.get("macro_sensitivities_json") or "{}"))
        except Exception:
            sens = {}
        betas_payload_cos.append({
            "ticker": c["ticker"],
            "name": c["name"],
            "hub": c["hub"],
            "sector": c["sector"],
            "betas": betas_by_co.get(int(c["id"]), {}),
            "sens": sens,
        })

        tk = str(c["ticker"])
        # Company HTML page
        cr = client.get(f"/companies/{tk}")
        if cr.status_code == 200:
            _write_text(os.path.join(out_root, f"companies/{tk}/index.html"), _inject_adapter(cr.text))
            pages_built += 1

        # Company price JSONs (3m, 1y, 5y)
        for rng in ("3m", "1y", "5y"):
            pr = client.get(f"/api/v1/companies/{tk}/prices?range={rng}")
            if pr.status_code == 200:
                _write_json(os.path.join(out_root, f"api/v1/companies/{tk}/prices/{rng}.json"), pr.json())

        # Company Supply-Chain Network JSON
        net = build_network_graph(tk, shock="none", db_path=db_path)
        _write_json(os.path.join(out_root, f"api/v1/network/{tk}.json"), net)

    # Top event & dossier detail pages
    for ev in top_events[:40]:
        er = client.get(f"/events/{ev['slug']}")
        if er.status_code == 200:
            _write_text(os.path.join(out_root, f"events/{ev['slug']}/index.html"), _inject_adapter(er.text))
            pages_built += 1

    for did in top_dossiers:
        dr = client.get(f"/dossiers/{did}")
        if dr.status_code == 200:
            _write_text(os.path.join(out_root, f"dossiers/{did}/index.html"), _inject_adapter(dr.text))
            pages_built += 1

    # Shared JSON snapshots & CSV exports
    _write_json(os.path.join(out_root, "api/v1/compare/betas.json"), {
        "us10y_level": us10y_level,
        "companies": betas_payload_cos,
    })
    _write_json(os.path.join(out_root, "api/v1/search-index.json"), {
        "companies": [{"ticker": c["ticker"], "name": c["name"], "sector": c["sector"]} for c in companies],
        "events": [
            {
                "slug": e["slug"],
                "title": e["title"],
                "summary": (e["summary"] or "")[:140],
                "event_date": e["event_date"],
                "market_impact_score": e["market_impact_score"],
            }
            for e in top_events
        ],
    })
    _write_json(os.path.join(out_root, "api/v1/playground/sector-replay/1.json"), build_sector_replay_frames(years=1, db_path=db_path))

    for api_route, rel_file in [
        ("/api/v1/health", "api/v1/health.json"),
        ("/api/v1/proof/verify", "api/v1/proof/verify.json"),
        ("/api/v1/proof/chain", "api/v1/proof/chain.json"),
        ("/api/v1/proof/export.csv", "api/v1/proof/export.csv"),
        ("/api/v1/proof/grades.csv", "api/v1/proof/grades.csv"),
    ]:
        ar = client.get(api_route)
        if ar.status_code == 200:
            _write_text(os.path.join(out_root, rel_file), ar.text)

    # Hugging Face Static Space YAML card (so dist/ uploads straight to a free Static Space!)
    hf_readme = (
        "---\n"
        "title: Causal Lab\n"
        "emoji: 📊\n"
        "colorFrom: red\n"
        "colorTo: gray\n"
        "sdk: static\n"
        "pinned: false\n"
        "---\n\n"
        "# Causal Lab — Global Causal Market Intelligence\n\n"
        "Zero-cost static research edition built from verified SQLite snapshots. Strictly NOT financial advice.\n"
    )
    _write_text(os.path.join(out_root, "README.md"), hf_readme)

    # Compute total output size
    total_bytes = 0
    total_files = 0
    for root, _, files in os.walk(out_root):
        for fn in files:
            total_files += 1
            total_bytes += os.path.getsize(os.path.join(root, fn))

    return {
        "out_dir": out_root,
        "pages_built": pages_built,
        "total_files": total_files,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "companies": len(companies),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build static edition of Causal Lab into dist/")
    parser.add_argument("--out", default="dist", help="Output directory (default: dist)")
    args = parser.parse_args()
    res = build_static_site(args.out)
    print(json.dumps(res, indent=2))
