"""Isolated test for Phase 4I zero-cost static site exporter (`build_static.py`)."""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_build_static_site_generates_pages_and_apis(tmp_path, monkeypatch):
    db_file = tmp_path / "static_test.db"
    out_dir = tmp_path / "dist_out"
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", str(db_file))

    import db
    import watchlist_seed
    import build_static

    db.init_db(str(db_file))
    watchlist_seed.seed_watchlist(str(db_file))

    res = build_static.build_static_site(str(out_dir), db_path=str(db_file))
    assert res["pages_built"] >= 20
    assert res["companies"] >= 70

    # Key HTML pages exist and load static-adapter.js
    for rel in (
        "index.html",
        "briefing/index.html",
        "compare/sectors/index.html",
        "compare/simulator/index.html",
        "playground/index.html",
        "playground/network/index.html",
        "playground/correlation/index.html",
        "playground/replay/index.html",
        "companies/NVDA/index.html",
        "proof/index.html",
        "README.md",
    ):
        fp = out_dir / rel
        assert fp.exists(), f"Missing {rel}"

    idx_html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "static-adapter.js" in idx_html
    assert 'href="/playground/network/"' in idx_html or 'href="/compare/simulator/"' in idx_html

    readme_txt = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "sdk: static" in readme_txt

    # Compact JSON snapshots exist & parse cleanly
    betas = json.loads((out_dir / "api/v1/compare/betas.json").read_text(encoding="utf-8"))
    assert len(betas["companies"]) >= 70
    sidx = json.loads((out_dir / "api/v1/search-index.json").read_text(encoding="utf-8"))
    assert len(sidx["companies"]) >= 70
    assert (out_dir / "api/v1/network/NVDA.json").exists()
    assert (out_dir / "api/v1/companies/NVDA/prices/1y.json").exists()
