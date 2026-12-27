"""Isolated pytest suite for Phase 4H Playgrounds, Pagination, Plain-English Pages & Proof Upgrades."""

import os
import sys

import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    db_file = tmp_path / "test_phase4h.db"
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", str(db_file))
    monkeypatch.setenv("CAUSAL_REFRESH_INTERVAL_MIN", "0")

    import config
    import db
    import watchlist_seed
    import security

    security.clear_mem_cache()
    db.init_db(str(db_file))
    watchlist_seed.seed_watchlist(str(db_file))

    # Seed realistic macro + 2-year OHLCV bars + filing + event for NVDA & TSM
    conn = db.get_db_connection(str(db_file))
    try:
        from datetime import date, timedelta
        start = date(2025, 1, 2)
        nvda_id = conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()[0]
        tsm_id = conn.execute("SELECT id FROM companies WHERE ticker = 'TSM'").fetchone()[0]
        spx_key = "IDX_GSPC"
        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("US10Y", "yahoo", "^TNX", "US 10Y Treasury Yield", "rate", "US", "%", "", "2026-12-26T00:00:00Z"),
        )
        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("USD_INR", "frankfurter", "USDINR", "USD/INR", "fx", "INDIA", "INR", "", "2026-12-26T00:00:00Z"),
        )
        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("EUR_USD", "frankfurter", "EURUSD", "EUR/USD", "fx", "EUROPE", "USD", "", "2026-12-26T00:00:00Z"),
        )
        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (spx_key, "yahoo", "^GSPC", "S&P 500", "benchmark", "US", "pts", "", "2026-12-26T00:00:00Z"),
        )

        # Insert 270 trading days so 1M/1Y comparisons & replay frames work cleanly
        for i in range(270):
            dt = (start + timedelta(days=i)).isoformat()
            nv_px = 100.0 + i * 0.35 + (i % 5) * 0.8
            ts_px = 150.0 + i * 0.20 + (i % 4) * 0.5
            spx_px = 5000.0 + i * 2.5
            y10 = 4.1 + (i % 10) * 0.03
            nv_ret = 0.5 if i % 2 == 0 else -0.2
            conn.execute(
                """INSERT OR REPLACE INTO market_prices_daily
                   (company_id, trade_date, open_val, high_val, low_val, close_val, volume, return_1d_pct, atr_14_pct, fetched_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (nvda_id, dt, nv_px, nv_px + 1, nv_px - 1, nv_px, 1000000, nv_ret, 2.5, "2026-12-26T00:00:00Z"),
            )
            conn.execute(
                """INSERT OR REPLACE INTO market_prices_daily
                   (company_id, trade_date, open_val, high_val, low_val, close_val, volume, return_1d_pct, atr_14_pct, fetched_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (tsm_id, dt, ts_px, ts_px + 1, ts_px - 1, ts_px, 900000, 0.3, 2.0, "2026-12-26T00:00:00Z"),
            )
            conn.execute(
                "INSERT OR REPLACE INTO macro_observations (series_key, obs_date, value, change_1d_pct, fetched_at) VALUES (?, ?, ?, ?, ?)",
                (spx_key, dt, spx_px, 0.1, "2026-12-26T00:00:00Z"),
            )
            conn.execute(
                "INSERT OR REPLACE INTO macro_observations (series_key, obs_date, value, change_1d_pct, fetched_at) VALUES (?, ?, ?, ?, ?)",
                ("US10Y", dt, y10, 0.4 if i % 2 == 0 else -0.3, "2026-12-26T00:00:00Z"),
            )
        conn.execute(
            "INSERT OR REPLACE INTO macro_observations (series_key, obs_date, value, change_1d_pct, fetched_at) VALUES (?, ?, ?, ?, ?)",
            ("USD_INR", "2025-09-20", 88.5, 0.1, "2026-12-26T00:00:00Z"),
        )
        conn.execute(
            "INSERT OR REPLACE INTO macro_observations (series_key, obs_date, value, change_1d_pct, fetched_at) VALUES (?, ?, ?, ?, ?)",
            ("EUR_USD", "2025-09-20", 1.07, -0.05, "2026-12-26T00:00:00Z"),
        )
        # Seed a filing inside the price date window so markPoint pin appears
        conn.execute(
            """INSERT INTO corporate_filings
               (company_id, authority, filing_type, event_category, title, summary, filing_date, filed_at, source_url, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (nvda_id, "SEC_EDGAR", "8-K", "EARNINGS", "NVDA Q3 Results Beat", "Strong demand.", "2025-06-15", "2025-06-15T12:00:00Z", "https://www.sec.gov/example", "2026-12-26T00:00:00Z"),
        )
        # Seed 30 active events so pagination triggers (>24 per page)
        for idx in range(30):
            conn.execute(
                """INSERT INTO event_clusters
                   (slug, title, summary, event_date, status, source_count, convergent_origins_count, market_impact_score, impact_tier, source_origins_json, hubs_json, countries_json, sectors_json, commodities_json, macro_channels_json, channel_direction_json, impact_breakdown_json, created_at, updated_at)
                   VALUES (?, ?, ?, ?, 'active', 2, 1, ?, 'MEDIUM', '["meridian"]', '["US"]', '["USA"]', '["Semiconductors"]', '[]', '["us_10y_yield"]', '{}', '{}', '2025-09-20T00:00:00Z', '2025-09-20T00:00:00Z')""",
                (f"evt-{idx}", f"Market Event {idx}", "Sample summary.", "2025-09-20", 50 + (idx % 30)),
            )
        conn.commit()
    finally:
        conn.close()

    import proof_ledger
    proof_ledger.record_daily_accuracy_proof(proof_date="2025-09-20", db_path=str(db_file))
    return str(db_file)


def test_playground_apis_and_pages(isolated_env):
    import app as app_mod

    client = TestClient(app_mod.app)

    # All 4 Playground HTML tabs render 200 OK
    for tab in ("heatmap", "network", "correlation", "replay"):
        r = client.get(f"/playground?tab={tab}")
        assert r.status_code == 200, f"tab={tab} failed: {r.status_code}"

    # Heatmap API
    hm = client.get("/api/v1/playground/heatmap?tf=1m&lens=price")
    assert hm.status_code == 200
    hm_j = hm.json()
    assert hm_j["total_companies"] >= 70
    assert len(hm_j["sectors"]) == 15

    # Network API with shock preset
    net = client.get("/api/v1/network/NVDA?shock=chip_curb")
    assert net.status_code == 200
    net_j = net.json()
    assert net_j["focus"]["id"] == "NVDA"
    assert net_j["shock"] == "chip_curb"
    assert len(net_j["upstream"]) >= 1

    # Correlation API
    cor = client.get("/api/v1/correlation?t=NVDA&m=US10Y&days=252")
    assert cor.status_code == 200
    cor_j = cor.json()
    assert cor_j["ticker"] == "NVDA"
    assert cor_j["macro_key"] == "US10Y"
    assert cor_j["n_obs"] >= 100
    assert "verdict" in cor_j

    # Sector Replay API
    rp = client.get("/api/v1/playground/sector-replay?years=1")
    assert rp.status_code == 200
    rp_j = rp.json()
    assert rp_j["frame_count"] >= 10

    # Company prices API includes markPoint event pins
    pr = client.get("/api/v1/companies/NVDA/prices?range=1y")
    assert pr.status_code == 200
    pr_j = pr.json()
    assert pr_j["chart"]["zoom"] is True
    assert len(pr_j["pins"]) >= 1
    assert pr_j["pins"][0]["kind"] == "Earnings"


def test_pagination_plain_english_pages_and_proof_review(isolated_env):
    import app as app_mod

    client = TestClient(app_mod.app)

    # Home page pagination (30 events > 24 per page -> page 2 exists)
    r1 = client.get("/?page=1")
    assert r1.status_code == 200
    assert "Page <strong>1</strong> of 2" in r1.text
    assert "Load 8 More" in r1.text
    assert "Show All on Page" in r1.text

    r2 = client.get("/?page=2")
    assert r2.status_code == 200
    assert "Page <strong>2</strong> of 2" in r2.text

    # Upgraded plain-English pages return 200 OK without old jargon
    for path, banned in [
        ("/filings", "ZERO RSU NOISE"),
        ("/sources", "worker.py --once --governance-only"),
        ("/lab", "LOW-N (&lt;20)"),
        ("/methodology", "48-company daily OHLCV"),
    ]:
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} failed"
        assert banned not in resp.text, f"Stale jargon '{banned}' left in {path}"

    # Filings search works
    fs = client.get("/filings?q=NVDA")
    assert fs.status_code == 200
    assert "NVDA Q3 Results Beat" in fs.text

    # Proof page includes Weekly 7-Day Review + currency toggle + Race Chart + FX
    pf = client.get("/proof")
    assert pf.status_code == 200
    assert "Weekly 7-Day Review" in pf.text
    assert "₹10,000" in pf.text or "&#8377;10,000" in pf.text
    assert "Play Race" in pf.text
    assert "og-card.svg" in pf.text

    # Compare sectors includes Compare Top 4 + Replay History
    cs = client.get("/compare?view=sectors")
    assert cs.status_code == 200
    assert "Compare Top 4" in cs.text
    assert "Replay History" in cs.text

    # Static og-card.svg served cleanly
    og = client.get("/static/og-card.svg")
    assert og.status_code == 200
    assert "svg" in og.headers.get("content-type", "")
