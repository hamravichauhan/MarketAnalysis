"""
Causal Lab — Phase 6 Deep Quantitative & Neural Sentiment Isolated Test Suite (TESTING=1).
Verifies Migration 007 (up/down), Multi-Factor Ridge OLS Decomposition, Cross-Timezone
Lead-Lag & Decoupling, Regime-Conditioned Block Bootstrap, Event-Study CAR, Sentiment
Momentum, What-If Confidence Ranges, Fast /companies Progressive Reveal, and /quant UI.
"""

from datetime import date, timedelta
import math
import sqlite3
import pytest
from fastapi.testclient import TestClient

import app as _app_mod
import migrations
import quant_engine
import security
from db import get_db_connection, init_db, utc_now_iso
from watchlist_seed import seed_watchlist


def test_migration_007_reversible(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_mig007.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)

    r_up = migrations.up_007(db_file, create_backup=False)
    assert r_up["status"] == "applied"
    assert migrations.up_007(db_file, create_backup=False)["status"] == "already_applied"

    r_down = migrations.down_007(db_file, create_backup=True)
    assert r_down["status"] == "reverted"

    conn = sqlite3.connect(db_file)
    try:
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "company_factor_models" not in tbls
        assert "cross_timezone_lead_lag" not in tbls
        assert "regime_bootstrap_stats" not in tbls
        assert "sentiment_momentum_daily" not in tbls
    finally:
        conn.close()


def test_ridge_ols_recovers_true_factor_betas():
    # Synthetic y = 0.05 + 1.2 * x1 + 0.5 * x2 - 0.3 * x3 + tiny noise
    x_rows = []
    y_vals = []
    for i in range(120):
        x1 = math.sin(i * 0.3) * 2.0
        x2 = math.cos(i * 0.5) * 1.5
        x3 = math.sin(i * 0.7 + 1.0) * 1.0
        y = 0.05 + 1.2 * x1 + 0.5 * x2 - 0.3 * x3 + (0.02 if i % 2 == 0 else -0.02)
        x_rows.append([x1, x2, x3])
        y_vals.append(y)

    fit = quant_engine.fit_ridge_ols(x_rows, y_vals, ridge_lambda=0.001)
    assert fit is not None
    assert fit["betas"][0] == pytest.approx(1.2, abs=0.05)
    assert fit["betas"][1] == pytest.approx(0.5, abs=0.05)
    assert fit["betas"][2] == pytest.approx(-0.3, abs=0.05)
    assert fit["r_squared"] > 0.99


def test_full_quant_pipeline_and_routes(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_phase6_quant.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    security.clear_mem_cache()

    init_db(db_file)
    seed_watchlist(db_file)

    now = utc_now_iso()
    conn = get_db_connection(db_file)
    try:
        nvda_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()[0])
        tsm_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'TSM'").fetchone()[0])

        for sk, sym, lbl, cat, hub, unit in [
            ("IDX_NDX", "^NDX", "Nasdaq 100", "benchmark", "US", "pts"),
            ("IDX_N225", "^N225", "Nikkei 225", "benchmark", "JAPAN_TW_KR", "pts"),
            ("BRENT", "BZ=F", "Brent Crude", "commodity", "GLOBAL", "USD"),
            ("US10Y", "^TNX", "US 10Y Yield", "rate", "US", "%"),
            ("DXY", "DX-Y.NYB", "US Dollar Index", "fx", "US", "pts"),
            ("USD_JPY", "USDJPY", "USD/JPY", "fx", "JAPAN_TW_KR", "JPY"),
            ("COPPER", "HG=F", "Copper", "commodity", "GLOBAL", "USD"),
            ("VIX", "^VIX", "VIX", "macro", "US", "pts"),
        ]:
            conn.execute(
                "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, updated_at) VALUES (?, 'test', ?, ?, ?, ?, ?, ?)",
                (sk, sym, lbl, cat, hub, unit, now),
            )

        start = date(2025, 1, 2)
        prev_nv = 0.0
        for i in range(180):
            dt = (start + timedelta(days=i)).isoformat()
            ndx_r = math.sin(i * 0.25) * 1.4
            brent_r = math.cos(i * 0.35) * 1.8
            y10_r = math.sin(i * 0.45) * 1.1
            cu_r = math.cos(i * 0.2) * 1.2
            dxy_r = math.sin(i * 0.15) * 0.5
            vix_val = 14.5 if i < 110 else 24.0

            # Give NVDA clean factor structure + big surges every 12 days to trigger lead-lag
            nv_surge = 5.5 if (i % 12 == 0 and i > 10) else (-5.0 if (i % 12 == 6 and i > 10) else 0.0)
            nv_r = 1.3 * ndx_r - 0.25 * y10_r + 0.15 * cu_r + nv_surge
            # Make TSM follow NVDA next session cleanly
            tsm_r = 0.5 * prev_nv + 0.4 * ndx_r
            prev_nv = nv_r

            conn.execute(
                """INSERT INTO market_prices_daily
                   (company_id, trade_date, open_val, high_val, low_val, close_val, volume, return_1d_pct, atr_14_pct, fetched_at)
                   VALUES (?, ?, 100, 102, 98, ?, 1000000, ?, 2.2, ?)""",
                (nvda_id, dt, 100.0 + i * 0.5, round(nv_r, 3), now),
            )
            conn.execute(
                """INSERT INTO market_prices_daily
                   (company_id, trade_date, open_val, high_val, low_val, close_val, volume, return_1d_pct, atr_14_pct, fetched_at)
                   VALUES (?, ?, 150, 152, 148, ?, 800000, ?, 2.0, ?)""",
                (tsm_id, dt, 150.0 + i * 0.3, round(tsm_r, 3), now),
            )
            for sk, val, chg in [
                ("IDX_NDX", 20000 + i * 10, ndx_r),
                ("IDX_N225", 40000 + i * 15, ndx_r * 0.4),
                ("BRENT", 80.0 + brent_r, brent_r),
                ("US10Y", 4.2 + y10_r * 0.05, y10_r),
                ("DXY", 104.0 + dxy_r, dxy_r),
                ("USD_JPY", 150.0 + dxy_r, dxy_r),
                ("COPPER", 4.5 + cu_r * 0.05, cu_r),
                ("VIX", vix_val, 0.5),
            ]:
                conn.execute(
                    "INSERT INTO macro_observations (series_key, obs_date, value, change_1d_pct, fetched_at) VALUES (?, ?, ?, ?, ?)",
                    (sk, dt, round(val, 3), round(chg, 3), now),
                )

        # Seed filings & recent events for CAR + Sentiment Momentum
        for j in range(4):
            fdt = (start + timedelta(days=40 + j * 25)).isoformat()
            conn.execute(
                """INSERT INTO corporate_filings
                   (company_id, authority, filing_type, event_category, title, summary, filing_date, filed_at, source_url, created_at)
                   VALUES (?, 'SEC_EDGAR', '8-K', 'EARNINGS', 'Quarterly earnings beat', 'Strong beat.', ?, ?, ?, ?)""",
                (nvda_id, fdt, fdt + "T12:00:00Z", f"https://www.sec.gov/x/{j}", now),
            )

        today_str = now[:10]
        old_str = (date.fromisoformat(today_str) - timedelta(days=18)).isoformat()
        for idx, (edate, title) in enumerate([
            (today_str, "NVIDIA beats guidance with record AI order win and expansion"),
            (today_str, "Semiconductor rally surges on record revenue and stimulus"),
            (old_str, "Export ban warning and probe weigh on chipmakers"),
            (old_str, "Tariff hike and shortage squeeze sector margins"),
        ]):
            eid = conn.execute(
                """INSERT INTO event_clusters
                   (slug, title, summary, event_date, status, source_count, convergent_origins_count,
                    market_impact_score, impact_tier, source_origins_json, hubs_json, countries_json,
                    sectors_json, commodities_json, macro_channels_json, channel_direction_json,
                    impact_breakdown_json, created_at, updated_at)
                   VALUES (?, ?, 'Sample summary', ?, 'active', 2, 1, 80, 'HIGH', '["extrovertnerd"]',
                           '["US"]', '["USA"]', '["Semiconductors"]', '[]', '["ai_capex"]', '{}', '{}', ?, ?)""",
                (f"q-ev-{idx}", title, edate, now, now),
            ).lastrowid
            conn.execute(
                """INSERT INTO event_company_links
                   (link_key, event_cluster_id, company_id, order_type, match_pathway,
                    match_confidence, inferred_direction, source_origin, source_tier, created_at)
                   VALUES (?, ?, ?, '1ST_ORDER', 'DIRECT_MENTION', 85, 'TAILWIND', 'extrovertnerd', 1, ?)""",
                (f"q-lk-{idx}", eid, nvda_id, now),
            )
        conn.commit()
    finally:
        conn.close()

    res = quant_engine.run_full_quant_and_sentiment_cycle(db_path=db_file)
    assert res["multifactor"]["models_computed"] >= 2
    assert res["lead_lag"]["lead_lag_pairs"] >= 2
    assert res["regime_bootstrap"]["regime_rows_written"] >= 4
    assert res["sentiment_momentum"]["entities_scored"] >= 2

    car = quant_engine.compute_event_study_car(db_path=db_file)
    assert any(st["category"] == "EARNINGS" and st["n_events"] == 4 for st in car["studies"])

    security.clear_mem_cache()
    client = TestClient(_app_mod.app)

    # /quant HTML + JSON APIs
    rq = client.get("/quant")
    assert rq.status_code == 200
    assert "Quant lab" in rq.text
    assert "NVDA" in rq.text and "TSM" in rq.text
    assert "Turning positive" in rq.text

    ro = client.get("/api/v1/quant/overview")
    assert ro.status_code == 200
    assert len(ro.json()["lead_lag"]) >= 1
    assert len(ro.json()["news_shocks"]) >= 2

    rco = client.get("/api/v1/quant/company/NVDA")
    assert rco.status_code == 200
    assert rco.json()["factor_model"]["ticker"] == "NVDA"
    assert "CALM_VIX" in rco.json()["regimes"]
    assert "ELEVATED_VIX" in rco.json()["regimes"]

    # Company detail renders Multi-Factor Decomposition & Calm vs High-Fear Ranges
    r_nvda = client.get("/companies/NVDA")
    assert r_nvda.status_code == 200
    assert "What drove the latest move" in r_nvda.text
    assert "Calm vs. high-fear range (5Y)" in r_nvda.text

    # Companies directory renders progressive Load 30 More cleanly
    r_cos = client.get("/companies")
    assert r_cos.status_code == 200
    assert "Load 30 More" in r_cos.text
    assert "Show All (150)" in r_cos.text


def test_phase6_refinements_boilerplate_form4_finbert_sync_and_watchlist(tmp_path, monkeypatch):
    """Verifies boilerplate filter, 180d Form 4 spacing, persisted FinBERT tone, internal sync auth, and Watchlist simulator."""
    from datetime import datetime, timedelta, timezone
    from fastapi.testclient import TestClient
    import app as _app_mod
    import db
    import quant_engine
    import security
    from watchlist_seed import seed_watchlist
    from connectors.india_filings import classify_nse_announcement, is_boilerplate_filing
    from connectors.sec_edgar import parse_sec_submissions

    # 1. Boilerplate filings never get promoted to REGULATORY
    assert is_boilerplate_filing("IOC.NS NSE Filing: Trading Window", "Closure of trading window under SEBI PIT Regulations")
    assert classify_nse_announcement("Trading Window", "Pursuant to SEBI (Prohibition of Insider Trading) Regulations") == "GENERAL"
    assert classify_nse_announcement("Loss of Share Certificate", "Intimation under SEBI LODR") == "GENERAL"
    assert classify_nse_announcement("Order Win worth Rs 850 Cr", "Award of order from NHAI") == "ORDER_WIN"
    assert classify_nse_announcement("USFDA Inspection Observation", "Form 483 issued by USFDA") == "REGULATORY"

    # 2. 180-day Form 4 spacing picks recent + older historical trades
    today = datetime.now(timezone.utc)
    f4_dates = [(today - timedelta(days=d)).strftime("%Y-%m-%d") for d in (1, 2, 3, 5, 10, 25, 45, 70, 100, 140)]
    mock_sub = {
        "filings": {
            "recent": {
                "form": ["4"] * len(f4_dates),
                "filingDate": f4_dates,
                "accessionNumber": [f"0001-26-{i:06d}" for i in range(len(f4_dates))],
                "primaryDocument": [f"xslF345X05/f4_{i}.xml" for i in range(len(f4_dates))],
                "items": [[] for _ in f4_dates],
                "primaryDocDescription": ["FORM 4"] * len(f4_dates),
            }
        }
    }
    _fls, f4_refs, _ed = parse_sec_submissions(mock_sub, ticker="NVDA", cik="0001045810")
    assert len(f4_refs) >= 6
    assert any(ref["filing_date"] == f4_dates[-1] for ref in f4_refs)  # spans out to ~140d ago

    # 3. Persisted FinBERT scores drive sentiment_momentum with engine='ProsusAI/finbert'
    db_file = str(tmp_path / "phase6_refinements.db")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    db.init_db(db_file, force=True)
    seed_watchlist(db_path=db_file)
    now_iso = db.utc_now_iso()
    conn = db.get_db_connection(db_file)
    try:
        conn.execute(
            """
            INSERT INTO event_clusters (
                slug, title, summary, event_date, market_impact_score, impact_tier,
                sectors_json, status, finbert_label, finbert_score, created_at, updated_at
            ) VALUES ('fb-1', 'Chip demand jumps sharply', 'Strong data center orders', ?, 85, 'HIGH',
                      '["Semiconductors"]', 'active', 'positive', 0.91, ?, ?)
            """,
            (now_iso[:10], now_iso, now_iso),
        )
        conn.commit()
    finally:
        conn.close()
    sm = quant_engine.compute_sentiment_momentum(db_path=db_file)
    assert sm["engine"] == "ProsusAI/finbert"

    # 4. Authenticated /api/v1/internal/reload + Watchlist What-If Simulator
    monkeypatch.setenv("CAUSAL_SYNC_SECRET", "unit-test-sync-token-123")
    security.clear_mem_cache()
    client = TestClient(_app_mod.app)
    assert client.post("/api/v1/internal/reload").status_code == 403
    assert client.post("/api/v1/internal/reload", headers={"Authorization": "Bearer wrong"}).status_code == 403
    ok_sync = client.post("/api/v1/internal/reload", headers={"Authorization": "Bearer unit-test-sync-token-123"})
    assert ok_sync.status_code == 200
    assert ok_sync.json()["status"] == "reloaded_test_mode"

    sim_wl = client.get("/api/v1/compare/simulate?brent_pct=10&tickers=NVDA,TSM")
    assert sim_wl.status_code == 200
    assert "watchlist_summary" in sim_wl.json()

    # 5. Collector parent never starts dense CPU embedding thread (keeps ZeroGPU CUDA fork clean)
    import semantic_index
    monkeypatch.setenv("CAUSAL_SPACE_ROLE", "collector")
    monkeypatch.setattr(semantic_index._cfg, "is_testing_mode", lambda: False)
    monkeypatch.setattr(semantic_index.local_models, "local_models_enabled", lambda: True)
    st_col = semantic_index._GLOBAL_INDEX.rebuild(db_path=db_file, include_dense=True)
    assert st_col["dense_active"] is False
    assert st_col["dense_warming"] is False
