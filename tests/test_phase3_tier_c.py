"""
Causal Lab — Phase 3 (Tier C) Comprehensive Isolated Test Suite.

Validates:
1. 1st-Order Direct Mention + 1st-Order Official Filing + 2nd-Order Macro Channel +
   2nd-Order 1-Hop Supply-Chain + 2nd-Order Competitor Substitution matching.
2. Number-Locked 4-Step P&L Causal Dossier generation & verification audit logging.
3. Strict Zero-Lookahead T=0 Paper Locking (weekend/non-trading day -> PENDING_NEXT_CLOSE -> settles
   strictly on next trading day >= locked_at[:10], never reaches backwards).
4. Hard SQLite Immutability Trigger (refusing any UPDATE to locked T=0 prices or thesis fields).
5. Forward Out-of-Sample Auto-Grader (T+1d, T+5d, T+20d, T+60d Excess Return vs Benchmark,
   Volatility-Adjusted Alpha, Earnings Overlap flag, and Post-Mortem Signal Lab slicing).
6. All Part C HTML & JSON API routes (/dossiers, /dossiers/{id}, /scorecard, /lab).
"""

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import db
import migrations
from causal_dossier import generate_causal_dossiers
from causal_matcher import match_events_and_filings
from clusterer import cluster_unassigned_signals
from harvester import ingest_signal_records
from impact import score_all_active_events
from scorecard import (
    compute_signal_lab_metrics,
    grade_open_hypotheses,
    lock_hypotheses_from_dossiers,
    settle_pending_t0_prices,
)
from watchlist_seed import seed_watchlist


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    test_db = str(tmp_path / "test_tier_c.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", test_db)
    db.reset_init_db_cache()
    db.init_db(test_db, force=True)
    seed_watchlist(test_db)
    return test_db


def test_migration_003_up_and_down(isolated_db):
    r_up = migrations.up_003(isolated_db, create_backup=True)
    assert r_up["status"] == "applied"
    r_dn = migrations.down_003(isolated_db, create_backup=True)
    assert r_dn["status"] == "reverted"
    # Re-apply cleanly
    r_up2 = migrations.up_003(isolated_db, create_backup=False)
    assert r_up2["status"] == "applied"


def test_first_and_second_order_matcher_and_supply_chain_hops(isolated_db):
    # Inject a high-impact negative event directly hitting ASML & semiconductor export controls
    ingest_signal_records([
        {
            "source_origin": "meridian",
            "source_name": "Meridian GEO",
            "source_tier": 1,
            "url": "https://meridian-geo.ravichauhanbhai26.workers.dev/brief/asml-euv-curbs-2026",
            "title": "Netherlands and US ban ASML lithography exports to China amid tighter semiconductor export controls",
            "summary": "New export restrictions curb EUV and DUV tool shipments from ASML to Chinese fabs.",
            "published_at": "2026-12-26T09:00:00+00:00",
            "upstream_tags": ["trade", "NLD", "USA", "CHN"],
        },
        {
            "source_origin": "tier_c_wire",
            "source_name": "SemiWiki Supply Chain",
            "source_tier": 2,
            "url": "https://semiwiki.com/asml-china-lithography-ban",
            "title": "ASML lithography export ban tightens semiconductor export controls across Asia",
            "summary": "Foundries face tighter chip equipment restrictions.",
            "published_at": "2026-12-26T10:00:00+00:00",
            "default_hub": "EUROPE",
        },
    ], db_path=isolated_db)
    cluster_unassigned_signals(db_path=isolated_db)
    score_all_active_events(db_path=isolated_db)

    # Also add an official NSE Order Win filing for HAL.NS
    conn = db.get_db_connection(isolated_db)
    try:
        hal_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'HAL.NS'").fetchone()["id"])
        now = db.utc_now_iso()
        conn.execute(
            """
            INSERT INTO corporate_filings (company_id, authority, filing_type, event_category, title, summary, filing_date, filed_at, source_url, created_at)
            VALUES (?, 'NSE', 'NSE_ANN', 'ORDER_WIN', 'HAL.NS NSE Filing: Award of Order for 40 Tejas Aircraft', 'Major defense contract awarded.', '2026-12-26', ?, 'https://nseindia.com/hal-order', ?)
            """,
            (hal_id, now, now),
        )
        conn.commit()
    finally:
        conn.close()

    res = match_events_and_filings(db_path=isolated_db, min_event_impact=40)
    assert res["links_created"] >= 5
    assert res["first_order"] >= 2
    assert res["second_order"] >= 3

    conn = db.get_db_connection(isolated_db)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT l.order_type, l.match_pathway, l.inferred_direction, l.via_company_ticker, c.ticker
                FROM event_company_links l
                JOIN companies c ON c.id = l.company_id
                """
            ).fetchall()
        ]
    finally:
        conn.close()

    pathways = {(r["ticker"], r["match_pathway"]): r for r in rows}
    # 1st-order direct mention on ASML.AS (HEADWIND)
    assert ("ASML.AS", "DIRECT_MENTION") in pathways
    assert pathways[("ASML.AS", "DIRECT_MENTION")]["inferred_direction"] == "HEADWIND"
    # 2nd-order downstream customer hop from ASML.AS -> TSM
    assert ("TSM", "SUPPLY_CHAIN_DOWN") in pathways
    assert pathways[("TSM", "SUPPLY_CHAIN_DOWN")]["via_company_ticker"] == "ASML.AS"
    # 2nd-order competitor substitution hop from ASML.AS -> 8035.T (Tokyo Electron)
    assert ("8035.T", "COMPETITOR_SUB") in pathways
    assert pathways[("8035.T", "COMPETITOR_SUB")]["inferred_direction"] == "TAILWIND"
    # 1st-order official NSE filing on HAL.NS -> TAILWIND
    assert ("HAL.NS", "OFFICIAL_FILING") in pathways
    assert pathways[("HAL.NS", "OFFICIAL_FILING")]["inferred_direction"] == "TAILWIND"


def test_causal_dossier_number_lock_immutable_t0_and_forward_grader(isolated_db):
    # Create an official ORDER_WIN filing for NVDA and generate dossier + lock + grade across 65 trading days
    conn = db.get_db_connection(isolated_db)
    try:
        nvda_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()["id"])
        now = db.utc_now_iso()
        conn.execute(
            """
            INSERT INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at)
            VALUES ('IDX_NDX', 'yahoo_v8', '^NDX', 'Nasdaq 100', 'benchmark', 'US', 'pts', 'https://yahoo.com', ?)
            """,
            (now,),
        )
        # Seed historical bar strictly BEFORE today (lock_date) so initial lock MUST be PENDING_NEXT_CLOSE (zero lookahead!)
        yesterday = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%d")
        conn.execute(
            """
            INSERT INTO market_prices_daily (company_id, trade_date, close_val, return_5d_pct, excess_5d_vs_bench_pct, atr_14_pct, fetched_at)
            VALUES (?, ?, 138.0, 1.2, 0.5, 2.5, ?)
            """,
            (nvda_id, yesterday, now),
        )
        conn.execute(
            """
            INSERT INTO company_fundamentals (company_id, period_end, fiscal_period, revenue_usd, gross_margin_pct, op_margin_pct, net_income_usd, source_authority, source_url, fetched_at)
            VALUES (?, '2026-10-25', 'Q3', 115844000000.0, 74.82, 66.92, 65287000000.0, 'SEC_EDGAR_XBRL', 'https://data.sec.gov/xbrl', ?)
            """,
            (nvda_id, now),
        )
        conn.execute(
            """
            INSERT INTO corporate_filings (company_id, authority, filing_type, event_category, title, summary, filing_date, filed_at, source_url, created_at)
            VALUES (?, 'SEC_EDGAR', '8-K', 'ORDER_WIN', 'NVDA Form 8-K: Entry into Material Definitive Agreement', 'Major sovereign AI cluster supply agreement.', ?, ?, 'https://www.sec.gov/Archives/nvda-8k-test', ?)
            """,
            (nvda_id, now[:10], now, now),
        )
        conn.commit()
    finally:
        conn.close()

    match_events_and_filings(db_path=isolated_db)
    dos_res = generate_causal_dossiers(db_path=isolated_db)
    assert dos_res["dossiers_created"] == 1
    assert dos_res["number_lock_verified"] == 1

    # 1. Lock at T=0 when no bar >= today exists -> MUST be PENDING_NEXT_CLOSE (zero lookahead!)
    lock_res = lock_hypotheses_from_dossiers(db_path=isolated_db)
    assert lock_res["pending_next_close"] == 1
    assert lock_res["locked_immediate"] == 0

    # 2. Now simulate 62 future trading days arriving (>= today), where NVDA rises +15% while NDX rises +3%
    conn = db.get_db_connection(isolated_db)
    try:
        base_d = datetime.now(timezone.utc).date()
        now = db.utc_now_iso()
        for i in range(62):
            d_str = (base_d + timedelta(days=i)).isoformat()
            nvda_px = round(140.0 * (1.0 + 0.0025 * i), 4)
            ndx_px = round(20000.0 * (1.0 + 0.0005 * i), 4)
            conn.execute(
                """
                INSERT OR REPLACE INTO market_prices_daily (company_id, trade_date, close_val, return_5d_pct, excess_5d_vs_bench_pct, atr_14_pct, fetched_at)
                VALUES (?, ?, ?, 1.0, 0.5, 2.0, ?)
                """,
                (nvda_id, d_str, nvda_px, now),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO macro_observations (series_key, obs_date, value, fetched_at)
                VALUES ('IDX_NDX', ?, ?, ?)
                """,
                (d_str, ndx_px, now),
            )
        conn.commit()
    finally:
        conn.close()

    # 3. Settle pending T=0 -> permanently LOCKED at day 0 (140.0 vs 20000.0)
    settled = settle_pending_t0_prices(db_path=isolated_db)
    assert settled == 1

    # 4. Verify HARD IMMUTABILITY TRIGGER blocks tampering with locked T=0 price or direction
    conn = db.get_db_connection(isolated_db)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE T=0 VIOLATION"):
            conn.execute("UPDATE paper_hypotheses SET stock_price_t0 = 99.0")
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE T=0 VIOLATION"):
            conn.execute("UPDATE paper_hypotheses SET direction = 'HEADWIND'")
    finally:
        conn.close()

    # 5. Grade all 4 forward horizons (T+1d, T+5d, T+20d, T+60d)
    g_res = grade_open_hypotheses(db_path=isolated_db)
    assert g_res["grades_written"] == 4
    assert g_res["hypotheses_completed"] == 1

    lab = compute_signal_lab_metrics(db_path=isolated_db)
    assert lab["summary"]["total_grades"] == 4
    assert lab["by_source"][0]["label"] == "SEC_EDGAR"
    assert lab["by_source"][0]["hit_rate_pct"] == 100.0
    assert lab["by_source"][0]["low_sample"] is True  # N=4 < 20 flagged cleanly
    assert lab["by_hub"][0]["label"] == "US"
    assert len(lab["by_horizon"]) == 4

    # 6. Verify all Part C HTML & JSON API routes render 200 OK
    import app as causal_app

    with TestClient(causal_app.app) as client:
        for path in ("/dossiers", "/dossiers/1", "/scorecard", "/lab", "/api/v1/dossiers", "/api/v1/scorecard", "/api/v1/lab"):
            resp = client.get(path)
            assert resp.status_code == 200, f"Route failed: {path}"
        assert "100.0%" in client.get("/lab").text
        assert client.get("/api/v1/lab").json()["summary"]["total_grades"] == 4
