"""
Causal Lab — Stage 2 (Phase 4B) Isolated Test Suite:
EOD Market Backtracking (Pre-Open vs Post-Open Causality), 0–100 Source Trust Scorer,
3-Stage Manual Source Governance (SANDBOX -> ACTIVE -> ARCHIVED), Gap Scout,
and 5-Year Historical Analog Base Rates (strictly isolated from Live Forward Scorecard).
"""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import db
import migrations
from backtracker import run_eod_backtracking
from harvester import ingest_signal_records
from historical_analogs import compute_5y_macro_shock_base_rates
from source_governance import (
    admit_source_to_sandbox,
    compute_source_trust_scores,
    run_gap_and_sector_scout,
    sync_source_registry_from_config,
    transition_source_stage,
)
from watchlist_seed import seed_watchlist


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    test_db = str(tmp_path / "test_phase4b.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", test_db)
    db.reset_init_db_cache()
    db.init_db(test_db, force=True)
    seed_watchlist(test_db)
    return test_db


def test_migration_005_reversible(isolated_db):
    r1 = migrations.up_005(isolated_db, create_backup=True)
    assert r1["status"] == "applied"
    r2 = migrations.down_005(isolated_db, create_backup=True)
    assert r2["status"] == "reverted"
    r3 = migrations.up_005(isolated_db, create_backup=False)
    assert r3["status"] == "applied"


def test_eod_backtracking_strict_pre_open_vs_post_open_causality(isolated_db):
    today = datetime.now(timezone.utc).date()
    move_day = (today - timedelta(days=1)).isoformat()

    conn = db.get_db_connection(isolated_db)
    try:
        nvda_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()["id"])
        fcx_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'FCX'").fetchone()["id"])
        lin_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'LIN'").fetchone()["id"])
        now = db.utc_now_iso()

        # NVDA moves +6% (3x ATR=2.0) -> caught PRE-OPEN (11:00Z < 14:30Z US open)
        # FCX moves -6% (3x ATR=2.0) -> only POST-OPEN explainer (18:00Z >= 14:30Z -> 0 credit!)
        # LIN moves +5% (2.5x ATR=2.0) -> ZERO signals -> UNEXPLAINED_GAP
        for cid, ret in ((nvda_id, 6.0), (fcx_id, -6.0), (lin_id, 5.0)):
            conn.execute(
                "INSERT INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, atr_14_pct, fetched_at) VALUES (?, ?, 100.0, ?, 2.0, ?)",
                (cid, move_day, ret, now),
            )
        conn.commit()
    finally:
        conn.close()

    ingest_signal_records([
        {
            "source_origin": "meridian",
            "source_name": "Meridian GEO",
            "source_tier": 1,
            "url": "https://example.com/nvda-preopen",
            "title": "NVIDIA secures sovereign Blackwell AI cluster contract",
            "summary": "Pre-market official announcement.",
            "published_at": f"{move_day}T11:00:00+00:00",  # STRICTLY BEFORE 14:30 UTC US open
        },
        {
            "source_origin": "rss_market",
            "source_name": "Late Explainer Wire",
            "source_tier": 2,
            "url": "https://example.com/fcx-postopen",
            "title": "Why Freeport-McMoRan FCX fell sharply today",
            "summary": "Post-close market wrap.",
            "published_at": f"{move_day}T18:00:00+00:00",  # AFTER 14:30 UTC -> POST_MOVE_ONLY
        },
    ], db_path=isolated_db)

    bt = run_eod_backtracking(db_path=isolated_db, lookback_days=5)
    assert bt["pre_move_caught"] == 1
    assert bt["post_move_only"] == 1
    assert bt["unexplained_gaps"] == 1

    # Gap Scout should pick up Chemicals & Materials unexplained gap (LIN)
    scout = run_gap_and_sector_scout(db_path=isolated_db, verify_candidates_live=False)
    assert scout["candidate_feed_proposals"] >= 1


def test_source_governance_lifecycle_and_trust_scores(isolated_db):
    sync_res = sync_source_registry_from_config(db_path=isolated_db)
    assert sync_res["registered_new"] >= 50

    # SSRF guard blocks private/localhost URLs from Sandbox admission
    with pytest.raises(ValueError):
        admit_source_to_sandbox("Evil Feed", "http://127.0.0.1:8080/rss", verify_live=False, db_path=isolated_db)

    # Valid external candidate admitted strictly into SANDBOX
    sb = admit_source_to_sandbox("Mining Weekly", "https://www.miningweekly.com/page/rss", sector="Metals & Mining", verify_live=False, db_path=isolated_db)
    assert sb["lifecycle_stage"] == "SANDBOX"

    # Manual human promote -> ACTIVE, then manual drop -> ARCHIVED
    act = transition_source_stage(int(sb["id"]), "ACTIVE", db_path=isolated_db)
    assert act["lifecycle_stage"] == "ACTIVE"
    arch = transition_source_stage(int(sb["id"]), "ARCHIVED", db_path=isolated_db)
    assert arch["lifecycle_stage"] == "ARCHIVED"

    trust = compute_source_trust_scores(db_path=isolated_db)
    assert trust["sources_scored"] >= 50


def test_5y_historical_analog_base_rates_isolated_from_live_scorecard(isolated_db):
    conn = db.get_db_connection(isolated_db)
    try:
        indigo_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'INDIGO.NS'").fetchone()["id"])
        now = db.utc_now_iso()
        for sk, sym, cat in (("BRENT", "BZ=F", "commodity"), ("IDX_NSEI", "^NSEI", "benchmark")):
            conn.execute(
                "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES (?, 'yahoo_v8', ?, ?, ?, 'INDIA', '', 'https://y', ?)",
                (sk, sym, sk, cat, now),
            )

        # Build 160 trading days with 4 distinct >+2.5σ Brent spikes (25 days apart),
        # where INDIGO.NS underperforms Nifty by ~-3% over the next 5 trading days each time
        base_d = datetime(2025, 1, 1, tzinfo=timezone.utc).date()
        shock_indices = {15, 45, 75, 105}
        indigo_px = 4000.0
        nifty_px = 24000.0
        for i in range(160):
            ds = (base_d + timedelta(days=i)).isoformat()
            is_shock = i in shock_indices
            z = 2.8 if is_shock else 0.2
            c1 = 4.5 if is_shock else 0.1
            conn.execute(
                "INSERT INTO macro_observations (series_key, obs_date, value, change_1d_pct, zscore_20d, fetched_at) VALUES ('BRENT', ?, ?, ?, ?, ?)",
                (ds, 75.0 + (3.0 if is_shock else 0.0), c1, z, now),
            )
            # After each Brent shock, INDIGO drops 0.7%/day for 5 days while Nifty stays flat
            in_drop = any(0 < (i - s) <= 5 for s in shock_indices)
            indigo_px *= (0.993 if in_drop else 1.001)
            nifty_px *= 1.0005
            conn.execute(
                "INSERT INTO market_prices_daily (company_id, trade_date, close_val, fetched_at) VALUES (?, ?, ?, ?)",
                (indigo_id, ds, round(indigo_px, 2), now),
            )
            conn.execute(
                "INSERT INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('IDX_NSEI', ?, ?, ?)",
                (ds, round(nifty_px, 2), now),
            )
        conn.commit()
    finally:
        conn.close()

    res = compute_5y_macro_shock_base_rates(db_path=isolated_db)
    assert res["base_rates_written"] >= 1

    conn = db.get_db_connection(isolated_db)
    try:
        br = dict(conn.execute("SELECT * FROM historical_analog_base_rates WHERE rate_key = 'SHOCK:BRENT:UP:INDIGO.NS'").fetchone())
        live_hyps = int(conn.execute("SELECT COUNT(*) FROM paper_hypotheses").fetchone()[0])
    finally:
        conn.close()

    assert br["n_events"] == 4
    assert br["avg_alpha_5d"] < -2.0
    assert br["hit_rate_5d_pct"] == 100.0
    # Strict separation: historical analogs NEVER touch Live Forward Scorecard
    assert live_hyps == 0

    import app as causal_app
    with TestClient(causal_app.app) as client:
        for path in ("/sources", "/api/v1/sources", "/api/v1/backtracking", "/api/v1/analogs/base-rates"):
            r = client.get(path)
            assert r.status_code == 200, f"FAILED {path}"
