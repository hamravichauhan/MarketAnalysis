"""
Isolated tests for Phase 7 Daily Dummy-$100 Prediction & Outcome Diary (`daily_sim.py`).
Strictly runs under TESTING=1 against a temporary SQLite DB.
"""

import sqlite3
import pytest
from fastapi.testclient import TestClient

import app as _app_mod
import daily_sim
import db
import migrations
import security
from watchlist_seed import seed_watchlist


def _seed_sim_fixture(db_file: str):
    db.init_db(db_file, force=True)
    seed_watchlist(db_path=db_file)
    conn = db.get_db_connection(db_file)
    try:
        now = "2026-12-28T16:00:00+00:00"
        nvda_row = conn.execute("SELECT id, benchmark_series_key FROM companies WHERE ticker = 'NVDA'").fetchone()
        nvda_id = int(nvda_row["id"])
        nvda_bkey = str(nvda_row["benchmark_series_key"])
        xom_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'XOM'").fetchone()["id"])

        # Seed benchmark & stock closes (entry day: 2026-12-28)
        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES (?, 'yahoo', '^GSPC', 'US Bench', 'benchmark', 'US', 'pts', 'https://example.com', ?)",
            (nvda_bkey, now),
        )
        conn.execute(
            "INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES (?, '2026-12-28', 6000.0, ?)",
            (nvda_bkey, now),
        )
        conn.execute(
            "INSERT OR IGNORE INTO market_prices_daily (company_id, trade_date, close_val, atr_14_pct, fetched_at) VALUES (?, '2026-12-28', 100.0, 2.5, ?)",
            (nvda_id, now),
        )
        conn.execute(
            "INSERT OR IGNORE INTO market_prices_daily (company_id, trade_date, close_val, atr_14_pct, fetched_at) VALUES (?, '2026-12-28', 120.0, 2.0, ?)",
            (xom_id, now),
        )

        # Seed active FinBERT tone
        conn.execute(
            """
            INSERT OR REPLACE INTO sentiment_momentum_daily (
                entity_type, entity_key, as_of_date, tone_7d, tone_30d, tone_delta,
                n_7d, n_30d, inflection_label, engine, computed_at
            ) VALUES ('company', 'NVDA', '2026-12-28', 0.55, 0.25, 0.30, 4, 10, 'TURNING_POSITIVE', 'ProsusAI/finbert', ?)
            """,
            (now,),
        )

        # Seed links + dossiers (1 strong TAILWIND on NVDA, 1 strong HEADWIND on XOM)
        conn.execute(
            """
            INSERT INTO event_company_links (
                link_key, company_id, order_type, match_pathway, match_confidence,
                inferred_direction, source_origin, source_tier, created_at
            ) VALUES ('ds-l1', ?, '1ST_ORDER', 'DIRECT_MENTION', 92, 'TAILWIND', 'meridian', 1, ?)
            """,
            (nvda_id, now),
        )
        lid1 = conn.execute("SELECT id FROM event_company_links WHERE link_key = 'ds-l1'").fetchone()["id"]
        conn.execute(
            """
            INSERT INTO causal_dossiers (
                link_id, company_id, headline, direction, primary_mechanism,
                priced_in_status, counter_thesis, invalidation_trigger, confluence_score, created_at
            ) VALUES (?, ?, 'Major AI data-center orders lift GPU backlog', 'TAILWIND', 'DEMAND_SURGE',
                      'FRESH', 'Capex pauses', 'Orders cancelled', 72, ?)
            """,
            (lid1, nvda_id, now),
        )

        conn.execute(
            """
            INSERT INTO event_company_links (
                link_key, company_id, order_type, match_pathway, match_confidence,
                inferred_direction, source_origin, source_tier, created_at
            ) VALUES ('ds-l2', ?, '1ST_ORDER', 'DIRECT_MENTION', 88, 'HEADWIND', 'meridian', 1, ?)
            """,
            (xom_id, now),
        )
        lid2 = conn.execute("SELECT id FROM event_company_links WHERE link_key = 'ds-l2'").fetchone()["id"]
        conn.execute(
            """
            INSERT INTO causal_dossiers (
                link_id, company_id, headline, direction, primary_mechanism,
                priced_in_status, counter_thesis, invalidation_trigger, confluence_score, created_at
            ) VALUES (?, ?, 'OPEC supply hike pushes crude prices lower', 'HEADWIND', 'DEMAND_SLOWDOWN',
                      'FRESH', 'Supply disruption', 'Crude rebounds', 68, ?)
            """,
            (lid2, xom_id, now),
        )
        conn.commit()
        return nvda_id, xom_id
    finally:
        conn.close()


def test_migration_008_reversible(tmp_path):
    db_file = str(tmp_path / "mig008.db")
    db.init_db(db_file, force=True)
    assert migrations.up_008(db_file, create_backup=False)["status"] == "applied"
    assert migrations.up_008(db_file, create_backup=False)["status"] == "already_applied"
    assert migrations.down_008(db_file, create_backup=True)["status"] == "reverted"
    assert migrations.up_008(db_file, create_backup=False)["status"] == "applied"
    # Migration 009 (multi-company basket) is also fully reversible
    assert migrations.up_009(db_file, create_backup=False)["status"] == "applied"
    assert migrations.up_009(db_file, create_backup=False)["status"] == "already_applied"
    assert migrations.down_009(db_file, create_backup=True)["status"] == "reverted"
    assert migrations.up_009(db_file, create_backup=False)["status"] == "applied"


def test_daily_sim_lock_immutability_grade_and_routes(tmp_path, monkeypatch):
    db_file = str(tmp_path / "daily_sim.db")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    nvda_id, xom_id = _seed_sim_fixture(db_file)

    # 1. Lock picks for 2026-12-28 (targeting 2026-12-29)
    res1 = daily_sim.lock_daily_dummy_picks(pick_date="2026-12-28", db_path=db_file)
    assert "LONG:NVDA" in res1["created"]
    assert "WATCH_OUT:XOM" in res1["created"]

    # Idempotent rerun leaves locked rows untouched
    res2 = daily_sim.lock_daily_dummy_picks(pick_date="2026-12-28", db_path=db_file)
    assert res2["created"] == []
    assert "LONG" in res2["skipped"]

    # 2. SQLite immutability triggers block modifying locked prediction fields or deleting
    conn = db.get_db_connection(db_file)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE DAILY SIM"):
            conn.execute("UPDATE daily_dummy_picks SET ticker = 'MSFT' WHERE slot_type = 'LONG'")
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE DAILY SIM"):
            conn.execute("DELETE FROM daily_dummy_picks WHERE slot_type = 'LONG'")
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE DAILY SIM"):
            conn.execute("UPDATE daily_dummy_basket SET ticker = 'MSFT' WHERE slot_type = 'LONG'")
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE DAILY SIM"):
            conn.execute("DELETE FROM daily_dummy_basket WHERE slot_type = 'LONG'")
    finally:
        conn.close()

    # 3. Grade once real 2026-12-29 closes arrive
    conn = db.get_db_connection(db_file)
    try:
        bkey = conn.execute("SELECT benchmark_series_key FROM companies WHERE id = ?", (nvda_id,)).fetchone()["benchmark_series_key"]
        conn.execute(
            "INSERT INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES (?, '2026-12-29', 6030.0, '2026-12-29T22:00:00+00:00')",
            (bkey,),
        )
        conn.execute(
            "INSERT INTO market_prices_daily (company_id, trade_date, close_val, atr_14_pct, fetched_at) VALUES (?, '2026-12-29', 104.0, 2.5, '2026-12-29T22:00:00+00:00')",
            (nvda_id,),
        )
        conn.execute(
            "INSERT INTO market_prices_daily (company_id, trade_date, close_val, atr_14_pct, fetched_at) VALUES (?, '2026-12-29', 117.6, 2.0, '2026-12-29T22:00:00+00:00')",
            (xom_id,),
        )
        conn.commit()
    finally:
        conn.close()

    g = daily_sim.grade_pending_daily_picks(db_path=db_file)
    assert g["graded"] == 2
    assert g["still_pending"] == 0

    # Graded rows can never be altered retroactively
    conn = db.get_db_connection(db_file)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE DAILY SIM"):
            conn.execute("UPDATE daily_dummy_picks SET profit_usd = 999.0 WHERE slot_type = 'LONG'")
    finally:
        conn.close()

    # 4. Verify view math & HTTP routes
    view = daily_sim.build_daily_sim_view(db_path=db_file)
    assert view["summary"]["hits"] == 1
    assert view["summary"]["misses"] == 0
    assert view["summary"]["compounded_value_usd"] == 104.0
    assert view["summary"]["compounded_profit_usd"] == 4.0
    assert view["latest_result"]["ticker"] == "NVDA"
    assert view["latest_result"]["alpha_pct"] == 3.5  # +4.0% stock vs +0.5% S&P 500

    security.clear_mem_cache()
    client = TestClient(_app_mod.app)
    r_html = client.get("/daily-sim")
    assert r_html.status_code == 200
    assert "Daily $100 sim" in r_html.text
    assert "NVDA" in r_html.text
    assert "XOM" in r_html.text
    assert "Split evenly" in r_html.text
    assert "Filter region" in r_html.text
    assert "$104.00" in r_html.text

    r_json = client.get("/api/v1/daily-sim")
    assert r_json.status_code == 200
    assert r_json.json()["summary"]["hits"] == 1

    r_csv = client.get("/api/v1/daily-sim/export.csv")
    assert r_csv.status_code == 200
    assert "pick_date,target_date,slot_type,rank_num,ticker" in r_csv.text
    assert "NVDA" in r_csv.text


def test_daily_sim_honest_cash_when_no_strong_setup(tmp_path):
    db_file = str(tmp_path / "daily_sim_cash.db")
    db.init_db(db_file, force=True)
    seed_watchlist(db_path=db_file)
    res = daily_sim.lock_daily_dummy_picks(pick_date="2026-12-28", db_path=db_file)
    assert res["created"] == ["LONG:CASH"]
    view = daily_sim.build_daily_sim_view(db_path=db_file)
    assert view["latest_long"]["direction"] == "CASH"
    assert view["summary"]["cash_days"] == 1


def test_phase7c_custom_tracker_sector_copy_and_multi_horizon(tmp_path, monkeypatch):
    """Tests Migration 010, sector-aware copy, custom user-selected daily tracker, immutability & 5D grading."""
    db_file = str(tmp_path / "phase7c.db")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    nvda_id, _xom_id = _seed_sim_fixture(db_file)

    assert migrations.up_010(db_file, create_backup=False)["status"] == "applied"
    assert migrations.down_010(db_file, create_backup=True)["status"] == "reverted"
    assert migrations.up_010(db_file, create_backup=False)["status"] == "applied"

    # Sector-aware mechanism phrasing (banks never get manufacturing input-cost wording)
    bank_txt = daily_sim._plain_reason({
        "headline": "Rupee, bonds eye quiet end; oil in focus",
        "primary_mechanism": "INPUT_COST_SQUEEZE",
        "sector": "Banking & Financials",
    })
    assert "macro inflation, oil & rate pressure" in bank_txt

    # Add AAPL close on 2026-12-28 (no dossier -> tests quant_tone fallback!)
    conn = db.get_db_connection(db_file)
    try:
        aapl_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'AAPL'").fetchone()["id"])
        conn.execute(
            "INSERT INTO market_prices_daily (company_id, trade_date, close_val, return_5d_pct, atr_14_pct, fetched_at) VALUES (?, '2026-12-28', 220.0, 0.4, 1.5, '2026-12-28T22:00:00+00:00')",
            (aapl_id,),
        )
        conn.commit()
    finally:
        conn.close()

    security.clear_mem_cache()
    client = TestClient(_app_mod.app)
    r_add = client.post("/api/v1/daily-sim/custom-list", json={"tickers": ["NVDA", "AAPL", "FAKE999"]})
    assert r_add.status_code == 200
    body = r_add.json()
    assert "NVDA" in body["added"] and "AAPL" in body["added"]
    assert "FAKE999" in body["rejected"]

    # Insert 5 future trading sessions strictly AFTER locked entry_date (2026-12-28)
    conn = db.get_db_connection(db_file)
    try:
        for d, px in (("2026-12-31", 101.0), ("2027-01-04", 102.0), ("2027-01-05", 103.0), ("2027-01-06", 104.0), ("2027-01-07", 106.0)):
            conn.execute(
                "INSERT INTO market_prices_daily (company_id, trade_date, close_val, atr_14_pct, fetched_at) VALUES (?, ?, ?, 2.5, '2027-01-07T22:00:00+00:00')",
                (nvda_id, d, px),
            )
        conn.commit()
    finally:
        conn.close()

    # Grade custom predictions across 1D & 5D
    g = daily_sim.grade_pending_daily_picks(db_path=db_file)
    assert g["custom_graded"] >= 1
    assert g["horizons_custom"]["5d"] >= 1

    # Verify custom prediction immutability trigger
    conn = db.get_db_connection(db_file)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE DAILY SIM"):
            conn.execute("DELETE FROM daily_custom_predictions WHERE ticker = 'NVDA'")
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE DAILY SIM"):
            conn.execute("UPDATE daily_custom_predictions SET ret_5d_pct = 999.0 WHERE ticker = 'NVDA'")
    finally:
        conn.close()

    # Check page renders custom tracker + diagnostics + Copy basket
    r_page = client.get("/daily-sim")
    assert r_page.status_code == 200
    assert "My daily tracked companies" in r_page.text
    assert "Honest edge diagnostics" in r_page.text
    assert "Copy basket" in r_page.text
    assert "Details" in r_page.text

    # Remove AAPL from active tracking (keeps historical predictions intact!)
    r_del = client.post("/api/v1/daily-sim/custom-list/remove", json={"ticker": "AAPL"})
    assert r_del.status_code == 200
    assert all(w["ticker"] != "AAPL" for w in r_del.json()["watchlist"])
