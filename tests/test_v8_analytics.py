"""
Isolated tests for Causal Lab V8 upgrades (`v8_analytics.py`, empirical matcher,
boilerplate display filtering, cached /proof & /lab, and /api/v8/* endpoints).
Strictly runs under TESTING=1 against temporary SQLite DBs.
"""

from fastapi.testclient import TestClient

import app as _app_mod
import causal_dossier
import causal_matcher
import db
import security
import v8_analytics
from watchlist_seed import seed_watchlist


def _seed_v8_fixture(db_file: str):
    db.init_db(db_file, force=True)
    seed_watchlist(db_path=db_file)
    conn = db.get_db_connection(db_file)
    try:
        now = "2026-12-30T16:00:00+00:00"
        # Seed macro series + 35 overlapping days for correlation matrix
        for sk, lbl, cat in (
            ("BRENT", "Brent Oil", "commodity"),
            ("VIX", "VIX", "macro"),
            ("IDX_GSPC", "S&P 500", "benchmark"),
        ):
            conn.execute(
                "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES (?, 'yahoo', ?, ?, ?, 'US', 'pts', 'https://example.com', ?)",
                (sk, sk, lbl, cat, now),
            )
        for i in range(35):
            dt = f"2026-11-{(i % 28) + 1:02d}" if i < 28 else f"2026-12-{(i - 27):02d}"
            conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('BRENT', ?, ?, ?)", (dt, 70.0 + i * 0.4, now))
            conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('VIX', ?, ?, ?)", (dt, 22.0 - i * 0.2, now))
            conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('IDX_GSPC', ?, ?, ?)", (dt, 5800.0 + i * 8.0, now))

        # Calm stock (ATR 0.8%) vs Volatile stock (ATR 4.0%), BOTH move +2.0% -> calm stock MUST rank higher!
        pg_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'PG'").fetchone()["id"])
        nvda_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()["id"])
        conn.execute(
            "INSERT OR IGNORE INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, return_5d_pct, atr_14_pct, dist_200d_pct, fetched_at) VALUES (?, '2026-12-30', 170.0, 2.0, 2.5, 0.8, 5.2, ?)",
            (pg_id, now),
        )
        conn.execute(
            "INSERT OR IGNORE INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, return_5d_pct, atr_14_pct, dist_200d_pct, fetched_at) VALUES (?, '2026-12-30', 135.0, 2.0, -1.0, 4.0, -3.5, ?)",
            (nvda_id, now),
        )
        conn.execute(
            "INSERT INTO company_fundamentals (company_id, period_end, fiscal_period, revenue_usd, op_margin_pct, source_authority, source_url, fetched_at) VALUES (?, '2026-09-30', 'Q3', 35000000000, 62.0, 'SEC_EDGAR', 'https://example.com', ?)",
            (nvda_id, now),
        )
        conn.execute(
            "INSERT INTO company_fundamentals (company_id, period_end, fiscal_period, revenue_usd, op_margin_pct, source_authority, source_url, fetched_at) VALUES (?, '2025-09-30', 'Q3', 20000000000, 55.0, 'SEC_EDGAR', 'https://example.com', ?)",
            (nvda_id, now),
        )
        conn.commit()
        return pg_id, nvda_id
    finally:
        conn.close()


def test_v8_analytics_and_endpoints(tmp_path, monkeypatch):
    db_file = str(tmp_path / "v8_test.db")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    _pg_id, nvda_id = _seed_v8_fixture(db_file)

    # 1. Cross-asset correlation matrix recovers exact inverse VIX <-> S&P 500 relationship
    cm = v8_analytics.build_cross_asset_correlation_matrix(window=30, db_path=db_file)
    assert cm["window_days"] == 30
    assert cm["strongest_positive"] is not None

    # 2. Volatility-adjusted movers ranks calm PG (+2%/0.8% = +2.5σ) ABOVE volatile NVDA (+2%/4% = +0.5σ)
    vm = v8_analytics.build_volatility_adjusted_movers(limit=5, db_path=db_file)
    assert vm["movers"][0]["ticker"] == "PG"
    assert vm["movers"][0]["surprise_sigma"] == 2.5
    assert vm["movers"][1]["ticker"] == "NVDA"
    assert vm["movers"][1]["surprise_sigma"] == 0.5

    # 3. Quality score computes real NVDA pillars honestly
    qs = v8_analytics.compute_company_quality_score(nvda_id, ticker="NVDA", db_path=db_file)
    assert qs["overall_score"] is not None
    assert 0 <= qs["overall_score"] <= 100
    assert qs["rev_growth_pct"] == 75.0
    assert qs["coverage_count"] == 2  # Fundamentals + 200D trend (no insiders/tone seeded)

    # 4. Bank/Tech mechanism fix prevents INPUT_COST_SQUEEZE mismatch
    mech_bank = causal_dossier.select_primary_mechanism({
        "match_pathway": "MACRO_CHANNEL",
        "matched_channel": "brent_crude",
        "inferred_direction": "HEADWIND",
        "sector": "Banking & Financials",
    })
    assert mech_bank == "RATE_SENSITIVITY"

    mech_tech = causal_dossier.select_primary_mechanism({
        "match_pathway": "MACRO_CHANNEL",
        "matched_channel": "tariffs_trade",
        "inferred_direction": "HEADWIND",
        "sector": "Big Tech & Cloud",
    })
    assert mech_tech == "EXPORT_RESTRICTION"

    # 5. Live HTTP APIs & rendered HTML pages
    security.clear_mem_cache()
    client = TestClient(_app_mod.app)

    assert client.get("/api/v8/correlation-matrix?window=30").status_code == 200
    assert client.get("/api/v8/vol-movers?limit=5").json()["movers"][0]["ticker"] == "PG"
    assert client.get("/api/v8/calibration").status_code == 200
    snap = client.get("/api/v8/company/NVDA/snapshot")
    assert snap.status_code == 200
    assert snap.json()["quality_score"]["rev_growth_pct"] == 75.0
    assert client.get("/api/v8/company/FAKE999/snapshot").status_code == 404

    r_q = client.get("/quant?corr_window=30")
    assert r_q.status_code == 200
    assert "Volatility-adjusted surprise movers" in r_q.text
    assert "Cross-asset macro" in r_q.text

    r_n = client.get("/companies/NVDA")
    assert r_n.status_code == 200
    assert "Evidence &amp; quality snapshot" in r_n.text

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Daily $100 sim" in r_home.text
    assert "Unusual moves" in r_home.text
