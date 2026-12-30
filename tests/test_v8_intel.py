"""
Isolated tests for Causal Lab V8 Institutional Intelligence (`v8_intel.py`):
- Divergence & Supply-Chain Ripple Radar (`/radar`, `/api/v8/radar`)
- ESOP / Employee Welfare Trust noise filtering
- Distinct insider (name, date) counting
- 5-Year Empirical VIX Regime Playbook (`/api/v8/playbook`, `/quant`)
"""

import os
import tempfile
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

os.environ["TESTING"] = "1"

import app as app_mod  # noqa: E402
import db as db_mod  # noqa: E402
import security  # noqa: E402
import v8_intel  # noqa: E402
from watchlist_seed import seed_watchlist  # noqa: E402


def _seed_v8_intel_db(db_path: str) -> None:
    db_mod.init_db(db_path, force=True)
    seed_watchlist(db_path=db_path)
    conn = db_mod.get_db_connection(db_path)
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    now_iso = now.isoformat()
    try:
        rows = conn.execute("SELECT id, ticker FROM companies WHERE ticker IN ('TSM', 'NVDA', 'BHARTIARTL.NS')").fetchall()
        cids = {str(r["ticker"]): int(r["id"]) for r in rows}

        # Seed 45 overlapping trading days for VIX + TSM + NVDA (enough for 20D playbook + ripples)
        conn.execute(
            """
            INSERT OR IGNORE INTO macro_series
            (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at)
            VALUES ('VIX', 'yahoo', '^VIX', 'Fear Index', 'macro', 'US', 'pts', 'https://example.test', ?)
            """,
            (now_iso,),
        )
        for i in range(110):
            dt = (now - timedelta(days=110 - i)).strftime("%Y-%m-%d")
            vix = 13.5 if i < 60 else 24.5
            if i == 109:
                vix = 14.8
            conn.execute(
                "INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('VIX', ?, ?, ?)",
                (dt, vix, now_iso),
            )
            for tk, cid in cids.items():
                base = 100.0 + i * (0.3 if tk == "TSM" else 0.2)
                r1 = 3.0 if (tk == "TSM" and i == 109) else (0.1 if i == 109 else 0.2)
                r5 = -4.5 if tk == "TSM" else 0.4
                d200 = -6.0 if tk == "TSM" else 5.0
                conn.execute(
                    """
                    INSERT OR IGNORE INTO market_prices_daily
                    (company_id, trade_date, close_val, return_1d_pct, return_5d_pct, atr_14_pct, dist_200d_pct, fetched_at)
                    VALUES (?, ?, ?, ?, ?, 1.5, ?, ?)
                    """,
                    (cid, dt, base, r1, r5, d200, now_iso),
                )

        # Genuine TSM exec buy + 2 duplicate split-lots on same day (should count as 1 distinct buy!)
        conn.execute(
            """
            INSERT INTO insider_transactions
            (company_id, insider_name, insider_role, tx_date, tx_code, shares, is_cluster_signal, source_url, created_at)
            VALUES (?, 'Real VP', 'VP', '2026-12-28', 'P', 500, 1, 'https://sec.gov/1', ?),
                   (?, 'Real VP', 'VP', '2026-12-28', 'P', 300, 1, 'https://sec.gov/2', ?)
            """,
            (cids["TSM"], now_iso, cids["TSM"], now_iso),
        )
        # ESOP Trust noise on BHARTIARTL.NS (MUST be excluded from stealth accumulation!)
        conn.execute(
            """
            INSERT INTO insider_transactions
            (company_id, insider_name, insider_role, tx_date, tx_code, shares, is_cluster_signal, source_url, created_at)
            VALUES (?, 'BHARTI AIRTEL EMPLOYEES WELFARE TRUST', 'Other', '2026-12-29', 'P', 99000, 0, 'https://nse.test/1', ?)
            """,
            (cids["BHARTIARTL.NS"], now_iso),
        )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture()
def v8i_env(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test_v8i.db")
        _seed_v8_intel_db(db_path)
        monkeypatch.setenv("CAUSAL_DB_PATH", db_path)
        monkeypatch.setenv("TESTING", "1")
        security.clear_mem_cache()
        yield db_path
        security.clear_mem_cache()


def test_radar_esop_filtering_and_supply_ripple(v8i_env):
    r = v8_intel.build_divergence_and_ripple_radar(db_path=v8i_env)
    pos_tickers = [x["ticker"] for x in r["positive_divergence"]]
    assert "TSM" in pos_tickers
    assert "BHARTIARTL.NS" not in pos_tickers
    tsm = next(x for x in r["positive_divergence"] if x["ticker"] == "TSM")
    assert tsm["insider_buys"] == 1  # Split lots deduplicated by (name, date)

    # TSM (+3.0% / 1.5% ATR = +2.0σ) -> NVDA (+0.1% / 1.5% = +0.07σ) supply-chain lag
    ripples = [(x["leader_ticker"], x["peer_ticker"]) for x in r["supply_ripples"]]
    assert ("TSM", "NVDA") in ripples


def test_regime_playbook_and_routes(v8i_env):
    pb = v8_intel.build_regime_playbook(db_path=v8i_env, horizon_days=20)
    assert pb["active_regime"] == "CALM"
    assert pb["total_samples"] > 0

    client = TestClient(app_mod.app)
    assert client.get("/api/v8/radar").status_code == 200
    assert client.get("/api/v8/playbook?hz=20").status_code == 200

    rr = client.get("/radar")
    assert rr.status_code == 200
    assert "Divergence &amp; ripple radar" in rr.text
    assert "TSM" in rr.text

    rq = client.get("/quant?hz=20")
    assert rq.status_code == 200
    assert "5-Year VIX regime playbook" in rq.text
