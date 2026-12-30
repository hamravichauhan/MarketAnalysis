"""
Isolated tests for V8 Macro Event-Study Simulator (`v8_events.py`), Insider Efficacy Study,
Daily Markdown Digest (`v8_digest.py`), Underwater Drawdown Chart, and Peer Snapshot.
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
import v8_digest  # noqa: E402
import v8_events  # noqa: E402
import v8_risk  # noqa: E402
from watchlist_seed import seed_watchlist  # noqa: E402


def _seed_events_db(db_path: str) -> None:
    db_mod.init_db(db_path, force=True)
    seed_watchlist(db_path=db_path)
    conn = db_mod.get_db_connection(db_path)
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    now_iso = now.isoformat()
    try:
        rows = conn.execute("SELECT id, ticker FROM companies WHERE ticker IN ('NVDA', 'AMD', 'XOM')").fetchall()
        cids = {str(r["ticker"]): int(r["id"]) for r in rows}

        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES ('BRENT', 'yahoo', 'BZ=F', 'Brent Oil', 'commodity', 'GLOBAL', 'USD', 'https://test', ?)",
            (now_iso,),
        )
        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES ('IDX_GSPC', 'yahoo', '^GSPC', 'S&P 500', 'benchmark', 'US', 'pts', 'https://test', ?)",
            (now_iso,),
        )
        # 120 daily rows with 2 clear spaced-out Brent oil spikes (>= +2 sigma)
        b_px = 70.0
        for i in range(120):
            dt = (now - timedelta(days=120 - i)).strftime("%Y-%m-%d")
            if i in (40, 75):
                b_px *= 1.12  # huge oil spike!
            else:
                b_px *= 1.001 if i % 2 == 0 else 0.999
            conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('BRENT', ?, ?, ?)", (dt, b_px, now_iso))
            conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('IDX_GSPC', ?, ?, ?)", (dt, 5000.0 + i * 3.0, now_iso))
            for tk, cid in cids.items():
                base = 100.0 + i * (0.3 if tk == "XOM" else 0.15)
                if tk == "NVDA" and 55 <= i <= 65:
                    base *= 0.85
                conn.execute(
                    "INSERT OR IGNORE INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, return_5d_pct, atr_14_pct, dist_200d_pct, fetched_at) VALUES (?, ?, ?, 0.5, 1.0, 1.5, 2.0, ?)",
                    (cid, dt, base, now_iso),
                )

        # 1 genuine buy + 1 ESOP trust row (must be skipped!)
        buy_dt = (now - timedelta(days=40)).strftime("%Y-%m-%d")
        conn.execute(
            "INSERT INTO insider_transactions (company_id, insider_name, insider_role, tx_date, tx_code, shares, is_cluster_signal, source_url, created_at) VALUES (?, 'Real Exec', 'CFO', ?, 'P', 500, 0, 'https://sec.test', ?), (?, 'EMPLOYEES WELFARE TRUST', 'Other', ?, 'P', 99000, 0, 'https://nse.test', ?)",
            (cids["NVDA"], buy_dt, now_iso, cids["AMD"], buy_dt, now_iso),
        )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture()
def ev_env(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test_ev.db")
        _seed_events_db(db_path)
        monkeypatch.setenv("CAUSAL_DB_PATH", db_path)
        monkeypatch.setenv("TESTING", "1")
        security.clear_mem_cache()
        yield db_path
        security.clear_mem_cache()


def test_event_study_insider_and_peer_snapshot(ev_env):
    es = v8_events.run_macro_event_study(series_key="BRENT", direction="UP", threshold_sigma=2.0, db_path=ev_env)
    assert es["event_count"] >= 2
    assert len(es["hubs"]) >= 1
    assert es["path_chart"]["series"]

    ins = v8_events.build_insider_efficacy_study(db_path=ev_env)
    assert ins["esop_skipped"] == 1
    assert ins["buys_20d"]["n"] == 1

    conn = db_mod.get_db_connection(ev_env)
    nvda_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()["id"])
    conn.close()
    rk = v8_risk.compute_company_risk_profile(nvda_id, db_path=ev_env)
    assert rk["underwater_chart"]["values"]
    assert min(rk["underwater_chart"]["values"]) < -5.0

    peers = v8_risk.build_peer_comparison_snapshot(nvda_id, ["AMD", "XOM"], db_path=ev_env)
    assert len(peers) == 3
    assert peers[0]["is_self"] is True


def test_event_study_digest_and_company_routes(ev_env):
    client = TestClient(app_mod.app)
    r_es = client.get("/event-study?series=BRENT&dir=UP&sigma=2.0")
    assert r_es.status_code == 200
    assert "Macro event-study simulator" in r_es.text
    assert "Stored insider-filing reality check" in r_es.text

    assert client.get("/api/v8/event-study?series=BRENT&dir=UP&sigma=2.0").json()["event_count"] >= 2
    assert client.get("/api/v8/insider-study").json()["esop_skipped"] == 1

    md = client.get("/api/v8/digest.md")
    assert md.status_code == 200
    assert "Daily Research Digest" in md.text

    r_co = client.get("/companies/NVDA")
    assert r_co.status_code == 200
    assert "underwater drawdown chart" in r_co.text
    assert "Peer snapshot" in r_co.text

    assert app_mod._fmt_spct(-0.04, 1) == "+0.0%"
    assert app_mod._fmt_spct(-0.004, 2) == "+0.00%"
    assert app_mod._fmt_spct(3.456, 2) == "+3.46%"
    assert app_mod._fmt_spct(None) == "—"

    assert client.get("/api/v8/earnings-study").status_code == 200
    assert client.get("/api/v8/macro-analogs").status_code == 200
    r_es_csv = client.get("/api/v8/event-study.csv?series=BRENT&dir=UP&sigma=2.0")
    assert r_es_csv.status_code == 200 and "group,ticker_or_hub" in r_es_csv.text
    r_pf_csv = client.get("/api/v8/portfolio-check.csv?tickers=NVDA,AMD,XOM")
    assert r_pf_csv.status_code == 200 and "type,label,metric_1" in r_pf_csv.text
    # Verify homepage page 1 never emits broken /?page=0 link
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "/?page=0" not in r_home.text
