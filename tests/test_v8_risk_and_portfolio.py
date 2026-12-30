"""
Isolated tests for Causal Lab V8 Risk Geometry, Seasonality, Portfolio Stress Lab,
Sector Relative Strength (RRG), and Markdown Research Tear-Sheet export (`v8_risk.py`).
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
import v8_risk  # noqa: E402
from watchlist_seed import seed_watchlist  # noqa: E402


def _seed_risk_db(db_path: str) -> None:
    db_mod.init_db(db_path, force=True)
    seed_watchlist(db_path=db_path)
    conn = db_mod.get_db_connection(db_path)
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    now_iso = now.isoformat()
    try:
        rows = conn.execute("SELECT id, ticker FROM companies WHERE ticker IN ('NVDA', 'TSM', 'XOM')").fetchall()
        cids = {str(r["ticker"]): int(r["id"]) for r in rows}

        for sk, lbl, cat in [("IDX_GSPC", "S&P 500", "benchmark"), ("VIX", "VIX", "macro"), ("BRENT", "Brent", "commodity")]:
            conn.execute(
                "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES (?, 'yahoo', ?, ?, ?, 'US', 'pts', 'https://test', ?)",
                (sk, sk, lbl, cat, now_iso),
            )

        # 260 trading days with realistic oscillation + deliberate drawdown
        for i in range(260):
            dt = (now - timedelta(days=260 - i)).strftime("%Y-%m-%d")
            spx = 5000.0 + i * 2.0 + (40.0 if i % 2 == 0 else -30.0)
            vix = 16.0 + (6.0 if i % 10 == 0 else -0.5)
            brent = 75.0 + (5.0 if i % 12 == 0 else -1.0)
            conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('IDX_GSPC', ?, ?, ?)", (dt, spx, now_iso))
            conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('VIX', ?, ?, ?)", (dt, vix, now_iso))
            conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('BRENT', ?, ?, ?)", (dt, brent, now_iso))

            # NVDA & TSM move together (high positive correlation!) while XOM moves inversely
            wave = 3.0 if i % 2 == 0 else -2.5
            nvda_p = 100.0 + i * 0.25 + wave
            tsm_p = 150.0 + i * 0.35 + wave * 1.4
            xom_p = 95.0 + i * 0.05 - wave * 0.8
            # Deliberate drawdown dip mid-way on NVDA
            if 100 <= i <= 115:
                nvda_p *= 0.80
            for tk, px in [("NVDA", nvda_p), ("TSM", tsm_p), ("XOM", xom_p)]:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO market_prices_daily
                    (company_id, trade_date, close_val, return_1d_pct, return_5d_pct, atr_14_pct, dist_200d_pct, fetched_at)
                    VALUES (?, ?, ?, 0.5, 1.2, 1.5, 4.0, ?)
                    """,
                    (cids[tk], dt, px, now_iso),
                )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture()
def risk_env(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test_risk.db")
        _seed_risk_db(db_path)
        monkeypatch.setenv("CAUSAL_DB_PATH", db_path)
        monkeypatch.setenv("TESTING", "1")
        security.clear_mem_cache()
        yield db_path
        security.clear_mem_cache()


def test_risk_profile_and_portfolio_stress(risk_env):
    conn = db_mod.get_db_connection(risk_env)
    nvda_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()["id"])
    conn.close()

    rk = v8_risk.compute_company_risk_profile(nvda_id, db_path=risk_env)
    assert rk["available"] is True
    assert rk["dd_5y"]["max_dd_pct"] < -15.0
    assert rk["risk_5y"]["var_95_pct"] < 0
    assert rk["risk_5y"]["cvar_95_pct"] <= rk["risk_5y"]["var_95_pct"]
    assert len(rk["seasonality"]) == 12

    pf = v8_risk.analyze_portfolio_stress(["NVDA", "TSM", "XOM"], db_path=risk_env)
    assert pf["count"] == 3
    assert pf["diversification_benefit_pct"] is not None and pf["diversification_benefit_pct"] > 0
    assert any(p["a"] == "NVDA" and p["b"] == "TSM" and p["r"] >= 0.7 for p in pf["high_corr_pairs"])
    assert len(pf["stress_tests"]) >= 4

    rrg = v8_risk.build_relative_strength_matrix(db_path=risk_env)
    assert len(rrg["sectors"]) >= 2


def test_portfolio_rrg_and_tearsheet_routes(risk_env):
    client = TestClient(app_mod.app)

    rp = client.get("/portfolio?tickers=NVDA,TSM,XOM")
    assert rp.status_code == 200
    assert "Portfolio &amp; watchlist stress lab" in rp.text
    assert "Real 5Y macro shock replay" in rp.text
    assert "Pairwise correlation" in rp.text

    assert client.get("/api/v8/portfolio-check?tickers=NVDA,TSM,XOM").json()["count"] == 3
    assert client.get("/api/v8/rrg").status_code == 200
    assert client.get("/api/v8/company/NVDA/risk").json()["available"] is True

    rm = client.get("/api/v8/company/NVDA/tearsheet.md")
    assert rm.status_code == 200
    assert "Research Tear Sheet" in rm.text
    assert "Risk Geometry" in rm.text
    assert "attachment;" in rm.headers.get("content-disposition", "")

    assert client.get("/api/v8/company/NO_SUCH_TICKER/tearsheet.md").status_code == 404

    rco = client.get("/companies/NVDA")
    assert rco.status_code == 200
    assert "Risk &amp; 5Y seasonality" in rco.text
    assert "Export Memo (.md)" in rco.text

    rr = client.get("/radar")
    assert rr.status_code == 200
    assert "Industry relative strength" in rr.text

    ex = client.get("/api/v8/executive-summary")
    assert ex.status_code == 200
    ex_j = ex.json()
    assert "breadth" in ex_j and "radar_highlights" in ex_j and "proof_chain" in ex_j
    assert ex_j["proof_chain"]["valid"] is True
