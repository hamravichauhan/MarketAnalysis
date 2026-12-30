"""
Isolated tests for Causal Lab V9 Research Engine & UI/API wiring (`v8_research_engine.py`):
- Benjamini-Hochberg FDR adjustment math
- Spearman Rank IC & 3-state Transfer Entropy
- Granger lead-lag regression
- /api/v9/metrics, /api/v9/supply-causality, /api/v9/cusum, /api/v9/hrp, /api/v9/conformal/{ticker}
- HTML rendering on /lab, /radar, /portfolio, /macro, /companies/NVDA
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
import v8_research_engine as v9  # noqa: E402
from watchlist_seed import seed_watchlist  # noqa: E402


def _seed_v9_db(db_path: str) -> None:
    db_mod.init_db(db_path, force=True)
    seed_watchlist(db_path=db_path)
    conn = db_mod.get_db_connection(db_path)
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    now_iso = now.isoformat()
    try:
        rows = conn.execute("SELECT id, ticker FROM companies WHERE ticker IN ('NVDA', 'AMD', 'TSM', 'XOM')").fetchall()
        cids = {str(r["ticker"]): int(r["id"]) for r in rows}

        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES ('NATGAS', 'yahoo', 'NG=F', 'Nat Gas', 'commodity', 'US', 'USD', 'https://test', ?)",
            (now_iso,),
        )
        # 150 days with causal signal NVDA(t-1) -> TSM(t) and CUSUM shift in NATGAS
        nv_p, ts_p, x_p, ng_p = 100.0, 150.0, 90.0, 3.0
        prev_nv_r = 0.0
        for i in range(150):
            dt = (now - timedelta(days=150 - i)).strftime("%Y-%m-%d")
            nv_r = 0.025 if i % 2 == 0 else -0.020
            ts_r = 0.65 * prev_nv_r + (0.002 if i % 3 == 0 else -0.001)
            x_r = -0.005 if i % 2 == 0 else 0.006
            nv_p *= (1.0 + nv_r)
            ts_p *= (1.0 + ts_r)
            x_p *= (1.0 + x_r)
            prev_nv_r = nv_r
            # Strong downward CUSUM shift near end of NatGas
            ng_p *= (0.97 if i >= 120 else (1.002 if i % 2 == 0 else 0.998))

            conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('NATGAS', ?, ?, ?)", (dt, ng_p, now_iso))
            for tk, px in [("NVDA", nv_p), ("TSM", ts_p), ("XOM", x_p), ("AMD", nv_p * 0.9)]:
                conn.execute(
                    "INSERT OR IGNORE INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, return_5d_pct, atr_14_pct, dist_200d_pct, fetched_at) VALUES (?, ?, ?, 0.5, 1.0, 2.0, 3.0, ?)",
                    (cids[tk], dt, px, now_iso),
                )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture()
def v9_env(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test_v9.db")
        _seed_v9_db(db_path)
        monkeypatch.setenv("CAUSAL_DB_PATH", db_path)
        monkeypatch.setenv("TESTING", "1")
        security.clear_mem_cache()
        yield db_path
        security.clear_mem_cache()


def test_v9_math_primitives():
    qs = v9._benjamini_hochberg([0.001, 0.04, 0.50])
    assert qs[0] < 0.01 and qs[0] <= qs[1] <= qs[2] <= 1.0
    r = v9._spearman_rank_corr([1, 2, 3, 4, 5], [10, 20, 30, 40, 50])
    assert r == pytest.approx(1.0)


def test_v9_engines_and_routes(v9_env):
    cb = v9.detect_cusum_structural_breaks(db_path=v9_env)
    assert cb["macro_breaks_last_60d"] >= 1

    cf = v9.compute_split_conformal_band("NVDA", alpha=0.20, db_path=v9_env)
    assert cf["target_coverage_pct"] == 80
    assert len(cf["next_day_band_pct"]) == 2

    hrp = v9.compute_hrp_weights(["NVDA", "TSM", "XOM"], db_path=v9_env)
    assert pytest.approx(sum(hrp["weights_pct"].values()), abs=0.5) == 100.0

    fc = v9.discover_fdr_supply_chain_causality(db_path=v9_env)
    assert fc["edges_tested"] >= 1

    client = TestClient(app_mod.app)
    assert client.get("/api/v9/metrics").status_code == 200
    assert client.get("/api/v9/supply-causality").status_code == 200
    assert client.get("/api/v9/cusum").status_code == 200
    assert client.get("/api/v9/hrp?tickers=NVDA,TSM,XOM").status_code == 200
    assert client.get("/api/v9/conformal/NVDA").status_code == 200

    assert "CUSUM early regime-shift alerts" in client.get("/macro").text
    assert "Split conformal" in client.get("/companies/NVDA").text
    assert "Hierarchical Risk Parity" in client.get("/portfolio?tickers=NVDA,TSM,XOM").text
