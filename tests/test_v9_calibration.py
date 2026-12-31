"""
Isolated tests for V9 Calibration (`v9_calibration.py`), Triple-Barrier Path Grading,
CAH-SWC scoring, ESOP ingestion guard, Ledoit-Wolf HRP shrinkage, and variable-lag macro causality.
"""

import os
import tempfile
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

os.environ["TESTING"] = "1"

import app as app_mod  # noqa: E402
from connectors.india_filings import is_esop_trust_insider, parse_nse_pit_insiders  # noqa: E402
import db as db_mod  # noqa: E402
import security  # noqa: E402
import v8_research_engine as v9  # noqa: E402
import v9_calibration as vc  # noqa: E402
from watchlist_seed import seed_watchlist  # noqa: E402


def test_esop_trust_ingestion_guard():
    assert is_esop_trust_insider("BHARTI AIRTEL EMPLOYEES WELFARE TRUST") is True
    assert is_esop_trust_insider("Infosys ESOP Trust") is True
    assert is_esop_trust_insider("Jensen Huang") is False

    payload = {
        "data": [
            {"acqMode": "Market Purchase", "tdpTransactionType": "Buy", "acqName": "ACME EMPLOYEES WELFARE TRUST", "secAcq": "10000", "secVal": "500000", "date": "30-Dec-2026"},
            {"acqMode": "Market Purchase", "tdpTransactionType": "Buy", "acqName": "Real Director", "secAcq": "1000", "secVal": "150000", "date": "30-Dec-2026"},
        ]
    }
    parsed = parse_nse_pit_insiders(payload, company_id=1)
    assert len(parsed) == 1
    assert parsed[0]["insider_name"] == "Real Director"


def test_cah_swc_monotonicity():
    low = vc.compute_cah_swc_score(novelty_score=30, residual_zscore=0.2, fdr_transfer_entropy_bits=0.0, cusum_break_active=True, calibrated_mech_prob=0.40)
    high = vc.compute_cah_swc_score(novelty_score=95, residual_zscore=2.2, fdr_transfer_entropy_bits=0.05, cusum_break_active=False, calibrated_mech_prob=0.70)
    assert 0 <= low < high <= 100


def test_calibration_triple_barrier_and_var_lag(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test_v9c.db")
        db_mod.init_db(db_path, force=True)
        seed_watchlist(db_path=db_path)
        conn = db_mod.get_db_connection(db_path)
        now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
        now_iso = now.isoformat()
        try:
            for sk, lbl, cat in [
                ("BRENT", "Brent", "commodity"),
                ("IDX_GSPC", "SPX", "benchmark"),
                ("IDX_NSEI", "NIFTY", "benchmark"),
            ]:
                conn.execute(
                    "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES (?, 'yahoo', ?, ?, ?, 'GLOBAL', 'pts', 'https://test', ?)",
                    (sk, sk, lbl, cat, now_iso),
                )
            for i in range(130):
                dt = (now - timedelta(days=130 - i)).strftime("%Y-%m-%d")
                b = 70.0 + i * 0.2 + (2.0 if i % 2 == 0 else -1.5)
                spx = 5000.0 + i * 3.0 + (15.0 if i % 2 == 1 else -10.0)
                conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('BRENT', ?, ?, ?)", (dt, b, now_iso))
                conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('IDX_GSPC', ?, ?, ?)", (dt, spx, now_iso))
                conn.execute("INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('IDX_NSEI', ?, ?, ?)", (dt, 24000.0 + i * 10.0, now_iso))
            conn.commit()
        finally:
            conn.close()

        monkeypatch.setenv("CAUSAL_DB_PATH", db_path)
        monkeypatch.setenv("TESTING", "1")
        security.clear_mem_cache()

        vl = v9.discover_variable_lag_macro_causality(db_path=db_path)
        assert vl["tests_run"] >= 3

        client = TestClient(app_mod.app)
        assert client.get("/api/v9/calibration").status_code == 200
        assert client.get("/api/v9/triple-barrier").status_code == 200
        assert client.get("/api/v9/macro-causality").status_code == 200
        assert client.get("/lab").status_code == 200
