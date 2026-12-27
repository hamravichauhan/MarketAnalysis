"""
Causal Lab — Phase 4E Tamper-Evident Daily Real-Market Accuracy Proof Ledger Test Suite.
Runs strictly under TESTING=1 with isolated temporary DBs (never touches production DB).
"""

import json
import os
import sqlite3
import pytest
from fastapi.testclient import TestClient

import app as _app_mod
from db import get_db_connection, init_db, utc_now_iso
from migrations import down_006, up_006
from proof_ledger import (
    export_daily_proof_csv,
    export_graded_predictions_csv,
    record_daily_accuracy_proof,
    verify_proof_chain,
)
from watchlist_seed import seed_watchlist


@pytest.fixture()
def proof_db(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_phase4e_proof.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    init_db(db_file)
    seed_watchlist(db_file)

    conn = get_db_connection(db_file)
    try:
        now = utc_now_iso()
        nvda_id = conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()[0]
        conn.execute(
            """
            INSERT INTO market_regimes (
                regime_date, vix_close, dxy_close, t10y2y_spread, spx_vs_200d_pct,
                risk_regime, vol_regime, regime_tag, updated_at
            ) VALUES ('2026-12-25', 14.5, 105.2, 0.35, 6.4, 'RISK_ON', 'NORMAL_VOL', 'RISK_ON|NORMAL_VOL', ?)
            """,
            (now,),
        )
        conn.execute(
            """
            INSERT INTO source_trust_scores (
                source_name, sector, as_of_date, trust_score, accuracy_pts, recall_pts,
                speed_pts, snr_pts, uptime_pts, n_forward_grades, n_pre_move_catches, recommendation, computed_at
            ) VALUES ('Meridian GEO', 'ALL', '2026-12-25', 81.0, 26.0, 20.0, 16.0, 9.0, 10.0, 12, 6, 'KEEP', ?)
            """,
            (now,),
        )
        l_cur = conn.execute(
            """
            INSERT INTO event_company_links (
                link_key, company_id, order_type, match_pathway, match_confidence,
                inferred_direction, source_origin, source_tier, created_at
            ) VALUES ('lk-proof-1', ?, '1ST_ORDER', 'direct_mention', 85, 'TAILWIND', 'meridian', 1, ?)
            """,
            (nvda_id, now),
        )
        d_cur = conn.execute(
            """
            INSERT INTO causal_dossiers (
                link_id, company_id, headline, direction, primary_mechanism,
                transmission_chain_json, priced_in_status, counter_thesis,
                invalidation_trigger, confluence_score, verification_status, created_at
            ) VALUES (?, ?, 'Semiconductor demand surge', 'TAILWIND', 'Demand Surge', '[]', 'FRESH',
                      'Capex slows', 'Capex drops', 75, 'verified', ?)
            """,
            (l_cur.lastrowid, nvda_id, now),
        )
        h_cur = conn.execute(
            """
            INSERT INTO paper_hypotheses (
                dossier_id, company_id, ticker, hub, benchmark_series_key, locked_at,
                t0_status, t0_trade_date, stock_price_t0, benchmark_price_t0, direction,
                order_type, primary_mechanism, source_origin, source_tier, confluence_score
            ) VALUES (?, ?, 'NVDA', 'US', 'IDX_GSPC', '2026-12-24T12:00:00Z', 'LOCKED',
                      '2026-12-24', 140.0, 6000.0, 'TAILWIND', '1ST_ORDER', 'Demand Surge', 'meridian', 1, 75)
            """,
            (d_cur.lastrowid, nvda_id),
        )
        conn.execute(
            """
            INSERT INTO hypothesis_grades (
                hypothesis_id, horizon_days, target_trade_date, stock_price_tn, benchmark_price_tn,
                stock_return_pct, benchmark_return_pct, excess_alpha_pct, hit_bool, graded_at
            ) VALUES (?, 5, '2026-12-25', 147.0, 6060.0, 5.0, 1.0, 4.0, 1, ?)
            """,
            (h_cur.lastrowid, now),
        )
        conn.commit()
    finally:
        conn.close()
    return db_file


def test_migration_006_up_and_down_reversible(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_mig006.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)

    r_up = up_006(db_file, create_backup=False)
    assert r_up["status"] == "applied"
    r_down = down_006(db_file, create_backup=False)
    assert r_down["status"] == "reverted"
    r_up2 = up_006(db_file, create_backup=False)
    assert r_up2["status"] == "applied"


def test_daily_proof_chain_immutability_and_tamper_evidence(proof_db, tmp_path):
    arch = str(tmp_path / "proof_archive")

    # Day 1 seal
    d1 = record_daily_accuracy_proof(proof_date="2026-12-25", db_path=proof_db, archive_dir=arch)
    assert d1["status"] == "sealed"
    assert d1["trust_history_inserted"] == 1
    assert os.path.exists(d1["jsonl_path"])
    assert os.path.exists(d1["csv_path"])
    assert os.path.exists(os.path.join(arch, "2026-12-25.json"))

    # Re-running same day is strictly idempotent (never overwrites sealed day)
    d1_again = record_daily_accuracy_proof(proof_date="2026-12-25", db_path=proof_db, archive_dir=arch)
    assert d1_again["status"] == "already_sealed"
    assert d1_again["chain_hash"] == d1["chain_hash"]

    # Day 2 chains off Day 1 hash
    d2 = record_daily_accuracy_proof(proof_date="2026-12-26", db_path=proof_db, archive_dir=arch)
    assert d2["status"] == "sealed"
    assert d2["prev_chain_hash"] == d1["chain_hash"]
    assert d2["chain_hash"] != d1["chain_hash"]

    # Chain verification passes across both days
    check = verify_proof_chain(db_path=proof_db)
    assert check["valid"] is True
    assert check["days_verified"] == 2
    assert check["latest_hash"] == d2["chain_hash"]

    # SQLite immutability triggers block UPDATE and DELETE on sealed proof rows
    conn = get_db_connection(proof_db)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE PROOF LEDGER VIOLATION"):
            conn.execute("UPDATE daily_accuracy_proof_ledger SET hit_rate_5d_pct = 99.9 WHERE proof_date = '2026-12-25'")
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE PROOF LEDGER VIOLATION"):
            conn.execute("DELETE FROM daily_accuracy_proof_ledger WHERE proof_date = '2026-12-25'")
    finally:
        conn.close()

    # Verify archive JSONL has 2 chained records and CSV exports contain real graded data
    with open(d2["jsonl_path"], "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    assert len(lines) == 2
    assert lines[1]["prev_chain_hash"] == lines[0]["chain_hash"]

    daily_csv = export_daily_proof_csv(db_path=proof_db)
    assert "2026-12-25" in daily_csv and "100.0" in daily_csv
    grades_csv = export_graded_predictions_csv(db_path=proof_db)
    assert "NVDA" in grades_csv and "4.0" in grades_csv


def test_proof_ui_and_download_routes(proof_db, tmp_path):
    record_daily_accuracy_proof(proof_date="2026-12-25", db_path=proof_db, archive_dir=str(tmp_path / "arch"))
    client = TestClient(_app_mod.app)

    r_page = client.get("/proof")
    assert r_page.status_code == 200
    assert "SHA-256 CHAIN VERIFIED" in r_page.text
    assert "2026-12-25" in r_page.text
    assert "NVDA" in r_page.text

    r_verify = client.get("/api/v1/proof/verify")
    assert r_verify.status_code == 200
    assert r_verify.json()["valid"] is True

    r_csv = client.get("/api/v1/proof/export.csv")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]
    assert "chain_hash" in r_csv.text

    r_gcsv = client.get("/api/v1/proof/grades.csv")
    assert r_gcsv.status_code == 200
    assert "excess_alpha_pct" in r_gcsv.text
