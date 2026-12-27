"""
Causal Lab — Stage 3 (Phase 4C) Isolated Test Suite:
1. Private HF Dataset Snapshot Sync (`hf_sync.py`): integrity_check, Freshness Guard
   (immutable scorecard protection), Shrink Guard, atomic swap + sidecar cleanup, and no-op in TESTING=1.
2. Self-Contained Local CPU Model Adapter (`local_models.py`): 16 GB RAM OOM margin checks
   for Space 1 & Space 2, zero external LLM APIs, deterministic FinBERT/GLiNER fallbacks.
3. Space 1 Read-Only Vault Export API (`/api/v1/vault/manifest`, `/api/v1/vault/export/{table}`)
   + strict whitelist SQL-injection blocking.
4. Dual HF Space Dockerfiles, GitHub Actions $0 cron, and Cloudflare Worker relay artifacts present.
"""

import os
import sqlite3

import pytest
from fastapi.testclient import TestClient

import config as _cfg
import db
import hf_sync
import local_models
import vault_api
from watchlist_seed import seed_watchlist


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    test_db = str(tmp_path / "test_phase4c.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", test_db)
    db.reset_init_db_cache()
    db.init_db(test_db, force=True)
    seed_watchlist(test_db)
    return test_db


def test_hf_sync_guards_integrity_and_atomic_swap(isolated_db, tmp_path):
    # 1. Verify clean SQLite .backup() snapshot passes PRAGMA integrity_check
    snap_path = str(tmp_path / "snap.db")
    hf_sync.create_clean_snapshot(isolated_db, snap_path)
    assert hf_sync.verify_sqlite_integrity(snap_path) is True

    # 2. Freshness Guard: refuses restoring snapshot that has fewer hypotheses or grades
    local_rich = {"events": 100, "hypotheses": 50, "grades": 20, "price_bars": 5000, "latest_ts": "2026-12-26T15:00:00+00:00"}
    snap_stale = {"events": 90, "hypotheses": 40, "grades": 15, "price_bars": 4000, "latest_ts": "2026-12-25T15:00:00+00:00"}
    assert hf_sync.should_refuse_restore(local_rich, snap_stale) is not None
    assert hf_sync.should_refuse_restore({"events": 0, "hypotheses": 0}, local_rich) is None

    # 3. Shrink Guard: refuses uploading empty or shrunk DB over populated remote backup
    assert hf_sync.should_refuse_upload({"events": 0, "hypotheses": 0}, local_rich) is not None
    assert hf_sync.should_refuse_upload(snap_stale, local_rich) is not None
    assert hf_sync.should_refuse_upload(local_rich, snap_stale) is None

    # 4. Atomic swap removes stale -wal / -shm sidecars
    target_db = str(tmp_path / "target_swap.db")
    with open(f"{target_db}-wal", "wb") as f:
        f.write(b"stale-wal")
    hf_sync.atomic_swap_db(snap_path, target_db)
    assert hf_sync.verify_sqlite_integrity(target_db) is True
    assert not os.path.exists(f"{target_db}-wal")

    # 5. TESTING=1 strictly skips remote HF uploads/downloads
    assert hf_sync.backup_to_hf_dataset(db_path=isolated_db)["status"] == "skipped"
    assert hf_sync.restore_from_hf_dataset(db_path=isolated_db)["status"] == "skipped"


def test_local_models_ram_budgets_and_deterministic_fallbacks():
    for role in ("collector", "analyst", "standalone"):
        rep = local_models.model_ram_budget_report(role)
        assert rep["ram_limit_gb"] == 16.0
        # Enforce >= 3.5 GB OOM safety margin on 16 GB Free HF Spaces
        assert rep["oom_margin_gb"] >= 3.5
        assert rep["target_peak_gb"] <= 12.5
        assert "FORBIDDEN" in rep["external_llm_apis"]

    pos = local_models.analyze_financial_tone("Company beats earnings expectations and wins record order contract")
    neg = local_models.analyze_financial_tone("Regulator imposes export ban and heavy fine amid guidance cut")
    assert pos["label"] == "positive"
    assert neg["label"] == "negative"

    ents = local_models.extract_zero_shot_entities("NVIDIA and Taiwan Semiconductor face new SEC and FDA compliance reviews.")
    names = [e["text"] for e in ents]
    assert any("NVIDIA" in n for n in names)

    # Batch GGUF gracefully skips when local models disabled (TESTING=1)
    batch = local_models.run_number_locked_gguf_batch([{"id": 1, "prompt": "test", "facts": [], "signals": []}])
    assert batch[0]["status"] == "skipped_deterministic_fallback"


def test_vault_export_api_whitelist_and_manifest(isolated_db):
    import app as causal_app

    with TestClient(causal_app.app) as client:
        m = client.get("/api/v1/vault/manifest")
        assert m.status_code == 200
        m_data = m.json()
        assert "companies" in m_data["exportable_tables"]
        assert m_data["ram_budget"]["ram_limit_gb"] == 16.0

        exp = client.get("/api/v1/vault/export/companies?limit=10")
        assert exp.status_code == 200
        assert exp.json()["count"] == 10

        # Strictly reject non-whitelisted / SQL-injection table names
        bad = client.get("/api/v1/vault/export/paper_hypotheses;DROP TABLE companies")
        assert bad.status_code == 400
        bad2 = client.get("/api/v1/vault/export/sqlite_master")
        assert bad2.status_code == 400


def test_dual_hf_space_deployment_artifacts_exist():
    required_files = [
        "deploy/space1_collector/Dockerfile",
        "deploy/space1_collector/requirements-nlp.txt",
        "deploy/space2_analyst/Dockerfile",
        "deploy/space2_analyst/requirements-analyst.txt",
        "deploy/cloudflare_cron_relay.js",
        "deploy/DEPLOY_DUAL_SPACES.md",
        ".github/workflows/causal_cron.yml",
    ]
    for rel in required_files:
        full = os.path.join(_cfg.BASE_DIR, rel)
        assert os.path.exists(full), f"Missing deployment artifact: {rel}"
        assert os.path.getsize(full) > 50
