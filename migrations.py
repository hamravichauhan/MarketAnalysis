"""
Causal Lab — Reversible SQLite Schema Migrations with Verified Backups.

Every up()/down() takes an atomic `.backup()` snapshot verified via
`PRAGMA integrity_check` before modifying schema.
"""

import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List

import config as _cfg

MIGRATION_ID = "001_phase1_enrichment_columns"
MIGRATION_002_ID = "002_tier_b_filings_and_prices"
MIGRATION_003_ID = "003_tier_c_causal_and_scorecard"
MIGRATION_004_ID = "004_phase4a_15sectors_and_scientific_upgrades"
MIGRATION_005_ID = "005_phase4b_governance_backtracking_analogs"
MIGRATION_006_ID = "006_phase4e_daily_accuracy_proof_ledger"
MIGRATION_007_ID = "007_phase6_quant_decomposition_lead_lag_bootstrap_sentiment"
MIGRATION_008_ID = "008_phase7_daily_dummy_picks_log"
MIGRATION_009_ID = "009_phase7b_daily_dummy_basket_multi_company"
MIGRATION_010_ID = "010_phase7c_multi_horizon_and_custom_daily_tracker"


def _connect(db_path: str) -> sqlite3.Connection:
    target = _cfg.get_db_path(db_path)
    conn = sqlite3.connect(target, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=15000;")
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> List[str]:
    return [str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version      TEXT PRIMARY KEY,
            applied_at   TEXT NOT NULL,
            notes        TEXT DEFAULT ''
        );
        """
    )


def backup_before_migration(db_path: str, tag: str = "pre_migration") -> str:
    """Creates an atomic verified SQLite backup prior to schema migration."""
    target = _cfg.get_db_path(db_path)
    if not os.path.exists(target):
        raise FileNotFoundError(f"Database not found at {target}")
    parent = os.path.dirname(os.path.abspath(target))
    backup_dir = os.path.join(parent, "backups")
    os.makedirs(backup_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snap_path = os.path.join(backup_dir, f"causal_lab_{tag}_{ts}.db")

    src = sqlite3.connect(target, timeout=15.0)
    dst = sqlite3.connect(snap_path)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()

    chk = sqlite3.connect(snap_path, timeout=10.0)
    try:
        res = chk.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Pre-migration backup failed integrity_check: {snap_path}")
    finally:
        chk.close()
    return snap_path


def up(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Applies migration 001 idempotently after creating a verified backup."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="up_001") if create_backup else ""
    conn = _connect(target)
    added_cols: List[str] = []
    try:
        _ensure_migrations_table(conn)
        already = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = ? LIMIT 1",
            (MIGRATION_ID,),
        ).fetchone()

        ec_cols = _table_columns(conn, "event_clusters")
        if "analyst_notes" not in ec_cols:
            conn.execute("ALTER TABLE event_clusters ADD COLUMN analyst_notes TEXT NOT NULL DEFAULT '';")
            added_cols.append("event_clusters.analyst_notes")

        co_cols = _table_columns(conn, "companies")
        if "last_verified_at" not in co_cols:
            conn.execute("ALTER TABLE companies ADD COLUMN last_verified_at TEXT NOT NULL DEFAULT '';")
            added_cols.append("companies.last_verified_at")

        if not already:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?)",
                (
                    MIGRATION_ID,
                    datetime.now(timezone.utc).isoformat(),
                    "Added event_clusters.analyst_notes and companies.last_verified_at",
                ),
            )
        conn.commit()
    finally:
        conn.close()

    return {
        "status": "applied" if not already else "already_applied",
        "version": MIGRATION_ID,
        "backup_path": backup_path,
        "added_columns": added_cols,
    }


def down(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Reverts migration 001 cleanly while preserving all rows, FTS5, and DB integrity."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="down_001") if create_backup else ""
    conn = _connect(target)
    removed_cols: List[str] = []
    try:
        ec_cols = _table_columns(conn, "event_clusters")
        if "analyst_notes" in ec_cols:
            conn.execute("ALTER TABLE event_clusters DROP COLUMN analyst_notes;")
            removed_cols.append("event_clusters.analyst_notes")

        co_cols = _table_columns(conn, "companies")
        if "last_verified_at" in co_cols:
            conn.execute("ALTER TABLE companies DROP COLUMN last_verified_at;")
            removed_cols.append("companies.last_verified_at")

        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (MIGRATION_ID,))
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Post-down integrity check failed: {res}")
        conn.commit()
    finally:
        conn.close()

    return {
        "status": "reverted",
        "version": MIGRATION_ID,
        "backup_path": backup_path,
        "removed_columns": removed_cols,
    }


def up_002(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Records & ensures Tier B tables (corporate_filings, insider_transactions, fundamentals, OHLCV, earnings)."""
    import db as _db

    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="up_002") if create_backup else ""
    _db.init_db(target, force=True)
    conn = _connect(target)
    try:
        _ensure_migrations_table(conn)
        already = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = ? LIMIT 1",
            (MIGRATION_002_ID,),
        ).fetchone()
        if not already:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?)",
                (
                    MIGRATION_002_ID,
                    datetime.now(timezone.utc).isoformat(),
                    "Tier B tables: corporate_filings, insider_transactions, company_fundamentals, market_prices_daily, earnings_calendar",
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "applied" if not already else "already_applied",
        "version": MIGRATION_002_ID,
        "backup_path": backup_path,
    }


def down_002(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Reverts migration 002 cleanly with pre-migration backup and integrity check."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="down_002") if create_backup else ""
    conn = _connect(target)
    try:
        for tbl in (
            "insider_transactions",
            "corporate_filings",
            "company_fundamentals",
            "market_prices_daily",
            "earnings_calendar",
        ):
            conn.execute(f"DROP TABLE IF EXISTS {tbl};")
        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (MIGRATION_002_ID,))
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Post-down_002 integrity check failed: {res}")
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "reverted",
        "version": MIGRATION_002_ID,
        "backup_path": backup_path,
    }


def up_003(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Records & ensures Tier C tables (links, dossiers, immutable paper_hypotheses, grades)."""
    import db as _db

    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="up_003") if create_backup else ""
    _db.init_db(target, force=True)
    conn = _connect(target)
    try:
        _ensure_migrations_table(conn)
        already = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = ? LIMIT 1",
            (MIGRATION_003_ID,),
        ).fetchone()
        if not already:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?)",
                (
                    MIGRATION_003_ID,
                    datetime.now(timezone.utc).isoformat(),
                    "Tier C tables: event_company_links, causal_dossiers, paper_hypotheses (+immutability trigger), hypothesis_grades",
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "applied" if not already else "already_applied",
        "version": MIGRATION_003_ID,
        "backup_path": backup_path,
    }


def down_003(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Reverts migration 003 cleanly with pre-migration backup and integrity check."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="down_003") if create_backup else ""
    conn = _connect(target)
    try:
        conn.execute("DROP TRIGGER IF EXISTS paper_hypotheses_immutable_t0;")
        for tbl in ("hypothesis_grades", "paper_hypotheses", "causal_dossiers", "event_company_links"):
            conn.execute(f"DROP TABLE IF EXISTS {tbl};")
        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (MIGRATION_003_ID,))
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Post-down_003 integrity check failed: {res}")
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "reverted",
        "version": MIGRATION_003_ID,
        "backup_path": backup_path,
    }


def up_004(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Records & ensures Phase 4A tables and additive columns (regimes, empirical betas, TWSE rev, filing enrichments)."""
    import db as _db

    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="up_004") if create_backup else ""
    _db.init_db(target, force=True)
    conn = _connect(target)
    try:
        _ensure_migrations_table(conn)
        already = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = ? LIMIT 1",
            (MIGRATION_004_ID,),
        ).fetchone()
        if not already:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?)",
                (
                    MIGRATION_004_ID,
                    datetime.now(timezone.utc).isoformat(),
                    "Phase 4A: market_regimes, company_macro_betas, taiwan_monthly_revenue, filing_enrichments, nse_block_deals + novelty/confluence/latency/regime columns",
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "applied" if not already else "already_applied",
        "version": MIGRATION_004_ID,
        "backup_path": backup_path,
    }


def down_004(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Reverts Phase 4A tables cleanly with verified backup and PRAGMA integrity_check."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="down_004") if create_backup else ""
    conn = _connect(target)
    try:
        for tbl in (
            "market_regimes",
            "company_macro_betas",
            "taiwan_monthly_revenue",
            "filing_enrichments",
            "nse_block_deals",
        ):
            conn.execute(f"DROP TABLE IF EXISTS {tbl};")
        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (MIGRATION_004_ID,))
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Post-down_004 integrity check failed: {res}")
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "reverted",
        "version": MIGRATION_004_ID,
        "backup_path": backup_path,
    }


def up_005(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Records & ensures Phase 4B tables (EOD backtracking, source governance & trust, 5Y analog base rates)."""
    import db as _db

    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="up_005") if create_backup else ""
    _db.init_db(target, force=True)
    conn = _connect(target)
    try:
        _ensure_migrations_table(conn)
        already = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = ? LIMIT 1",
            (MIGRATION_005_ID,),
        ).fetchone()
        if not already:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?)",
                (
                    MIGRATION_005_ID,
                    datetime.now(timezone.utc).isoformat(),
                    "Phase 4B: eod_move_attributions, source_registry, source_fetch_logs, source_trust_scores, source_discovery_proposals, historical_analog_base_rates",
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "applied" if not already else "already_applied",
        "version": MIGRATION_005_ID,
        "backup_path": backup_path,
    }


def down_005(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Reverts Phase 4B tables cleanly with verified backup and integrity check."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="down_005") if create_backup else ""
    conn = _connect(target)
    try:
        for tbl in (
            "eod_move_attributions",
            "source_registry",
            "source_fetch_logs",
            "source_trust_scores",
            "source_discovery_proposals",
            "historical_analog_base_rates",
        ):
            conn.execute(f"DROP TABLE IF EXISTS {tbl};")
        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (MIGRATION_005_ID,))
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Post-down_005 integrity check failed: {res}")
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "reverted",
        "version": MIGRATION_005_ID,
        "backup_path": backup_path,
    }


def up_006(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Records & ensures Phase 4E tamper-evident Daily Real-Market Accuracy Proof Ledger tables."""
    import db as _db

    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="up_006") if create_backup else ""
    _db.init_db(target, force=True)
    conn = _connect(target)
    try:
        _ensure_migrations_table(conn)
        already = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = ? LIMIT 1",
            (MIGRATION_006_ID,),
        ).fetchone()
        if not already:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?)",
                (
                    MIGRATION_006_ID,
                    datetime.now(timezone.utc).isoformat(),
                    "Phase 4E: daily_accuracy_proof_ledger (+immutability triggers) & source_trust_history",
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "applied" if not already else "already_applied",
        "version": MIGRATION_006_ID,
        "backup_path": backup_path,
    }


def down_006(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Reverts Phase 4E tables & triggers cleanly with verified backup and PRAGMA integrity_check."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="down_006") if create_backup else ""
    conn = _connect(target)
    try:
        conn.execute("DROP TRIGGER IF EXISTS daily_proof_immutable_update;")
        conn.execute("DROP TRIGGER IF EXISTS daily_proof_immutable_delete;")
        conn.execute("DROP TABLE IF EXISTS daily_accuracy_proof_ledger;")
        conn.execute("DROP TABLE IF EXISTS source_trust_history;")
        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (MIGRATION_006_ID,))
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Post-down_006 integrity check failed: {res}")
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "reverted",
        "version": MIGRATION_006_ID,
        "backup_path": backup_path,
    }


def up_007(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Records & ensures Phase 6 Deep Quant & Neural Sentiment tables."""
    import db as _db

    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="up_007") if create_backup else ""
    _db.init_db(target, force=True)
    conn = _connect(target)
    try:
        _ensure_migrations_table(conn)
        already = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = ? LIMIT 1",
            (MIGRATION_007_ID,),
        ).fetchone()
        if not already:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?)",
                (
                    MIGRATION_007_ID,
                    datetime.now(timezone.utc).isoformat(),
                    "Phase 6: company_factor_models, cross_timezone_lead_lag, regime_bootstrap_stats, sentiment_momentum_daily",
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "applied" if not already else "already_applied",
        "version": MIGRATION_007_ID,
        "backup_path": backup_path,
    }


def down_007(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Reverts Phase 6 Deep Quant tables cleanly with verified backup and PRAGMA integrity_check."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="down_007") if create_backup else ""
    conn = _connect(target)
    try:
        for tbl in (
            "company_factor_models",
            "cross_timezone_lead_lag",
            "regime_bootstrap_stats",
            "sentiment_momentum_daily",
        ):
            conn.execute(f"DROP TABLE IF EXISTS {tbl};")
        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (MIGRATION_007_ID,))
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Post-down_007 integrity check failed: {res}")
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "reverted",
        "version": MIGRATION_007_ID,
        "backup_path": backup_path,
    }


def up_008(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Records & ensures Phase 7 Immutable Daily Dummy-$100 Simulation Log."""
    import db as _db

    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="up_008") if create_backup else ""
    _db.init_db(target, force=True)
    conn = _connect(target)
    try:
        _ensure_migrations_table(conn)
        already = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = ? LIMIT 1",
            (MIGRATION_008_ID,),
        ).fetchone()
        if not already:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?)",
                (
                    MIGRATION_008_ID,
                    datetime.now(timezone.utc).isoformat(),
                    "Phase 7: immutable daily_dummy_picks table + triggers for daily $100 simulation diary",
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "applied" if not already else "already_applied",
        "version": MIGRATION_008_ID,
        "backup_path": backup_path,
    }


def down_008(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Reverts Phase 7 daily_dummy_picks table cleanly with verified backup."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="down_008") if create_backup else ""
    conn = _connect(target)
    try:
        conn.execute("DROP TRIGGER IF EXISTS daily_dummy_picks_immutable_update;")
        conn.execute("DROP TRIGGER IF EXISTS daily_dummy_picks_immutable_delete;")
        conn.execute("DROP TABLE IF EXISTS daily_dummy_picks;")
        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (MIGRATION_008_ID,))
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Post-down_008 integrity check failed: {res}")
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "reverted",
        "version": MIGRATION_008_ID,
        "backup_path": backup_path,
    }


def up_009(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Records & ensures Phase 7B Multi-Company Daily Dummy Basket (Top 5 Up + Top 5 Watch Out)."""
    import db as _db

    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="up_009") if create_backup else ""
    _db.init_db(target, force=True)
    conn = _connect(target)
    try:
        _ensure_migrations_table(conn)
        already = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = ? LIMIT 1",
            (MIGRATION_009_ID,),
        ).fetchone()
        if not already:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?)",
                (
                    MIGRATION_009_ID,
                    datetime.now(timezone.utc).isoformat(),
                    "Phase 7B: immutable daily_dummy_basket table for diversified Top 5 Long + Top 5 Watch Out daily simulation",
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "applied" if not already else "already_applied",
        "version": MIGRATION_009_ID,
        "backup_path": backup_path,
    }


def down_009(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Reverts Phase 7B daily_dummy_basket table cleanly with verified backup."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="down_009") if create_backup else ""
    conn = _connect(target)
    try:
        conn.execute("DROP TRIGGER IF EXISTS daily_dummy_basket_immutable_update;")
        conn.execute("DROP TRIGGER IF EXISTS daily_dummy_basket_immutable_delete;")
        conn.execute("DROP TABLE IF EXISTS daily_dummy_basket;")
        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (MIGRATION_009_ID,))
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Post-down_009 integrity check failed: {res}")
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "reverted",
        "version": MIGRATION_009_ID,
        "backup_path": backup_path,
    }


def up_010(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Records & ensures Phase 7C Multi-Horizon (1D/5D/20D) & User-Selected Custom Daily Tracker."""
    import db as _db

    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="up_010") if create_backup else ""
    _db.init_db(target, force=True)
    conn = _connect(target)
    try:
        _ensure_migrations_table(conn)
        already = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = ? LIMIT 1",
            (MIGRATION_010_ID,),
        ).fetchone()
        if not already:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?)",
                (
                    MIGRATION_010_ID,
                    datetime.now(timezone.utc).isoformat(),
                    "Phase 7C: 5D/20D grading + counter_thesis/analog_note on daily_dummy_basket + daily_custom_watchlist + daily_custom_predictions",
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "applied" if not already else "already_applied",
        "version": MIGRATION_010_ID,
        "backup_path": backup_path,
    }


def down_010(db_path: str, create_backup: bool = True) -> Dict[str, Any]:
    """Reverts Phase 7C custom daily tracker tables cleanly with verified backup."""
    target = _cfg.get_db_path(db_path)
    backup_path = backup_before_migration(target, tag="down_010") if create_backup else ""
    conn = _connect(target)
    try:
        conn.execute("DROP TRIGGER IF EXISTS daily_custom_pred_immutable_update;")
        conn.execute("DROP TRIGGER IF EXISTS daily_custom_pred_immutable_delete;")
        conn.execute("DROP TABLE IF EXISTS daily_custom_predictions;")
        conn.execute("DROP TABLE IF EXISTS daily_custom_watchlist;")
        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (MIGRATION_010_ID,))
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"Post-down_010 integrity check failed: {res}")
        conn.commit()
    finally:
        conn.close()
    return {
        "status": "reverted",
        "version": MIGRATION_010_ID,
        "backup_path": backup_path,
    }
