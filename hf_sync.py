"""
Causal Lab — Stage 3 (Phase 4C) Resilient Private Hugging Face Dataset Snapshot Sync.

Guardrails (Zero Data Loss):
1. Remote backup dataset repo MUST be strictly private (`private=True`).
2. Verifies `PRAGMA integrity_check` before every upload and after every download.
3. Freshness Guard: NEVER overwrites a newer or richer local DB (especially never loses
   locked `paper_hypotheses` or `hypothesis_grades`) with an older remote snapshot.
4. Shrink Guard: NEVER overwrites a populated remote snapshot with an empty or shrunk local DB.
5. Atomic swap cleans stale `-wal`, `-shm`, and `-journal` sidecars cleanly.
6. No-ops gracefully when `HF_TOKEN` or repo env var is unset, or when `TESTING=1`.
"""

import os
import shutil
import sqlite3
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import config as _cfg

SNAPSHOT_FILES = ("causal_lab.db", "causal_lab_prev.db")


def _hf_cfg(role: str = "standalone") -> Tuple[str, str]:
    token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or "").strip()
    if role == "analyst":
        repo_id = (
            os.getenv("CAUSAL_HF_SCORECARD_REPO")
            or os.getenv("CAUSAL_HF_VAULT_REPO")
            or ""
        ).strip()
    else:
        repo_id = (os.getenv("CAUSAL_HF_VAULT_REPO") or "").strip()
    return token, repo_id


def verify_sqlite_integrity(path: str) -> bool:
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    conn = None
    try:
        conn = sqlite3.connect(path, timeout=5.0)
        res = conn.execute("PRAGMA integrity_check;").fetchone()
        return bool(res and str(res[0]).lower() == "ok")
    except Exception:
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def db_freshness_snapshot(path: str) -> Dict[str, Any]:
    """Reads row counts and newest timestamps via strictly read-only SQLite URI."""
    out: Dict[str, Any] = {
        "events": 0,
        "signals": 0,
        "filings": 0,
        "insiders": 0,
        "price_bars": 0,
        "dossiers": 0,
        "llm_verified_dossiers": 0,
        "hypotheses": 0,
        "grades": 0,
        "proof_days": 0,
        "latest_ts": "",
    }
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return out
    conn = None
    try:
        conn = sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True, timeout=5.0)
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for key, tbl in (
            ("events", "event_clusters"),
            ("signals", "raw_signals"),
            ("filings", "corporate_filings"),
            ("insiders", "insider_transactions"),
            ("price_bars", "market_prices_daily"),
            ("dossiers", "causal_dossiers"),
            ("hypotheses", "paper_hypotheses"),
            ("grades", "hypothesis_grades"),
            ("proof_days", "daily_accuracy_proof_ledger"),
        ):
            if tbl in tables:
                out[key] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0] or 0)

        if "causal_dossiers" in tables:
            out["llm_verified_dossiers"] = int(
                conn.execute(
                    "SELECT COUNT(*) FROM causal_dossiers WHERE synthesis_mode = 'llm_verified'"
                ).fetchone()[0]
                or 0
            )

        cands: List[str] = []
        for tbl, col in (
            ("event_clusters", "updated_at"),
            ("raw_signals", "first_seen_at"),
            ("paper_hypotheses", "locked_at"),
            ("hypothesis_grades", "graded_at"),
        ):
            if tbl in tables:
                ts = str(conn.execute(f"SELECT COALESCE(MAX({col}), '') FROM {tbl}").fetchone()[0] or "")
                if ts:
                    cands.append(ts)
        out["latest_ts"] = max(cands) if cands else ""
    except Exception:
        pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return out


def _has_data(meta: Dict[str, Any]) -> bool:
    return any(
        int(meta.get(k, 0)) > 0
        for k in ("events", "signals", "filings", "price_bars", "dossiers", "hypotheses")
    )


def should_refuse_restore(local_meta: Dict[str, Any], snap_meta: Dict[str, Any]) -> Optional[str]:
    """Freshness guard: returns a refusal reason if restoring `snap_meta` would lose local data."""
    if not _has_data(local_meta):
        return None
    # Immutable Scorecard & Proof Ledger protection: NEVER drop locked hypotheses, grades, proof days, or LLM dossiers
    if int(local_meta.get("hypotheses", 0)) > int(snap_meta.get("hypotheses", 0)):
        return (
            f"Refusing restore: local DB has {local_meta['hypotheses']} paper hypotheses "
            f"vs snapshot {snap_meta['hypotheses']}."
        )
    if int(local_meta.get("grades", 0)) > int(snap_meta.get("grades", 0)):
        return (
            f"Refusing restore: local DB has {local_meta['grades']} forward grades "
            f"vs snapshot {snap_meta['grades']}."
        )
    if int(local_meta.get("proof_days", 0)) > int(snap_meta.get("proof_days", 0)):
        return (
            f"Refusing restore: local DB has {local_meta['proof_days']} sealed proof days "
            f"vs snapshot {snap_meta['proof_days']}."
        )
    if int(local_meta.get("llm_verified_dossiers", 0)) > int(snap_meta.get("llm_verified_dossiers", 0)):
        return (
            f"Refusing restore: local DB has {local_meta['llm_verified_dossiers']} LLM-verified dossiers "
            f"vs snapshot {snap_meta['llm_verified_dossiers']}."
        )
    # If remote snapshot has MORE Qwen LLM-verified dossiers and didn't lose hypotheses/grades/proofs, allow restore!
    if int(snap_meta.get("llm_verified_dossiers", 0)) > int(local_meta.get("llm_verified_dossiers", 0)):
        return None
    if int(local_meta.get("events", 0)) > int(snap_meta.get("events", 0)) and int(local_meta.get("price_bars", 0)) >= int(snap_meta.get("price_bars", 0)):
        return (
            f"Refusing restore: local DB has more events ({local_meta['events']} vs {snap_meta['events']})."
        )
    if local_meta.get("latest_ts") and snap_meta.get("latest_ts") and local_meta["latest_ts"] > snap_meta["latest_ts"]:
        return (
            f"Refusing restore: local DB is newer ({local_meta['latest_ts']} > {snap_meta['latest_ts']})."
        )
    return None


def should_refuse_upload(local_meta: Dict[str, Any], remote_meta: Dict[str, Any]) -> Optional[str]:
    """Shrink guard: refuses overwriting a populated remote snapshot with an empty or shrunk local DB."""
    if not _has_data(local_meta):
        return "Refusing upload: local DB is empty."
    if not _has_data(remote_meta):
        return None
    if int(local_meta.get("hypotheses", 0)) < int(remote_meta.get("hypotheses", 0)):
        return (
            f"Refusing upload (shrink guard): local hypotheses ({local_meta['hypotheses']}) "
            f"< remote ({remote_meta['hypotheses']})."
        )
    if int(local_meta.get("proof_days", 0)) < int(remote_meta.get("proof_days", 0)):
        return (
            f"Refusing upload (shrink guard): local proof_days ({local_meta['proof_days']}) "
            f"< remote ({remote_meta['proof_days']})."
        )
    if int(local_meta.get("llm_verified_dossiers", 0)) < int(remote_meta.get("llm_verified_dossiers", 0)):
        return (
            f"Refusing upload (shrink guard): local llm_verified_dossiers ({local_meta['llm_verified_dossiers']}) "
            f"< remote ({remote_meta['llm_verified_dossiers']})."
        )
    if int(local_meta.get("events", 0)) < int(remote_meta.get("events", 0) * 0.7):
        return (
            f"Refusing upload (shrink guard): local events ({local_meta['events']}) "
            f"shrunk >30% vs remote ({remote_meta['events']})."
        )
    return None


def create_clean_snapshot(db_path: str, dest_path: str) -> str:
    """Uses SQLite `.backup()` to produce a consistent WAL-checkpointed snapshot verified with integrity_check."""
    src_path = _cfg.get_db_path(db_path)
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Source DB not found: {src_path}")
    src = sqlite3.connect(src_path, timeout=15.0)
    dst = sqlite3.connect(dest_path)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    if not verify_sqlite_integrity(dest_path):
        raise RuntimeError(f"Snapshot failed PRAGMA integrity_check: {dest_path}")
    return dest_path


def atomic_swap_db(snapshot_path: str, target_db_path: str) -> None:
    """Atomically replaces target SQLite DB and cleans stale WAL/SHM/journal sidecars."""
    if not verify_sqlite_integrity(snapshot_path):
        raise RuntimeError("Refusing atomic swap: candidate snapshot failed PRAGMA integrity_check.")
    parent = os.path.dirname(os.path.abspath(target_db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_dest = f"{target_db_path}.swap.tmp"
    shutil.copy2(snapshot_path, tmp_dest)
    try:
        os.chmod(tmp_dest, 0o644)
    except OSError:
        pass
    os.replace(tmp_dest, target_db_path)
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = f"{target_db_path}{suffix}"
        if os.path.exists(sidecar):
            try:
                os.remove(sidecar)
            except OSError:
                pass


def backup_to_hf_dataset(*, db_path: str = "", role: str = "standalone") -> Dict[str, Any]:
    """Uploads an integrity-checked SQLite backup to a strictly private HF Dataset repo."""
    if _cfg.is_testing_mode():
        return {"status": "skipped", "reason": "testing_mode"}
    token, repo_id = _hf_cfg(role)
    if not token or not repo_id:
        return {"status": "skipped", "reason": "hf_not_configured"}

    try:
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore[import-not-found]
    except ImportError:
        return {"status": "skipped", "reason": "huggingface_hub_not_installed"}

    target = _cfg.get_db_path(db_path)
    local_meta = db_freshness_snapshot(target)
    if not _has_data(local_meta):
        return {"status": "refused", "reason": "local_db_empty"}

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)

    # Check remote snapshot for shrink guard
    remote_meta: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            prev_dl = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename="causal_lab.db",
                token=token,
                local_dir=tmpdir,
            )
            remote_meta = db_freshness_snapshot(prev_dl)
        except Exception:
            remote_meta = {}

        refuse = should_refuse_upload(local_meta, remote_meta)
        if refuse:
            return {"status": "refused", "reason": refuse}

        snap_file = os.path.join(tmpdir, "causal_lab_upload.db")
        create_clean_snapshot(target, snap_file)
        api.upload_file(
            path_or_fileobj=snap_file,
            path_in_repo="causal_lab.db",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Causal Lab ({role}) snapshot: {local_meta['events']} events, {local_meta['hypotheses']} hypotheses",
        )
        # Also mirror tamper-evident daily proof archive files to private HF Dataset if present
        proof_dir = os.path.join(_cfg.DATA_DIR, "proof_ledger")
        for fname in ("ledger.jsonl", "daily_accuracy.csv"):
            fpath = os.path.join(proof_dir, fname)
            if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
                try:
                    api.upload_file(
                        path_or_fileobj=fpath,
                        path_in_repo=f"proof_ledger/{fname}",
                        repo_id=repo_id,
                        repo_type="dataset",
                        commit_message=f"Causal Lab daily accuracy proof archive ({fname})",
                    )
                except Exception:
                    pass
    return {"status": "uploaded", "repo_id": repo_id, "local_meta": local_meta}


def restore_from_hf_dataset(*, db_path: str = "", role: str = "standalone") -> Dict[str, Any]:
    """Restores private HF Dataset snapshot into local SQLite path if fresher and integrity-verified."""
    if _cfg.is_testing_mode():
        return {"status": "skipped", "reason": "testing_mode"}
    token, repo_id = _hf_cfg(role)
    if not token or not repo_id:
        return {"status": "skipped", "reason": "hf_not_configured"}

    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError:
        return {"status": "skipped", "reason": "huggingface_hub_not_installed"}

    target = _cfg.get_db_path(db_path)
    local_meta = db_freshness_snapshot(target)

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            dl_path = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename="causal_lab.db",
                token=token,
                local_dir=tmpdir,
            )
        except Exception as exc:
            return {"status": "not_found", "reason": str(exc)[:120]}

        if not verify_sqlite_integrity(dl_path):
            return {"status": "refused", "reason": "remote_snapshot_corrupt"}

        snap_meta = db_freshness_snapshot(dl_path)
        refuse = should_refuse_restore(local_meta, snap_meta)
        if refuse:
            return {"status": "refused", "reason": refuse}

        atomic_swap_db(dl_path, target)
    return {"status": "restored", "repo_id": repo_id, "restored_meta": snap_meta}


def merge_collector_vault_db(vault_db_path: str, target_db_path: str = "") -> Dict[str, Any]:
    """
    Additively merges collector-owned Tier A & Tier B tables from a verified Space 1 (`vault`)
    SQLite snapshot into Space 2's (`analyst`) SQLite database via SQLite `ATTACH DATABASE`.

    Strict Isolation Guarantees:
    - Resolves `company_id` by natural `ticker`, `event_cluster_id` by natural `slug`,
      and `filing_id` by natural `source_url` so autoincrement IDs never collide.
    - NEVER touches analyst-owned tables: `event_company_links`, `causal_dossiers`,
      `paper_hypotheses`, `hypothesis_grades`, `daily_accuracy_proof_ledger`,
      `verification_audit`, `eod_move_attributions`, `source_trust_scores`,
      `source_trust_history`, `source_discovery_proposals`, `historical_analog_base_rates`.
    """
    if not verify_sqlite_integrity(vault_db_path):
        return {"status": "refused", "reason": "vault_snapshot_corrupt"}

    target = _cfg.get_db_path(target_db_path)
    before = db_freshness_snapshot(target)

    conn = sqlite3.connect(target, timeout=30.0)
    try:
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("ATTACH DATABASE ? AS vault", (os.path.abspath(vault_db_path),))

        v_tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM vault.sqlite_master WHERE type='table'"
            ).fetchall()
        }
        m_tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM main.sqlite_master WHERE type='table'"
            ).fetchall()
        }

        def _has_both(tbl: str) -> bool:
            return tbl in v_tables and tbl in m_tables

        with conn:
            # 1. Macro series, observations & daily regimes (natural PKs)
            if _has_both("macro_series"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO main.macro_series
                    (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at)
                    SELECT series_key, provider, symbol, label, category, hub, unit, source_url, updated_at
                    FROM vault.macro_series
                    """
                )

            if _has_both("macro_observations"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO main.macro_observations
                    (series_key, obs_date, value, open_val, high_val, low_val, volume,
                     change_1d_pct, change_5d_pct, change_20d_pct, zscore_20d, fetched_at)
                    SELECT series_key, obs_date, value, open_val, high_val, low_val, volume,
                           change_1d_pct, change_5d_pct, change_20d_pct, zscore_20d, fetched_at
                    FROM vault.macro_observations
                    WHERE series_key IN (SELECT series_key FROM main.macro_series)
                    """
                )

            if _has_both("market_regimes"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO main.market_regimes
                    (regime_date, vix_close, dxy_close, t10y2y_spread, spx_vs_200d_pct,
                     nifty_vs_200d_pct, risk_regime, vol_regime, regime_tag, updated_at)
                    SELECT regime_date, vix_close, dxy_close, t10y2y_spread, spx_vs_200d_pct,
                           nifty_vs_200d_pct, risk_regime, vol_regime, regime_tag, updated_at
                    FROM vault.market_regimes
                    """
                )

            # 2. Company-linked Tier B market & financial tables (mapped via natural `ticker`)
            if _has_both("market_prices_daily") and _has_both("companies"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO main.market_prices_daily
                    (company_id, trade_date, open_val, high_val, low_val, close_val, volume,
                     return_1d_pct, return_5d_pct, excess_5d_vs_bench_pct, atr_14_pct, vol_ratio_20d,
                     fetched_at, sma_200, dist_200d_pct, pct_from_52w_high)
                    SELECT mc.id, vp.trade_date, vp.open_val, vp.high_val, vp.low_val, vp.close_val, vp.volume,
                           vp.return_1d_pct, vp.return_5d_pct, vp.excess_5d_vs_bench_pct, vp.atr_14_pct,
                           vp.vol_ratio_20d, vp.fetched_at, vp.sma_200, vp.dist_200d_pct, vp.pct_from_52w_high
                    FROM vault.market_prices_daily vp
                    JOIN vault.companies vc ON vc.id = vp.company_id
                    JOIN main.companies mc ON mc.ticker = vc.ticker
                    """
                )

            if _has_both("company_fundamentals") and _has_both("companies"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO main.company_fundamentals
                    (company_id, period_end, fiscal_period, revenue_usd, gross_profit_usd,
                     operating_income_usd, net_income_usd, capex_usd, gross_margin_pct,
                     op_margin_pct, source_authority, source_url, fetched_at)
                    SELECT mc.id, vf.period_end, vf.fiscal_period, vf.revenue_usd, vf.gross_profit_usd,
                           vf.operating_income_usd, vf.net_income_usd, vf.capex_usd, vf.gross_margin_pct,
                           vf.op_margin_pct, vf.source_authority, vf.source_url, vf.fetched_at
                    FROM vault.company_fundamentals vf
                    JOIN vault.companies vc ON vc.id = vf.company_id
                    JOIN main.companies mc ON mc.ticker = vc.ticker
                    """
                )

            if _has_both("company_macro_betas") and _has_both("companies"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO main.company_macro_betas
                    (company_id, macro_series_key, as_of_date, window_days, beta, corr_r,
                     r_squared, n_obs, theoretical_weight, alignment_status, computed_at)
                    SELECT mc.id, vb.macro_series_key, vb.as_of_date, vb.window_days, vb.beta, vb.corr_r,
                           vb.r_squared, vb.n_obs, vb.theoretical_weight, vb.alignment_status, vb.computed_at
                    FROM vault.company_macro_betas vb
                    JOIN vault.companies vc ON vc.id = vb.company_id
                    JOIN main.companies mc ON mc.ticker = vc.ticker
                    """
                )

            if _has_both("taiwan_monthly_revenue") and _has_both("companies"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO main.taiwan_monthly_revenue
                    (company_id, ym, revenue_twd_k, mom_pct, yoy_pct, ytd_yoy_pct, source_url, fetched_at)
                    SELECT mc.id, vt.ym, vt.revenue_twd_k, vt.mom_pct, vt.yoy_pct, vt.ytd_yoy_pct,
                           vt.source_url, vt.fetched_at
                    FROM vault.taiwan_monthly_revenue vt
                    JOIN vault.companies vc ON vc.id = vt.company_id
                    JOIN main.companies mc ON mc.ticker = vc.ticker
                    """
                )

            if _has_both("earnings_calendar") and _has_both("companies"):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO main.earnings_calendar
                    (company_id, earnings_date, fiscal_quarter, source_authority, confirmed, created_at)
                    SELECT mc.id, ve.earnings_date, ve.fiscal_quarter, ve.source_authority,
                           ve.confirmed, ve.created_at
                    FROM vault.earnings_calendar ve
                    JOIN vault.companies vc ON vc.id = ve.company_id
                    JOIN main.companies mc ON mc.ticker = vc.ticker
                    """
                )

            if _has_both("nse_block_deals") and _has_both("companies"):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO main.nse_block_deals
                    (company_id, deal_date, client_name, deal_type, quantity, trade_price,
                     total_value_inr_cr, source_url, created_at)
                    SELECT mc.id, vd.deal_date, vd.client_name, vd.deal_type, vd.quantity,
                           vd.trade_price, vd.total_value_inr_cr, vd.source_url, vd.created_at
                    FROM vault.nse_block_deals vd
                    JOIN vault.companies vc ON vc.id = vd.company_id
                    JOIN main.companies mc ON mc.ticker = vc.ticker
                    """
                )

            # 3. Source registry (preserve analyst manual stage changes) & newer fetch logs
            if _has_both("source_registry"):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO main.source_registry
                    (name, url, origin, tier, hub, sector, lifecycle_stage, sandbox_started_at,
                     promoted_at, archived_at, notes, created_at, updated_at)
                    SELECT name, url, origin, tier, hub, sector, lifecycle_stage, sandbox_started_at,
                           promoted_at, archived_at, notes, created_at, updated_at
                    FROM vault.source_registry
                    """
                )

            if _has_both("source_fetch_logs"):
                max_chk = str(
                    conn.execute("SELECT COALESCE(MAX(checked_at), '') FROM main.source_fetch_logs").fetchone()[0] or ""
                )
                conn.execute(
                    """
                    INSERT INTO main.source_fetch_logs
                    (source_name, status_code, items_fetched, ok, error_msg, checked_at)
                    SELECT source_name, status_code, items_fetched, ok, error_msg, checked_at
                    FROM vault.source_fetch_logs
                    WHERE checked_at > ?
                    """,
                    (max_chk,),
                )

            # 4. Event clusters (insert new slugs; update fresher existing slugs while keeping main.id intact)
            if _has_both("event_clusters"):
                conn.execute(
                    """
                    INSERT INTO main.event_clusters
                    (slug, title, summary, event_date, market_impact_score, impact_tier,
                     impact_breakdown_json, convergent_origins_count, source_origins_json,
                     countries_json, hubs_json, sectors_json, commodities_json,
                     macro_channels_json, channel_direction_json, source_count, status,
                     created_at, updated_at, novelty_score, novelty_tier)
                    SELECT v.slug, v.title, v.summary, v.event_date, v.market_impact_score, v.impact_tier,
                           v.impact_breakdown_json, v.convergent_origins_count, v.source_origins_json,
                           v.countries_json, v.hubs_json, v.sectors_json, v.commodities_json,
                           v.macro_channels_json, v.channel_direction_json, v.source_count, v.status,
                           v.created_at, v.updated_at, v.novelty_score, v.novelty_tier
                    FROM vault.event_clusters v
                    WHERE NOT EXISTS (
                        SELECT 1 FROM main.event_clusters m WHERE m.slug = v.slug
                    )
                    """
                )
                fresher_rows = conn.execute(
                    """
                    SELECT m.id AS main_id, v.summary, v.market_impact_score, v.impact_tier,
                           v.impact_breakdown_json, v.convergent_origins_count, v.source_origins_json,
                           v.countries_json, v.hubs_json, v.sectors_json, v.commodities_json,
                           v.macro_channels_json, v.channel_direction_json, v.source_count,
                           v.updated_at, v.novelty_score, v.novelty_tier
                    FROM vault.event_clusters v
                    JOIN main.event_clusters m ON m.slug = v.slug
                    WHERE v.updated_at > m.updated_at
                    """
                ).fetchall()
                for fr in fresher_rows:
                    conn.execute(
                        """
                        UPDATE main.event_clusters
                        SET summary = ?, market_impact_score = ?, impact_tier = ?,
                            impact_breakdown_json = ?, convergent_origins_count = ?,
                            source_origins_json = ?, countries_json = ?, hubs_json = ?,
                            sectors_json = ?, commodities_json = ?, macro_channels_json = ?,
                            channel_direction_json = ?, source_count = ?, updated_at = ?,
                            novelty_score = ?, novelty_tier = ?
                        WHERE id = ?
                        """,
                        (
                            fr[1], fr[2], fr[3], fr[4], fr[5], fr[6], fr[7], fr[8],
                            fr[9], fr[10], fr[11], fr[12], fr[13], fr[14], fr[15], fr[16],
                            fr[0],
                        ),
                    )

            # 5. Raw signals (mapped to main.event_clusters.id via natural `slug`)
            if _has_both("raw_signals") and _has_both("event_clusters"):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO main.raw_signals
                    (id, source_origin, source_name, source_tier, upstream_section, url,
                     external_url, title, summary, published_at, first_seen_at, title_norm,
                     content_hash, countries_json, hubs_json, sectors_json, commodities_json,
                     macro_channels_json, channel_direction_json, event_cluster_id)
                    SELECT v.id, v.source_origin, v.source_name, v.source_tier, v.upstream_section,
                           v.url, v.external_url, v.title, v.summary, v.published_at, v.first_seen_at,
                           v.title_norm, v.content_hash, v.countries_json, v.hubs_json, v.sectors_json,
                           v.commodities_json, v.macro_channels_json, v.channel_direction_json,
                           mec.id
                    FROM vault.raw_signals v
                    LEFT JOIN vault.event_clusters vec ON vec.id = v.event_cluster_id
                    LEFT JOIN main.event_clusters mec ON mec.slug = vec.slug
                    WHERE NOT EXISTS (SELECT 1 FROM main.raw_signals m WHERE m.url = v.url)
                    """
                )

            # 6. Corporate filings, enrichments & insider transactions (mapped via `ticker` & `source_url`)
            if _has_both("corporate_filings") and _has_both("companies"):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO main.corporate_filings
                    (company_id, authority, filing_type, item_codes_json, event_category,
                     title, summary, filing_date, filed_at, source_url, raw_meta_json, created_at)
                    SELECT mc.id, vf.authority, vf.filing_type, vf.item_codes_json, vf.event_category,
                           vf.title, vf.summary, vf.filing_date, vf.filed_at, vf.source_url,
                           vf.raw_meta_json, vf.created_at
                    FROM vault.corporate_filings vf
                    LEFT JOIN vault.companies vc ON vc.id = vf.company_id
                    LEFT JOIN main.companies mc ON mc.ticker = vc.ticker
                    WHERE NOT EXISTS (
                        SELECT 1 FROM main.corporate_filings mf WHERE mf.source_url = vf.source_url
                    )
                    """
                )

            if _has_both("filing_enrichments") and _has_both("corporate_filings"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO main.filing_enrichments
                    (filing_id, extracted_value_inr_cr, extracted_client, exhibit_url,
                     risk_diff_summary, added_risk_terms_json, removed_risk_terms_json, extracted_at)
                    SELECT mf.id, ve.extracted_value_inr_cr, ve.extracted_client, ve.exhibit_url,
                           ve.risk_diff_summary, ve.added_risk_terms_json,
                           ve.removed_risk_terms_json, ve.extracted_at
                    FROM vault.filing_enrichments ve
                    JOIN vault.corporate_filings vf ON vf.id = ve.filing_id
                    JOIN main.corporate_filings mf ON mf.source_url = vf.source_url
                    """
                )

            if _has_both("insider_transactions") and _has_both("companies"):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO main.insider_transactions
                    (company_id, filing_id, insider_name, insider_role, tx_date, tx_code,
                     shares, price_per_share, total_value_usd, is_cluster_signal, source_url, created_at)
                    SELECT mc.id, mf.id, vi.insider_name, vi.insider_role, vi.tx_date, vi.tx_code,
                           vi.shares, vi.price_per_share, vi.total_value_usd, vi.is_cluster_signal,
                           vi.source_url, vi.created_at
                    FROM vault.insider_transactions vi
                    JOIN vault.companies vc ON vc.id = vi.company_id
                    JOIN main.companies mc ON mc.ticker = vc.ticker
                    LEFT JOIN vault.corporate_filings vf ON vf.id = vi.filing_id
                    LEFT JOIN main.corporate_filings mf ON mf.source_url = vf.source_url
                    """
                )

            # 7. Propagate FinBERT neural tone scores & sentiment momentum from Collector vault
            if _has_both("event_clusters"):
                v_cols = {str(r[1]) for r in conn.execute("PRAGMA vault.table_info(event_clusters)").fetchall()}
                m_cols = {str(r[1]) for r in conn.execute("PRAGMA main.table_info(event_clusters)").fetchall()}
                if "finbert_label" in v_cols and "finbert_label" in m_cols:
                    conn.execute(
                        """
                        UPDATE main.event_clusters
                        SET finbert_label = (
                                SELECT v.finbert_label FROM vault.event_clusters v
                                WHERE v.slug = main.event_clusters.slug AND v.finbert_label != ''
                                LIMIT 1
                            ),
                            finbert_score = (
                                SELECT v.finbert_score FROM vault.event_clusters v
                                WHERE v.slug = main.event_clusters.slug AND v.finbert_label != ''
                                LIMIT 1
                            )
                        WHERE EXISTS (
                            SELECT 1 FROM vault.event_clusters v
                            WHERE v.slug = main.event_clusters.slug AND v.finbert_label != ''
                        )
                        """
                    )
            if _has_both("sentiment_momentum_daily"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO main.sentiment_momentum_daily
                    (entity_type, entity_key, as_of_date, tone_7d, tone_30d, tone_delta,
                     n_7d, n_30d, inflection_label, engine, computed_at)
                    SELECT entity_type, entity_key, as_of_date, tone_7d, tone_30d, tone_delta,
                           n_7d, n_30d, inflection_label, engine, computed_at
                    FROM vault.sentiment_momentum_daily
                    WHERE engine = 'ProsusAI/finbert'
                    """
                )

        conn.execute("DETACH DATABASE vault")
    finally:
        conn.close()

    after = db_freshness_snapshot(target)
    return {
        "status": "merged",
        "added_events": int(after["events"]) - int(before["events"]),
        "added_signals": int(after["signals"]) - int(before["signals"]),
        "added_filings": int(after["filings"]) - int(before["filings"]),
        "added_insiders": int(after["insiders"]) - int(before["insiders"]),
        "preserved_hypotheses": int(after["hypotheses"]),
        "preserved_llm_dossiers": int(after["llm_verified_dossiers"]),
        "preserved_proof_days": int(after["proof_days"]),
    }


def merge_collector_vault_into_analyst(*, db_path: str = "") -> Dict[str, Any]:
    """Downloads Space 1's private HF `vault` snapshot and additively merges Tier A/B data into Space 2."""
    if _cfg.is_testing_mode():
        return {"status": "skipped", "reason": "testing_mode"}
    token, vault_repo = _hf_cfg("collector")
    if not token or not vault_repo:
        return {"status": "skipped", "reason": "hf_vault_not_configured"}

    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError:
        return {"status": "skipped", "reason": "huggingface_hub_not_installed"}

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            dl_path = hf_hub_download(
                repo_id=vault_repo,
                repo_type="dataset",
                filename="causal_lab.db",
                token=token,
                local_dir=tmpdir,
            )
        except Exception as exc:
            return {"status": "not_found", "reason": str(exc)[:120]}

        res = merge_collector_vault_db(dl_path, target_db_path=db_path)
        res["vault_repo"] = vault_repo
        return res
