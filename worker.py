"""
Causal Lab — Full Staged Tier A++ -> Tier B -> Tier C Ingestion & Hypothesis Testing Worker.

Usage:
  python worker.py --once                # Full Tier A++ -> Tier B -> Tier C cycle
  python worker.py --once --tier-a-only  # Tier A++ only
  python worker.py --once --tier-b-only  # Tier B only (SEC EDGAR + NSE + OHLCV)
  python worker.py --once --tier-c-only  # Tier C only (Wires + Causal Engine + T=0 Scorecard)
"""

import argparse
import json
import time
from typing import Any, Dict

from backtracker import run_eod_backtracking
from causal_dossier import generate_causal_dossiers
from causal_matcher import match_events_and_filings
from clusterer import cluster_unassigned_signals
from connectors.empirical_betas import compute_all_empirical_betas
from connectors.india_filings import ingest_india_and_regulatory_filings
from connectors.macro_feeds import compute_daily_market_regime, ingest_all_macro_series
from connectors.market_prices import ingest_all_company_prices
from connectors.sec_edgar import enrich_sec_filing_risk_diffs, ingest_sec_edgar_for_watchlist
from connectors.taiwan_revenue import ingest_taiwan_monthly_revenue
from connectors.tier_c_wires import harvest_tier_c_wires
from db import init_db, utc_now_iso
from harvester import harvest_all_sources
from hf_sync import backup_to_hf_dataset, merge_collector_vault_into_analyst, restore_from_hf_dataset
from historical_analogs import compute_5y_macro_shock_base_rates
from quant_engine import run_full_quant_and_sentiment_cycle
from daily_sim import run_daily_sim_cycle
from impact import score_all_active_events
from local_models import get_space_role
from proof_ledger import record_daily_accuracy_proof
from scorecard import grade_open_hypotheses, lock_hypotheses_from_dossiers, settle_pending_t0_prices
from source_governance import (
    compute_source_trust_scores,
    run_gap_and_sector_scout,
    sync_source_registry_from_config,
)
from watchlist_seed import seed_watchlist


def run_tier_a_cycle(*, db_path: str = "", include_rss: bool = True) -> Dict[str, Any]:
    """Runs one full deterministic Tier A++ refresh cycle."""
    t0 = time.monotonic()
    init_db(db_path)
    seed_res = seed_watchlist(db_path=db_path)
    macro_res = ingest_all_macro_series(db_path=db_path)
    regime_res = compute_daily_market_regime(db_path=db_path)
    harvest_res = harvest_all_sources(db_path=db_path, include_rss=include_rss)
    cluster_res = cluster_unassigned_signals(db_path=db_path)
    score_res = score_all_active_events(db_path=db_path)

    return {
        "completed_at": utc_now_iso(),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "watchlist": seed_res,
        "macro": macro_res,
        "regime": regime_res,
        "harvest": harvest_res,
        "clustering": cluster_res,
        "scoring": score_res,
    }


def run_tier_b_cycle(
    *,
    db_path: str = "",
    fetch_form4_xml: bool = True,
    fetch_xbrl: bool = True,
) -> Dict[str, Any]:
    """Runs one full deterministic Tier B refresh cycle (5Y OHLCV + 252D Betas + SEC EDGAR + India NSE + TWSE)."""
    t0 = time.monotonic()
    init_db(db_path)
    seed_watchlist(db_path=db_path)
    prices_res = ingest_all_company_prices(db_path=db_path)
    betas_res = compute_all_empirical_betas(db_path=db_path)
    sec_res = ingest_sec_edgar_for_watchlist(
        db_path=db_path,
        max_companies=35,
        fetch_form4_xml=fetch_form4_xml,
        fetch_xbrl=fetch_xbrl,
    )
    risk_diffs = enrich_sec_filing_risk_diffs(db_path=db_path, max_companies=6)
    india_res = ingest_india_and_regulatory_filings(db_path=db_path)
    twse_res = ingest_taiwan_monthly_revenue(db_path=db_path)

    return {
        "completed_at": utc_now_iso(),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "prices": prices_res,
        "empirical_betas": betas_res,
        "sec_edgar": sec_res,
        "sec_risk_diffs": risk_diffs,
        "india_and_regulators": india_res,
        "taiwan_monthly_rev": twse_res,
    }


def run_tier_c_cycle(*, db_path: str = "", include_wires: bool = True) -> Dict[str, Any]:
    """Runs one full Tier C cycle: Supply-Chain Wires -> Causal Matcher -> Dossiers -> T=0 Lock & Forward Grader."""
    t0 = time.monotonic()
    init_db(db_path)
    seed_watchlist(db_path=db_path)
    wires_res = harvest_tier_c_wires(db_path=db_path) if include_wires else {"fetched": 0}
    if include_wires and wires_res.get("ingest", {}).get("inserted", 0) > 0:
        cluster_unassigned_signals(db_path=db_path)
        score_all_active_events(db_path=db_path)

    match_res = match_events_and_filings(db_path=db_path)
    dossier_res = generate_causal_dossiers(db_path=db_path)
    lock_res = lock_hypotheses_from_dossiers(db_path=db_path)
    settled_cnt = settle_pending_t0_prices(db_path=db_path)
    grade_res = grade_open_hypotheses(db_path=db_path)

    return {
        "completed_at": utc_now_iso(),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "tier_c_wires": wires_res,
        "matching": match_res,
        "dossiers": dossier_res,
        "scorecard_lock": lock_res,
        "t0_settled": settled_cnt,
        "grading": grade_res,
    }


def run_governance_and_analogs_cycle(*, db_path: str = "", verify_scout_live: bool = False) -> Dict[str, Any]:
    """Runs Stage 2 (Phase 4B): EOD Backtracking -> 0-100 Source Trust -> Gap/Sector Scout -> 5Y Base Rates."""
    t0 = time.monotonic()
    init_db(db_path)
    reg_res = sync_source_registry_from_config(db_path=db_path)
    bt_res = run_eod_backtracking(db_path=db_path)
    trust_res = compute_source_trust_scores(db_path=db_path)
    scout_res = run_gap_and_sector_scout(db_path=db_path, verify_candidates_live=verify_scout_live)
    analog_res = compute_5y_macro_shock_base_rates(db_path=db_path)
    quant_res = run_full_quant_and_sentiment_cycle(db_path=db_path)
    daily_sim_res = run_daily_sim_cycle(db_path=db_path)
    proof_res = record_daily_accuracy_proof(db_path=db_path)

    return {
        "completed_at": utc_now_iso(),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "registry": reg_res,
        "eod_backtracking": bt_res,
        "source_trust": trust_res,
        "gap_scout": scout_res,
        "historical_5y_base_rates": analog_res,
        "quant_and_sentiment": quant_res,
        "daily_sim": daily_sim_res,
        "daily_accuracy_proof": proof_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal Lab Tier A++ / B / C Worker")
    parser.add_argument("--once", action="store_true", help="Run one refresh cycle and exit.")
    parser.add_argument("--loop", action="store_true", help="Run continuously on interval.")
    parser.add_argument("--interval-min", type=int, default=30, help="Loop interval in minutes.")
    parser.add_argument("--skip-rss", action="store_true", help="Skip external RSS feeds.")
    parser.add_argument("--tier-a-only", action="store_true", help="Run Tier A++ only.")
    parser.add_argument("--tier-b-only", action="store_true", help="Run Tier B only.")
    parser.add_argument("--tier-c-only", action="store_true", help="Run Tier C only.")
    parser.add_argument("--governance-only", action="store_true", help="Run Stage 2 EOD Backtracking, Source Trust & 5Y Analogs only.")
    parser.add_argument("--proof-only", action="store_true", help="Seal today's tamper-evident Daily Real-Market Accuracy Proof Ledger only.")
    parser.add_argument("--role", default="", help="Space role override: standalone | collector | analyst")
    parser.add_argument("--sync-hf", action="store_true", help="Backup verified SQLite snapshot to private HF Dataset after run.")
    args = parser.parse_args()

    role = (args.role or get_space_role()).strip().lower()
    single_mode = args.tier_a_only or args.tier_b_only or args.tier_c_only or args.governance_only or args.proof_only

    def _run_selected() -> Dict[str, Any]:
        out: Dict[str, Any] = {"role": role}
        if args.sync_hf:
            out["hf_restore"] = restore_from_hf_dataset(role=role)
            if role == "analyst":
                out["hf_vault_merge"] = merge_collector_vault_into_analyst()
        if not single_mode:
            if role == "collector":
                out["tier_a"] = run_tier_a_cycle(include_rss=not args.skip_rss)
                out["tier_b"] = run_tier_b_cycle()
            elif role == "analyst":
                out["tier_c"] = run_tier_c_cycle()
                out["governance_4b"] = run_governance_and_analogs_cycle()
            else:
                out["tier_a"] = run_tier_a_cycle(include_rss=not args.skip_rss)
                out["tier_b"] = run_tier_b_cycle()
                out["tier_c"] = run_tier_c_cycle()
                out["governance_4b"] = run_governance_and_analogs_cycle()
        else:
            if args.tier_a_only:
                out["tier_a"] = run_tier_a_cycle(include_rss=not args.skip_rss)
            if args.tier_b_only:
                out["tier_b"] = run_tier_b_cycle()
            if args.tier_c_only:
                out["tier_c"] = run_tier_c_cycle()
            if args.governance_only:
                out["governance_4b"] = run_governance_and_analogs_cycle()
            if args.proof_only:
                out["daily_accuracy_proof"] = record_daily_accuracy_proof()
        if args.sync_hf:
            out["hf_backup"] = backup_to_hf_dataset(role=role)
        return out

    if args.loop and not args.once:
        interval_sec = max(60, int(args.interval_min) * 60)
        while True:
            print(json.dumps(_run_selected(), indent=2), flush=True)
            time.sleep(interval_sec)
    else:
        print(json.dumps(_run_selected(), indent=2), flush=True)


if __name__ == "__main__":
    main()


