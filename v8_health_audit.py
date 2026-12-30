"""
Causal Lab V8 — Deep Data-Quality, Integrity & Security Health Audit (`v8_health_audit.py`).

Run locally:
    .venv/bin/python v8_health_audit.py
Exits 0 when all critical invariants pass, non-zero if any critical invariant fails.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from typing import Any, Dict, List

from connectors.india_filings import is_boilerplate_filing
from db import get_db_connection
from proof_ledger import verify_proof_chain


def run_audit(db_path: str = "") -> Dict[str, Any]:
    conn = get_db_connection(db_path)
    issues: List[str] = []
    warnings: List[str] = []
    try:
        integ = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if integ != "ok":
            issues.append(f"SQLite integrity_check failed: {integ}")

        trigs = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()}
        required_trigs = {
            "paper_hypotheses_immutable_t0",
            "daily_proof_immutable_update",
            "daily_proof_immutable_delete",
            "daily_dummy_basket_immutable_update",
            "daily_dummy_picks_immutable_update",
            "daily_custom_pred_immutable_update",
        }
        missing_trigs = sorted(required_trigs - trigs)
        if missing_trigs:
            issues.append(f"Missing immutable triggers: {missing_trigs}")

        # 1. Company coverage & price freshness
        n_active = int(conn.execute("SELECT COUNT(*) FROM companies WHERE active = 1").fetchone()[0])
        no_px = [
            r[0]
            for r in conn.execute(
                """
                SELECT c.ticker FROM companies c
                WHERE c.active = 1 AND NOT EXISTS (SELECT 1 FROM market_prices_daily p WHERE p.company_id = c.id)
                """
            ).fetchall()
        ]
        if no_px:
            warnings.append(f"{len(no_px)} active companies have zero price bars: {no_px[:10]}")

        max_px_dt = conn.execute("SELECT MAX(trade_date) FROM market_prices_daily").fetchone()[0]
        stale_cos = [
            r[0]
            for r in conn.execute(
                """
                SELECT c.ticker FROM companies c
                JOIN (SELECT company_id, MAX(trade_date) AS mx FROM market_prices_daily GROUP BY company_id) m
                  ON m.company_id = c.id
                WHERE c.active = 1 AND m.mx < date(?, '-7 days')
                """,
                (max_px_dt,),
            ).fetchall()
        ] if max_px_dt else []
        if stale_cos:
            warnings.append(f"{len(stale_cos)} companies stale >7d vs {max_px_dt}: {stale_cos[:10]}")

        # 2. Invalid/negative prices or NaN-like values
        bad_px = int(conn.execute("SELECT COUNT(*) FROM market_prices_daily WHERE close_val IS NULL OR close_val <= 0").fetchone()[0])
        if bad_px:
            issues.append(f"{bad_px} price bars have NULL or <= 0 close_val")

        # 3. Duplicate dossier links or boilerplate leakage
        dup_links = int(
            conn.execute(
                "SELECT COUNT(*) FROM (SELECT link_id FROM causal_dossiers GROUP BY link_id HAVING COUNT(*) > 1)"
            ).fetchone()[0]
        )
        if dup_links:
            issues.append(f"{dup_links} duplicate link_id rows in causal_dossiers")

        bp_dossiers = 0
        for (hl,) in conn.execute("SELECT headline FROM causal_dossiers").fetchall():
            if is_boilerplate_filing(str(hl or "")):
                bp_dossiers += 1
        if bp_dossiers:
            warnings.append(f"{bp_dossiers} legacy boilerplate NSE dossiers still in DB (filtered in UI display)")

        # 4. Exposure geo sums != ~100%
        bad_geo: List[str] = []
        for tk, raw in conn.execute(
            "SELECT c.ticker, e.revenue_geo_json FROM company_exposures e JOIN companies c ON c.id = e.company_id WHERE c.active = 1"
        ).fetchall():
            try:
                g = json.loads(raw or "{}")
                s = sum(float(v) for v in g.values())
                if g and not (95.0 <= s <= 105.0):
                    bad_geo.append(f"{tk}={s:.1f}%")
            except Exception:
                bad_geo.append(f"{tk}=INVALID_JSON")
        if bad_geo:
            warnings.append(f"{len(bad_geo)} companies have revenue_geo sum outside [95%,105%]: {bad_geo[:8]}")

        # 5. Insider ESOP welfare trust rows present
        esop_cnt = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM insider_transactions
                WHERE LOWER(insider_name) LIKE '%welfare trust%'
                   OR LOWER(insider_name) LIKE '%esop trust%'
                   OR LOWER(insider_name) LIKE '%employee trust%'
                """
            ).fetchone()[0]
        )
        if esop_cnt:
            warnings.append(f"{esop_cnt} ESOP/Welfare Trust insider rows stored (filtered in Radar divergence engine)")

        # 6. Macro observations coverage
        n_macro_series = int(conn.execute("SELECT COUNT(*) FROM macro_series").fetchone()[0])
        n_macro_obs = int(conn.execute("SELECT COUNT(*) FROM macro_observations").fetchone()[0])
        latest_macro_dt = conn.execute("SELECT MAX(obs_date) FROM macro_observations").fetchone()[0]

        # 7. Proof chain
        proof = verify_proof_chain(db_path=db_path)
        if not proof.get("valid"):
            issues.append(f"SHA-256 Proof Chain INVALID: {proof.get('breaks')}")

        # 8. Missing fundamentals & earnings
        n_fund_cos = int(conn.execute("SELECT COUNT(DISTINCT company_id) FROM company_fundamentals").fetchone()[0])
        n_factor_cos = int(conn.execute("SELECT COUNT(*) FROM company_factor_models").fetchone()[0])
        n_tone_cos = int(conn.execute("SELECT COUNT(*) FROM sentiment_momentum_daily WHERE entity_type='company'").fetchone()[0])

        # 9. Orphan records
        orphan_hyp = int(
            conn.execute(
                "SELECT COUNT(*) FROM paper_hypotheses h WHERE NOT EXISTS (SELECT 1 FROM companies c WHERE c.id = h.company_id)"
            ).fetchone()[0]
        )
        if orphan_hyp:
            issues.append(f"{orphan_hyp} orphan paper_hypotheses rows")

        return {
            "status": "PASS" if not issues else "FAIL",
            "critical_issues": issues,
            "warnings": warnings,
            "summary": {
                "active_companies": n_active,
                "latest_price_date": max_px_dt,
                "latest_macro_date": latest_macro_dt,
                "macro_series": n_macro_series,
                "macro_observations": n_macro_obs,
                "companies_with_fundamentals": n_fund_cos,
                "companies_with_factor_models": n_factor_cos,
                "companies_with_sentiment_tone": n_tone_cos,
                "triggers_total": len(trigs),
                "proof_days_verified": proof.get("days_verified", 0),
                "proof_valid": proof.get("valid", False),
            },
        }
    finally:
        conn.close()


if __name__ == "__main__":
    res = run_audit()
    print(f"CAUSAL LAB V8 HEALTH AUDIT: {res['status']}")
    for k, v in res["summary"].items():
        print(f"  {k:32s}: {v}")
    if res["critical_issues"]:
        print("\nCRITICAL ISSUES:")
        for i in res["critical_issues"]:
            print(f"  [FAIL] {i}")
    if res["warnings"]:
        print("\nWARNINGS:")
        for w in res["warnings"]:
            print(f"  [WARN] {w}")
    sys.exit(0 if res["status"] == "PASS" else 1)
