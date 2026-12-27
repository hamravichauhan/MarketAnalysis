"""
Causal Lab — Stage 3 (Phase 4C) Space 1 Read-Only Vault Export API & Space 2 Pull Sync.

Allows Space 1 (Collector, Cleaner & Vault API) to serve clean analysis-ready JSON datasets
and allows Space 2 (Deep Causal Analysis, Historical Analog & Trust Lab) to pull fresh data
via SSRF-guarded HTTP without ever touching Space 2's immutable `paper_hypotheses`.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import requests

import config as _cfg
from db import get_db_connection, init_db, safe_http_request, utc_now_iso
from hf_sync import db_freshness_snapshot
from local_models import model_ram_budget_report

# Strictly whitelisted analytical tables & their incremental timestamp/date column
VAULT_EXPORT_TABLES: Dict[str, Tuple[str, str]] = {
    "event_clusters": ("event_date", "event_date DESC, id DESC"),
    "raw_signals": ("published_at", "published_at DESC"),
    "macro_series": ("updated_at", "series_key ASC"),
    "macro_observations": ("obs_date", "obs_date DESC"),
    "market_regimes": ("regime_date", "regime_date DESC"),
    "companies": ("updated_at", "ticker ASC"),
    "company_exposures": ("updated_at", "company_id ASC"),
    "corporate_filings": ("filing_date", "filing_date DESC, id DESC"),
    "insider_transactions": ("tx_date", "tx_date DESC, id DESC"),
    "company_fundamentals": ("period_end", "period_end DESC"),
    "market_prices_daily": ("trade_date", "trade_date DESC"),
    "company_macro_betas": ("as_of_date", "company_id ASC"),
    "taiwan_monthly_revenue": ("ym", "ym DESC"),
    "earnings_calendar": ("earnings_date", "earnings_date DESC"),
    "historical_analog_base_rates": ("computed_at", "n_events DESC"),
    "daily_accuracy_proof_ledger": ("proof_date", "proof_date DESC, id DESC"),
    "source_trust_history": ("as_of_date", "as_of_date DESC, trust_score DESC"),
}


def build_vault_manifest(*, db_path: str = "") -> Dict[str, Any]:
    target = _cfg.get_db_path(db_path)
    return {
        "service": "Causal Lab Vault API",
        "generated_at": utc_now_iso(),
        "ram_budget": model_ram_budget_report(),
        "freshness": db_freshness_snapshot(target),
        "exportable_tables": sorted(VAULT_EXPORT_TABLES.keys()),
    }


def export_vault_table(
    table_name: str,
    *,
    since: str = "",
    limit: int = 500,
    offset: int = 0,
    db_path: str = "",
) -> Dict[str, Any]:
    """Exports rows from a strictly whitelisted table cleanly (zero SQL injection)."""
    tbl = str(table_name or "").strip().lower()
    if tbl not in VAULT_EXPORT_TABLES:
        raise ValueError(f"Table '{tbl}' is not in the whitelisted Vault export list.")

    date_col, order_sql = VAULT_EXPORT_TABLES[tbl]
    lim = max(1, min(int(limit), 2000))
    off = max(0, int(offset))

    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        params: List[Any] = []
        where_sql = ""
        if since.strip():
            where_sql = f"WHERE {date_col} >= ?"
            params.append(since.strip())
        params.extend([lim, off])
        rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT * FROM {tbl} {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
                params,
            ).fetchall()
        ]
    finally:
        conn.close()

    return {
        "table": tbl,
        "since": since,
        "limit": lim,
        "offset": off,
        "count": len(rows),
        "rows": rows,
    }


def pull_events_from_space1(space1_base_url: str, *, since: str = "", db_path: str = "") -> Dict[str, int]:
    """
    Space 2 lightweight pull helper: fetches clean `event_clusters` from Space 1's Vault Export API
    via DNS-pinned SSRF-guarded HTTP and upserts locally without touching `paper_hypotheses`.
    """
    base = str(space1_base_url or "").strip().rstrip("/")
    if not base:
        return {"pulled": 0}
    url = f"{base}/api/v1/vault/export/event_clusters?limit=250" + (f"&since={since}" if since else "")
    headers = dict(_cfg.HTTP_HEADERS)
    hf_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or "").strip()
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    resp = safe_http_request(requests.get, url, headers=headers, timeout=15, max_bytes=8 * 1024 * 1024)
    if not resp or resp.status_code != 200:
        return {"pulled": 0}
    data = resp.json()
    rows = data.get("rows") or []
    if not isinstance(rows, list):
        return {"pulled": 0}

    init_db(db_path)
    conn = get_db_connection(db_path)
    upserted = 0
    try:
        for r in rows:
            if not isinstance(r, dict) or not r.get("slug"):
                continue
            conn.execute(
                """
                INSERT INTO event_clusters (
                    slug, title, summary, event_date, market_impact_score, impact_tier,
                    impact_breakdown_json, convergent_origins_count, source_origins_json,
                    countries_json, hubs_json, sectors_json, commodities_json,
                    macro_channels_json, channel_direction_json, source_count,
                    novelty_score, novelty_tier, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    market_impact_score = excluded.market_impact_score,
                    impact_tier = excluded.impact_tier,
                    source_count = excluded.source_count,
                    updated_at = excluded.updated_at
                """,
                (
                    r["slug"], r["title"], r.get("summary", ""), r["event_date"],
                    int(r.get("market_impact_score") or 0), r.get("impact_tier", "LOW"),
                    r.get("impact_breakdown_json", "{}"), int(r.get("convergent_origins_count") or 1),
                    r.get("source_origins_json", "[]"), r.get("countries_json", "[]"),
                    r.get("hubs_json", "[]"), r.get("sectors_json", "[]"),
                    r.get("commodities_json", "[]"), r.get("macro_channels_json", "[]"),
                    r.get("channel_direction_json", "{}"), int(r.get("source_count") or 1),
                    int(r.get("novelty_score") or 100), r.get("novelty_tier", "FIRST_SHOCK"),
                    r.get("status", "active"), r.get("created_at", utc_now_iso()), r.get("updated_at", utc_now_iso()),
                ),
            )
            upserted += 1
        conn.commit()
    finally:
        conn.close()
    return {"pulled": upserted}
