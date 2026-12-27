"""
Causal Lab — Phase 4A Upgrade #7: 60-Second Pre-Market Morning Brief (+ Optional Quiet Telegram Hook).

Surfaces ONLY high-signal, non-noisy intelligence:
1. Active Daily Market Regime (RISK_ON/RISK_OFF, HIGH_VOL/LOW_VOL, VIX, DXY, T10Y2Y)
2. Active >= 2.0σ Macro Shocks
3. Top 3 High-Novelty + Fresh + Multi-Layer Confluence Causal Dossiers
4. Upcoming / Active Earnings-Week Confounder Warnings (+/- 5 trading days)
5. Open-Market Insider Cluster Buys (Form 4 + NSE PIT)
"""

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import requests

import config as _cfg
from connectors.macro_feeds import get_latest_macro_snapshot, get_latest_market_regime
from db import get_db_connection, init_db, safe_http_request, utc_now_iso


def build_morning_brief(*, db_path: str = "") -> Dict[str, Any]:
    """Assembles the deterministic 60-second pre-market research brief."""
    init_db(db_path)
    now_iso = utc_now_iso()
    today_d = now_iso[:10]
    horizon_7d = (datetime.now(timezone.utc) + timedelta(days=7)).strftime("%Y-%m-%d")
    lookback_7d = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")

    regime = get_latest_market_regime(db_path=db_path)
    macro_snap = get_latest_macro_snapshot(db_path=db_path)
    macro_shocks = [
        m for m in macro_snap
        if m.get("zscore_20d") is not None and abs(float(m["zscore_20d"])) >= 2.0
    ]

    conn = get_db_connection(db_path)
    try:
        # Top 3 High-Novelty + Fresh + Multi-Layer Confluence Dossiers
        top_dossiers_rows = conn.execute(
            """
            SELECT d.*, c.ticker, c.name AS company_name, c.hub, c.sector,
                   l.order_type, l.match_pathway, l.match_confidence, l.source_origin,
                   COALESCE(e.novelty_score, 80) AS novelty_score,
                   COALESCE(e.novelty_tier, 'FIRST_SHOCK') AS novelty_tier
            FROM causal_dossiers d
            JOIN companies c ON c.id = d.company_id
            JOIN event_company_links l ON l.id = d.link_id
            LEFT JOIN event_clusters e ON e.id = d.event_cluster_id
            WHERE d.direction IN ('TAILWIND', 'HEADWIND')
              AND d.priced_in_status != 'ALREADY_PRICED_IN'
            ORDER BY
                d.confluence_score DESC,
                CASE WHEN d.priced_in_status = 'FRESH' THEN 1 ELSE 0 END DESC,
                COALESCE(e.novelty_score, 80) DESC,
                l.match_confidence DESC,
                d.id DESC
            LIMIT 5
            """
        ).fetchall()
        top_dossiers: List[Dict[str, Any]] = []
        seen_tickers = set()
        for r in top_dossiers_rows:
            d = dict(r)
            if d["ticker"] in seen_tickers:
                continue
            seen_tickers.add(d["ticker"])
            try:
                d["confluence_layers"] = json.loads(str(d.get("confluence_layers_json") or "[]"))
            except Exception:
                d["confluence_layers"] = []
            top_dossiers.append(d)
            if len(top_dossiers) >= 3:
                break

        # Active / Upcoming Earnings-Week Confounder Warnings (+/- 7 calendar days)
        earn_warnings = [
            dict(r)
            for r in conn.execute(
                """
                SELECT ec.earnings_date, ec.fiscal_quarter, ec.source_authority,
                       c.ticker, c.name AS company_name, c.hub
                FROM earnings_calendar ec
                JOIN companies c ON c.id = ec.company_id
                WHERE ec.earnings_date BETWEEN ? AND ?
                ORDER BY ec.earnings_date ASC, c.ticker ASC
                LIMIT 15
                """,
                (lookback_7d, horizon_7d),
            ).fetchall()
        ]

        # Open-Market Insider Cluster Buys (strictly tx_code = 'P')
        cluster_buys = [
            dict(r)
            for r in conn.execute(
                """
                SELECT i.*, c.ticker, c.name AS company_name, c.hub
                FROM insider_transactions i
                JOIN companies c ON c.id = i.company_id
                WHERE i.tx_code = 'P'
                ORDER BY i.is_cluster_signal DESC, i.tx_date DESC, i.total_value_usd DESC
                LIMIT 6
                """
            ).fetchall()
        ]
    finally:
        conn.close()

    return {
        "generated_at": now_iso,
        "date": today_d,
        "disclaimer": _cfg.DISCLAIMER_TEXT,
        "regime": regime,
        "macro_shocks": macro_shocks,
        "top_dossiers": top_dossiers,
        "earnings_warnings": earn_warnings,
        "insider_buys": cluster_buys,
    }


def format_brief_plain_text(brief: Dict[str, Any]) -> str:
    reg = brief.get("regime") or {}
    lines = [
        f"CAUSAL LAB — 60-SEC PRE-MARKET RESEARCH BRIEF ({brief.get('date')})",
        f"Regime: {reg.get('regime_tag', 'UNKNOWN')} | VIX: {reg.get('vix_close')} | DXY: {reg.get('dxy_close')}",
        "",
    ]
    shocks = brief.get("macro_shocks") or []
    lines.append(f"MACRO SHOCKS (>=2σ): {len(shocks)}")
    for s in shocks[:4]:
        lines.append(f"- {s['label']}: {s['value']:.2f} {s['unit']} ({s['change_1d_pct']:+.2f}%, {s['zscore_20d']:+.1f}σ)")

    lines.append("\nTOP 3 CONFLUENCE DOSSIERS:")
    for d in brief.get("top_dossiers") or []:
        lines.append(f"- [{d['ticker']} | {d['direction']} | Conf {d['confluence_score']}] {d['headline'][:95]}")

    lines.append(f"\nEARNINGS WINDOW WARNINGS (±5d): {len(brief.get('earnings_warnings') or [])}")
    for e in (brief.get("earnings_warnings") or [])[:5]:
        lines.append(f"- {e['ticker']} ({e['earnings_date']} · {e['source_authority']})")

    lines.append("\nResearch only — NOT financial advice.")
    return "\n".join(lines)


def send_telegram_brief_if_configured(*, db_path: str = "") -> Dict[str, Any]:
    """Optional quiet Telegram push. No-ops cleanly unless TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID are set."""
    if _cfg.is_testing_mode():
        return {"sent": False, "reason": "testing_mode"}
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        return {"sent": False, "reason": "not_configured"}
    brief = build_morning_brief(db_path=db_path)
    msg = format_brief_plain_text(brief)
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = safe_http_request(
            requests.post,
            url,
            json={"chat_id": chat_id, "text": msg[:3900], "disable_notification": True},
            timeout=10,
        )
        return {"sent": bool(resp and resp.status_code == 200), "status_code": getattr(resp, "status_code", 0)}
    except Exception as exc:
        return {"sent": False, "reason": str(exc)[:100]}
