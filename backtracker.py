"""
Causal Lab — Stage 2 (Phase 4B) End-of-Day Market Backtracking ("Reverse Move Attribution").

Strict Timestamp Causality Rules:
1. After market close, identifies every watchlist equity moving > +/- 2.0x ATR-14 vs its hub benchmark
   and every macro instrument moving > +/- 2.0σ (20D Z-score).
2. Computes exact market session open in UTC per trading hub:
   - US: 14:30 UTC (NYSE/NASDAQ)
   - INDIA: 03:45 UTC (NSE 09:15 IST)
   - EUROPE: 08:00 UTC (LSE/Euronext/XETRA)
   - JAPAN_TW_KR: 00:00 UTC (TSE/KRX/TWSE)
   - CHINA_HK: 01:30 UTC (HKEX/SZSE)
3. Looks back 72h before session open through end of move day:
   - published_at < session_open_utc -> PRE_MOVE_CAUGHT (earns Pre-Move Causal Credit + lead_hours)
   - published_at >= session_open_utc -> POST_MOVE_ONLY (Post-Move Explainer -> 0 predictive credit!)
   - Zero pre-move signals -> UNEXPLAINED_GAP (feeds the Source Scout!)
"""

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import config as _cfg
from db import get_db_connection, init_db, utc_now_iso

HUB_SESSION_OPEN_UTC: Dict[str, str] = {
    "US": "14:30:00+00:00",
    "INDIA": "03:45:00+00:00",
    "EUROPE": "08:00:00+00:00",
    "JAPAN_TW_KR": "00:00:00+00:00",
    "CHINA_HK": "01:30:00+00:00",
    "GLOBAL": "00:00:00+00:00",
}


def session_open_iso(move_date: str, hub: str) -> str:
    hms = HUB_SESSION_OPEN_UTC.get(hub, "00:00:00+00:00")
    return f"{move_date[:10]}T{hms}"


def _parse_utc(raw: str) -> datetime:
    s = str(raw or "").strip()
    if len(s) == 10:
        s = f"{s}T12:00:00+00:00"
    elif s.endswith("Z"):
        s = f"{s[:-1]}+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _match_signals_for_move(
    signals: List[Dict[str, Any]],
    *,
    session_open_dt: datetime,
    aliases: List[str],
    strong_channels: List[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits matching signals strictly into pre-move (< session_open) vs post-move (>= session_open)."""
    window_start = session_open_dt - timedelta(hours=72)
    window_end = session_open_dt + timedelta(hours=24)

    pre_hits: List[Dict[str, Any]] = []
    post_hits: List[Dict[str, Any]] = []
    seen_pre_sources = set()
    seen_post_sources = set()

    clean_aliases = [a.strip().lower() for a in aliases if len(a.strip()) >= 3]
    strong_ch_set = set(strong_channels)

    for sig in signals:
        try:
            pub_dt = _parse_utc(str(sig["published_at"]))
        except Exception:
            continue
        if pub_dt < window_start or pub_dt > window_end:
            continue

        blob = f" {sig.get('title', '')} {sig.get('summary', '')} ".lower()
        try:
            sig_chs = set(json.loads(str(sig.get("macro_channels_json") or "[]")))
        except Exception:
            sig_chs = set()

        matched = bool(strong_ch_set & sig_chs)
        if not matched and clean_aliases:
            matched = any(re.search(rf"\b{re.escape(al)}\b", blob) for al in clean_aliases)
        if not matched:
            continue

        src_name = str(sig.get("source_name") or "Unknown")
        if pub_dt < session_open_dt:
            if src_name not in seen_pre_sources:
                seen_pre_sources.add(src_name)
                lead_h = round((session_open_dt - pub_dt).total_seconds() / 3600.0, 2)
                pre_hits.append({
                    "source_name": src_name,
                    "source_origin": str(sig.get("source_origin") or ""),
                    "signal_id": str(sig.get("id") or ""),
                    "published_at": str(sig.get("published_at") or ""),
                    "lead_hours": lead_h,
                })
        else:
            if src_name not in seen_post_sources:
                seen_post_sources.add(src_name)
                post_hits.append({
                    "source_name": src_name,
                    "source_origin": str(sig.get("source_origin") or ""),
                    "signal_id": str(sig.get("id") or ""),
                    "published_at": str(sig.get("published_at") or ""),
                })

    return pre_hits, post_hits


def run_eod_backtracking(
    *,
    db_path: str = "",
    lookback_days: int = 10,
    atr_multiplier: float = 2.0,
    macro_z_threshold: float = 2.0,
) -> Dict[str, int]:
    """
    Runs reverse move attribution across recent equity (> +/-2x ATR-14 vs hub benchmark)
    and macro (> +/-2σ) outlier moves, strictly separating pre-open vs post-open coverage.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    cutoff_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    sig_cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days + 5)).isoformat()

    conn = get_db_connection(db_path)
    counts = {"moves_evaluated": 0, "pre_move_caught": 0, "post_move_only": 0, "unexplained_gaps": 0}
    try:
        recent_signals = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, source_name, source_origin, title, summary, published_at, macro_channels_json
                FROM raw_signals
                WHERE published_at >= ? AND source_origin != 'macro_shock'
                """,
                (sig_cutoff,),
            ).fetchall()
        ]

        # Benchmark 1D returns by (series_key, obs_date)
        bench_1d: Dict[Tuple[str, str], float] = {}
        for br in conn.execute(
            "SELECT series_key, obs_date, change_1d_pct FROM macro_observations WHERE obs_date >= ? AND change_1d_pct IS NOT NULL",
            (cutoff_date,),
        ).fetchall():
            bench_1d[(str(br["series_key"]), str(br["obs_date"]))] = float(br["change_1d_pct"])

        # 1. Equity Outlier Moves (> +/-2.0x ATR-14 vs hub benchmark)
        eq_rows = conn.execute(
            """
            SELECT p.trade_date, p.return_1d_pct, p.atr_14_pct,
                   c.id AS company_id, c.ticker, c.name, c.hub, c.sector, c.benchmark_series_key, c.aliases_json,
                   e.macro_sensitivities_json
            FROM market_prices_daily p
            JOIN companies c ON c.id = p.company_id
            JOIN company_exposures e ON e.company_id = c.id
            WHERE p.trade_date >= ?
              AND p.return_1d_pct IS NOT NULL
              AND p.atr_14_pct IS NOT NULL
              AND p.atr_14_pct >= 0.4
            ORDER BY p.trade_date DESC
            """,
            (cutoff_date,),
        ).fetchall()

        for r in eq_rows:
            tdate = str(r["trade_date"])
            r1 = float(r["return_1d_pct"])
            atr = float(r["atr_14_pct"])
            bm_r1 = bench_1d.get((str(r["benchmark_series_key"]), tdate), 0.0)
            excess = round(r1 - bm_r1, 4)
            sigma = round(excess / atr, 2)
            if abs(sigma) < atr_multiplier:
                continue

            ticker = str(r["ticker"])
            hub = str(r["hub"])
            open_iso = session_open_iso(tdate, hub)
            open_dt = _parse_utc(open_iso)

            aliases = json.loads(str(r["aliases_json"] or "[]")) + [ticker, ticker.split(".")[0]]
            sens_map = json.loads(str(r["macro_sensitivities_json"] or "{}"))
            strong_chs = [k for k, v in sens_map.items() if abs(int(v)) >= 2]

            pre_hits, post_hits = _match_signals_for_move(
                recent_signals,
                session_open_dt=open_dt,
                aliases=aliases,
                strong_channels=strong_chs,
            )

            if pre_hits:
                status = "PRE_MOVE_CAUGHT"
                counts["pre_move_caught"] += 1
            elif post_hits:
                status = "POST_MOVE_ONLY"
                counts["post_move_only"] += 1
            else:
                status = "UNEXPLAINED_GAP"
                counts["unexplained_gaps"] += 1

            counts["moves_evaluated"] += 1
            move_key = f"eq:{ticker}:{tdate}"
            conn.execute(
                """
                INSERT INTO eod_move_attributions (
                    move_key, entity_type, ticker_or_key, hub, sector, move_date,
                    session_open_utc, return_1d_pct, excess_1d_vs_bench_pct, move_sigma,
                    direction, attribution_status, pre_move_sources_json,
                    post_move_sources_json, created_at
                ) VALUES (?, 'EQUITY', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(move_key) DO UPDATE SET
                    attribution_status = excluded.attribution_status,
                    pre_move_sources_json = excluded.pre_move_sources_json,
                    post_move_sources_json = excluded.post_move_sources_json
                """,
                (
                    move_key, ticker, hub, str(r["sector"]), tdate, open_iso,
                    round(r1, 4), excess, sigma, "UP" if excess > 0 else "DOWN",
                    status, json.dumps(pre_hits), json.dumps(post_hits), now_iso,
                ),
            )

        # 2. Macro Outlier Moves (> +/-2.0σ 20D Z-score)
        m_rows = conn.execute(
            """
            SELECT o.series_key, o.obs_date, o.change_1d_pct, o.zscore_20d, s.label, s.hub, s.category
            FROM macro_observations o
            JOIN macro_series s ON s.series_key = o.series_key
            WHERE o.obs_date >= ? AND o.zscore_20d IS NOT NULL AND ABS(o.zscore_20d) >= ?
            ORDER BY o.obs_date DESC
            """,
            (cutoff_date, macro_z_threshold),
        ).fetchall()

        for mr in m_rows:
            skey = str(mr["series_key"])
            odate = str(mr["obs_date"])
            hub = str(mr["hub"])
            c1 = float(mr["change_1d_pct"] or 0.0)
            z = round(float(mr["zscore_20d"]), 2)
            open_iso = session_open_iso(odate, hub)
            open_dt = _parse_utc(open_iso)

            ch = _cfg.MACRO_SHOCK_CHANNEL_MAP.get(skey, "")
            pre_hits, post_hits = _match_signals_for_move(
                recent_signals,
                session_open_dt=open_dt,
                aliases=[str(mr["label"])],
                strong_channels=[ch] if ch else [],
            )
            if pre_hits:
                status = "PRE_MOVE_CAUGHT"
                counts["pre_move_caught"] += 1
            elif post_hits:
                status = "POST_MOVE_ONLY"
                counts["post_move_only"] += 1
            else:
                status = "UNEXPLAINED_GAP"
                counts["unexplained_gaps"] += 1

            counts["moves_evaluated"] += 1
            move_key = f"macro:{skey}:{odate}"
            conn.execute(
                """
                INSERT INTO eod_move_attributions (
                    move_key, entity_type, ticker_or_key, hub, sector, move_date,
                    session_open_utc, return_1d_pct, excess_1d_vs_bench_pct, move_sigma,
                    direction, attribution_status, pre_move_sources_json,
                    post_move_sources_json, created_at
                ) VALUES (?, 'MACRO', ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(move_key) DO UPDATE SET
                    attribution_status = excluded.attribution_status,
                    pre_move_sources_json = excluded.pre_move_sources_json,
                    post_move_sources_json = excluded.post_move_sources_json
                """,
                (
                    move_key, skey, hub, str(mr["category"]), odate, open_iso,
                    round(c1, 4), z, "UP" if c1 >= 0 else "DOWN",
                    status, json.dumps(pre_hits), json.dumps(post_hits), now_iso,
                ),
            )

        conn.commit()
    finally:
        conn.close()
    return counts
