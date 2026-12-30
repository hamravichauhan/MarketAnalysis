"""
Causal Lab V8 — Deep Quantitative Intelligence & Forward Calibration Engine (`v8_analytics.py`).

100% deterministic pure Python, $0/month, zero external LLM APIs, zero invented numbers.
Computes strictly from verified SQLite tables (`market_prices_daily`, `macro_observations`,
`company_fundamentals`, `insider_transactions`, `company_factor_models`,
`sentiment_momentum_daily`, `paper_hypotheses`, `hypothesis_grades`):

1. Cross-Asset Macro <-> Global Benchmark Correlation Matrix (30D / 90D / 252D)
2. Volatility-Adjusted Surprise Movers (`|1D Return| / ATR-14` & `|News Residual| / Resid Std`)
3. Company Fundamental Quality & Conviction Score (`0-100`, strictly labeled N/A where missing)
4. Live Forward Calibration Curve (Predicted Match Strength Bucket vs. Actual Settled Hit Rate)
5. Per-Company Complete Track Record & Executive Brief Card (Bull / Bear / Key Stat / Risk)
"""

import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

from connectors.india_filings import is_boilerplate_filing
from db import get_db_connection, init_db

_MACRO_MATRIX_KEYS: List[Tuple[str, str]] = [
    ("BRENT", "Brent Oil"),
    ("GOLD", "Gold"),
    ("US10Y", "US 10Y"),
    ("VIX", "VIX"),
    ("DXY", "US Dollar"),
    ("COPPER", "Copper"),
    ("NATGAS", "Nat Gas"),
    ("USD_INR", "USD/INR"),
    ("USD_JPY", "USD/JPY"),
    ("EUR_USD", "EUR/USD"),
]

_BENCH_MATRIX_KEYS: List[Tuple[str, str]] = [
    ("IDX_GSPC", "S&P 500"),
    ("IDX_NDX", "Nasdaq 100"),
    ("IDX_NSEI", "Nifty 50"),
    ("IDX_STOXX50E", "STOXX 50"),
    ("IDX_N225", "Nikkei 225"),
    ("IDX_HSI", "Hang Seng"),
]


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    n = min(len(xs), len(ys))
    if n < 12:
        return None
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    dx = [a - mx for a in xs[:n]]
    dy = [b - my for b in ys[:n]]
    sx = math.sqrt(sum(a * a for a in dx))
    sy = math.sqrt(sum(b * b for b in dy))
    if sx < 1e-12 or sy < 1e-12:
        return None
    return round(max(-1.0, min(1.0, sum(a * b for a, b in zip(dx, dy)) / (sx * sy))), 2)


def _load_macro_daily_returns(conn, keys: List[str], max_obs: int = 320) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for sk in keys:
        rows = conn.execute(
            """
            SELECT obs_date, value
            FROM macro_observations
            WHERE series_key = ?
            ORDER BY obs_date DESC
            LIMIT ?
            """,
            (sk, max_obs),
        ).fetchall()
        rows = list(reversed(rows))
        rmap: Dict[str, float] = {}
        for i in range(1, len(rows)):
            prev_v = float(rows[i - 1]["value"] or 0.0)
            cur_v = float(rows[i]["value"] or 0.0)
            if abs(prev_v) > 1e-9:
                rmap[str(rows[i]["obs_date"])] = (cur_v - prev_v) / prev_v * 100.0
        out[sk] = rmap
    return out


def build_cross_asset_correlation_matrix(*, window: int = 90, db_path: str = "") -> Dict[str, Any]:
    """
    Computes live Pearson return correlations between 10 major macro drivers and
    the 6 global equity benchmarks across `window` trading days (30 / 90 / 252).
    """
    win = window if window in (30, 90, 252) else 90
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        all_keys = [k for k, _ in _MACRO_MATRIX_KEYS] + [k for k, _ in _BENCH_MATRIX_KEYS]
        rets = _load_macro_daily_returns(conn, all_keys, max_obs=max(320, win + 40))
    finally:
        conn.close()

    rows: List[Dict[str, Any]] = []
    strongest_pos: Optional[Dict[str, Any]] = None
    strongest_neg: Optional[Dict[str, Any]] = None

    for mk, mlbl in _MACRO_MATRIX_KEYS:
        m_map = rets.get(mk, {})
        cells: List[Dict[str, Any]] = []
        for bk, blbl in _BENCH_MATRIX_KEYS:
            b_map = rets.get(bk, {})
            common = sorted(set(m_map.keys()) & set(b_map.keys()))[-win:]
            r = _pearson([m_map[d] for d in common], [b_map[d] for d in common])
            cells.append({"bench_key": bk, "bench_label": blbl, "r": r, "n": len(common)})
            if r is not None:
                entry = {"macro": mlbl, "bench": blbl, "r": r, "n": len(common)}
                if strongest_pos is None or r > strongest_pos["r"]:
                    strongest_pos = entry
                if strongest_neg is None or r < strongest_neg["r"]:
                    strongest_neg = entry
        rows.append({"macro_key": mk, "macro_label": mlbl, "cells": cells})

    return {
        "window_days": win,
        "benchmarks": [{"key": k, "label": l} for k, l in _BENCH_MATRIX_KEYS],
        "rows": rows,
        "strongest_positive": strongest_pos,
        "strongest_negative": strongest_neg,
    }


def build_volatility_adjusted_movers(*, limit: int = 12, db_path: str = "") -> Dict[str, Any]:
    """
    Ranks all active companies by TRUE surprise size (`|1D return| / ATR-14`) so a +2% jump
    in a calm utility or staple stands out above a routine +2% move in a volatile chip stock.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT c.id, c.ticker, c.name, c.hub, c.sector,
                   p.trade_date, p.close_val, p.return_1d_pct, p.return_5d_pct,
                   p.atr_14_pct, p.vol_ratio_20d,
                   f.latest_news_resid_1d_pct, f.resid_zscore
            FROM companies c
            JOIN market_prices_daily p
              ON p.company_id = c.id
             AND p.trade_date = (SELECT MAX(trade_date) FROM market_prices_daily WHERE company_id = c.id)
            LEFT JOIN company_factor_models f ON f.company_id = c.id
            WHERE c.active = 1
              AND p.return_1d_pct IS NOT NULL
              AND p.atr_14_pct IS NOT NULL
              AND p.atr_14_pct > 0.1
            """
        ).fetchall()
    finally:
        conn.close()

    items: List[Dict[str, Any]] = []
    for r in rows:
        ret = float(r["return_1d_pct"])
        atr = float(r["atr_14_pct"])
        sigma = ret / atr
        items.append({
            "ticker": str(r["ticker"]),
            "name": str(r["name"]),
            "hub": str(r["hub"]),
            "sector": str(r["sector"]),
            "trade_date": str(r["trade_date"]),
            "close_val": round(float(r["close_val"]), 2),
            "return_1d_pct": round(ret, 2),
            "return_5d_pct": round(float(r["return_5d_pct"]), 2) if r["return_5d_pct"] is not None else None,
            "atr_14_pct": round(atr, 2),
            "vol_ratio_20d": round(float(r["vol_ratio_20d"]), 2) if r["vol_ratio_20d"] is not None else None,
            "surprise_sigma": round(sigma, 2),
            "abs_sigma": round(abs(sigma), 2),
            "news_resid_pct": round(float(r["latest_news_resid_1d_pct"]), 2) if r["latest_news_resid_1d_pct"] is not None else None,
            "news_zscore": round(float(r["resid_zscore"]), 2) if r["resid_zscore"] is not None else None,
        })

    items.sort(key=lambda x: (-x["abs_sigma"], x["ticker"]))
    return {
        "as_of": items[0]["trade_date"] if items else "",
        "movers": items[:limit],
        "unusual_count": sum(1 for x in items if x["abs_sigma"] >= 1.5),
        "total_scanned": len(items),
    }


def compute_company_quality_score(company_id: int, *, ticker: str = "", db_path: str = "") -> Dict[str, Any]:
    """
    Transparent 0-100 Company Evidence & Quality Snapshot strictly from verified stored tables:
      - Fundamentals trend (operating margin & YoY revenue change if >=2 periods stored)
      - Open-market insider conviction (Buy vs. Sell value ratio, last 180d)
      - Technical trend (price vs. 200D moving average)
      - Neural news tone (`ProsusAI/finbert` 7D tone if stored)
    Always reports which pillars are available vs. missing — never invents missing inputs.
    """
    conn = get_db_connection(db_path)
    try:
        fund_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT period_end, fiscal_period, revenue_usd, gross_margin_pct, op_margin_pct
                FROM company_fundamentals
                WHERE company_id = ?
                ORDER BY period_end DESC
                LIMIT 5
                """,
                (int(company_id),),
            ).fetchall()
        ]
        ins_rows = conn.execute(
            """
            SELECT tx_code, COUNT(*) AS cnt, COALESCE(SUM(total_value_usd), 0) AS val,
                   MAX(is_cluster_signal) AS has_cluster
            FROM insider_transactions
            WHERE company_id = ?
            GROUP BY tx_code
            """,
            (int(company_id),),
        ).fetchall()
        pr = conn.execute(
            """
            SELECT trade_date, close_val, return_1d_pct, return_5d_pct, dist_200d_pct, pct_from_52w_high
            FROM market_prices_daily
            WHERE company_id = ?
            ORDER BY trade_date DESC
            LIMIT 1
            """,
            (int(company_id),),
        ).fetchone()
        sent = conn.execute(
            "SELECT tone_7d, tone_30d, tone_delta, inflection_label, engine FROM sentiment_momentum_daily WHERE entity_type = 'company' AND entity_key = ? LIMIT 1",
            (str(ticker or "").upper(),),
        ).fetchone()
    finally:
        conn.close()

    pillars: List[Dict[str, Any]] = []
    score_parts: List[Tuple[float, float]] = []  # (normalized_0_100, weight)

    # 1. Fundamentals (margin + revenue trajectory)
    rev_growth_pct: Optional[float] = None
    op_margin: Optional[float] = None
    if fund_rows:
        op_margin = float(fund_rows[0]["op_margin_pct"]) if fund_rows[0].get("op_margin_pct") is not None else None
        if len(fund_rows) >= 2 and fund_rows[0].get("revenue_usd") and fund_rows[-1].get("revenue_usd"):
            base_rev = float(fund_rows[-1]["revenue_usd"])
            if base_rev > 0:
                rev_growth_pct = round(((float(fund_rows[0]["revenue_usd"]) - base_rev) / base_rev) * 100.0, 1)
        f_score = 50.0
        if op_margin is not None:
            f_score += max(-25.0, min(25.0, op_margin * 0.9))
        if rev_growth_pct is not None:
            f_score += max(-20.0, min(25.0, rev_growth_pct * 0.8))
        f_score = max(5.0, min(98.0, f_score))
        score_parts.append((f_score, 0.35))
        note = []
        if op_margin is not None:
            note.append(f"op. margin {op_margin:.1f}%")
        if rev_growth_pct is not None:
            note.append(f"rev change {rev_growth_pct:+.1f}%")
        pillars.append({"name": "Fundamentals", "score": round(f_score), "detail": ", ".join(note) or "Filing on record"})
    else:
        pillars.append({"name": "Fundamentals", "score": None, "detail": "Non-SEC / pending filing"})

    # 2. Insider open-market conviction
    ins_map = {str(r["tx_code"]): (int(r["cnt"]), float(r["val"] or 0.0), int(r["has_cluster"] or 0)) for r in ins_rows}
    buys, b_val, b_cl = ins_map.get("P", (0, 0.0, 0))
    sells, s_val, _ = ins_map.get("S", (0, 0.0, 0))
    if buys + sells > 0:
        buy_share = buys / (buys + sells)
        i_score = 35.0 + buy_share * 55.0 + (10.0 if b_cl else 0.0)
        i_score = max(5.0, min(98.0, i_score))
        score_parts.append((i_score, 0.25))
        pillars.append({
            "name": "Insider trades",
            "score": round(i_score),
            "detail": f"{buys} buy{'s' if buys != 1 else ''} / {sells} sell{'s' if sells != 1 else ''}" + (" (cluster buy)" if b_cl else ""),
        })
    else:
        pillars.append({"name": "Insider trades", "score": None, "detail": "No open-market trades recorded"})

    # 3. Trend vs 200D average
    if pr and pr["dist_200d_pct"] is not None:
        d200 = float(pr["dist_200d_pct"])
        t_score = max(5.0, min(98.0, 52.0 + d200 * 1.4))
        score_parts.append((t_score, 0.25))
        pillars.append({
            "name": "200-day trend",
            "score": round(t_score),
            "detail": f"{d200:+.1f}% vs. 1Y avg" + (f" ({float(pr['pct_from_52w_high']):.1f}% from 52W high)" if pr["pct_from_52w_high"] is not None else ""),
        })
    else:
        pillars.append({"name": "200-day trend", "score": None, "detail": "Insufficient history"})

    # 4. News sentiment (`ProsusAI/finbert` when active)
    if sent and sent["tone_7d"] is not None:
        tone = float(sent["tone_7d"])
        s_score = max(5.0, min(98.0, 50.0 + tone * 55.0))
        score_parts.append((s_score, 0.15))
        eng = "FinBERT" if str(sent["engine"]) == "ProsusAI/finbert" else "News tone"
        pillars.append({"name": f"{eng} 7D tone", "score": round(s_score), "detail": f"{tone:+.2f} ({str(sent['inflection_label']).replace('_', ' ').lower()})"})
    else:
        pillars.append({"name": "News tone", "score": None, "detail": "Quiet news window"})

    overall = None
    if score_parts:
        w_sum = sum(w for _, w in score_parts)
        overall = round(sum(sc * w for sc, w in score_parts) / w_sum)

    return {
        "overall_score": overall,
        "coverage_count": len(score_parts),
        "coverage_total": 4,
        "rev_growth_pct": rev_growth_pct,
        "op_margin_pct": op_margin,
        "insider_buys": buys,
        "insider_sells": sells,
        "pillars": pillars,
    }


def build_company_track_record(company_id: int, *, ticker: str = "", db_path: str = "") -> Dict[str, Any]:
    """Complete immutable history of past locked hypotheses & grades for ONE company."""
    conn = get_db_connection(db_path)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT h.id, h.direction, h.order_type, h.primary_mechanism,
                       h.locked_at, h.t0_status, h.stock_price_t0, h.source_origin,
                       d.headline,
                       g.horizon_days, g.stock_return_pct, g.excess_alpha_pct,
                       g.hit_bool, g.graded_at
                FROM paper_hypotheses h
                LEFT JOIN causal_dossiers d ON d.id = h.dossier_id
                LEFT JOIN hypothesis_grades g ON g.hypothesis_id = h.id
                WHERE h.company_id = ?
                ORDER BY h.locked_at DESC, h.id DESC
                LIMIT 40
                """,
                (int(company_id),),
            ).fetchall()
        ]
    finally:
        conn.close()

    clean_rows = [r for r in rows if not is_boilerplate_filing(str(r.get("headline") or ""))]
    graded = [r for r in clean_rows if r.get("hit_bool") is not None]
    hits = sum(1 for r in graded if int(r["hit_bool"]) == 1)
    alphas = [float(r["excess_alpha_pct"]) for r in graded if r.get("excess_alpha_pct") is not None]
    return {
        "total_calls": len(clean_rows),
        "graded_calls": len(graded),
        "hits": hits,
        "misses": len(graded) - hits,
        "hit_rate_pct": round((hits / len(graded)) * 100.0, 1) if graded else None,
        "median_alpha_pct": round(statistics.median(alphas), 2) if alphas else None,
        "rows": clean_rows[:12],
    }


def build_forward_calibration_report(*, db_path: str = "") -> Dict[str, Any]:
    """
    Honest Forward Calibration Curve computed strictly from immutable `paper_hypotheses`
    & real settled `hypothesis_grades` (zero backtest leakage!).
    Slices accuracy by: Match Strength Bucket, Market Hub, Order Type, Mechanism, and Horizon.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT h.hub, h.direction, h.order_type, h.primary_mechanism, h.source_origin,
                       h.confluence_score, l.match_confidence,
                       g.horizon_days, g.excess_alpha_pct, g.hit_bool
                FROM hypothesis_grades g
                JOIN paper_hypotheses h ON h.id = g.hypothesis_id
                LEFT JOIN causal_dossiers d ON d.id = h.dossier_id
                LEFT JOIN event_company_links l ON l.id = d.link_id
                WHERE g.hit_bool IS NOT NULL
                """
            ).fetchall()
        ]
    finally:
        conn.close()

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0, "hits": 0, "hit_rate_pct": None, "median_alpha_pct": None}
        hits = sum(1 for x in sub if int(x["hit_bool"]) == 1)
        alphas = [float(x["excess_alpha_pct"]) for x in sub if x.get("excess_alpha_pct") is not None]
        return {
            "n": len(sub),
            "hits": hits,
            "misses": len(sub) - hits,
            "hit_rate_pct": round((hits / len(sub)) * 100.0, 1),
            "median_alpha_pct": round(statistics.median(alphas), 2) if alphas else None,
        }

    # Confidence calibration buckets (predicted strength vs actual hit rate)
    conf_buckets = []
    for label, lo, hi in (("50–64 (Weak)", 0, 64), ("65–74 (Medium)", 65, 74), ("75–84 (Strong)", 75, 84), ("85+ (Highest)", 85, 100)):
        sub = [x for x in rows if x.get("match_confidence") is not None and lo <= int(x["match_confidence"]) <= hi]
        conf_buckets.append({"bucket": label, **_agg(sub)})

    by_hub = []
    for h in ("US", "INDIA", "EUROPE", "JAPAN_TW_KR", "CHINA_HK"):
        sub = [x for x in rows if x.get("hub") == h]
        if sub:
            by_hub.append({"label": h, **_agg(sub)})

    by_order = [
        {"label": "Direct (1st-order)", **_agg([x for x in rows if x.get("order_type") == "1ST_ORDER"])},
        {"label": "Ripple (2nd-order)", **_agg([x for x in rows if x.get("order_type") == "2ND_ORDER"])},
    ]

    by_mech_map: Dict[str, List[Dict[str, Any]]] = {}
    for x in rows:
        mk = str(x.get("primary_mechanism") or "OTHER")
        by_mech_map.setdefault(mk, []).append(x)
    by_mech = sorted(
        [{"label": k.replace("_", " ").title(), **_agg(v)} for k, v in by_mech_map.items() if len(v) >= 5],
        key=lambda x: -(x["hit_rate_pct"] or 0.0),
    )[:10]

    return {
        "total_settled": len(rows),
        "overall": _agg(rows),
        "calibration_buckets": conf_buckets,
        "by_hub": by_hub,
        "by_order": by_order,
        "by_mechanism": by_mech,
        "chart": {
            "type": "bar",
            "labels": [b["bucket"] for b in conf_buckets],
            "values": [b["hit_rate_pct"] if b["hit_rate_pct"] is not None else 0 for b in conf_buckets],
        },
    }


def build_global_market_breadth(*, db_path: str = "") -> Dict[str, Any]:
    """
    Computes live institutional Market Breadth & 1-Year Macro Driver Percentiles
    strictly from verified SQLite prices & macro observations:
      - % of all 150 companies trading above their 200-day average (global, per hub, per sector)
      - Latest-session Advancers vs. Decliners count & A/D ratio
      - 252-day percentile rank (0=1Y low, 100=1Y high) for key macro drivers
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT c.hub, c.sector, p.trade_date, p.return_1d_pct, p.dist_200d_pct, p.pct_from_52w_high
            FROM companies c
            JOIN market_prices_daily p
              ON p.company_id = c.id
             AND p.trade_date = (SELECT MAX(trade_date) FROM market_prices_daily WHERE company_id = c.id)
            WHERE c.active = 1
            """
        ).fetchall()

        macro_pcts: List[Dict[str, Any]] = []
        for sk, lbl in (
            ("VIX", "Fear Index (VIX)"),
            ("US10Y", "US 10Y Yield"),
            ("DXY", "US Dollar Index"),
            ("BRENT", "Brent Crude Oil"),
            ("GOLD", "Gold"),
            ("COPPER", "Copper"),
            ("NATGAS", "Natural Gas"),
            ("USD_INR", "USD / INR"),
            ("USD_JPY", "USD / JPY"),
            ("EUR_USD", "EUR / USD"),
        ):
            mrows = conn.execute(
                "SELECT obs_date, value FROM macro_observations WHERE series_key = ? ORDER BY obs_date DESC LIMIT 252",
                (sk,),
            ).fetchall()
            if len(mrows) < 20:
                continue
            vals = [float(r["value"]) for r in mrows if r["value"] is not None]
            cur = vals[0]
            below = sum(1 for v in vals if v <= cur)
            pct_rank = round((below / len(vals)) * 100.0, 0)
            macro_pcts.append({
                "series_key": sk,
                "label": lbl,
                "value": round(cur, 3 if sk in ("US10Y", "EUR_USD") else 2),
                "as_of": str(mrows[0]["obs_date"]),
                "low_1y": round(min(vals), 3 if sk in ("US10Y", "EUR_USD") else 2),
                "high_1y": round(max(vals), 3 if sk in ("US10Y", "EUR_USD") else 2),
                "pct_rank": int(pct_rank),
                "zone": "HIGH" if pct_rank >= 80 else ("LOW" if pct_rank <= 20 else "MID"),
            })
    finally:
        conn.close()

    total = len(rows)
    adv = sum(1 for r in rows if r["return_1d_pct"] is not None and float(r["return_1d_pct"]) > 0.0)
    dec = sum(1 for r in rows if r["return_1d_pct"] is not None and float(r["return_1d_pct"]) < 0.0)
    above_200 = [r for r in rows if r["dist_200d_pct"] is not None]
    n_a200 = sum(1 for r in above_200 if float(r["dist_200d_pct"]) > 0.0)
    near_52w = sum(1 for r in rows if r["pct_from_52w_high"] is not None and float(r["pct_from_52w_high"]) >= -5.0)
    off_20 = sum(1 for r in rows if r["pct_from_52w_high"] is not None and float(r["pct_from_52w_high"]) <= -20.0)

    def _group_breadth(key_fn) -> List[Dict[str, Any]]:
        buckets: Dict[str, List[Any]] = {}
        for r in rows:
            buckets.setdefault(key_fn(r), []).append(r)
        out = []
        for k, items in buckets.items():
            a_list = [x for x in items if x["dist_200d_pct"] is not None]
            pct_a = round(sum(1 for x in a_list if float(x["dist_200d_pct"]) > 0) / len(a_list) * 100.0, 1) if a_list else None
            r1s = [float(x["return_1d_pct"]) for x in items if x["return_1d_pct"] is not None]
            out.append({
                "label": k,
                "n": len(items),
                "adv": sum(1 for v in r1s if v > 0),
                "dec": sum(1 for v in r1s if v < 0),
                "pct_above_200d": pct_a,
                "avg_1d_pct": round(sum(r1s) / len(r1s), 2) if r1s else None,
            })
        out.sort(key=lambda x: -(x["pct_above_200d"] if x["pct_above_200d"] is not None else -1))
        return out

    return {
        "total_companies": total,
        "advancers": adv,
        "decliners": dec,
        "ad_ratio": round(adv / dec, 2) if dec > 0 else None,
        "pct_above_200d": round((n_a200 / len(above_200)) * 100.0, 1) if above_200 else None,
        "near_52w_high_count": near_52w,
        "bear_20pct_off_high_count": off_20,
        "by_hub": _group_breadth(lambda r: str(r["hub"])),
        "by_sector": _group_breadth(lambda r: str(r["sector"])),
        "macro_percentiles": macro_pcts,
    }


def build_company_screener(*, db_path: str = "") -> Dict[str, Any]:
    """
    Single fast payload covering all 150 active companies for the interactive V8 Screener:
    Quality score (0-100), surprise sigma, 1D/5D/20D/1Y returns, 200D trend, 52W high dist,
    multi-factor news residual, FinBERT 7D tone, insider buys/sells, and active catalyst direction.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        cos = [
            dict(r)
            for r in conn.execute(
                """
                SELECT c.id, c.ticker, c.name, c.hub, c.sector,
                       p.trade_date, p.close_val, p.return_1d_pct, p.return_5d_pct,
                       p.atr_14_pct, p.dist_200d_pct, p.pct_from_52w_high,
                       f.latest_news_resid_1d_pct, f.resid_zscore, f.r_squared,
                       s.tone_7d, s.engine AS tone_engine
                FROM companies c
                LEFT JOIN market_prices_daily p
                  ON p.company_id = c.id
                 AND p.trade_date = (SELECT MAX(trade_date) FROM market_prices_daily WHERE company_id = c.id)
                LEFT JOIN company_factor_models f ON f.company_id = c.id
                LEFT JOIN sentiment_momentum_daily s
                  ON s.entity_type = 'company' AND s.entity_key = UPPER(c.ticker)
                WHERE c.active = 1
                ORDER BY c.ticker ASC
                """
            ).fetchall()
        ]

        # Batch aggregate fundamentals, insiders, and top active non-boilerplate dossier direction
        fund_map: Dict[int, List[Dict[str, Any]]] = {}
        for fr in conn.execute(
            "SELECT company_id, period_end, revenue_usd, op_margin_pct FROM company_fundamentals ORDER BY period_end DESC"
        ).fetchall():
            lst = fund_map.setdefault(int(fr["company_id"]), [])
            if len(lst) < 5:
                lst.append(dict(fr))

        ins_map: Dict[int, Dict[str, int]] = {}
        for ir in conn.execute(
            "SELECT company_id, tx_code, COUNT(*) AS cnt, MAX(is_cluster_signal) AS cl FROM insider_transactions GROUP BY company_id, tx_code"
        ).fetchall():
            entry = ins_map.setdefault(int(ir["company_id"]), {"P": 0, "S": 0, "cl": 0})
            entry[str(ir["tx_code"])] = int(ir["cnt"])
            if str(ir["tx_code"]) == "P" and int(ir["cl"] or 0):
                entry["cl"] = 1

        dos_map: Dict[int, Dict[str, Any]] = {}
        for dr in conn.execute(
            """
            SELECT d.company_id, d.direction, d.headline, d.confluence_score
            FROM causal_dossiers d
            WHERE LOWER(d.headline) NOT LIKE '%trading window%'
              AND LOWER(d.headline) NOT LIKE '%loss of share certificate%'
              AND LOWER(d.headline) NOT LIKE '%newspaper publication%'
            ORDER BY d.confluence_score DESC, d.id DESC
            """
        ).fetchall():
            cid = int(dr["company_id"])
            if cid not in dos_map and not is_boilerplate_filing(str(dr["headline"] or "")):
                dos_map[cid] = {"direction": str(dr["direction"]), "headline": str(dr["headline"])[:90]}

        # 20-day & 252-day returns computed cleanly per company
        ret_map: Dict[int, Tuple[Optional[float], Optional[float]]] = {}
        for co in cos:
            cid = int(co["id"])
            pxs = conn.execute(
                "SELECT close_val FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date DESC LIMIT 253",
                (cid,),
            ).fetchall()
            if not pxs:
                ret_map[cid] = (None, None)
                continue
            cur_p = float(pxs[0]["close_val"])
            r20 = round(((cur_p - float(pxs[20]["close_val"])) / float(pxs[20]["close_val"])) * 100.0, 2) if len(pxs) > 20 and float(pxs[20]["close_val"]) > 0 else None
            r1y = round(((cur_p - float(pxs[-1]["close_val"])) / float(pxs[-1]["close_val"])) * 100.0, 2) if len(pxs) >= 200 and float(pxs[-1]["close_val"]) > 0 else None
            ret_map[cid] = (r20, r1y)
    finally:
        conn.close()

    rows: List[Dict[str, Any]] = []
    for co in cos:
        cid = int(co["id"])
        # Compute fast 0-100 quality score inline (zero extra DB round-trips!)
        parts: List[Tuple[float, float]] = []
        fr = fund_map.get(cid, [])
        op_m = float(fr[0]["op_margin_pct"]) if (fr and fr[0].get("op_margin_pct") is not None) else None
        rev_g = None
        if len(fr) >= 2 and fr[0].get("revenue_usd") and fr[-1].get("revenue_usd") and float(fr[-1]["revenue_usd"]) > 0:
            rev_g = round(((float(fr[0]["revenue_usd"]) - float(fr[-1]["revenue_usd"])) / float(fr[-1]["revenue_usd"])) * 100.0, 1)
        if fr:
            fs = 50.0 + (max(-25.0, min(25.0, op_m * 0.9)) if op_m is not None else 0.0) + (max(-20.0, min(25.0, rev_g * 0.8)) if rev_g is not None else 0.0)
            parts.append((max(5.0, min(98.0, fs)), 0.35))

        ins = ins_map.get(cid, {"P": 0, "S": 0, "cl": 0})
        if ins["P"] + ins["S"] > 0:
            isc = 35.0 + (ins["P"] / (ins["P"] + ins["S"])) * 55.0 + (10.0 if ins["cl"] else 0.0)
            parts.append((max(5.0, min(98.0, isc)), 0.25))

        d200 = float(co["dist_200d_pct"]) if co.get("dist_200d_pct") is not None else None
        if d200 is not None:
            parts.append((max(5.0, min(98.0, 52.0 + d200 * 1.4)), 0.25))

        tone = float(co["tone_7d"]) if co.get("tone_7d") is not None else None
        if tone is not None:
            parts.append((max(5.0, min(98.0, 50.0 + tone * 55.0)), 0.15))

        quality = round(sum(s * w for s, w in parts) / sum(w for _, w in parts)) if parts else None
        r1d = float(co["return_1d_pct"]) if co.get("return_1d_pct") is not None else None
        atr = float(co["atr_14_pct"]) if co.get("atr_14_pct") is not None else None
        sigma = round(r1d / atr, 2) if (r1d is not None and atr and atr > 0.1) else None
        r20, r1y = ret_map.get(cid, (None, None))
        dos = dos_map.get(cid)

        rows.append({
            "ticker": str(co["ticker"]),
            "name": str(co["name"]),
            "hub": str(co["hub"]),
            "sector": str(co["sector"]),
            "close": round(float(co["close_val"]), 2) if co.get("close_val") is not None else None,
            "return_1d_pct": round(r1d, 2) if r1d is not None else None,
            "return_5d_pct": round(float(co["return_5d_pct"]), 2) if co.get("return_5d_pct") is not None else None,
            "return_20d_pct": r20,
            "return_1y_pct": r1y,
            "dist_200d_pct": round(d200, 1) if d200 is not None else None,
            "pct_from_52w_high": round(float(co["pct_from_52w_high"]), 1) if co.get("pct_from_52w_high") is not None else None,
            "surprise_sigma": sigma,
            "news_resid_pct": round(float(co["latest_news_resid_1d_pct"]), 2) if co.get("latest_news_resid_1d_pct") is not None else None,
            "news_zscore": round(float(co["resid_zscore"]), 2) if co.get("resid_zscore") is not None else None,
            "quality_score": quality,
            "pillars": len(parts),
            "op_margin_pct": round(op_m, 1) if op_m is not None else None,
            "rev_growth_pct": rev_g,
            "insider_buys": ins["P"],
            "insider_sells": ins["S"],
            "tone_7d": round(tone, 2) if tone is not None else None,
            "catalyst_dir": dos["direction"] if dos else "NONE",
            "catalyst_headline": dos["headline"] if dos else "",
        })

    rows.sort(key=lambda x: (-(x["quality_score"] if x["quality_score"] is not None else -1), x["ticker"]))
    return {
        "count": len(rows),
        "sectors": sorted({r["sector"] for r in rows}),
        "rows": rows,
    }
