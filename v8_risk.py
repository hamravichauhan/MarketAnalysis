"""
Causal Lab V8 — Institutional Risk Geometry, Seasonality, Portfolio Stress Lab,
Sector Relative Strength (RRG), and Markdown Research Tear-Sheet Engine (`v8_risk.py`).

100% deterministic pure Python, $0/month, zero external LLM APIs, zero invented numbers.
Every figure is computed strictly from verified 5-year SQLite daily price & macro series.
"""

from __future__ import annotations

import math
import statistics
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from db import get_db_connection, init_db
import v8_analytics

_MONTH_NAMES = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _nz(v: Optional[float], d: int = 2) -> Optional[float]:
    if v is None:
        return None
    r = round(float(v), d)
    return 0.0 if r == 0.0 else r


def _max_drawdown(closes: List[Tuple[str, float]]) -> Dict[str, Any]:
    if len(closes) < 2:
        return {"max_dd_pct": None, "current_dd_pct": None, "peak_date": "", "trough_date": ""}
    peak = closes[0][1]
    peak_dt = closes[0][0]
    max_dd = 0.0
    best_peak_dt = peak_dt
    best_trough_dt = peak_dt
    for dt, px in closes:
        if px <= 0:
            continue
        if px > peak:
            peak = px
            peak_dt = dt
        dd = ((px / peak) - 1.0) * 100.0
        if dd < max_dd:
            max_dd = dd
            best_peak_dt = peak_dt
            best_trough_dt = dt
    cur_dd = ((closes[-1][1] / peak) - 1.0) * 100.0 if peak > 0 else 0.0
    return {
        "max_dd_pct": _nz(max_dd, 1),
        "current_dd_pct": _nz(cur_dd, 1),
        "peak_date": best_peak_dt,
        "trough_date": best_trough_dt,
    }


def _daily_returns(closes: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    for i in range(1, len(closes)):
        c0 = closes[i - 1][1]
        c1 = closes[i][1]
        if c0 > 0 and c1 > 0:
            out.append((closes[i][0], (c1 / c0) - 1.0))
    return out


def _risk_stats_from_returns(rets: List[float], rf_annual: float = 0.0) -> Dict[str, Any]:
    if len(rets) < 20:
        return {
            "n_days": len(rets),
            "ann_return_pct": None,
            "ann_vol_pct": None,
            "sharpe": None,
            "sortino": None,
            "var_95_pct": None,
            "cvar_95_pct": None,
            "best_day_pct": None,
            "worst_day_pct": None,
        }
    mean_d = sum(rets) / len(rets)
    var_d = sum((r - mean_d) ** 2 for r in rets) / max(1, len(rets) - 1)
    std_d = math.sqrt(max(0.0, var_d))
    ann_ret = mean_d * 252.0
    ann_vol = std_d * math.sqrt(252.0)

    rf_d = rf_annual / 252.0
    excess_d = mean_d - rf_d
    sharpe = (excess_d / std_d) * math.sqrt(252.0) if std_d > 1e-8 else None

    downside = [min(0.0, r - rf_d) for r in rets]
    dd_std = math.sqrt(sum(d * d for d in downside) / len(downside))
    sortino = (excess_d / dd_std) * math.sqrt(252.0) if dd_std > 1e-8 else None

    sorted_r = sorted(rets)
    idx_5 = max(0, min(len(sorted_r) - 1, int(math.floor(len(sorted_r) * 0.05))))
    var_95 = sorted_r[idx_5] * 100.0
    tail = sorted_r[: idx_5 + 1]
    cvar_95 = (sum(tail) / len(tail)) * 100.0 if tail else var_95

    return {
        "n_days": len(rets),
        "ann_return_pct": _nz(ann_ret * 100.0, 1),
        "ann_vol_pct": _nz(ann_vol * 100.0, 1),
        "sharpe": _nz(sharpe, 2),
        "sortino": _nz(sortino, 2),
        "var_95_pct": _nz(var_95, 2),
        "cvar_95_pct": _nz(cvar_95, 2),
        "best_day_pct": _nz(max(rets) * 100.0, 2),
        "worst_day_pct": _nz(min(rets) * 100.0, 2),
    }


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    n = len(xs)
    if n < 15 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def compute_company_risk_profile(company_id: int, *, db_path: str = "") -> Dict[str, Any]:
    """Full 5Y + 1Y Risk Geometry, Volatility Regime & Monthly Seasonality for one company."""
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT trade_date, close_val FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date ASC",
            (int(company_id),),
        ).fetchall()
    finally:
        conn.close()

    closes = [(str(r["trade_date"]), float(r["close_val"])) for r in rows if r["close_val"] is not None and float(r["close_val"]) > 0]
    if len(closes) < 30:
        return {"available": False, "n_days": len(closes)}

    rets_all = _daily_returns(closes)
    rets_1y = rets_all[-252:]
    rets_60d = rets_all[-60:]

    stats_5y = _risk_stats_from_returns([r for _, r in rets_all], rf_annual=0.0)
    stats_1y = _risk_stats_from_returns([r for _, r in rets_1y], rf_annual=0.0)
    stats_60 = _risk_stats_from_returns([r for _, r in rets_60d], rf_annual=0.0)

    vol_ratio = None
    vol_regime = "Normal"
    if stats_60["ann_vol_pct"] and stats_1y["ann_vol_pct"] and stats_1y["ann_vol_pct"] > 0:
        vol_ratio = round(stats_60["ann_vol_pct"] / stats_1y["ann_vol_pct"], 2)
        if vol_ratio >= 1.25:
            vol_regime = "Expanding"
        elif vol_ratio <= 0.80:
            vol_regime = "Contracting"

    dd_5y = _max_drawdown(closes)
    dd_1y = _max_drawdown(closes[-252:])

    # Monthly seasonality from full 5Y history (group closing price by YYYY-MM)
    month_end: Dict[str, float] = {}
    for dt, px in closes:
        month_end[dt[:7]] = px
    ym_sorted = sorted(month_end.keys())
    by_month: Dict[int, List[float]] = {m: [] for m in range(1, 13)}
    for i in range(1, len(ym_sorted)):
        prev_ym, cur_ym = ym_sorted[i - 1], ym_sorted[i]
        p0, p1 = month_end[prev_ym], month_end[cur_ym]
        if p0 > 0:
            m_num = int(cur_ym[5:7])
            by_month[m_num].append(((p1 / p0) - 1.0) * 100.0)

    seasonality = []
    for m in range(1, 13):
        vals = by_month[m]
        seasonality.append({
            "month": m,
            "label": _MONTH_NAMES[m],
            "n_years": len(vals),
            "median_pct": _nz(statistics.median(vals), 1) if vals else None,
            "win_rate_pct": _nz(sum(1 for v in vals if v > 0) / len(vals) * 100.0, 0) if vals else None,
        })

    valid_m = [s for s in seasonality if s["n_years"] >= 2 and s["median_pct"] is not None]
    best_m = max(valid_m, key=lambda x: x["median_pct"]) if valid_m else None
    worst_m = min(valid_m, key=lambda x: x["median_pct"]) if valid_m else None
    cur_m_num = int(closes[-1][0][5:7])
    cur_m_stat = seasonality[cur_m_num - 1] if 1 <= cur_m_num <= 12 else None

    # Underwater drawdown curve (sampled every ~5 trading days to stay ultra compact)
    uw_dates: List[str] = []
    uw_vals: List[float] = []
    run_peak = closes[0][1]
    for i, (dt, px) in enumerate(closes):
        if px > run_peak:
            run_peak = px
        if i % 5 == 0 or i == len(closes) - 1:
            dd_pt = ((px / run_peak) - 1.0) * 100.0 if run_peak > 0 else 0.0
            uw_dates.append(dt)
            uw_vals.append(_nz(dd_pt, 1) or 0.0)
    underwater_chart = {
        "type": "line",
        "label": "Drawdown from 5Y Peak (%)",
        "dates": uw_dates,
        "values": uw_vals,
    }

    season_chart = {
        "type": "bar",
        "labels": [s["label"] for s in seasonality],
        "values": [s["median_pct"] if s["median_pct"] is not None else 0.0 for s in seasonality],
        "unit": "%",
    }

    return {
        "available": True,
        "start_date": closes[0][0],
        "end_date": closes[-1][0],
        "n_days": len(closes),
        "risk_5y": stats_5y,
        "risk_1y": stats_1y,
        "vol_60d_pct": stats_60["ann_vol_pct"],
        "vol_ratio_60_252": vol_ratio,
        "vol_regime": vol_regime,
        "dd_5y": dd_5y,
        "dd_1y": dd_1y,
        "underwater_chart": underwater_chart,
        "seasonality": seasonality,
        "seasonality_chart": season_chart,
        "best_month": best_m,
        "worst_month": worst_m,
        "current_month": cur_m_stat,
    }


def build_peer_comparison_snapshot(
    company_id: int,
    peer_tickers: List[str],
    *,
    db_path: str = "",
) -> List[Dict[str, Any]]:
    """Compact side-by-side Peer Snapshot for a company and up to 4 tracked competitors."""
    clean_peers = [str(t).strip().upper() for t in (peer_tickers or []) if str(t).strip()][:4]
    conn = get_db_connection(db_path)
    try:
        base_row = conn.execute(
            "SELECT id, ticker, name, hub FROM companies WHERE id = ? LIMIT 1",
            (int(company_id),),
        ).fetchone()
        if not base_row:
            return []
        rows = [dict(base_row)]
        if clean_peers:
            ph = ",".join("?" for _ in clean_peers)
            p_rows = conn.execute(
                f"SELECT id, ticker, name, hub FROM companies WHERE active = 1 AND id != ? AND UPPER(ticker) IN ({ph})",
                [int(company_id)] + clean_peers,
            ).fetchall()
            rows.extend(dict(r) for r in p_rows)
        if len(rows) < 2:
            return []

        out: List[Dict[str, Any]] = []
        for r in rows:
            cid = int(r["id"])
            pxs = conn.execute(
                "SELECT close_val, return_1d_pct, return_5d_pct, dist_200d_pct FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date DESC LIMIT 253",
                (cid,),
            ).fetchall()
            if not pxs:
                continue
            cur_p = float(pxs[0]["close_val"])
            ret_1y = _nz(((cur_p / float(pxs[-1]["close_val"])) - 1.0) * 100.0, 1) if len(pxs) >= 200 and float(pxs[-1]["close_val"]) > 0 else None
            rk = compute_company_risk_profile(cid, db_path=db_path)
            qs = v8_analytics.compute_company_quality_score(cid, ticker=str(r["ticker"]), db_path=db_path)
            out.append({
                "ticker": str(r["ticker"]),
                "name": str(r["name"]),
                "hub": str(r["hub"]),
                "is_self": cid == int(company_id),
                "ret_1d_pct": _nz(pxs[0]["return_1d_pct"], 2) if pxs[0]["return_1d_pct"] is not None else None,
                "ret_5d_pct": _nz(pxs[0]["return_5d_pct"], 2) if pxs[0]["return_5d_pct"] is not None else None,
                "ret_1y_pct": ret_1y,
                "dist_200d_pct": _nz(pxs[0]["dist_200d_pct"], 1) if pxs[0]["dist_200d_pct"] is not None else None,
                "vol_1y_pct": rk["risk_1y"]["ann_vol_pct"] if rk.get("available") else None,
                "max_dd_1y_pct": rk["dd_1y"]["max_dd_pct"] if rk.get("available") else None,
                "quality_score": qs.get("overall_score"),
            })
        return out
    finally:
        conn.close()


def analyze_portfolio_stress(tickers: List[str], *, db_path: str = "") -> Dict[str, Any]:
    """
    Equal-weight Portfolio / Watchlist Stress-Test & Hidden-Correlation Analyzer.
    Uses strictly verified 5Y daily closing prices and macro series:
      - Portfolio annualized vol, 1Y Max Drawdown, VaR 95%, CVaR 95%
      - Diversification Benefit (% vol shaved off vs. average single holding)
      - Sector & Hub concentration alerts
      - Pairwise correlation matrix (flags hidden duplicate bets where r >= 0.70)
      - Empirical Macro Shock Replay (worst 5% Oil/VIX/US10Y days in last 5 years)
      - 1-Year Equal-Weight Equity Curve vs. S&P 500
    """
    clean_tks = []
    seen = set()
    for t in tickers:
        tu = str(t or "").strip().upper()
        if tu and tu not in seen:
            seen.add(tu)
            clean_tks.append(tu)
        if len(clean_tks) >= 12:
            break

    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        if not clean_tks:
            return {"count": 0, "tickers": [], "error": "Select at least 2 tracked companies."}

        placeholders = ",".join("?" for _ in clean_tks)
        co_rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT id, ticker, name, hub, sector FROM companies WHERE active = 1 AND UPPER(ticker) IN ({placeholders})",
                clean_tks,
            ).fetchall()
        ]
        if not co_rows:
            return {"count": 0, "tickers": [], "error": "No matching active companies found."}

        ret_maps: Dict[str, Dict[str, float]] = {}
        single_vols: List[float] = []
        holdings: List[Dict[str, Any]] = []
        for co in co_rows:
            tk = str(co["ticker"])
            pxs = [
                (str(r["trade_date"]), float(r["close_val"]))
                for r in conn.execute(
                    "SELECT trade_date, close_val FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date ASC",
                    (int(co["id"]),),
                ).fetchall()
                if r["close_val"] is not None and float(r["close_val"]) > 0
            ]
            drm = dict(_daily_returns(pxs))
            ret_maps[tk] = drm
            rs_1y = _risk_stats_from_returns([v for _, v in sorted(drm.items())[-252:]])
            if rs_1y["ann_vol_pct"] is not None:
                single_vols.append(float(rs_1y["ann_vol_pct"]))
            holdings.append({
                "ticker": tk,
                "name": str(co["name"]),
                "hub": str(co["hub"]),
                "sector": str(co["sector"]),
                "ann_vol_1y_pct": rs_1y["ann_vol_pct"],
                "sharpe_1y": rs_1y["sharpe"],
                "var_95_1y_pct": rs_1y["var_95_pct"],
            })

        # S&P 500 + macro shock series for historical stress replay
        macro_ret_maps: Dict[str, Dict[str, float]] = {}
        for sk in ("IDX_GSPC", "BRENT", "VIX", "US10Y", "DXY"):
            mrows = [
                (str(r["obs_date"]), float(r["value"]))
                for r in conn.execute(
                    "SELECT obs_date, value FROM macro_observations WHERE series_key = ? ORDER BY obs_date ASC",
                    (sk,),
                ).fetchall()
                if r["value"] is not None and float(r["value"]) > 0
            ]
            macro_ret_maps[sk] = dict(_daily_returns(mrows))
    finally:
        conn.close()

    tks = [h["ticker"] for h in holdings]
    # Union of dates where >= 50% of holdings traded (handles holiday gaps across US/IN/EU/JP/HK cleanly)
    all_dates = sorted({d for m in ret_maps.values() for d in m.keys()})
    port_rets: List[Tuple[str, float]] = []
    min_need = max(1, (len(tks) + 1) // 2)
    for dt in all_dates:
        vals = [ret_maps[tk][dt] for tk in tks if dt in ret_maps[tk]]
        if len(vals) >= min_need:
            port_rets.append((dt, sum(vals) / len(vals)))

    port_1y = port_rets[-252:]
    p_stats_1y = _risk_stats_from_returns([r for _, r in port_1y])
    p_stats_5y = _risk_stats_from_returns([r for _, r in port_rets])

    # Build equity curve indexed to 100 over last 252 trading days
    eq_dates: List[str] = []
    eq_port: List[float] = []
    eq_spx: List[float] = []
    p_val = 100.0
    s_val = 100.0
    spx_map = macro_ret_maps.get("IDX_GSPC", {})
    p_closes_1y: List[Tuple[str, float]] = []
    for dt, r in port_1y:
        p_val *= (1.0 + r)
        if dt in spx_map:
            s_val *= (1.0 + spx_map[dt])
        eq_dates.append(dt)
        eq_port.append(round(p_val, 2))
        eq_spx.append(round(s_val, 2))
        p_closes_1y.append((dt, p_val))
    dd_1y = _max_drawdown(p_closes_1y)

    # Diversification benefit (% vol reduction vs avg single stock)
    avg_single_vol = (sum(single_vols) / len(single_vols)) if single_vols else None
    div_benefit_pct = None
    if avg_single_vol and p_stats_1y["ann_vol_pct"] is not None and avg_single_vol > 0:
        div_benefit_pct = _nz((1.0 - (p_stats_1y["ann_vol_pct"] / avg_single_vol)) * 100.0, 1)

    # Sector & Hub concentration
    sec_counts: Dict[str, int] = {}
    hub_counts: Dict[str, int] = {}
    for h in holdings:
        sec_counts[h["sector"]] = sec_counts.get(h["sector"], 0) + 1
        hub_counts[h["hub"]] = hub_counts.get(h["hub"], 0) + 1
    alerts: List[str] = []
    for sec, cnt in sorted(sec_counts.items(), key=lambda x: -x[1]):
        pct = round(cnt / len(holdings) * 100)
        if len(holdings) >= 3 and pct >= 50:
            alerts.append(f"High industry concentration: {pct}% in {sec}")
    for hub, cnt in sorted(hub_counts.items(), key=lambda x: -x[1]):
        pct = round(cnt / len(holdings) * 100)
        if len(holdings) >= 3 and pct >= 70:
            alerts.append(f"Regional concentration: {pct}% in {hub.replace('_', ' / ')}")

    # Pairwise correlations (last 252 overlapping days)
    corr_matrix: List[Dict[str, Any]] = []
    high_corr_pairs: List[Dict[str, Any]] = []
    for i, t1 in enumerate(tks):
        row_cells = []
        for j, t2 in enumerate(tks):
            if i == j:
                row_cells.append(1.0)
                continue
            common = sorted(set(ret_maps[t1].keys()) & set(ret_maps[t2].keys()))[-252:]
            r = _pearson([ret_maps[t1][d] for d in common], [ret_maps[t2][d] for d in common])
            rv = _nz(r, 2) if r is not None else None
            row_cells.append(rv)
            if i < j and rv is not None and rv >= 0.65:
                high_corr_pairs.append({"a": t1, "b": t2, "r": rv})
        corr_matrix.append({"ticker": t1, "cells": row_cells})
    high_corr_pairs.sort(key=lambda x: -x["r"])
    for hp in high_corr_pairs[:2]:
        alerts.append(f"Hidden overlap: {hp['a']} & {hp['b']} moved tightly together (r={hp['r']:+.2f})")

    # Empirical Macro Stress Replay (worst/largest 5% shocks in 5Y history)
    stress_tests: List[Dict[str, Any]] = []
    p_map = dict(port_rets)
    for sk, lbl, tail_high in (
        ("VIX", "VIX Spike (top 5% jumps)", True),
        ("BRENT", "Oil Spike (top 5% jumps)", True),
        ("BRENT", "Oil Crash (worst 5% drops)", False),
        ("US10Y", "US 10Y Yield Spike (top 5%)", True),
        ("IDX_GSPC", "S&P 500 Selloff (worst 5%)", False),
    ):
        mm = macro_ret_maps.get(sk, {})
        common = sorted(set(p_map.keys()) & set(mm.keys()))
        if len(common) < 60:
            continue
        ordered = sorted(((mm[d], d) for d in common), reverse=tail_high)
        k = max(5, len(ordered) // 20)
        shock_days = ordered[:k]
        p_on_shocks = [p_map[d] * 100.0 for _, d in shock_days]
        s_on_shocks = [spx_map[d] * 100.0 for _, d in shock_days if d in spx_map]
        stress_tests.append({
            "scenario": lbl,
            "n_days": len(shock_days),
            "avg_port_pct": _nz(sum(p_on_shocks) / len(p_on_shocks), 2),
            "avg_spx_pct": _nz(sum(s_on_shocks) / len(s_on_shocks), 2) if s_on_shocks else None,
            "worst_port_pct": _nz(min(p_on_shocks), 2),
        })

    # Total 1Y return vs S&P
    port_ret_1y_pct = _nz(p_val - 100.0, 2)
    spx_ret_1y_pct = _nz(s_val - 100.0, 2)

    return {
        "count": len(holdings),
        "tickers": tks,
        "holdings": holdings,
        "port_1y": p_stats_1y,
        "port_5y": p_stats_5y,
        "dd_1y": dd_1y,
        "avg_single_vol_pct": _nz(avg_single_vol, 1),
        "diversification_benefit_pct": div_benefit_pct,
        "port_ret_1y_pct": port_ret_1y_pct,
        "spx_ret_1y_pct": spx_ret_1y_pct,
        "alerts": alerts,
        "high_corr_pairs": high_corr_pairs[:8],
        "corr_matrix": corr_matrix,
        "stress_tests": stress_tests,
        "sector_split": [{"label": k, "count": v, "pct": round(v / len(holdings) * 100)} for k, v in sorted(sec_counts.items(), key=lambda x: -x[1])],
        "hub_split": [{"label": k, "count": v, "pct": round(v / len(holdings) * 100)} for k, v in sorted(hub_counts.items(), key=lambda x: -x[1])],
        "equity_chart": {
            "type": "multiline",
            "dates": eq_dates,
            "series": [
                {"name": f"Equal-Weight Basket ({len(holdings)})", "values": eq_port},
                {"name": "S&P 500 ($100)", "values": eq_spx},
            ],
        },
    }


def build_relative_strength_matrix(*, db_path: str = "") -> Dict[str, Any]:
    """
    Relative Rotation / Strength Leaderboard for all 15 industries vs. global 150-stock median:
    Computes 20D (~1M) and 60D (~3M) excess return vs. the equal-weight global universe
    and assigns classic RRG quadrant: LEADING, IMPROVING, WEAKENING, or LAGGING.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        cos = [dict(r) for r in conn.execute("SELECT id, sector FROM companies WHERE active = 1").fetchall()]
        sec_20: Dict[str, List[float]] = {}
        sec_60: Dict[str, List[float]] = {}
        uni_20: List[float] = []
        uni_60: List[float] = []
        for co in cos:
            pxs = conn.execute(
                "SELECT close_val FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date DESC LIMIT 65",
                (int(co["id"]),),
            ).fetchall()
            if len(pxs) < 22:
                continue
            cur = float(pxs[0]["close_val"])
            p20 = float(pxs[20]["close_val"])
            if p20 > 0:
                r20 = ((cur / p20) - 1.0) * 100.0
                sec_20.setdefault(str(co["sector"]), []).append(r20)
                uni_20.append(r20)
            if len(pxs) >= 61:
                p60 = float(pxs[60]["close_val"])
                if p60 > 0:
                    r60 = ((cur / p60) - 1.0) * 100.0
                    sec_60.setdefault(str(co["sector"]), []).append(r60)
                    uni_60.append(r60)
    finally:
        conn.close()

    base_20 = statistics.median(uni_20) if uni_20 else 0.0
    base_60 = statistics.median(uni_60) if uni_60 else 0.0
    items: List[Dict[str, Any]] = []
    for sec in sorted(sec_20.keys()):
        m20 = statistics.median(sec_20[sec])
        m60 = statistics.median(sec_60.get(sec, [m20]))
        ex20 = m20 - base_20
        ex60 = m60 - base_60
        if ex60 >= 0 and ex20 >= 0:
            quad = "LEADING"
        elif ex60 < 0 and ex20 >= 0:
            quad = "IMPROVING"
        elif ex60 >= 0 and ex20 < 0:
            quad = "WEAKENING"
        else:
            quad = "LAGGING"
        items.append({
            "sector": sec,
            "n_stocks": len(sec_20[sec]),
            "ret_20d_pct": _nz(m20, 2),
            "ret_60d_pct": _nz(m60, 2),
            "excess_20d_pct": _nz(ex20, 2),
            "excess_60d_pct": _nz(ex60, 2),
            "quadrant": quad,
        })
    items.sort(key=lambda x: -(x["excess_20d_pct"] or 0.0))
    return {
        "universe_median_20d_pct": _nz(base_20, 2),
        "universe_median_60d_pct": _nz(base_60, 2),
        "sectors": items,
    }


def build_company_tearsheet_markdown(ticker: str, *, db_path: str = "") -> Optional[str]:
    """Generates a crisp, Number-Locked Markdown Research Tear Sheet for any tracked company."""
    conn = get_db_connection(db_path)
    try:
        co = conn.execute(
            "SELECT * FROM companies WHERE UPPER(ticker) = UPPER(?) LIMIT 1",
            (ticker.strip(),),
        ).fetchone()
        if not co:
            return None
        co_d = dict(co)
        cid = int(co_d["id"])
        px = conn.execute(
            "SELECT trade_date, close_val, return_1d_pct, return_5d_pct, dist_200d_pct, atr_14_pct FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date DESC LIMIT 1",
            (cid,),
        ).fetchone()
        dos = conn.execute(
            "SELECT headline, direction, primary_mechanism, priced_in_status, counter_thesis, invalidation_trigger, confluence_score FROM causal_dossiers WHERE company_id = ? ORDER BY confluence_score DESC, id DESC LIMIT 1",
            (cid,),
        ).fetchone()
    finally:
        conn.close()

    qs = v8_analytics.compute_company_quality_score(cid, ticker=str(co_d["ticker"]), db_path=db_path)
    tr = v8_analytics.build_company_track_record(cid, ticker=str(co_d["ticker"]), db_path=db_path)
    rk = compute_company_risk_profile(cid, db_path=db_path)

    lines = [
        f"# {co_d['name']} ({co_d['ticker']}) — Research Tear Sheet",
        "",
        f"> Generated deterministically by Causal Lab V8 (Research only — NOT financial advice).",
        f"> **Hub:** {co_d['hub']} · **Industry:** {co_d['sector']} · **Exchange:** {co_d['exchange']}",
        "",
    ]
    if px:
        lines += [
            "## 1. Latest Price Snapshot",
            f"- **Close ({px['trade_date']}):** {px['close_val']:.2f}",
            f"- **1D / 5D:** {(px['return_1d_pct'] or 0):+.2f}% / {(px['return_5d_pct'] or 0):+.2f}%",
            f"- **vs. 200D Average:** {(px['dist_200d_pct'] or 0):+.1f}% · **Typical Daily Swing (ATR-14):** {(px['atr_14_pct'] or 0):.2f}%",
            "",
        ]
    if qs and qs.get("overall_score") is not None:
        lines += [
            f"## 2. Evidence & Quality Score: **{qs['overall_score']}/100** ({qs['coverage_count']}/{qs['coverage_total']} pillars)",
        ]
        for pl in qs["pillars"]:
            sc_s = f"{pl['score']}/100" if pl["score"] is not None else "N/A"
            lines.append(f"- **{pl['name']}:** {sc_s} — {pl['detail']}")
        lines.append("")
    if rk.get("available"):
        r1 = rk["risk_1y"]
        r5 = rk["risk_5y"]
        lines += [
            f"## 3. Risk Geometry & Drawdown ({rk['start_date']} → {rk['end_date']}, {rk['n_days']} days)",
            f"- **1Y / 5Y Annualized Volatility:** {r1['ann_vol_pct']}% / {r5['ann_vol_pct']}% (60D regime: **{rk['vol_regime']}**, ratio {rk['vol_ratio_60_252']}x)",
            f"- **1Y / 5Y Max Drawdown:** {rk['dd_1y']['max_dd_pct']}% / {rk['dd_5y']['max_dd_pct']}% (Current vs peak: {rk['dd_5y']['current_dd_pct']}%)",
            f"- **Daily Tail Risk (5Y):** VaR 95% = {r5['var_95_pct']}% · CVaR 95% (avg worst 5% day) = {r5['cvar_95_pct']}%",
            f"- **Risk-Adjusted (5Y, 0% RF):** Sharpe = {r5['sharpe']} · Sortino = {r5['sortino']}",
        ]
        if rk.get("best_month") and rk.get("worst_month"):
            lines.append(f"- **Seasonality (5Y median):** Best = **{rk['best_month']['label']}** ({rk['best_month']['median_pct']:+.1f}%) · Worst = **{rk['worst_month']['label']}** ({rk['worst_month']['median_pct']:+.1f}%)")
        lines.append("")
    if dos:
        lines += [
            "## 4. Top Stored Catalyst",
            f"- **Headline:** {dos['headline']}",
            f"- **Direction:** {dos['direction']} · **Driver:** {dos['primary_mechanism']} · **Priced-in:** {dos['priced_in_status']}",
            f"- **Counter-thesis:** {dos['counter_thesis']}",
            f"- **Invalidation trigger:** {dos['invalidation_trigger']}",
            "",
        ]
    lines += [
        "## 5. Immutable Forward Track Record",
        f"- **Logged Calls:** {tr['total_calls']} · **Settled:** {tr['graded_calls']} · **Hit Rate:** {tr['hit_rate_pct']}% · **Median Alpha:** {tr['median_alpha_pct']}%",
        "",
    ]
    return "\n".join(lines)
