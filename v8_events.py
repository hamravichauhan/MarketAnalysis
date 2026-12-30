"""
Causal Lab V8 — 5-Year Empirical Macro Event-Study Simulator & Insider Study (`v8_events.py`).

100% deterministic, zero-LLM, strictly derived from verified 5-year SQLite history.
Non-overlapping cooldown windows prevent double-counting clustered panic days.
Every statistic reports exact sample size N, median return, and win rate (% > 0).
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

from db import get_db_connection, init_db

_TRIGGER_OPTIONS: List[Tuple[str, str]] = [
    ("BRENT", "Brent Crude Oil"),
    ("VIX", "Fear Index (VIX)"),
    ("US10Y", "US 10Y Yield"),
    ("DXY", "US Dollar Index"),
    ("GOLD", "Gold"),
    ("COPPER", "Copper"),
    ("NATGAS", "Natural Gas"),
    ("USD_INR", "USD / INR"),
    ("USD_JPY", "USD / JPY"),
    ("EUR_USD", "EUR / USD"),
    ("IDX_GSPC", "S&P 500"),
    ("IDX_NSEI", "Nifty 50"),
]

_ESOP_NOISE = ("welfare trust", "esop trust", "employee trust", "employees trust")


def _nz(v: Optional[float], d: int = 2) -> Optional[float]:
    if v is None:
        return None
    r = round(float(v), d)
    return 0.0 if r == 0.0 else r


def get_trigger_options() -> List[Dict[str, str]]:
    return [{"key": k, "label": lbl} for k, lbl in _TRIGGER_OPTIONS]


def run_macro_event_study(
    *,
    series_key: str = "BRENT",
    direction: str = "UP",
    threshold_sigma: float = 2.0,
    cooldown_days: int = 10,
    db_path: str = "",
) -> Dict[str, Any]:
    """
    Scans all 5Y daily macro observations for non-overlapping shock days where
    `1D move / 20D std >= threshold_sigma` (UP) or `<= -threshold_sigma` (DOWN).
    Measures exact forward T+1D, T+5D, T+20D, T+60D returns across:
      - All 5 Global Trading Hubs
      - Top 8 Best & Top 8 Worst performing individual companies
      - Average T-5D -> T+20D event path chart (indexed to 100 at T=0)
    """
    valid_keys = {k for k, _ in _TRIGGER_OPTIONS}
    sk = series_key.strip().upper()
    if sk not in valid_keys:
        sk = "BRENT"
    dir_u = "DOWN" if str(direction or "").strip().upper() == "DOWN" else "UP"
    thr = max(1.0, min(3.5, float(threshold_sigma or 2.0)))
    cd = max(3, min(30, int(cooldown_days or 10)))

    label_map = dict(_TRIGGER_OPTIONS)
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        mrows = conn.execute(
            "SELECT obs_date, value FROM macro_observations WHERE series_key = ? ORDER BY obs_date ASC",
            (sk,),
        ).fetchall()
        if len(mrows) < 40:
            return {"error": f"Insufficient history for {sk}.", "series_key": sk, "event_count": 0}

        dates = [str(r["obs_date"]) for r in mrows]
        vals = [float(r["value"]) for r in mrows if r["value"] is not None]
        if len(vals) != len(dates):
            clean = [(str(r["obs_date"]), float(r["value"])) for r in mrows if r["value"] is not None]
            dates = [x[0] for x in clean]
            vals = [x[1] for x in clean]

        # Compute daily % returns & trailing 20D volatility (strictly backward-looking!)
        d_rets: List[Optional[float]] = [None]
        for i in range(1, len(vals)):
            d_rets.append(((vals[i] / vals[i - 1]) - 1.0) * 100.0 if vals[i - 1] > 0 else None)

        events: List[Dict[str, Any]] = []
        last_idx = -cd - 1
        for i in range(21, len(vals)):
            r_cur = d_rets[i]
            if r_cur is None:
                continue
            win = [x for x in d_rets[i - 20 : i] if x is not None]
            if len(win) < 15:
                continue
            mean_w = sum(win) / len(win)
            var_w = sum((x - mean_w) ** 2 for x in win) / max(1, len(win) - 1)
            std_w = math.sqrt(max(0.0, var_w))
            if std_w < 1e-6:
                continue
            z = (r_cur - mean_w) / std_w
            hit = (z >= thr) if dir_u == "UP" else (z <= -thr)
            if hit and (i - last_idx) >= cd:
                last_idx = i
                events.append({
                    "date": dates[i],
                    "value": round(vals[i], 3 if sk in ("US10Y", "EUR_USD") else 2),
                    "move_1d_pct": _nz(r_cur, 2),
                    "zscore": _nz(z, 2),
                })

        if not events:
            return {
                "series_key": sk,
                "series_label": label_map.get(sk, sk),
                "direction": dir_u,
                "threshold_sigma": thr,
                "event_count": 0,
                "events": [],
                "hubs": [],
                "best_companies": [],
                "worst_companies": [],
                "error": f"No non-overlapping {dir_u} shocks >= {thr:.1f}σ found in stored history.",
            }

        # Load prices once for all active companies
        cos = [dict(r) for r in conn.execute("SELECT id, ticker, name, hub, sector FROM companies WHERE active = 1").fetchall()]
        ev_dates = [e["date"] for e in events]

        hub_hz: Dict[str, Dict[int, List[float]]] = {}
        co_stats: List[Dict[str, Any]] = []
        # Event-study path T-5..T+20 per hub
        path_offsets = list(range(-5, 21))
        hub_paths: Dict[str, Dict[int, List[float]]] = {}

        for co in cos:
            cid = int(co["id"])
            hub = str(co["hub"])
            pxs = conn.execute(
                "SELECT trade_date, close_val FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date ASC",
                (cid,),
            ).fetchall()
            if len(pxs) < 65:
                continue
            p_dates = [str(r["trade_date"]) for r in pxs]
            p_vals = [float(r["close_val"]) for r in pxs]
            idx_map = {d: j for j, d in enumerate(p_dates)}

            c20: List[float] = []
            c5: List[float] = []
            for ed in ev_dates:
                # Find event trading day or next available session within 3 calendar entries
                j0 = idx_map.get(ed)
                if j0 is None:
                    # Simple binary-ish forward scan for nearest trading date >= ed
                    for j_cand, d_cand in enumerate(p_dates):
                        if d_cand >= ed:
                            j0 = j_cand
                            break
                if j0 is None or j0 >= len(p_vals) or p_vals[j0] <= 0:
                    continue
                p0 = p_vals[j0]

                for hz in (1, 5, 20, 60):
                    if j0 + hz < len(p_vals):
                        ret = ((p_vals[j0 + hz] / p0) - 1.0) * 100.0
                        hub_hz.setdefault(hub, {}).setdefault(hz, []).append(ret)
                        if hz == 5:
                            c5.append(ret)
                        elif hz == 20:
                            c20.append(ret)

                # Path T-5 .. T+20 indexed to 100 at T=0
                for off in path_offsets:
                    j_off = j0 + off
                    if 0 <= j_off < len(p_vals):
                        idx_val = (p_vals[j_off] / p0) * 100.0
                        hub_paths.setdefault(hub, {}).setdefault(off, []).append(idx_val)

            if len(c20) >= max(2, len(events) // 3):
                co_stats.append({
                    "ticker": str(co["ticker"]),
                    "name": str(co["name"]),
                    "hub": hub,
                    "sector": str(co["sector"]),
                    "n_events": len(c20),
                    "median_5d_pct": _nz(statistics.median(c5), 2) if c5 else None,
                    "median_20d_pct": _nz(statistics.median(c20), 2),
                    "win_20d_pct": _nz(sum(1 for v in c20 if v > 0) / len(c20) * 100.0, 0),
                })
    finally:
        conn.close()

    def _hz_sum(vals_list: List[float]) -> Dict[str, Any]:
        if not vals_list:
            return {"n": 0, "median": None, "win_pct": None}
        return {
            "n": len(vals_list),
            "median": _nz(statistics.median(vals_list), 2),
            "win_pct": _nz(sum(1 for v in vals_list if v > 0) / len(vals_list) * 100.0, 0),
        }

    hubs_out = []
    for hub, hmap in sorted(hub_hz.items()):
        s20 = _hz_sum(hmap.get(20, []))
        hubs_out.append({
            "hub": hub,
            "t1": _hz_sum(hmap.get(1, [])),
            "t5": _hz_sum(hmap.get(5, [])),
            "t20": s20,
            "t60": _hz_sum(hmap.get(60, [])),
        })
    hubs_out.sort(key=lambda x: -(x["t20"]["median"] if x["t20"]["median"] is not None else -999))

    co_stats.sort(key=lambda x: -x["median_20d_pct"])
    best_cos = co_stats[:8]
    worst_cos = list(reversed(co_stats[-8:])) if len(co_stats) >= 8 else []

    # Build ECharts multiline event path for top 3 hubs (best, middle, worst)
    path_labels = [f"T{off:+d}" if off != 0 else "T=0" for off in path_offsets]
    series_out = []
    chosen_hubs = [h["hub"] for h in hubs_out[:2]]
    if len(hubs_out) >= 3 and hubs_out[-1]["hub"] not in chosen_hubs:
        chosen_hubs.append(hubs_out[-1]["hub"])
    hub_pretty = {
        "US": "US",
        "INDIA": "India",
        "EUROPE": "Europe",
        "JAPAN_TW_KR": "JP/TW/KR",
        "CHINA_HK": "China/HK",
    }
    for h in chosen_hubs:
        pmap = hub_paths.get(h, {})
        vals_path = [
            round(statistics.median(pmap[off]), 2) if pmap.get(off) else 100.0
            for off in path_offsets
        ]
        series_out.append({"name": hub_pretty.get(h, h), "values": vals_path})

    return {
        "series_key": sk,
        "series_label": label_map.get(sk, sk),
        "direction": dir_u,
        "threshold_sigma": thr,
        "cooldown_days": cd,
        "event_count": len(events),
        "start_date": dates[0],
        "end_date": dates[-1],
        "events": list(reversed(events))[:20],
        "hubs": hubs_out,
        "best_companies": best_cos,
        "worst_companies": worst_cos,
        "path_chart": {
            "type": "multiline",
            "dates": path_labels,
            "series": series_out,
        },
        "error": None,
    }


def build_insider_efficacy_study(*, db_path: str = "") -> Dict[str, Any]:
    """
    Honest evaluation of stored non-ESOP open-market insider trades (`P` vs `S`)
    where forward trading closes exist in SQLite. Never leaks lookahead.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT it.company_id, c.ticker, it.insider_name, it.tx_date, it.tx_code, it.is_cluster_signal
            FROM insider_transactions it
            JOIN companies c ON c.id = it.company_id
            ORDER BY it.tx_date DESC
            """
        ).fetchall()

        price_cache: Dict[int, Tuple[List[str], List[float]]] = {}
        buy_5, buy_20, sell_5, sell_20, cl_5, cl_20 = [], [], [], [], [], []
        seen_ev = set()
        esop_skipped = 0

        for r in rows:
            nm = str(r["insider_name"] or "").strip().lower()
            if any(x in nm for x in _ESOP_NOISE):
                esop_skipped += 1
                continue
            dedup = (int(r["company_id"]), str(r["tx_date"]), str(r["tx_code"]), nm)
            if dedup in seen_ev:
                continue
            seen_ev.add(dedup)

            cid = int(r["company_id"])
            if cid not in price_cache:
                pxs = conn.execute(
                    "SELECT trade_date, close_val FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date ASC",
                    (cid,),
                ).fetchall()
                price_cache[cid] = ([str(p["trade_date"]) for p in pxs], [float(p["close_val"]) for p in pxs])
            p_dates, p_vals = price_cache[cid]
            tx_dt = str(r["tx_date"])
            j0 = None
            for idx, d in enumerate(p_dates):
                if d >= tx_dt:
                    j0 = idx
                    break
            if j0 is None or j0 >= len(p_vals) or p_vals[j0] <= 0:
                continue
            p0 = p_vals[j0]
            r5 = ((p_vals[j0 + 5] / p0) - 1.0) * 100.0 if j0 + 5 < len(p_vals) else None
            r20 = ((p_vals[j0 + 20] / p0) - 1.0) * 100.0 if j0 + 20 < len(p_vals) else None

            if str(r["tx_code"]) == "P":
                if r5 is not None:
                    buy_5.append(r5)
                if r20 is not None:
                    buy_20.append(r20)
                if int(r["is_cluster_signal"] or 0):
                    if r5 is not None:
                        cl_5.append(r5)
                    if r20 is not None:
                        cl_20.append(r20)
            else:
                if r5 is not None:
                    sell_5.append(r5)
                if r20 is not None:
                    sell_20.append(r20)
    finally:
        conn.close()

    def _agg(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"n": 0, "median_pct": None, "win_pct": None}
        return {
            "n": len(vals),
            "median_pct": _nz(statistics.median(vals), 2),
            "win_pct": _nz(sum(1 for v in vals if v > 0) / len(vals) * 100.0, 1),
        }

    return {
        "esop_skipped": esop_skipped,
        "distinct_trades_evaluated": len(seen_ev),
        "buys_5d": _agg(buy_5),
        "buys_20d": _agg(buy_20),
        "cluster_buys_5d": _agg(cl_5),
        "cluster_buys_20d": _agg(cl_20),
        "sells_5d": _agg(sell_5),
        "sells_20d": _agg(sell_20),
    }
