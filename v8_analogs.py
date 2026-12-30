"""
Causal Lab V8 — Earnings Reaction & Historical Macro-Regime Analog Finder (`v8_analogs.py`).

100% deterministic, zero-LLM, strictly derived from verified 5-year SQLite data:
  1. Earnings Reaction & Post-Earnings Drift Study (from `earnings_calendar` + `market_prices_daily`)
  2. 5-Year Macro Regime Analog Finder (standardized Euclidean distance over
     VIX, US10Y, DXY, BRENT, COPPER, and S&P 20D momentum -> finds top 5 closest past dates
     and measures what actually happened over the NEXT 20D and 60D across all 5 hubs!).
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

from db import get_db_connection, init_db


def _nz(v: Optional[float], d: int = 2) -> Optional[float]:
    if v is None:
        return None
    r = round(float(v), d)
    return 0.0 if r == 0.0 else r


def build_earnings_reaction_study(*, db_path: str = "") -> Dict[str, Any]:
    """Evaluates real stored earnings dates against daily price bars (T-5->T0, T+1, T+5, T+20)."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT ec.company_id, c.ticker, c.name, c.hub, ec.earnings_date, ec.fiscal_quarter
            FROM earnings_calendar ec
            JOIN companies c ON c.id = ec.company_id
            ORDER BY ec.earnings_date DESC
            """
        ).fetchall()

        price_cache: Dict[int, Tuple[List[str], List[float], List[Optional[float]]]] = {}
        pre5, post1, post5, post20, surprise_abs = [], [], [], [], []
        samples: List[Dict[str, Any]] = []
        seen = set()

        for r in rows:
            cid = int(r["company_id"])
            edt = str(r["earnings_date"])
            if (cid, edt) in seen:
                continue
            seen.add((cid, edt))
            if cid not in price_cache:
                pxs = conn.execute(
                    "SELECT trade_date, close_val, atr_14_pct FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date ASC",
                    (cid,),
                ).fetchall()
                price_cache[cid] = (
                    [str(p["trade_date"]) for p in pxs],
                    [float(p["close_val"]) for p in pxs],
                    [float(p["atr_14_pct"]) if p["atr_14_pct"] is not None else None for p in pxs],
                )
            p_dates, p_vals, p_atrs = price_cache[cid]
            j0 = None
            for idx, d in enumerate(p_dates):
                if d >= edt:
                    j0 = idx
                    break
            if j0 is None or j0 < 5 or j0 + 1 >= len(p_vals) or p_vals[j0] <= 0:
                continue
            p_pre = p_vals[j0 - 5]
            p0 = p_vals[j0]
            p1 = p_vals[j0 + 1]
            r_pre5 = ((p0 / p_pre) - 1.0) * 100.0 if p_pre > 0 else None
            r_p1 = ((p1 / p0) - 1.0) * 100.0
            r_p5 = ((p_vals[j0 + 5] / p0) - 1.0) * 100.0 if j0 + 5 < len(p_vals) else None
            r_p20 = ((p_vals[j0 + 20] / p0) - 1.0) * 100.0 if j0 + 20 < len(p_vals) else None
            atr = p_atrs[j0]
            sig = (abs(r_p1) / atr) if (atr and atr > 0.1) else None

            if r_pre5 is not None:
                pre5.append(r_pre5)
            post1.append(r_p1)
            if r_p5 is not None:
                post5.append(r_p5)
            if r_p20 is not None:
                post20.append(r_p20)
            if sig is not None:
                surprise_abs.append(sig)
            samples.append({
                "ticker": str(r["ticker"]),
                "name": str(r["name"]),
                "hub": str(r["hub"]),
                "earnings_date": edt,
                "pre_5d_pct": _nz(r_pre5, 2),
                "post_1d_pct": _nz(r_p1, 2),
                "post_5d_pct": _nz(r_p5, 2),
                "post_20d_pct": _nz(r_p20, 2),
                "surprise_sigma": _nz(sig, 2),
            })
    finally:
        conn.close()

    def _agg(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"n": 0, "median_pct": None, "abs_median_pct": None, "win_pct": None}
        return {
            "n": len(vals),
            "median_pct": _nz(statistics.median(vals), 2),
            "abs_median_pct": _nz(statistics.median(abs(v) for v in vals), 2),
            "win_pct": _nz(sum(1 for v in vals if v > 0) / len(vals) * 100.0, 1),
        }

    samples.sort(key=lambda x: -(x["surprise_sigma"] if x["surprise_sigma"] is not None else 0.0))
    return {
        "events_evaluated": len(samples),
        "pre_5d": _agg(pre5),
        "post_1d": _agg(post1),
        "post_5d": _agg(post5),
        "post_20d": _agg(post20),
        "median_surprise_sigma": _nz(statistics.median(surprise_abs), 2) if surprise_abs else None,
        "biggest_moves": samples[:10],
    }


def find_macro_regime_analogs(
    *,
    top_k: int = 5,
    min_gap_days: int = 60,
    db_path: str = "",
) -> Dict[str, Any]:
    """
    Compares TODAY's macro vector `(VIX, US10Y, DXY, BRENT, COPPER, SPX_20D%)`
    against every historical trading day in our 5-year SQLite database using
    z-score standardized Euclidean distance. Returns the `top_k` closest non-overlapping
    past dates (at least `min_gap_days` apart & >=25 trading days before today)
    and what actually happened over the NEXT 20D and 60D!
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        series_keys = ["VIX", "US10Y", "DXY", "BRENT", "COPPER", "IDX_GSPC"]
        maps: Dict[str, Dict[str, float]] = {}
        for sk in series_keys:
            rows = conn.execute(
                "SELECT obs_date, value FROM macro_observations WHERE series_key = ? ORDER BY obs_date ASC",
                (sk,),
            ).fetchall()
            maps[sk] = {str(r["obs_date"]): float(r["value"]) for r in rows if r["value"] is not None and float(r["value"]) > 0}

        common_dates = sorted(set.intersection(*(set(maps[k].keys()) for k in series_keys)))
        if len(common_dates) < 120:
            return {"analogs": [], "error": "Insufficient overlapping macro history."}

        # Build feature vectors: level for VIX/US10Y/DXY/BRENT/COPPER + 20D return % for IDX_GSPC
        feats: List[Tuple[str, List[float]]] = []
        spx_list = [maps["IDX_GSPC"][d] for d in common_dates]
        for i in range(20, len(common_dates)):
            d = common_dates[i]
            spx_20 = ((spx_list[i] / spx_list[i - 20]) - 1.0) * 100.0
            feats.append((
                d,
                [
                    maps["VIX"][d],
                    maps["US10Y"][d],
                    maps["DXY"][d],
                    maps["BRENT"][d],
                    maps["COPPER"][d],
                    spx_20,
                ],
            ))

        # Standardize each dimension
        dim = 6
        means = [sum(f[1][j] for f in feats) / len(feats) for j in range(dim)]
        stds = [
            math.sqrt(sum((f[1][j] - means[j]) ** 2 for f in feats) / max(1, len(feats) - 1)) or 1.0
            for j in range(dim)
        ]

        today_dt, today_vec = feats[-1]
        today_z = [(today_vec[j] - means[j]) / stds[j] for j in range(dim)]

        # Score historical candidates strictly >= 60 index steps before today
        candidates: List[Tuple[float, int, str, List[float]]] = []
        for idx in range(0, len(feats) - 61):
            dt_i, vec_i = feats[idx]
            z_i = [(vec_i[j] - means[j]) / stds[j] for j in range(dim)]
            dist = math.sqrt(sum((today_z[j] - z_i[j]) ** 2 for j in range(dim)))
            candidates.append((dist, idx, dt_i, vec_i))
        candidates.sort(key=lambda x: x[0])

        selected: List[Tuple[float, int, str, List[float]]] = []
        for item in candidates:
            if all(abs(item[1] - s[1]) >= min_gap_days for s in selected):
                selected.append(item)
                if len(selected) >= top_k:
                    break

        # Forward returns of global indices after each analog date
        idx_series = [("IDX_GSPC", "S&P 500"), ("IDX_NSEI", "Nifty 50"), ("IDX_STOXX50E", "STOXX 50"), ("IDX_N225", "Nikkei 225")]
        idx_maps: Dict[str, List[Tuple[str, float]]] = {}
        for sk, _ in idx_series:
            rows = conn.execute(
                "SELECT obs_date, value FROM macro_observations WHERE series_key = ? ORDER BY obs_date ASC",
                (sk,),
            ).fetchall()
            idx_maps[sk] = [(str(r["obs_date"]), float(r["value"])) for r in rows if r["value"] is not None]
    finally:
        conn.close()

    def _fwd_ret(sk: str, dt0: str, steps: int) -> Optional[float]:
        arr = idx_maps.get(sk, [])
        j0 = None
        for idx, (d, _) in enumerate(arr):
            if d >= dt0:
                j0 = idx
                break
        if j0 is None or j0 + steps >= len(arr) or arr[j0][1] <= 0:
            return None
        return _nz(((arr[j0 + steps][1] / arr[j0][1]) - 1.0) * 100.0, 2)

    analogs: List[Dict[str, Any]] = []
    for dist, _, dt_i, vec_i in selected:
        similarity = round(max(0.0, min(99.0, 100.0 * math.exp(-dist * 0.45))), 1)
        analogs.append({
            "date": dt_i,
            "distance": round(dist, 2),
            "similarity_pct": similarity,
            "vix": round(vec_i[0], 2),
            "us10y": round(vec_i[1], 2),
            "dxy": round(vec_i[2], 2),
            "brent": round(vec_i[3], 2),
            "copper": round(vec_i[4], 2),
            "spx_20d_pct": _nz(vec_i[5], 2),
            "fwd_spx_20d": _fwd_ret("IDX_GSPC", dt_i, 20),
            "fwd_spx_60d": _fwd_ret("IDX_GSPC", dt_i, 60),
            "fwd_nifty_20d": _fwd_ret("IDX_NSEI", dt_i, 20),
            "fwd_nifty_60d": _fwd_ret("IDX_NSEI", dt_i, 60),
        })

    def _med(vals: List[Optional[float]]) -> Optional[float]:
        clean = [v for v in vals if v is not None]
        return _nz(statistics.median(clean), 2) if clean else None

    return {
        "today_date": today_dt,
        "today_vector": {
            "vix": round(today_vec[0], 2),
            "us10y": round(today_vec[1], 2),
            "dxy": round(today_vec[2], 2),
            "brent": round(today_vec[3], 2),
            "copper": round(today_vec[4], 2),
            "spx_20d_pct": _nz(today_vec[5], 2),
        },
        "window_days": len(feats),
        "analogs": analogs,
        "median_outcomes": {
            "spx_20d_pct": _med([a["fwd_spx_20d"] for a in analogs]),
            "spx_60d_pct": _med([a["fwd_spx_60d"] for a in analogs]),
            "nifty_20d_pct": _med([a["fwd_nifty_20d"] for a in analogs]),
            "nifty_60d_pct": _med([a["fwd_nifty_60d"] for a in analogs]),
        },
        "error": None,
    }
