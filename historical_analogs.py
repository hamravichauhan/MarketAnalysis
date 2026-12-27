"""
Causal Lab — Stage 2 (Phase 4B) 5-Year Historical Analog Finder & Deterministic Base Rates.

STRICT SEPARATION RULE:
- Never mixes historical analogs or 5-year deterministic base rates into `paper_hypotheses`
  or `hypothesis_grades` (which remain 100% forward out-of-sample with zero lookahead bias).
- Uses our 5-year verified `macro_observations` + `market_prices_daily` database to compute
  transparent historical base rates (e.g., >2σ Brent/Copper/DXY/VIX shocks) and retrieve the
  top 3–5 closest historical event analogs with verified T+1d/5d/20d/60d excess alpha.
"""

import json
import math
import re
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import config as _cfg
from db import get_db_connection, init_db, utc_now_iso

ANALOG_MACRO_SERIES: List[Tuple[str, str]] = [
    ("BRENT", "brent_crude"),
    ("COPPER", "copper_metals"),
    ("GOLD", "gold"),
    ("USD_INR", "usd_inr"),
    ("USD_JPY", "usd_jpy"),
    ("US10Y", "us_10y_yield"),
    ("DXY", "us_dollar_dxy"),
    ("VIX", "volatility_vix"),
]


def _forward_excess_alpha(
    stock_dates: List[str],
    stock_closes: List[float],
    bench_by_date: Dict[str, float],
    bench_dates: List[str],
    t0_idx: int,
    horizon: int,
) -> Optional[float]:
    if t0_idx + horizon >= len(stock_dates):
        return None
    sp0 = stock_closes[t0_idx]
    spn = stock_closes[t0_idx + horizon]
    if sp0 <= 0:
        return None
    d0 = stock_dates[t0_idx]
    dn = stock_dates[t0_idx + horizon]

    def _bench_at_or_before(d: str) -> Optional[float]:
        if d in bench_by_date:
            return bench_by_date[d]
        # Binary-style scan backwards from nearest <= d
        lo, hi = 0, len(bench_dates) - 1
        ans = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if bench_dates[mid] <= d:
                ans = bench_dates[mid]
                lo = mid + 1
            else:
                hi = mid - 1
        return bench_by_date.get(ans) if ans else None

    bp0 = _bench_at_or_before(d0)
    bpn = _bench_at_or_before(dn)
    if not bp0 or not bpn or bp0 <= 0:
        return None

    st_ret = ((spn - sp0) / sp0) * 100.0
    bm_ret = ((bpn - bp0) / bp0) * 100.0
    return round(st_ret - bm_ret, 3)


def compute_5y_macro_shock_base_rates(
    *,
    db_path: str = "",
    z_threshold: float = 2.0,
    cooldown_days: int = 10,
) -> Dict[str, int]:
    """
    Computes 5-year deterministic base rates across all historical >= 2σ macro shocks
    for every watchlist company strongly exposed to that macro factor (|weight| >= 2,
    or top hub flagships for VIX). Persists into `historical_analog_base_rates`.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    rates_written = 0

    try:
        # Preload benchmark closes
        benchmarks: Dict[str, Tuple[List[str], Dict[str, float]]] = {}
        for sk_row in conn.execute("SELECT DISTINCT benchmark_series_key FROM companies WHERE active = 1").fetchall():
            bkey = str(sk_row["benchmark_series_key"])
            b_rows = conn.execute(
                "SELECT obs_date, value FROM macro_observations WHERE series_key = ? ORDER BY obs_date ASC",
                (bkey,),
            ).fetchall()
            bdates = [str(r["obs_date"]) for r in b_rows]
            bmap = {str(r["obs_date"]): float(r["value"]) for r in b_rows}
            benchmarks[bkey] = (bdates, bmap)

        # Find de-clustered 5Y macro shock episodes (>= 2σ, 10-day cooldown per direction)
        shock_episodes: Dict[Tuple[str, str], List[str]] = {}
        for skey, _ch in ANALOG_MACRO_SERIES:
            m_rows = conn.execute(
                """
                SELECT obs_date, change_1d_pct, zscore_20d
                FROM macro_observations
                WHERE series_key = ? AND zscore_20d IS NOT NULL AND ABS(zscore_20d) >= ?
                ORDER BY obs_date ASC
                """,
                (skey, z_threshold),
            ).fetchall()
            last_dt_by_dir: Dict[str, Optional[datetime]] = {"UP": None, "DOWN": None}
            for mr in m_rows:
                od = str(mr["obs_date"])
                c1 = float(mr["change_1d_pct"] or 0.0)
                direction = "UP" if c1 >= 0 else "DOWN"
                try:
                    dt = datetime.fromisoformat(od)
                except ValueError:
                    continue
                prev_dt = last_dt_by_dir[direction]
                if prev_dt is not None and (dt - prev_dt).days < cooldown_days:
                    continue
                last_dt_by_dir[direction] = dt
                shock_episodes.setdefault((skey, direction), []).append(od)

        # Load companies & exposure cards
        comp_rows = conn.execute(
            """
            SELECT c.id, c.ticker, c.hub, c.benchmark_series_key, e.macro_sensitivities_json
            FROM companies c
            JOIN company_exposures e ON e.company_id = c.id
            WHERE c.active = 1
            """
        ).fetchall()

        for comp in comp_rows:
            cid = int(comp["id"])
            ticker = str(comp["ticker"])
            bkey = str(comp["benchmark_series_key"])
            bdates, bmap = benchmarks.get(bkey, ([], {}))
            if not bdates:
                continue

            sens_map = json.loads(str(comp["macro_sensitivities_json"] or "{}"))
            target_series = []
            for skey, ch_key in ANALOG_MACRO_SERIES:
                w = int(sens_map.get(ch_key) or 0)
                if abs(w) >= 2:
                    target_series.append((skey, w))
                elif skey == "VIX" and ticker in ("NVDA", "AAPL", "MSFT", "TCS.NS", "HDFCBANK.NS", "ASML.AS", "TSM", "9988.HK"):
                    target_series.append((skey, -1))
            if not target_series:
                continue

            p_rows = conn.execute(
                "SELECT trade_date, close_val FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date ASC",
                (cid,),
            ).fetchall()
            if len(p_rows) < 65:
                continue
            s_dates = [str(r["trade_date"]) for r in p_rows]
            s_closes = [float(r["close_val"]) for r in p_rows]
            date_to_idx = {d: idx for idx, d in enumerate(s_dates)}

            for skey, theo_w in target_series:
                for trig_dir in ("UP", "DOWN"):
                    ep_dates = shock_episodes.get((skey, trig_dir), [])
                    if len(ep_dates) < 3:
                        continue

                    expected_pos = (theo_w > 0) if trig_dir == "UP" else (theo_w < 0)
                    a1_list, a5_list, a20_list, a60_list = [], [], [], []
                    hits_5, hits_20 = 0, 0

                    for ed in ep_dates:
                        # Anchor to first trading date >= ed
                        idx = date_to_idx.get(ed)
                        if idx is None:
                            # Find first s_dates[k] >= ed
                            lo, hi = 0, len(s_dates) - 1
                            while lo <= hi:
                                mid = (lo + hi) // 2
                                if s_dates[mid] >= ed:
                                    idx = mid
                                    hi = mid - 1
                                else:
                                    lo = mid + 1
                        if idx is None:
                            continue

                        a1 = _forward_excess_alpha(s_dates, s_closes, bmap, bdates, idx, 1)
                        a5 = _forward_excess_alpha(s_dates, s_closes, bmap, bdates, idx, 5)
                        a20 = _forward_excess_alpha(s_dates, s_closes, bmap, bdates, idx, 20)
                        a60 = _forward_excess_alpha(s_dates, s_closes, bmap, bdates, idx, 60)

                        if a1 is not None:
                            a1_list.append(a1)
                        if a5 is not None:
                            a5_list.append(a5)
                            if (expected_pos and a5 > 0) or (not expected_pos and a5 < 0):
                                hits_5 += 1
                        if a20 is not None:
                            a20_list.append(a20)
                            if (expected_pos and a20 > 0) or (not expected_pos and a20 < 0):
                                hits_20 += 1
                        if a60 is not None:
                            a60_list.append(a60)

                    n_ev = len(a5_list)
                    if n_ev < 3:
                        continue

                    rate_key = f"SHOCK:{skey}:{trig_dir}:{ticker}"
                    conn.execute(
                        """
                        INSERT INTO historical_analog_base_rates (
                            rate_key, trigger_type, macro_series_key, trigger_direction,
                            company_id, ticker, n_events, avg_alpha_1d, avg_alpha_5d,
                            avg_alpha_20d, avg_alpha_60d, hit_rate_5d_pct, hit_rate_20d_pct,
                            lookback_years, computed_at
                        ) VALUES (?, 'MACRO_SHOCK_2SIGMA', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 5, ?)
                        ON CONFLICT(rate_key) DO UPDATE SET
                            n_events = excluded.n_events,
                            avg_alpha_1d = excluded.avg_alpha_1d,
                            avg_alpha_5d = excluded.avg_alpha_5d,
                            avg_alpha_20d = excluded.avg_alpha_20d,
                            avg_alpha_60d = excluded.avg_alpha_60d,
                            hit_rate_5d_pct = excluded.hit_rate_5d_pct,
                            hit_rate_20d_pct = excluded.hit_rate_20d_pct,
                            computed_at = excluded.computed_at
                        """,
                        (
                            rate_key, skey, trig_dir, cid, ticker, n_ev,
                            round(sum(a1_list) / len(a1_list), 2) if a1_list else None,
                            round(sum(a5_list) / len(a5_list), 2) if a5_list else None,
                            round(sum(a20_list) / len(a20_list), 2) if a20_list else None,
                            round(sum(a60_list) / len(a60_list), 2) if a60_list else None,
                            round((hits_5 / n_ev) * 100.0, 1) if n_ev else None,
                            round((hits_20 / len(a20_list)) * 100.0, 1) if a20_list else None,
                            now_iso,
                        ),
                    )
                    rates_written += 1

        conn.commit()
    finally:
        conn.close()
    return {"base_rates_written": rates_written}


def _toks(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]{3,}", str(text or "").lower()))


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    num = sum(c1[k] * c2[k] for k in c1 if k in c2)
    den = math.sqrt(sum(v * v for v in c1.values())) * math.sqrt(sum(v * v for v in c2.values()))
    return (num / den) if den > 0 else 0.0


def find_analogs_for_dossier(dossier_id: int, *, db_path: str = "", limit: int = 5) -> Dict[str, Any]:
    """
    Returns strictly separated Historical Analog context for a dossier:
    1. Matching 5-Year Deterministic Macro Shock Base Rates for that company
    2. Closest past event clusters with historical verified excess alpha on the company
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        dos = conn.execute(
            """
            SELECT d.*, c.ticker, c.benchmark_series_key, l.matched_channel
            FROM causal_dossiers d
            JOIN companies c ON c.id = d.company_id
            JOIN event_company_links l ON l.id = d.link_id
            WHERE d.id = ?
            LIMIT 1
            """,
            (dossier_id,),
        ).fetchone()
        if not dos:
            return {"base_rates": [], "event_analogs": []}

        cid = int(dos["company_id"])
        base_rates = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM historical_analog_base_rates
                WHERE company_id = ?
                ORDER BY n_events DESC, ABS(COALESCE(avg_alpha_5d, 0)) DESC
                LIMIT 6
                """,
                (cid,),
            ).fetchall()
        ]

        # Retrieve closest past event clusters (excluding self)
        target_toks = _toks(str(dos["headline"]))
        past_events = conn.execute(
            """
            SELECT id, slug, title, event_date, macro_channels_json, market_impact_score
            FROM event_clusters
            WHERE status = 'active' AND id != COALESCE(?, -1)
            ORDER BY event_date DESC
            LIMIT 300
            """,
            (dos["event_cluster_id"],),
        ).fetchall()

        scored = []
        for pe in past_events:
            sim = _cos(target_toks, _toks(str(pe["title"])))
            if sim >= 0.18:
                scored.append((round(sim, 3), dict(pe)))
        scored.sort(key=lambda x: (-x[0], x[1]["event_date"]))

        # Attach actual historical 5D excess alpha around each analog date if OHLCV exists
        p_rows = conn.execute(
            "SELECT trade_date, close_val FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date ASC",
            (cid,),
        ).fetchall()
        s_dates = [str(r["trade_date"]) for r in p_rows]
        s_closes = [float(r["close_val"]) for r in p_rows]
        b_rows = conn.execute(
            "SELECT obs_date, value FROM macro_observations WHERE series_key = ? ORDER BY obs_date ASC",
            (str(dos["benchmark_series_key"]),),
        ).fetchall()
        bdates = [str(r["obs_date"]) for r in b_rows]
        bmap = {str(r["obs_date"]): float(r["value"]) for r in b_rows}

        analogs = []
        for sim, pe in scored[:limit]:
            ev_d = str(pe["event_date"])[:10]
            idx = next((i for i, d in enumerate(s_dates) if d >= ev_d), None)
            a5 = _forward_excess_alpha(s_dates, s_closes, bmap, bdates, idx, 5) if idx is not None else None
            a20 = _forward_excess_alpha(s_dates, s_closes, bmap, bdates, idx, 20) if idx is not None else None
            analogs.append({
                "similarity": sim,
                "slug": pe["slug"],
                "title": pe["title"],
                "event_date": ev_d,
                "hist_alpha_5d": a5,
                "hist_alpha_20d": a20,
            })

        return {"base_rates": base_rates, "event_analogs": analogs}
    finally:
        conn.close()
