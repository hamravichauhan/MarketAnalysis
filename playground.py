"""
Causal Lab — Interactive Visual Playgrounds Engine (Pure Python, Zero External APIs).

Powers:
  1. World Market Heat Grid (78 companies x 15 industries, 1D/1W/1M/1Y, Price/Mood/Unusual Swing)
  2. Supply-Chain Ripple Explorer (2-hop clickable SVG graph + macro shock ripple coloring)
  3. Macro <-> Stock Correlation Playground (dual Base-100 line + daily-return scatter + verdict)
  4. Time-Machine Sector Replay (weekly 5D vs 20D quadrant snapshots over 1-3 years)
  5. Company Chart Event Pins (Earnings, Order Win, Executive Buy, Major News)
  6. Weekly 7-Day Review Rollup for `/proof`
  7. Live FX Rates (USD/INR, EUR/USD) for `$100 / ₹10,000 / €100` fun tracker

Strictly analytical research — NOT financial advice.
"""

from collections import defaultdict
import json
import math
from typing import Any, Dict, List, Optional, Tuple

from analytics_compare import _ticker_currency
from connectors.empirical_betas import compute_ols_beta
from db import get_db_connection, init_db


def _jload(raw: Any, default: Any) -> Any:
    if isinstance(raw, (list, dict)):
        return raw
    try:
        v = json.loads(str(raw or ""))
        return v if isinstance(v, type(default)) else default
    except Exception:
        return default


def get_fx_rates(*, db_path: str = "") -> Dict[str, float]:
    """Reads latest verified USD/INR and EUR/USD from `macro_observations`."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rates = {"USD_INR": 84.0, "EUR_USD": 1.08}
        for sk in ("USD_INR", "EUR_USD"):
            row = conn.execute(
                "SELECT value FROM macro_observations WHERE series_key = ? AND value > 0 ORDER BY obs_date DESC LIMIT 1",
                (sk,),
            ).fetchone()
            if row and row["value"]:
                rates[sk] = round(float(row["value"]), 4)
        return rates
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Color-Coded World Market Heat Grid (78 Companies x 15 Industries)
# ---------------------------------------------------------------------------
def build_heatmap_data(*, timeframe: str = "1m", lens: str = "price", db_path: str = "") -> Dict[str, Any]:
    tf = timeframe.lower() if timeframe.lower() in ("1d", "1w", "1m", "1y") else "1m"
    active_lens = lens.lower() if lens.lower() in ("price", "mood", "swing") else "price"
    days_back = {"1d": 1, "1w": 5, "1m": 20, "1y": 251}[tf]

    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        companies = [
            dict(r)
            for r in conn.execute(
                "SELECT id, ticker, name, hub, country_iso3, sector, exchange FROM companies WHERE active = 1 ORDER BY sector ASC, ticker ASC"
            ).fetchall()
        ]

        # Fetch price closes for 1D/1W/1M/1Y calculation
        p_rows = conn.execute(
            """
            SELECT company_id, trade_date, close_val, return_1d_pct, atr_14_pct
            FROM market_prices_daily
            WHERE close_val IS NOT NULL AND close_val > 0
            ORDER BY company_id ASC, trade_date DESC
            """
        ).fetchall()
        series_by_co: Dict[int, List[Tuple[str, float, Optional[float], Optional[float]]]] = defaultdict(list)
        for r in p_rows:
            cid = int(r["company_id"])
            if len(series_by_co[cid]) <= 260:
                series_by_co[cid].append((
                    str(r["trade_date"]),
                    float(r["close_val"]),
                    float(r["return_1d_pct"]) if r["return_1d_pct"] is not None else None,
                    float(r["atr_14_pct"]) if r["atr_14_pct"] is not None else None,
                ))

        # Active dossier mood per company
        d_rows = conn.execute(
            """
            SELECT company_id, direction, confluence_score
            FROM causal_dossiers
            ORDER BY id DESC
            """
        ).fetchall()
        mood_by_co: Dict[int, Dict[str, Any]] = {}
        for dr in d_rows:
            cid = int(dr["company_id"])
            m = mood_by_co.setdefault(cid, {"tw": 0, "hw": 0, "mx": 0, "max_conf": 0})
            if dr["direction"] == "TAILWIND":
                m["tw"] += 1
            elif dr["direction"] == "HEADWIND":
                m["hw"] += 1
            else:
                m["mx"] += 1
            m["max_conf"] = max(m["max_conf"], int(dr["confluence_score"] or 0))

        groups_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in companies:
            cid = int(c["id"])
            bars = series_by_co.get(cid, [])
            latest_close = round(bars[0][1], 2) if bars else None
            atr = bars[0][3] if bars else None

            ret_pct: Optional[float] = None
            if bars:
                if tf == "1d" and bars[0][2] is not None:
                    ret_pct = round(bars[0][2], 2)
                elif len(bars) > days_back and bars[days_back][1] > 0:
                    ret_pct = round(((bars[0][1] / bars[days_back][1]) - 1.0) * 100.0, 2)
                elif len(bars) > 1 and bars[-1][1] > 0:
                    ret_pct = round(((bars[0][1] / bars[-1][1]) - 1.0) * 100.0, 2)

            swing_ratio: Optional[float] = None
            if ret_pct is not None and atr and atr > 0.1:
                # Normalize multi-day return by sqrt(days) * ATR for apples-to-apples unusualness
                swing_ratio = round(abs(ret_pct) / (atr * math.sqrt(max(1, days_back))), 2)

            m = mood_by_co.get(cid, {"tw": 0, "hw": 0, "mx": 0, "max_conf": 0})
            if m["tw"] > m["hw"]:
                mood_label = "BOOST"
                mood_score = min(100, (m["tw"] - m["hw"]) * 30 + m["max_conf"] // 2)
            elif m["hw"] > m["tw"]:
                mood_label = "PRESSURE"
                mood_score = -min(100, (m["hw"] - m["tw"]) * 30 + m["max_conf"] // 2)
            elif m["mx"] > 0:
                mood_label = "MIXED"
                mood_score = 0
            else:
                mood_label = "QUIET"
                mood_score = 0

            # Compute tone level (-3..+3) for pure CSS color scale
            if active_lens == "mood":
                if mood_label == "BOOST":
                    tone = "pos-3" if mood_score >= 60 else "pos-2"
                elif mood_label == "PRESSURE":
                    tone = "neg-3" if mood_score <= -60 else "neg-2"
                elif mood_label == "MIXED":
                    tone = "mixed"
                else:
                    tone = "flat"
                display_val = "Boost" if mood_label == "BOOST" else ("Pressure" if mood_label == "PRESSURE" else ("Mixed" if mood_label == "MIXED" else "Quiet"))
            elif active_lens == "swing":
                sv = swing_ratio or 0.0
                if sv >= 2.0:
                    tone = "pos-3" if (ret_pct or 0) >= 0 else "neg-3"
                elif sv >= 1.2:
                    tone = "pos-2" if (ret_pct or 0) >= 0 else "neg-2"
                elif sv >= 0.7:
                    tone = "pos-1" if (ret_pct or 0) >= 0 else "neg-1"
                else:
                    tone = "flat"
                display_val = f"{sv:.1f}x" if swing_ratio is not None else "—"
            else:
                rv = ret_pct or 0.0
                thresh = {"1d": (2.5, 1.0, 0.25), "1w": (5.0, 2.0, 0.5), "1m": (10.0, 4.0, 1.0), "1y": (35.0, 15.0, 3.0)}[tf]
                if rv >= thresh[0]:
                    tone = "pos-3"
                elif rv >= thresh[1]:
                    tone = "pos-2"
                elif rv >= thresh[2]:
                    tone = "pos-1"
                elif rv <= -thresh[0]:
                    tone = "neg-3"
                elif rv <= -thresh[1]:
                    tone = "neg-2"
                elif rv <= -thresh[2]:
                    tone = "neg-1"
                else:
                    tone = "flat"
                display_val = f"{ret_pct:+.1f}%" if ret_pct is not None else "—"

            groups_map[str(c["sector"])].append({
                "ticker": str(c["ticker"]),
                "name": str(c["name"]),
                "hub": str(c["hub"]),
                "sector": str(c["sector"]),
                "currency": _ticker_currency(c["ticker"], c["exchange"], c["hub"]),
                "close": latest_close,
                "return_pct": ret_pct,
                "swing_ratio": swing_ratio,
                "mood_label": mood_label,
                "tailwinds": m["tw"],
                "headwinds": m["hw"],
                "tone": tone,
                "display_val": display_val,
            })

        sectors = []
        for sec_name, tiles in groups_map.items():
            rets = [t["return_pct"] for t in tiles if t["return_pct"] is not None]
            avg_ret = round(sum(rets) / len(rets), 2) if rets else 0.0
            sectors.append({
                "sector": sec_name,
                "count": len(tiles),
                "avg_return_pct": avg_ret,
                "tiles": sorted(tiles, key=lambda x: (x["return_pct"] or -999), reverse=True),
            })
        sectors.sort(key=lambda s: s["avg_return_pct"], reverse=True)

        return {
            "timeframe": tf,
            "lens": active_lens,
            "total_companies": len(companies),
            "sectors": sectors,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. Interactive Supply-Chain Ripple Explorer (Pure Inline SVG 2-Hop Graph)
# ---------------------------------------------------------------------------
SHOCK_PRESETS: Dict[str, Dict[str, Any]] = {
    "none": {"label": "None (Neutral)", "betas": {}, "channels": {}},
    "oil_up": {"label": "Oil +15%", "betas": {"BRENT": 15.0}, "channels": {"brent_crude": 1}},
    "chip_curb": {"label": "Chip Export Curb", "betas": {}, "channels": {"semi_export_controls": 1}},
    "rates_up": {"label": "Rates +50 bps", "betas": {"US10Y": 11.9}, "channels": {"us_10y_yield": 1}},
    "copper_up": {"label": "Copper +15%", "betas": {"COPPER": 15.0}, "channels": {"copper_metals": 1}},
    "strong_usd": {"label": "Strong USD (+5%)", "betas": {"DXY": 5.0, "USD_INR": 5.0, "USD_JPY": 5.0}, "channels": {"usd_inr": 1, "us_dollar_dxy": 1}},
}


def build_network_graph(ticker: str = "NVDA", *, shock: str = "none", db_path: str = "") -> Dict[str, Any]:
    init_db(db_path)
    shock_key = shock if shock in SHOCK_PRESETS else "none"
    shock_meta = SHOCK_PRESETS[shock_key]
    conn = get_db_connection(db_path)
    try:
        all_rows = conn.execute(
            """
            SELECT c.id, c.ticker, c.name, c.hub, c.sector,
                   e.upstream_suppliers_json, e.downstream_customers_json,
                   e.direct_competitors_json, e.macro_sensitivities_json
            FROM companies c
            JOIN company_exposures e ON e.company_id = c.id
            WHERE c.active = 1
            """
        ).fetchall()
        by_tk = {str(r["ticker"]).upper(): dict(r) for r in all_rows}

        focus_tk = str(ticker or "NVDA").strip().upper()
        if focus_tk not in by_tk:
            focus_tk = "NVDA" if "NVDA" in by_tk else next(iter(by_tk.keys()), "")
        if not focus_tk:
            return {"focus": None, "shock": shock_key, "shocks": SHOCK_PRESETS, "upstream": [], "downstream": [], "competitors": [], "all_tickers": []}

        # Load empirical betas for shock coloring
        beta_rows = conn.execute(
            "SELECT company_id, macro_series_key, beta FROM company_macro_betas"
        ).fetchall()
        betas_by_co: Dict[int, Dict[str, float]] = defaultdict(dict)
        for b in beta_rows:
            betas_by_co[int(b["company_id"])][str(b["macro_series_key"])] = float(b["beta"])

        def _shock_effect(label_or_tk: str) -> Dict[str, Any]:
            tk_u = str(label_or_tk).upper()
            if shock_key == "none" or tk_u not in by_tk:
                return {"tone": "neutral", "est_pct": None, "label": ""}
            info = by_tk[tk_u]
            cid = int(info["id"])
            est = 0.0
            used_beta = False
            for mk, mag in shock_meta["betas"].items():
                if mk in betas_by_co.get(cid, {}):
                    est += betas_by_co[cid][mk] * mag
                    used_beta = True
            sens = _jload(info.get("macro_sensitivities_json"), {})
            ch_hit = 0
            for ch, sign in shock_meta["channels"].items():
                ch_hit += int(sens.get(ch) or 0) * sign
            if used_beta and abs(est) >= 0.4:
                return {
                    "tone": "boost" if est > 0 else "pressure",
                    "est_pct": round(max(-25.0, min(25.0, est)), 1),
                    "label": f"{est:+.1f}%",
                }
            if ch_hit != 0:
                return {
                    "tone": "boost" if ch_hit > 0 else "pressure",
                    "est_pct": None,
                    "label": "Boost" if ch_hit > 0 else "Pressure",
                }
            return {"tone": "neutral", "est_pct": None, "label": ""}

        def _node_obj(raw_id: str) -> Dict[str, Any]:
            tk_u = str(raw_id).upper()
            tracked = tk_u in by_tk
            info = by_tk.get(tk_u, {})
            eff = _shock_effect(tk_u)
            hop2 = []
            if tracked:
                hop2_up = _jload(info.get("upstream_suppliers_json"), [])
                hop2_dn = _jload(info.get("downstream_customers_json"), [])
                hop2 = [str(x) for x in (hop2_up[:2] + hop2_dn[:2]) if str(x).upper() != focus_tk][:2]
            return {
                "id": str(raw_id),
                "name": str(info.get("name") or raw_id),
                "sector": str(info.get("sector") or "Supply Chain"),
                "hub": str(info.get("hub") or ""),
                "tracked": tracked,
                "effect": eff,
                "hop2": hop2,
            }

        focal_raw = by_tk[focus_tk]
        upstream = [_node_obj(x) for x in _jload(focal_raw.get("upstream_suppliers_json"), [])[:6]]
        downstream = [_node_obj(x) for x in _jload(focal_raw.get("downstream_customers_json"), [])[:6]]
        competitors = [_node_obj(x) for x in _jload(focal_raw.get("direct_competitors_json"), [])[:6]]

        return {
            "focus": _node_obj(focus_tk),
            "shock": shock_key,
            "shock_label": shock_meta["label"],
            "shocks": {k: {"label": v["label"]} for k, v in SHOCK_PRESETS.items()},
            "upstream": upstream,
            "downstream": downstream,
            "competitors": competitors,
            "all_tickers": sorted(
                [{"ticker": r["ticker"], "name": r["name"], "hub": r["hub"]} for r in by_tk.values()],
                key=lambda x: x["ticker"],
            ),
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 3. Macro <-> Stock Correlation Playground
# ---------------------------------------------------------------------------
def build_correlation_playground(
    ticker: str = "NVDA",
    macro_key: str = "US10Y",
    window_days: int = 252,
    *,
    db_path: str = "",
) -> Dict[str, Any]:
    init_db(db_path)
    lim = max(30, min(int(window_days), 1260))
    conn = get_db_connection(db_path)
    try:
        companies = [
            dict(r)
            for r in conn.execute("SELECT id, ticker, name, sector FROM companies WHERE active = 1 ORDER BY ticker ASC").fetchall()
        ]
        macros = [
            dict(r)
            for r in conn.execute("SELECT series_key, label, unit, category FROM macro_series ORDER BY label ASC").fetchall()
        ]
        if not companies or not macros:
            return {
                "ticker": ticker,
                "company_name": ticker,
                "macro_key": macro_key,
                "macro_label": macro_key,
                "window_days": lim,
                "n_obs": 0,
                "corr_r": 0.0,
                "beta": 0.0,
                "r_squared": 0.0,
                "verdict": "Not enough data yet",
                "verdict_tone": "low",
                "companies": [{"ticker": c["ticker"], "name": c["name"]} for c in companies],
                "macros": [{"series_key": m["series_key"], "label": m["label"]} for m in macros],
                "overlay_chart": {"type": "multiline", "dates": [], "y_label": "Start = 100", "series": []},
                "scatter_chart": {"type": "scatter", "x_label": "", "y_label": "", "show_labels": False, "points": []},
            }
        co_map = {str(c["ticker"]).upper(): c for c in companies}
        m_map = {str(m["series_key"]).upper(): m for m in macros}

        sel_tk = str(ticker or "NVDA").upper()
        if sel_tk not in co_map:
            sel_tk = "NVDA" if "NVDA" in co_map else companies[0]["ticker"]
        sel_mk = str(macro_key or "US10Y").upper()
        if sel_mk not in m_map:
            sel_mk = "US10Y" if "US10Y" in m_map else macros[0]["series_key"]

        co = co_map[sel_tk]
        mo = m_map[sel_mk]

        st_rows = conn.execute(
            """
            SELECT trade_date, close_val, return_1d_pct
            FROM market_prices_daily
            WHERE company_id = ? AND close_val IS NOT NULL AND close_val > 0
            ORDER BY trade_date DESC
            LIMIT ?
            """,
            (co["id"], lim),
        ).fetchall()
        ma_rows = conn.execute(
            """
            SELECT obs_date, value, change_1d_pct
            FROM macro_observations
            WHERE series_key = ? AND value IS NOT NULL
            ORDER BY obs_date DESC
            LIMIT ?
            """,
            (sel_mk, lim + 30),
        ).fetchall()

        st_by_dt = {str(r["trade_date"]): (float(r["close_val"]), r["return_1d_pct"]) for r in st_rows}
        ma_by_dt = {str(r["obs_date"]): (float(r["value"]), r["change_1d_pct"]) for r in ma_rows}
        common_dates = sorted(set(st_by_dt.keys()) & set(ma_by_dt.keys()))

        dates: List[str] = []
        st_idx: List[float] = []
        ma_idx: List[float] = []
        xs: List[float] = []
        ys: List[float] = []
        scatter_pts: List[Dict[str, Any]] = []

        if common_dates:
            st_base = st_by_dt[common_dates[0]][0]
            ma_base = ma_by_dt[common_dates[0]][0] or 1.0
            for dt in common_dates:
                sv, sr = st_by_dt[dt]
                mv, mr = ma_by_dt[dt]
                dates.append(dt)
                st_idx.append(round((sv / st_base) * 100.0, 2))
                ma_idx.append(round((mv / ma_base) * 100.0, 2) if ma_base != 0 else 100.0)
                if sr is not None and mr is not None:
                    xs.append(float(mr))
                    ys.append(float(sr))
                    scatter_pts.append({
                        "name": dt,
                        "x": round(float(mr), 2),
                        "y": round(float(sr), 2),
                        "group": "LEADING" if float(sr) >= 0 else "PRESSURED",
                        "size": 8,
                    })

        ols = compute_ols_beta(xs, ys)
        if ols:
            beta, corr_r, r_sq = ols
        else:
            beta, corr_r, r_sq = 0.0, 0.0, 0.0

        abs_r = abs(corr_r)
        if len(xs) < 25:
            verdict = "Not enough overlapping days yet"
            verdict_tone = "low"
        elif corr_r >= 0.45:
            verdict = "Moves together strongly"
            verdict_tone = "tailwind"
        elif corr_r >= 0.20:
            verdict = "Tends to move together"
            verdict_tone = "tailwind"
        elif corr_r <= -0.45:
            verdict = "Strongly moves opposite"
            verdict_tone = "headwind"
        elif corr_r <= -0.20:
            verdict = "Usually moves opposite"
            verdict_tone = "headwind"
        else:
            verdict = "Mostly unrelated"
            verdict_tone = "low"

        return {
            "ticker": sel_tk,
            "company_name": co["name"],
            "macro_key": sel_mk,
            "macro_label": mo["label"],
            "window_days": lim,
            "n_obs": len(xs),
            "corr_r": corr_r,
            "beta": beta,
            "r_squared": r_sq,
            "verdict": verdict,
            "verdict_tone": verdict_tone,
            "companies": [{"ticker": c["ticker"], "name": c["name"]} for c in companies],
            "macros": [{"series_key": m["series_key"], "label": m["label"]} for m in macros],
            "overlay_chart": {
                "type": "multiline",
                "dates": dates,
                "y_label": "Start = 100",
                "series": [
                    {"name": sel_tk, "values": st_idx},
                    {"name": mo["label"], "values": ma_idx},
                ],
            },
            "scatter_chart": {
                "type": "scatter",
                "x_label": f"{mo['label']} Daily Move (%)",
                "y_label": f"{sel_tk} Daily (%)",
                "show_labels": False,
                "points": scatter_pts[-180:],
            },
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 4. Time-Machine Sector Replay Frames (Weekly 5D vs 20D Quadrant Snapshots)
# ---------------------------------------------------------------------------
def build_sector_replay_frames(*, years: int = 1, db_path: str = "") -> Dict[str, Any]:
    yr = max(1, min(int(years), 3))
    lookback = yr * 252 + 25
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        co_rows = conn.execute("SELECT id, sector FROM companies WHERE active = 1").fetchall()
        sector_of = {int(r["id"]): str(r["sector"]) for r in co_rows}

        p_rows = conn.execute(
            """
            SELECT company_id, trade_date, close_val
            FROM market_prices_daily
            WHERE close_val IS NOT NULL AND close_val > 0
            ORDER BY trade_date DESC
            """
        ).fetchall()

        # Group ascending close prices per company, capped at lookback
        by_co_desc: Dict[int, List[Tuple[str, float]]] = defaultdict(list)
        for r in p_rows:
            cid = int(r["company_id"])
            if cid in sector_of and len(by_co_desc[cid]) < lookback:
                by_co_desc[cid].append((str(r["trade_date"]), float(r["close_val"])))

        # Compute per-date sector average 5D & 20D returns
        by_date_sec_5: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        by_date_sec_20: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for cid, desc_list in by_co_desc.items():
            asc = list(reversed(desc_list))
            sec = sector_of[cid]
            for i in range(20, len(asc)):
                dt, cur = asc[i]
                p5 = asc[i - 5][1]
                p20 = asc[i - 20][1]
                if p5 > 0 and p20 > 0:
                    by_date_sec_5[dt][sec].append(((cur / p5) - 1.0) * 100.0)
                    by_date_sec_20[dt][sec].append(((cur / p20) - 1.0) * 100.0)

        all_dates = sorted(by_date_sec_20.keys())
        # Sample weekly (every 5 trading days) so payload stays fast and smooth
        sampled = all_dates[::5]
        if all_dates and (not sampled or sampled[-1] != all_dates[-1]):
            sampled.append(all_dates[-1])

        frames: List[Dict[str, Any]] = []
        for dt in sampled:
            pts = []
            for sec, r20_list in sorted(by_date_sec_20[dt].items()):
                r5_list = by_date_sec_5[dt].get(sec, [])
                if not r5_list or not r20_list:
                    continue
                x = round(sum(r5_list) / len(r5_list), 2)
                y = round(sum(r20_list) / len(r20_list), 2)
                grp = "LEADING" if y >= 2.0 else ("PRESSURED" if y <= -2.0 else "MIXED")
                pts.append({"name": sec[:14], "x": x, "y": y, "group": grp, "size": 12 + len(r20_list)})
            if pts:
                frames.append({"date": dt, "points": pts})

        return {"years": yr, "frame_count": len(frames), "frames": frames}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 5. Company Chart Event Pins (markPoint from Real SQLite Events & Filings)
# ---------------------------------------------------------------------------
def build_company_event_pins(
    company_id: int,
    ticker: str,
    price_dates: List[str],
    *,
    db_path: str = "",
) -> List[Dict[str, Any]]:
    if not price_dates:
        return []
    min_dt = price_dates[0]
    max_dt = price_dates[-1]
    date_set = set(price_dates)

    def _snap_date(raw_dt: str) -> Optional[str]:
        d = str(raw_dt or "")[:10]
        if d in date_set:
            return d
        for pd in price_dates:
            if pd >= d:
                return pd
        return None

    conn = get_db_connection(db_path)
    pins: List[Dict[str, Any]] = []
    seen_keys = set()
    try:
        # 1. Price map for pin y-coordinate
        px_map = {
            str(r["trade_date"]): float(r["close_val"])
            for r in conn.execute(
                "SELECT trade_date, close_val FROM market_prices_daily WHERE company_id = ? AND trade_date BETWEEN ? AND ?",
                (company_id, min_dt, max_dt),
            ).fetchall()
        }

        # 2. Corporate Filings (Earnings, Order Win, Regulatory)
        f_rows = conn.execute(
            """
            SELECT filing_date, event_category, title, source_url
            FROM corporate_filings
            WHERE company_id = ? AND filing_date BETWEEN ? AND ?
              AND event_category IN ('EARNINGS', 'ORDER_WIN', 'REGULATORY', 'MA')
            ORDER BY filing_date DESC
            LIMIT 12
            """,
            (company_id, min_dt, max_dt),
        ).fetchall()
        for f in f_rows:
            sd = _snap_date(f["filing_date"])
            if not sd or sd not in px_map:
                continue
            k = (sd, f["event_category"])
            if k in seen_keys:
                continue
            seen_keys.add(k)
            lbl = {"EARNINGS": "Earnings", "ORDER_WIN": "Order Win", "REGULATORY": "Regulator", "MA": "M&A"}.get(f["event_category"], "Filing")
            tone = "boost" if f["event_category"] == "ORDER_WIN" else ("pressure" if f["event_category"] == "REGULATORY" else "info")
            pins.append({
                "date": sd,
                "price": px_map[sd],
                "kind": lbl,
                "tone": tone,
                "title": str(f["title"])[:90],
                "url": str(f["source_url"]),
                "external": True,
            })

        # 3. Open-Market Executive Buys
        i_rows = conn.execute(
            """
            SELECT tx_date, insider_name, shares, source_url
            FROM insider_transactions
            WHERE company_id = ? AND tx_code = 'P' AND tx_date BETWEEN ? AND ?
            ORDER BY tx_date DESC
            LIMIT 6
            """,
            (company_id, min_dt, max_dt),
        ).fetchall()
        for ins in i_rows:
            sd = _snap_date(ins["tx_date"])
            if not sd or sd not in px_map or (sd, "BUY") in seen_keys:
                continue
            seen_keys.add((sd, "BUY"))
            pins.append({
                "date": sd,
                "price": px_map[sd],
                "kind": "Exec Buy",
                "tone": "boost",
                "title": f"{ins['insider_name']} bought {int(ins['shares']):,} shares",
                "url": str(ins["source_url"]),
                "external": True,
            })

        # 4. Major Linked News Dossiers
        d_rows = conn.execute(
            """
            SELECT d.id, d.headline, d.direction, SUBSTR(d.created_at, 1, 10) AS dt
            FROM causal_dossiers d
            WHERE d.company_id = ? AND SUBSTR(d.created_at, 1, 10) BETWEEN ? AND ?
            ORDER BY d.confluence_score DESC, d.id DESC
            LIMIT 8
            """,
            (company_id, min_dt, max_dt),
        ).fetchall()
        for d in d_rows:
            sd = _snap_date(d["dt"])
            if not sd or sd not in px_map or (sd, "NEWS") in seen_keys:
                continue
            seen_keys.add((sd, "NEWS"))
            pins.append({
                "date": sd,
                "price": px_map[sd],
                "kind": "News",
                "tone": "boost" if d["direction"] == "TAILWIND" else "pressure",
                "title": str(d["headline"])[:90],
                "url": f"/dossiers/{d['id']}",
                "external": False,
            })
    finally:
        conn.close()

    return pins[:16]


# ---------------------------------------------------------------------------
# 6. Weekly 7-Day Review Rollup (for `/proof`)
# ---------------------------------------------------------------------------
def build_weekly_review(*, db_path: str = "") -> Dict[str, Any]:
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        recent_days = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_accuracy_proof_ledger ORDER BY proof_date DESC LIMIT 7"
            ).fetchall()
        ]
        # Best call & biggest miss from real grades
        best_row = conn.execute(
            """
            SELECT h.ticker, h.direction, h.primary_mechanism, g.horizon_days, g.excess_alpha_pct, g.target_trade_date
            FROM hypothesis_grades g
            JOIN paper_hypotheses h ON h.id = g.hypothesis_id
            ORDER BY CASE WHEN h.direction = 'TAILWIND' THEN g.excess_alpha_pct ELSE -g.excess_alpha_pct END DESC
            LIMIT 1
            """
        ).fetchone()
        miss_row = conn.execute(
            """
            SELECT h.ticker, h.direction, h.primary_mechanism, g.horizon_days, g.excess_alpha_pct, g.target_trade_date
            FROM hypothesis_grades g
            JOIN paper_hypotheses h ON h.id = g.hypothesis_id
            ORDER BY CASE WHEN h.direction = 'TAILWIND' THEN g.excess_alpha_pct ELSE -g.excess_alpha_pct END ASC
            LIMIT 1
            """
        ).fetchone()
        top_src = recent_days[0]["top_source_name"] if recent_days else ""
        top_sec = recent_days[0]["top_sector_name"] if recent_days else ""
        top_sec_20d = recent_days[0]["top_sector_20d_pct"] if recent_days else None
        avg_pre_move = None
        pm_vals = [float(d["eod_pre_move_pct"]) for d in recent_days if d.get("eod_pre_move_pct") is not None]
        if pm_vals:
            avg_pre_move = round(sum(pm_vals) / len(pm_vals), 1)
        return {
            "days_covered": len(recent_days),
            "start_date": recent_days[-1]["proof_date"] if recent_days else None,
            "end_date": recent_days[0]["proof_date"] if recent_days else None,
            "top_source": top_src,
            "top_sector": top_sec,
            "top_sector_20d_pct": top_sec_20d,
            "avg_eod_pre_move_pct": avg_pre_move,
            "best_call": dict(best_row) if best_row else None,
            "biggest_miss": dict(miss_row) if miss_row else None,
        }
    finally:
        conn.close()
