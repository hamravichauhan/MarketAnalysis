"""
Causal Lab — Live Comparator, Sector/Country/Source Scoring & Dataset Vault Analytics Engine.

Powers the two-part website:
  Part 1: Live Market Analyst & Compare Studio (/compare)
    - Thesis vs. Reality comparison (locked T=0 hypotheses vs actual moves & 5Y base rates)
    - Company-vs-Company comparator (2-4 companies normalized curves, returns, betas, geo, dossiers)
    - Hub, Country & Sector live matrix (all 15 sectors + 5 hubs + countries)
    - Source & Tier live leaderboard (origin/tier comparison + top source per company & sector)
  Part 2: Dataset Vault & Live Scoring Console (/dataset)
    - Vault health, freshness, row counts, 16 GB RAM budgets & Vault API manifest
    - Live scoring breakdown across sources, companies, sectors, and countries
    - Whitelisted interactive Dataset Explorer across core SQLite tables

Strictly analytical research — NOT financial advice.
"""

from collections import defaultdict
import json
from typing import Any, Dict, List, Optional, Tuple

import config as _cfg
from db import get_db_connection, init_db
from hf_sync import db_freshness_snapshot
from local_models import get_space_role, model_ram_budget_report

# Whitelisted tables for the interactive Dataset Vault Explorer (strict anti-SQLi)
DATASET_TABLES: Dict[str, Dict[str, Any]] = {
    "event_clusters": {
        "label": "Events",
        "date_col": "event_date",
        "order_sql": "event_date DESC, market_impact_score DESC, id DESC",
        "search_cols": ("title", "summary", "sectors_json", "hubs_json", "countries_json"),
        "columns": (
            "id", "event_date", "title", "market_impact_score", "impact_tier",
            "novelty_score", "source_count", "hubs_json", "sectors_json",
        ),
    },
    "raw_signals": {
        "label": "Raw Signals",
        "date_col": "published_at",
        "order_sql": "published_at DESC",
        "search_cols": ("source_name", "source_origin", "title"),
        "columns": (
            "id", "published_at", "source_origin", "source_tier", "source_name", "title",
        ),
    },
    "companies": {
        "label": "Companies",
        "date_col": "updated_at",
        "order_sql": "hub ASC, sector ASC, ticker ASC",
        "search_cols": ("ticker", "name", "hub", "country_iso3", "sector", "sub_industry"),
        "columns": (
            "id", "ticker", "name", "hub", "country_iso3", "sector", "sub_industry", "exchange",
        ),
    },
    "macro_observations": {
        "label": "Macro & Commodities",
        "date_col": "obs_date",
        "order_sql": "obs_date DESC, series_key ASC",
        "search_cols": ("series_key",),
        "columns": (
            "series_key", "obs_date", "value", "change_1d_pct", "change_5d_pct", "zscore_20d",
        ),
    },
    "corporate_filings": {
        "label": "Corporate Filings",
        "date_col": "filing_date",
        "order_sql": "filing_date DESC, id DESC",
        "search_cols": ("authority", "filing_type", "event_category", "title"),
        "columns": (
            "id", "filing_date", "authority", "filing_type", "event_category", "title",
        ),
    },
    "insider_transactions": {
        "label": "Insider Trades",
        "date_col": "tx_date",
        "order_sql": "tx_date DESC, id DESC",
        "search_cols": ("insider_name", "insider_role", "tx_code"),
        "columns": (
            "id", "tx_date", "company_id", "insider_name", "insider_role",
            "tx_code", "shares", "total_value_usd", "is_cluster_signal",
        ),
    },
    "market_prices_daily": {
        "label": "Daily Stock Prices",
        "date_col": "trade_date",
        "order_sql": "trade_date DESC, company_id ASC",
        "search_cols": ("trade_date",),
        "columns": (
            "company_id", "trade_date", "open_val", "high_val", "low_val",
            "close_val", "volume", "return_1d_pct", "return_5d_pct",
        ),
    },
    "causal_dossiers": {
        "label": "Causal Dossiers",
        "date_col": "created_at",
        "order_sql": "confluence_score DESC, id DESC",
        "search_cols": ("direction", "primary_mechanism", "headline", "priced_in_status"),
        "columns": (
            "id", "company_id", "direction", "primary_mechanism", "confluence_score",
            "priced_in_status", "verification_status", "headline",
        ),
    },
    "paper_hypotheses": {
        "label": "Paper Scorecard",
        "date_col": "locked_at",
        "order_sql": "locked_at DESC, id DESC",
        "search_cols": ("ticker", "hub", "direction", "primary_mechanism", "source_origin", "t0_status"),
        "columns": (
            "id", "locked_at", "ticker", "hub", "direction", "order_type",
            "source_origin", "confluence_score", "t0_status", "stock_price_t0",
        ),
    },
    "source_trust_scores": {
        "label": "Source Trust Scores",
        "date_col": "as_of_date",
        "order_sql": "trust_score DESC, source_name ASC",
        "search_cols": ("source_name", "sector", "recommendation"),
        "columns": (
            "as_of_date", "source_name", "sector", "trust_score", "accuracy_pts",
            "recall_pts", "speed_pts", "snr_pts", "uptime_pts", "recommendation",
        ),
    },
    "historical_analog_base_rates": {
        "label": "5Y Base Rates",
        "date_col": "computed_at",
        "order_sql": "n_events DESC, ABS(COALESCE(avg_alpha_5d, 0)) DESC",
        "search_cols": ("ticker", "macro_series_key", "trigger_direction"),
        "columns": (
            "ticker", "macro_series_key", "trigger_direction", "n_events",
            "avg_alpha_5d", "avg_alpha_20d", "hit_rate_5d_pct", "hit_rate_20d_pct",
        ),
    },
    "daily_accuracy_proof_ledger": {
        "label": "Daily Accuracy Proof",
        "date_col": "proof_date",
        "order_sql": "proof_date DESC, id DESC",
        "search_cols": ("proof_date", "regime_tag", "top_source_name", "top_sector_name", "chain_hash"),
        "columns": (
            "proof_date", "regime_tag", "total_hypotheses", "locked_t0_count",
            "graded_5d_count", "hit_rate_5d_pct", "median_alpha_5d_pct",
            "eod_pre_move_pct", "top_source_name", "chain_hash",
        ),
    },
    "source_trust_history": {
        "label": "Source Trust History",
        "date_col": "as_of_date",
        "order_sql": "as_of_date DESC, trust_score DESC",
        "search_cols": ("as_of_date", "source_name", "sector"),
        "columns": (
            "as_of_date", "source_name", "sector", "trust_score",
            "accuracy_pts", "recall_pts", "speed_pts", "n_pre_move_catches",
        ),
    },
}


def _jload(raw: Any, default: Any) -> Any:
    if isinstance(raw, (list, dict)):
        return raw
    try:
        val = json.loads(str(raw or ""))
        return val if isinstance(val, type(default)) else default
    except Exception:
        return default


def _ticker_currency(ticker: str, exchange: str, hub: str) -> str:
    tk = str(ticker or "").upper()
    ex = str(exchange or "").upper()
    if tk.endswith(".NS") or tk.endswith(".BO"):
        return "INR"
    if tk.endswith(".T"):
        return "JPY"
    if tk.endswith(".TW"):
        return "TWD"
    if tk.endswith(".KS"):
        return "KRW"
    if tk.endswith(".HK"):
        return "HKD"
    if tk.endswith(".SZ") or tk.endswith(".SS"):
        return "CNY"
    if tk.endswith(".L"):
        return "GBP"
    if tk.endswith(".SW"):
        return "CHF"
    if tk.endswith(".CO"):
        return "DKK"
    if tk.endswith((".AS", ".DE", ".PA", ".MC")):
        return "EUR"
    if ex in ("NYSE", "NASDAQ", "NYSEARCA", "AMEX") or "." not in tk:
        return "USD"
    meta = _cfg.TRADING_HUBS.get(str(hub or ""), {})
    return str(meta.get("currency") or "USD")


def _latest_company_price_stats(conn) -> Dict[int, Dict[str, Any]]:
    """
    Computes latest close, 1D / 5D / 20D / 252D returns, SMA200 gap, and latest date
    for every active company from `market_prices_daily`.
    """
    rows = conn.execute(
        """
        SELECT company_id, trade_date, close_val, return_1d_pct, return_5d_pct,
               sma_200, dist_200d_pct, atr_14_pct, vol_ratio_20d
        FROM market_prices_daily
        ORDER BY company_id ASC, trade_date ASC
        """
    ).fetchall()

    by_co: Dict[int, List[Tuple[str, float, Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]]] = defaultdict(list)
    for r in rows:
        if r["close_val"] is None or float(r["close_val"]) <= 0:
            continue
        by_co[int(r["company_id"])].append((
            str(r["trade_date"]),
            float(r["close_val"]),
            float(r["return_1d_pct"]) if r["return_1d_pct"] is not None else None,
            float(r["return_5d_pct"]) if r["return_5d_pct"] is not None else None,
            float(r["sma_200"]) if r["sma_200"] is not None else None,
            float(r["dist_200d_pct"]) if r["dist_200d_pct"] is not None else None,
            float(r["atr_14_pct"]) if r["atr_14_pct"] is not None else None,
            float(r["vol_ratio_20d"]) if r["vol_ratio_20d"] is not None else None,
        ))

    out: Dict[int, Dict[str, Any]] = {}
    for cid, series in by_co.items():
        if not series:
            continue
        last_date, last_close, r1, r5, sma200, dist200, atr14, vol_ratio = series[-1]

        def _pct_ago(days_back: int) -> Optional[float]:
            if len(series) <= days_back or days_back <= 0:
                return None
            prev = series[-1 - days_back][1]
            if prev <= 0:
                return None
            return round(((last_close / prev) - 1.0) * 100.0, 2)

        r20 = _pct_ago(20)
        r60 = _pct_ago(60)
        r252 = _pct_ago(252) if len(series) > 252 else _pct_ago(len(series) - 1)
        if r5 is None:
            r5 = _pct_ago(5)
        if r1 is None:
            r1 = _pct_ago(1)

        vs_sma200 = dist200
        if vs_sma200 is None and sma200 and sma200 > 0:
            vs_sma200 = round(((last_close / sma200) - 1.0) * 100.0, 2)

        out[cid] = {
            "trade_date": last_date,
            "close": round(last_close, 2),
            "return_1d_pct": round(r1, 2) if r1 is not None else None,
            "return_5d_pct": round(r5, 2) if r5 is not None else None,
            "return_20d_pct": r20,
            "return_60d_pct": r60,
            "return_1y_pct": r252,
            "sma_200": round(sma200, 2) if sma200 is not None else None,
            "vs_sma200_pct": round(vs_sma200, 2) if vs_sma200 is not None else None,
            "atr_14_pct": round(atr14, 2) if atr14 is not None else None,
            "vol_ratio_20d": round(vol_ratio, 2) if vol_ratio is not None else None,
            "bar_count": len(series),
        }
    return out


# ---------------------------------------------------------------------------
# PART 1A: Thesis vs. Market Reality Comparator
# ---------------------------------------------------------------------------
def build_thesis_vs_reality(
    *,
    hub: str = "",
    direction: str = "",
    limit: int = 50,
    db_path: str = "",
) -> Dict[str, Any]:
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        price_stats = _latest_company_price_stats(conn)

        clauses = ["1=1"]
        params: List[Any] = []
        if hub and hub in _cfg.TRADING_HUBS:
            clauses.append("h.hub = ?")
            params.append(hub)
        if direction in ("TAILWIND", "HEADWIND", "MIXED"):
            clauses.append("h.direction = ?")
            params.append(direction)
        params.append(max(1, min(int(limit), 120)))

        rows = conn.execute(
            f"""
            SELECT h.*, c.name AS company_name, c.sector, c.country_iso3,
                   d.headline, d.confluence_score AS dossier_confluence,
                   d.priced_in_status AS dossier_priced_in,
                   d.signal_latency_hours AS dossier_latency
            FROM paper_hypotheses h
            JOIN companies c ON c.id = h.company_id
            LEFT JOIN causal_dossiers d ON d.id = h.dossier_id
            WHERE {' AND '.join(clauses)}
            ORDER BY COALESCE(h.confluence_score, 0) DESC, h.locked_at DESC, h.id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

        grade_rows = conn.execute(
            "SELECT * FROM hypothesis_grades ORDER BY horizon_days ASC"
        ).fetchall()
        grades_by_hyp: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        for g in grade_rows:
            grades_by_hyp[int(g["hypothesis_id"])][int(g["horizon_days"])] = dict(g)

        br_rows = conn.execute(
            """
            SELECT ticker, macro_series_key, trigger_direction, n_events, avg_alpha_5d, hit_rate_5d_pct
            FROM historical_analog_base_rates
            ORDER BY n_events DESC, ABS(COALESCE(avg_alpha_5d, 0)) DESC
            """
        ).fetchall()
        top_br_by_ticker: Dict[str, Dict[str, Any]] = {}
        for br in br_rows:
            tk = str(br["ticker"]).upper()
            if tk not in top_br_by_ticker:
                top_br_by_ticker[tk] = dict(br)

        items: List[Dict[str, Any]] = []
        summary = {
            "total": 0,
            "tailwinds": 0,
            "headwinds": 0,
            "graded_count": 0,
            "hits_5d": 0,
            "graded_5d": 0,
            "fresh_count": 0,
            "high_confluence_count": 0,
        }

        for r in rows:
            d = dict(r)
            cid = int(d["company_id"])
            tk = str(d["ticker"]).upper()
            pinfo = price_stats.get(cid, {})
            hgrades = grades_by_hyp.get(int(d["id"]), {})
            g1 = hgrades.get(1)
            g5 = hgrades.get(5)
            g20 = hgrades.get(20)

            latest_close = pinfo.get("close")
            t0_price = d.get("stock_price_t0")
            live_move_since_t0 = None
            if latest_close is not None and t0_price is not None and float(t0_price) > 0:
                live_move_since_t0 = round(((float(latest_close) / float(t0_price)) - 1.0) * 100.0, 2)

            if g5:
                alignment = "HIT (T+5D)" if g5.get("hit_bool") else "MISS (T+5D)"
                alignment_class = "tailwind" if g5.get("hit_bool") else "headwind"
            elif g1:
                alignment = "HIT (T+1D)" if g1.get("hit_bool") else "MISS (T+1D)"
                alignment_class = "tailwind" if g1.get("hit_bool") else "headwind"
            elif live_move_since_t0 is not None and live_move_since_t0 != 0:
                expected_up = d["direction"] == "TAILWIND"
                aligned = (live_move_since_t0 > 0) == expected_up
                alignment = "TRACKING ALIGNED" if aligned else "TRACKING AGAINST"
                alignment_class = "tailwind" if aligned else "headwind"
            else:
                alignment = "AWAITING NEXT CLOSE" if d.get("t0_status") == "PENDING_NEXT_CLOSE" else "LIVE (T=0)"
                alignment_class = "low"

            priced_in_label = str(d.get("dossier_priced_in") or ("PRICED_IN" if d.get("priced_in_flag") else "FRESH"))
            d["priced_in_status"] = priced_in_label
            d["latest_close"] = latest_close
            d["latest_trade_date"] = pinfo.get("trade_date")
            d["return_5d_pct"] = pinfo.get("return_5d_pct")
            d["return_20d_pct"] = pinfo.get("return_20d_pct")
            d["live_move_since_t0"] = live_move_since_t0
            d["grade_1d"] = g1
            d["grade_5d"] = g5
            d["grade_20d"] = g20
            d["analog_base_rate"] = top_br_by_ticker.get(tk)
            d["alignment"] = alignment
            d["alignment_class"] = alignment_class
            items.append(d)

            summary["total"] += 1
            if d["direction"] == "TAILWIND":
                summary["tailwinds"] += 1
            elif d["direction"] == "HEADWIND":
                summary["headwinds"] += 1
            if hgrades:
                summary["graded_count"] += 1
            if g5:
                summary["graded_5d"] += 1
                if g5.get("hit_bool"):
                    summary["hits_5d"] += 1
            if priced_in_label == "FRESH":
                summary["fresh_count"] += 1
            if int(d.get("confluence_score") or d.get("dossier_confluence") or 0) >= 60:
                summary["high_confluence_count"] += 1

        summary["hit_rate_5d_pct"] = (
            round(summary["hits_5d"] / summary["graded_5d"] * 100.0, 1)
            if summary["graded_5d"] > 0
            else None
        )
        direction_donut = {
            "type": "donut",
            "items": [
                {"name": "Likely Boost", "value": summary["tailwinds"], "tone": "pos"},
                {"name": "Likely Pressure", "value": summary["headwinds"], "tone": "neg"},
                {"name": "Mixed", "value": max(0, summary["total"] - summary["tailwinds"] - summary["headwinds"]), "tone": "muted"},
            ],
        }
        scatter_pts = []
        for it in items[:40]:
            r5 = it.get("return_5d_pct")
            conf = int(it.get("confluence_score") or it.get("dossier_confluence") or 30)
            if r5 is not None:
                scatter_pts.append({
                    "name": it["ticker"],
                    "x": round(float(r5), 2),
                    "y": conf,
                    "group": it["direction"],
                    "size": 14 if it.get("priced_in_status") == "FRESH" else 10,
                })
        scatter_chart = {
            "type": "scatter",
            "x_label": "Last Week Stock Move (%)",
            "y_label": "Signal Strength",
            "points": scatter_pts,
        }
        return {
            "summary": summary,
            "items": items,
            "charts": {"direction_donut": direction_donut, "confluence_scatter": scatter_chart},
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# PART 1B: Company-vs-Company Comparator (2-4 Tickers Side-by-Side)
# ---------------------------------------------------------------------------
def build_company_comparison(
    tickers: Optional[List[str]] = None,
    *,
    window_days: int = 120,
    db_path: str = "",
) -> Dict[str, Any]:
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        all_companies = [
            dict(r)
            for r in conn.execute(
                "SELECT id, ticker, name, hub, country_iso3, sector FROM companies WHERE active = 1 ORDER BY hub ASC, ticker ASC"
            ).fetchall()
        ]
        by_tk = {str(c["ticker"]).upper(): c for c in all_companies}

        requested = [str(t).strip().upper() for t in (tickers or []) if str(t).strip()]
        valid = [t for t in requested if t in by_tk][:4]

        if not valid:
            defaults = ["NVDA", "TSM", "RELIANCE.NS", "ASML.AS"]
            valid = [t for t in defaults if t in by_tk][:3]
            if not valid:
                valid = [c["ticker"] for c in all_companies[:3]]

        price_stats = _latest_company_price_stats(conn)
        lim_days = max(20, min(int(window_days), 1260))

        compared: List[Dict[str, Any]] = []
        series_map: Dict[str, Dict[str, float]] = {}
        all_dates_set = set()

        for tk in valid:
            c_row = conn.execute(
                """
                SELECT c.*, e.revenue_geo_json, e.macro_sensitivities_json,
                       e.upstream_suppliers_json, e.downstream_customers_json,
                       e.direct_competitors_json, e.exposure_notes
                FROM companies c
                JOIN company_exposures e ON e.company_id = c.id
                WHERE UPPER(c.ticker) = UPPER(?)
                LIMIT 1
                """,
                (tk,),
            ).fetchone()
            if not c_row:
                continue
            comp = dict(c_row)
            cid = int(comp["id"])
            comp["currency"] = _ticker_currency(comp["ticker"], comp.get("exchange", ""), comp["hub"])
            comp["revenue_geo"] = _jload(comp.get("revenue_geo_json"), {})
            comp["macro_sensitivities"] = _jload(comp.get("macro_sensitivities_json"), {})
            comp["upstream_suppliers"] = _jload(comp.get("upstream_suppliers_json"), [])
            comp["direct_competitors"] = _jload(comp.get("direct_competitors_json"), [])
            comp["price"] = price_stats.get(cid, {})

            betas = [
                dict(b)
                for b in conn.execute(
                    """
                    SELECT macro_series_key, beta, corr_r, r_squared
                    FROM company_macro_betas
                    WHERE company_id = ?
                    ORDER BY ABS(COALESCE(corr_r, 0)) DESC
                    LIMIT 6
                    """,
                    (cid,),
                ).fetchall()
            ]
            comp["empirical_betas"] = betas

            dossiers = [
                dict(d)
                for d in conn.execute(
                    """
                    SELECT id, direction, primary_mechanism, confluence_score, headline, created_at
                    FROM causal_dossiers
                    WHERE company_id = ?
                    ORDER BY confluence_score DESC, id DESC
                    LIMIT 3
                    """,
                    (cid,),
                ).fetchall()
            ]
            comp["active_dossiers"] = dossiers
            comp["filings_count"] = int(
                conn.execute("SELECT COUNT(*) FROM corporate_filings WHERE company_id = ?", (cid,)).fetchone()[0]
            )
            comp["insiders_count"] = int(
                conn.execute("SELECT COUNT(*) FROM insider_transactions WHERE company_id = ?", (cid,)).fetchone()[0]
            )

            p_rows = conn.execute(
                """
                SELECT trade_date, close_val
                FROM market_prices_daily
                WHERE company_id = ? AND close_val IS NOT NULL AND close_val > 0
                ORDER BY trade_date DESC
                LIMIT ?
                """,
                (cid, lim_days),
            ).fetchall()
            p_rows = list(reversed(p_rows))
            if p_rows:
                base = float(p_rows[0]["close_val"])
                norm: Dict[str, float] = {}
                for pr in p_rows:
                    dt = str(pr["trade_date"])
                    norm[dt] = round((float(pr["close_val"]) / base) * 100.0, 2)
                    all_dates_set.add(dt)
                series_map[tk] = norm
            compared.append(comp)

        sorted_dates = sorted(all_dates_set)
        chart_series = []
        for comp in compared:
            tk = str(comp["ticker"]).upper()
            sm = series_map.get(tk, {})
            last_v: Optional[float] = None
            vals: List[Optional[float]] = []
            for dt in sorted_dates:
                if dt in sm:
                    last_v = sm[dt]
                vals.append(last_v)
            chart_series.append({"name": tk, "values": vals})

        returns_grouped_chart = {
            "type": "grouped_bar",
            "labels": [c["ticker"] for c in compared],
            "unit": "%",
            "series": [
                {"name": "5D %", "values": [c["price"].get("return_5d_pct") or 0.0 for c in compared]},
                {"name": "20D %", "values": [c["price"].get("return_20d_pct") or 0.0 for c in compared]},
                {"name": "1Y %", "values": [c["price"].get("return_1y_pct") or 0.0 for c in compared]},
            ],
        }
        return {
            "selected_tickers": valid,
            "window_days": lim_days,
            "all_companies": all_companies,
            "compared": compared,
            "chart": {
                "type": "multiline",
                "dates": sorted_dates,
                "series": chart_series,
                "y_label": "Indexed = 100",
            },
            "returns_chart": returns_grouped_chart,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# PART 1C & PART 2: Live Sector, Country & Hub Scoreboard
# ---------------------------------------------------------------------------
def build_sector_country_scoreboard(*, db_path: str = "") -> Dict[str, Any]:
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        price_stats = _latest_company_price_stats(conn)

        companies = [
            dict(r)
            for r in conn.execute(
                "SELECT id, ticker, name, hub, country_iso3, sector FROM companies WHERE active = 1"
            ).fetchall()
        ]

        dossiers = [
            dict(r)
            for r in conn.execute(
                """
                SELECT d.id, d.company_id, d.direction, d.confluence_score, l.source_origin
                FROM causal_dossiers d
                JOIN event_company_links l ON l.id = d.link_id
                """
            ).fetchall()
        ]

        hyps = [
            dict(r)
            for r in conn.execute("SELECT id, company_id, hub, direction FROM paper_hypotheses").fetchall()
        ]
        g5_rows = conn.execute(
            "SELECT hypothesis_id, hit_bool, excess_alpha_pct FROM hypothesis_grades WHERE horizon_days = 5"
        ).fetchall()
        g5_by_hyp = {int(g["hypothesis_id"]): dict(g) for g in g5_rows}

        trust_rows = conn.execute(
            """
            SELECT source_name, sector, trust_score, recommendation
            FROM source_trust_scores
            ORDER BY trust_score DESC
            """
        ).fetchall()
        top_src_by_sector: Dict[str, Dict[str, Any]] = {}
        fallback_top_src: Optional[Dict[str, Any]] = dict(trust_rows[0]) if trust_rows else None
        for tr in trust_rows:
            sec = str(tr["sector"] or "")
            if sec and sec not in top_src_by_sector:
                top_src_by_sector[sec] = dict(tr)

        ev_rows = conn.execute(
            "SELECT hubs_json, countries_json, sectors_json, market_impact_score FROM event_clusters WHERE status = 'active'"
        ).fetchall()
        ev_by_hub: Dict[str, List[float]] = defaultdict(list)
        ev_by_country: Dict[str, List[float]] = defaultdict(list)
        ev_by_sector: Dict[str, List[float]] = defaultdict(list)
        for ev in ev_rows:
            sc = float(ev["market_impact_score"] or 0)
            for h in _jload(ev["hubs_json"], []):
                ev_by_hub[str(h)].append(sc)
            for cn in _jload(ev["countries_json"], []):
                ev_by_country[str(cn)].append(sc)
            for sec in _jload(ev["sectors_json"], []):
                ev_by_sector[str(sec)].append(sc)

        dos_by_co: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for d in dossiers:
            dos_by_co[int(d["company_id"])].append(d)

        hyp_by_co: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for h in hyps:
            hyp_by_co[int(h["company_id"])].append(h)

        def _aggregate_group(group_key_fn, ev_map: Dict[str, List[float]]) -> List[Dict[str, Any]]:
            buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for c in companies:
                k = str(group_key_fn(c) or "Unknown")
                buckets[k].append(c)

            result: List[Dict[str, Any]] = []
            for key, members in buckets.items():
                r5_vals: List[float] = []
                r20_vals: List[float] = []
                r1y_vals: List[float] = []
                above_200 = 0
                with_200 = 0
                tw = 0
                hw = 0
                conf_vals: List[float] = []
                hits = 0
                graded = 0
                movers: List[Tuple[float, str]] = []

                for m in members:
                    cid = int(m["id"])
                    ps = price_stats.get(cid, {})
                    if ps.get("return_5d_pct") is not None:
                        r5_vals.append(float(ps["return_5d_pct"]))
                        movers.append((float(ps["return_5d_pct"]), str(m["ticker"])))
                    if ps.get("return_20d_pct") is not None:
                        r20_vals.append(float(ps["return_20d_pct"]))
                    if ps.get("return_1y_pct") is not None:
                        r1y_vals.append(float(ps["return_1y_pct"]))
                    if ps.get("vs_sma200_pct") is not None:
                        with_200 += 1
                        if float(ps["vs_sma200_pct"]) > 0:
                            above_200 += 1

                    for d in dos_by_co.get(cid, []):
                        if d["direction"] == "TAILWIND":
                            tw += 1
                        elif d["direction"] == "HEADWIND":
                            hw += 1
                        if d.get("confluence_score") is not None:
                            conf_vals.append(float(d["confluence_score"]))

                    for h in hyp_by_co.get(cid, []):
                        g = g5_by_hyp.get(int(h["id"]))
                        if g:
                            graded += 1
                            if g.get("hit_bool"):
                                hits += 1

                movers.sort(key=lambda x: x[0], reverse=True)
                avg_r5 = round(sum(r5_vals) / len(r5_vals), 2) if r5_vals else None
                avg_r20 = round(sum(r20_vals) / len(r20_vals), 2) if r20_vals else None
                avg_r1y = round(sum(r1y_vals) / len(r1y_vals), 2) if r1y_vals else None
                pct_above_200 = round(above_200 / with_200 * 100.0, 1) if with_200 else None
                avg_conf = round(sum(conf_vals) / len(conf_vals), 1) if conf_vals else None
                ev_scores = ev_map.get(key, [])

                mom_component = 50.0 + max(-25.0, min(25.0, (avg_r20 or 0.0) * 2.0))
                trend_component = ((pct_above_200 if pct_above_200 is not None else 50.0) - 50.0) * 0.3
                causal_net = (tw - hw) * 3.0
                live_score = round(max(5.0, min(98.0, mom_component + trend_component + max(-15.0, min(15.0, causal_net)))), 1)

                if live_score >= 62:
                    regime_label = "LEADING"
                elif live_score <= 42:
                    regime_label = "PRESSURED"
                else:
                    regime_label = "BALANCED"

                sec_src = top_src_by_sector.get(key) or top_src_by_sector.get("ALL") or fallback_top_src or {}

                result.append({
                    "key": key,
                    "company_count": len(members),
                    "tickers": [m["ticker"] for m in members[:6]],
                    "avg_return_5d_pct": avg_r5,
                    "avg_return_20d_pct": avg_r20,
                    "avg_return_1y_pct": avg_r1y,
                    "pct_above_sma200": pct_above_200,
                    "event_count": len(ev_scores),
                    "avg_event_impact": round(sum(ev_scores) / len(ev_scores), 1) if ev_scores else None,
                    "tailwind_dossiers": tw,
                    "headwind_dossiers": hw,
                    "avg_confluence": avg_conf,
                    "hit_rate_5d_pct": round(hits / graded * 100.0, 1) if graded else None,
                    "top_leader": f"{movers[0][1]} ({movers[0][0]:+.1f}%)" if movers else "—",
                    "top_laggard": f"{movers[-1][1]} ({movers[-1][0]:+.1f}%)" if len(movers) > 1 else "—",
                    "top_source": sec_src.get("source_name") or "—",
                    "top_source_score": sec_src.get("trust_score"),
                    "live_score": live_score,
                    "regime_label": regime_label,
                })
            result.sort(key=lambda x: (x["live_score"], x["company_count"]), reverse=True)
            return result

        sectors = _aggregate_group(lambda c: c["sector"], ev_by_sector)
        hubs = _aggregate_group(lambda c: c["hub"], ev_by_hub)
        countries = _aggregate_group(lambda c: c["country_iso3"], ev_by_country)

        return {
            "sectors": sectors,
            "hubs": hubs,
            "countries": countries,
            "sector_chart": {
                "type": "bar",
                "labels": [s["key"][:16] for s in sectors],
                "values": [s["avg_return_20d_pct"] if s["avg_return_20d_pct"] is not None else 0.0 for s in sectors],
            },
            "sector_score_chart": {
                "type": "hbar",
                "color_mode": "score",
                "unit": "",
                "max": 100,
                "left": 156,
                "labels": [s["key"][:20] for s in sectors],
                "values": [s["live_score"] for s in sectors],
            },
            "sector_quadrant_chart": {
                "type": "scatter",
                "x_label": "Avg 5D Return (%)",
                "y_label": "Avg 20D (%)",
                "points": [
                    {
                        "name": s["key"][:14],
                        "x": s["avg_return_5d_pct"] or 0.0,
                        "y": s["avg_return_20d_pct"] or 0.0,
                        "group": s["regime_label"],
                        "size": 10 + int(s["company_count"]) * 2,
                    }
                    for s in sectors
                ],
            },
            "country_chart": {
                "type": "hbar",
                "unit": "%",
                "left": 70,
                "labels": [cn["key"] for cn in countries],
                "values": [cn["avg_return_20d_pct"] if cn["avg_return_20d_pct"] is not None else 0.0 for cn in countries],
            },
            "hub_chart": {
                "type": "bar",
                "unit": "%",
                "labels": [(_cfg.TRADING_HUBS[h["key"]]["short"] if h["key"] in _cfg.TRADING_HUBS else h["key"]) for h in hubs],
                "values": [h["avg_return_20d_pct"] if h["avg_return_20d_pct"] is not None else 0.0 for h in hubs],
            },
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# PART 1D & PART 2: Live Source Leaderboard & Top Source Per Company
# ---------------------------------------------------------------------------
def build_source_live_leaderboard(*, db_path: str = "") -> Dict[str, Any]:
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        sig_by_origin = conn.execute(
            """
            SELECT source_origin, MIN(source_tier) AS source_tier, COUNT(*) AS signal_count,
                   COUNT(DISTINCT source_name) AS feed_count,
                   MAX(published_at) AS latest_at
            FROM raw_signals
            GROUP BY source_origin
            ORDER BY signal_count DESC
            """
        ).fetchall()

        hyp_by_origin = conn.execute(
            """
            SELECT h.source_origin,
                   COUNT(h.id) AS hyp_count,
                   AVG(COALESCE(h.confluence_score, 0)) AS avg_confluence,
                   SUM(CASE WHEN g.hit_bool = 1 THEN 1 ELSE 0 END) AS hits_5d,
                   COUNT(g.hypothesis_id) AS graded_5d
            FROM paper_hypotheses h
            LEFT JOIN hypothesis_grades g ON g.hypothesis_id = h.id AND g.horizon_days = 5
            GROUP BY h.source_origin
            """
        ).fetchall()
        hyp_map = {str(r["source_origin"]): dict(r) for r in hyp_by_origin}

        origins: List[Dict[str, Any]] = []
        for r in sig_by_origin:
            orig = str(r["source_origin"])
            hm = hyp_map.get(orig, {})
            graded = int(hm.get("graded_5d") or 0)
            hits = int(hm.get("hits_5d") or 0)
            origins.append({
                "origin": orig,
                "tier": f"TIER {r['source_tier']}" if r["source_tier"] is not None else "TIER 2",
                "signal_count": int(r["signal_count"]),
                "feed_count": int(r["feed_count"]),
                "latest_at": r["latest_at"],
                "hypotheses": int(hm.get("hyp_count") or 0),
                "avg_confluence": round(float(hm["avg_confluence"]), 1) if hm.get("avg_confluence") else None,
                "hit_rate_5d_pct": round(hits / graded * 100.0, 1) if graded else None,
            })

        sig_counts = {
            str(r["source_name"]): int(r["cnt"])
            for r in conn.execute(
                "SELECT source_name, COUNT(*) AS cnt FROM raw_signals GROUP BY source_name"
            ).fetchall()
        }

        src_rows = conn.execute(
            """
            SELECT r.name, r.origin, r.tier, r.sector, r.lifecycle_stage,
                   t.trust_score, t.accuracy_pts, t.recall_pts, t.speed_pts,
                   t.snr_pts, t.uptime_pts, t.n_pre_move_catches,
                   t.median_lead_hours, t.recommendation
            FROM source_registry r
            LEFT JOIN source_trust_scores t ON t.source_name = r.name AND t.sector = r.sector
            ORDER BY COALESCE(t.trust_score, 50) DESC, r.name ASC
            """
        ).fetchall()

        src_company_rows = conn.execute(
            """
            SELECT rs.source_name, c.ticker, c.name AS company_name, c.sector, c.hub,
                   COUNT(DISTINCT l.id) AS match_count,
                   AVG(COALESCE(d.confluence_score, 50)) AS avg_conf
            FROM raw_signals rs
            JOIN event_clusters ec ON ec.id = rs.event_cluster_id
            JOIN event_company_links l ON l.event_cluster_id = ec.id
            JOIN companies c ON c.id = l.company_id
            LEFT JOIN causal_dossiers d ON d.link_id = l.id
            GROUP BY rs.source_name, c.ticker
            ORDER BY match_count DESC, avg_conf DESC
            """
        ).fetchall()

        companies_for_source: Dict[str, List[str]] = defaultdict(list)
        top_sources_by_company: Dict[str, Dict[str, Any]] = {}
        trust_lookup = {str(r["name"]): float(r["trust_score"] or 50.0) for r in src_rows}

        for sc in src_company_rows:
            sname = str(sc["source_name"])
            tk = str(sc["ticker"])
            cnt = int(sc["match_count"])
            conf = round(float(sc["avg_conf"] or 50.0), 1)
            if len(companies_for_source[sname]) < 5:
                companies_for_source[sname].append(f"{tk} ({cnt})")

            tscore = trust_lookup.get(sname, 55.0)
            composite = round(tscore * 0.55 + conf * 0.35 + min(cnt, 5) * 2.0, 1)
            prev = top_sources_by_company.get(tk)
            if prev is None or composite > prev["composite_score"]:
                top_sources_by_company[tk] = {
                    "ticker": tk,
                    "company_name": sc["company_name"],
                    "sector": sc["sector"],
                    "hub": sc["hub"],
                    "top_source": sname,
                    "source_trust_score": round(tscore, 1),
                    "match_count": cnt,
                    "avg_confluence": conf,
                    "composite_score": composite,
                }

        top_sources: List[Dict[str, Any]] = []
        for r in src_rows:
            d = dict(r)
            d["total_signals"] = sig_counts.get(str(d["name"]), 0)
            d["top_companies"] = companies_for_source.get(str(d["name"]), [])
            top_sources.append(d)

        company_source_leaders = sorted(
            top_sources_by_company.values(),
            key=lambda x: (x["composite_score"], x["match_count"]),
            reverse=True,
        )

        top10 = top_sources[:10]
        trust_stacked_chart = {
            "type": "stacked_hbar",
            "max": 100,
            "left": 160,
            "labels": [str(s["name"])[:22] for s in top10],
            "series": [
                {"name": "Accuracy", "values": [round(float(s.get("accuracy_pts") or 0), 1) for s in top10]},
                {"name": "Recall", "values": [round(float(s.get("recall_pts") or 0), 1) for s in top10]},
                {"name": "Speed", "values": [round(float(s.get("speed_pts") or 0), 1) for s in top10]},
                {"name": "SNR", "values": [round(float(s.get("snr_pts") or 0), 1) for s in top10]},
                {"name": "Uptime", "values": [round(float(s.get("uptime_pts") or 0), 1) for s in top10]},
            ],
        }
        origin_bar_chart = {
            "type": "bar",
            "unit": "",
            "labels": [str(o["origin"]) for o in origins[:8]],
            "values": [int(o["signal_count"]) for o in origins[:8]],
        }

        return {
            "origins": origins,
            "top_sources": top_sources,
            "company_source_leaders": company_source_leaders[:40],
            "trust_stacked_chart": trust_stacked_chart,
            "origin_bar_chart": origin_bar_chart,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# PART 2: Dataset Vault Overview & Whitelisted Interactive Explorer
# ---------------------------------------------------------------------------
def build_dataset_overview(*, db_path: str = "") -> Dict[str, Any]:
    init_db(db_path)
    target = _cfg.get_db_path(db_path)
    conn = get_db_connection(db_path)
    try:
        table_cards: List[Dict[str, Any]] = []
        total_rows = 0
        for tkey, meta in DATASET_TABLES.items():
            cnt = int(conn.execute(f"SELECT COUNT(*) FROM {tkey}").fetchone()[0])
            latest = conn.execute(f"SELECT MAX({meta['date_col']}) FROM {tkey}").fetchone()[0]
            total_rows += cnt
            table_cards.append({
                "key": tkey,
                "label": meta["label"],
                "rows": cnt,
                "latest": latest or "—",
                "date_col": meta["date_col"],
            })

        return {
            "total_rows": total_rows,
            "tables": table_cards,
            "freshness": db_freshness_snapshot(target),
            "space_role": get_space_role(),
            "ram_budget": model_ram_budget_report(),
        }
    finally:
        conn.close()


def query_dataset_table(
    table_name: str,
    *,
    q: str = "",
    limit: int = 30,
    offset: int = 0,
    db_path: str = "",
) -> Dict[str, Any]:
    """Strictly whitelisted paginated Dataset Explorer query (zero SQL injection)."""
    tbl = str(table_name or "event_clusters").strip().lower()
    if tbl not in DATASET_TABLES:
        raise ValueError(f"Unsupported dataset table '{tbl}'.")

    meta = DATASET_TABLES[tbl]
    cols = meta["columns"]
    lim = max(1, min(int(limit), 100))
    off = max(0, int(offset))

    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        where_sql = ""
        params: List[Any] = []
        if q.strip() and meta["search_cols"]:
            like = f"%{q.strip()}%"
            conds = [f"CAST({col} AS TEXT) LIKE ?" for col in meta["search_cols"]]
            where_sql = "WHERE (" + " OR ".join(conds) + ")"
            params.extend([like] * len(conds))

        total_matched = int(
            conn.execute(f"SELECT COUNT(*) FROM {tbl} {where_sql}", params).fetchone()[0]
        )
        col_sql = ", ".join(cols)
        rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT {col_sql} FROM {tbl} {where_sql} ORDER BY {meta['order_sql']} LIMIT ? OFFSET ?",
                params + [lim, off],
            ).fetchall()
        ]
        return {
            "table": tbl,
            "label": meta["label"],
            "columns": list(cols),
            "total_matched": total_matched,
            "limit": lim,
            "offset": off,
            "rows": rows,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Pure-SVG 20-Day Sparklines (Zero JS, <220B each)
# ---------------------------------------------------------------------------
def build_svg_sparkline(values: List[float], *, width: int = 64, height: int = 22, wide: bool = False) -> str:
    clean = [float(v) for v in values if v is not None]
    if len(clean) < 2:
        return ""
    lo = min(clean)
    hi = max(clean)
    span = hi - lo
    if span <= 1e-12:
        mid = height / 2.0
        pts = f"1,{mid:.1f} {width - 1},{mid:.1f}"
    else:
        n = len(clean)
        step_x = (width - 2.0) / max(1, n - 1)
        coords = []
        for i, v in enumerate(clean):
            x = 1.0 + i * step_x
            y = 2.0 + (1.0 - (v - lo) / span) * (height - 4.0)
            coords.append(f"{x:.1f},{y:.1f}")
        pts = " ".join(coords)
    stroke = "var(--tailwind)" if clean[-1] >= clean[0] else "var(--headwind)"
    cls = "spark-svg wide" if wide else "spark-svg"
    return (
        f'<svg class="{cls}" viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true">'
        f'<polyline fill="none" stroke="{stroke}" stroke-width="1.6" stroke-linecap="round" '
        f'stroke-linejoin="round" points="{pts}"/></svg>'
    )


def get_macro_sparklines(series_keys: List[str], *, points: int = 20, db_path: str = "") -> Dict[str, str]:
    if not series_keys:
        return {}
    conn = get_db_connection(db_path)
    try:
        out: Dict[str, str] = {}
        for sk in series_keys:
            rows = conn.execute(
                """
                SELECT value FROM macro_observations
                WHERE series_key = ?
                ORDER BY obs_date DESC
                LIMIT ?
                """,
                (sk, max(5, min(int(points), 60))),
            ).fetchall()
            vals = [float(r["value"]) for r in reversed(rows)]
            svg = build_svg_sparkline(vals)
            if svg:
                out[sk] = svg
        return out
    finally:
        conn.close()


def get_company_sparklines(*, points: int = 20, db_path: str = "") -> Dict[str, Dict[str, Any]]:
    """Returns 20D SVG sparkline + latest close + 20D % change per company ticker."""
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT c.ticker, p.trade_date, p.close_val
            FROM market_prices_daily p
            JOIN companies c ON c.id = p.company_id
            WHERE c.active = 1 AND p.close_val IS NOT NULL AND p.close_val > 0
            ORDER BY c.ticker ASC, p.trade_date DESC
            """
        ).fetchall()
        grouped: Dict[str, List[float]] = defaultdict(list)
        lim = max(5, min(int(points), 40))
        for r in rows:
            tk = str(r["ticker"])
            if len(grouped[tk]) < lim:
                grouped[tk].append(float(r["close_val"]))
        out: Dict[str, Dict[str, Any]] = {}
        for tk, vals_desc in grouped.items():
            vals = list(reversed(vals_desc))
            if len(vals) < 2:
                continue
            chg = round(((vals[-1] / vals[0]) - 1.0) * 100.0, 2) if vals[0] > 0 else None
            out[tk] = {
                "close": round(vals[-1], 2),
                "chg_20d_pct": chg,
                "svg": build_svg_sparkline(vals, width=78, height=24, wide=True),
            }
        return out
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Interactive What-If Macro Shock Simulator (252D Empirical Betas + 5Y Analogs)
# ---------------------------------------------------------------------------
def build_what_if_simulation(
    *,
    brent_pct: float = 0.0,
    us10y_bps: float = 0.0,
    usd_inr_pct: float = 0.0,
    usd_jpy_pct: float = 0.0,
    copper_pct: float = 0.0,
    tickers: Optional[List[str]] = None,
    db_path: str = "",
) -> Dict[str, Any]:
    """
    Computes estimated stock price sensitivity across all tracked companies using
    verified rolling 252-day empirical OLS betas in `company_macro_betas` plus
    available 5-year historical analog base rates.

    Note: `US10Y` betas in SQLite were regressed against % daily change in yield level,
    so `us10y_bps` is converted to yield-% change using the latest verified US 10Y yield.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        # Latest US 10Y yield level for accurate bps -> % conversion
        y_row = conn.execute(
            "SELECT value FROM macro_observations WHERE series_key = 'US10Y' ORDER BY obs_date DESC LIMIT 1"
        ).fetchone()
        us10y_level = float(y_row["value"]) if (y_row and y_row["value"] and float(y_row["value"]) > 0.25) else 4.2
        us10y_pct_equiv = (float(us10y_bps) / 100.0) / us10y_level * 100.0

        shocks = {
            "BRENT": float(brent_pct),
            "US10Y": us10y_pct_equiv,
            "USD_INR": float(usd_inr_pct),
            "USD_JPY": float(usd_jpy_pct),
            "COPPER": float(copper_pct),
        }
        has_shock = any(abs(v) > 1e-6 for v in shocks.values())

        # Fetch all active companies & their empirical betas
        beta_rows = conn.execute(
            """
            SELECT c.id, c.ticker, c.name, c.hub, c.sector,
                   b.macro_series_key, b.beta, b.corr_r, b.r_squared, b.n_obs
            FROM companies c
            JOIN company_macro_betas b ON b.company_id = c.id
            WHERE c.active = 1 AND b.macro_series_key IN ('BRENT', 'US10Y', 'USD_INR', 'USD_JPY', 'COPPER')
            """
        ).fetchall()

        # Optional 5Y analog lookup for dominant shock factor
        dominant_key = max(shocks.items(), key=lambda kv: abs(kv[1]))[0] if has_shock else "BRENT"
        dominant_dir = "UP" if shocks[dominant_key] >= 0 else "DOWN"
        analog_rows = conn.execute(
            """
            SELECT ticker, macro_series_key, trigger_direction, n_events, avg_alpha_5d
            FROM historical_analog_base_rates
            WHERE macro_series_key = ? AND trigger_direction = ?
            """,
            (dominant_key, dominant_dir),
        ).fetchall()
        analog_map = {str(a["ticker"]).upper(): dict(a) for a in analog_rows}

        by_company: Dict[int, Dict[str, Any]] = {}
        for r in beta_rows:
            cid = int(r["id"])
            entry = by_company.setdefault(cid, {
                "ticker": str(r["ticker"]),
                "name": str(r["name"]),
                "hub": str(r["hub"]),
                "sector": str(r["sector"]),
                "est_move_pct": 0.0,
                "contributions": {},
                "max_abs_corr": 0.0,
                "avg_n_obs": 0,
                "_n_list": [],
            })
            sk = str(r["macro_series_key"])
            beta = float(r["beta"])
            corr = float(r["corr_r"])
            contrib = beta * shocks[sk]
            entry["est_move_pct"] += contrib
            entry["contributions"][sk] = round(contrib, 2)
            if abs(shocks[sk]) > 1e-6 and abs(corr) > entry["max_abs_corr"]:
                entry["max_abs_corr"] = abs(corr)
            entry["_n_list"].append(int(r["n_obs"]))

        # Optional multi-factor Ridge residual std for realistic 10th-90th percentile shock ranges
        fm_map: Dict[int, Dict[str, Any]] = {}
        try:
            for fr in conn.execute(
                "SELECT company_id, resid_std_pct, r_squared FROM company_factor_models"
            ).fetchall():
                fm_map[int(fr["company_id"])] = {
                    "resid_std_pct": float(fr["resid_std_pct"] or 1.5),
                    "r_squared": float(fr["r_squared"] or 0.0),
                }
        except Exception:
            pass

        results: List[Dict[str, Any]] = []
        for cid, entry in by_company.items():
            nl = entry.pop("_n_list")
            entry["avg_n_obs"] = int(round(sum(nl) / len(nl))) if nl else 0
            est = round(max(-35.0, min(35.0, entry["est_move_pct"])), 2)
            entry["est_move_pct"] = est
            entry["max_abs_corr"] = round(entry["max_abs_corr"], 2)
            # 10th-90th percentile 1-week band (+/- 1.28 * residual_std * sqrt(5) scaled by shock)
            fm_info = fm_map.get(cid)
            rstd = fm_info["resid_std_pct"] if fm_info else 1.4
            band = round(max(0.8, min(12.0, 1.28 * rstd * (1.2 if has_shock else 0.5))), 2)
            entry["est_low_pct"] = round(est - band, 2)
            entry["est_high_pct"] = round(est + band, 2)
            entry["model_r2"] = round(fm_info["r_squared"], 2) if fm_info else None
            an = analog_map.get(entry["ticker"].upper())
            entry["analog_5y"] = {
                "macro": an["macro_series_key"],
                "dir": an["trigger_direction"],
                "n_events": int(an["n_events"]),
                "avg_alpha_5d": round(float(an["avg_alpha_5d"]), 2) if an.get("avg_alpha_5d") is not None else None,
            } if an else None
            results.append(entry)

        if tickers:
            allowed = {str(t).strip().upper() for t in tickers if str(t).strip()}
            results = [r for r in results if r["ticker"].upper() in allowed]

        results.sort(key=lambda x: x["est_move_pct"], reverse=True)
        beneficiaries = [r for r in results if r["est_move_pct"] > 0][:5]
        pressured = sorted([r for r in results if r["est_move_pct"] < 0], key=lambda x: x["est_move_pct"])[:5]

        watchlist_summary = None
        if tickers and results:
            avg_est = round(sum(r["est_move_pct"] for r in results) / len(results), 2)
            avg_low = round(sum(r["est_low_pct"] for r in results) / len(results), 2)
            avg_high = round(sum(r["est_high_pct"] for r in results) / len(results), 2)
            watchlist_summary = {
                "count": len(results),
                "avg_est_move_pct": avg_est,
                "est_low_pct": avg_low,
                "est_high_pct": avg_high,
                "tickers": [r["ticker"] for r in results],
            }

        # Diverging bar chart: Top 5 Beneficiaries + Top 5 Pressured
        chart_rows = beneficiaries + list(reversed(pressured))
        chart_spec = {
            "type": "hbar",
            "unit": "%",
            "left": 100,
            "labels": [r["ticker"] for r in chart_rows],
            "values": [r["est_move_pct"] for r in chart_rows],
        }

        return {
            "inputs": {
                "brent_pct": round(float(brent_pct), 2),
                "us10y_bps": round(float(us10y_bps), 1),
                "us10y_level": round(us10y_level, 2),
                "us10y_pct_equiv": round(us10y_pct_equiv, 2),
                "usd_inr_pct": round(float(usd_inr_pct), 2),
                "usd_jpy_pct": round(float(usd_jpy_pct), 2),
                "copper_pct": round(float(copper_pct), 2),
            },
            "dominant_factor": dominant_key,
            "dominant_direction": dominant_dir,
            "company_count": len(results),
            "has_shock": has_shock,
            "beneficiaries": beneficiaries,
            "pressured": pressured,
            "watchlist_summary": watchlist_summary,
            "chart": chart_spec,
        }
    finally:
        conn.close()
