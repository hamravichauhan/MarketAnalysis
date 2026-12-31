"""
Causal Lab — FastAPI Editorial Workbench & Read-Only Intelligence API (Phase 1 / Tier A++).

Personal analytical research & hypothesis-testing platform — strictly NOT financial advice.
"""

import json
import math
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import config as _cfg
from analytics_compare import (
    build_company_comparison,
    build_dataset_overview,
    build_sector_country_scoreboard,
    build_source_live_leaderboard,
    build_thesis_vs_reality,
    build_what_if_simulation,
    get_company_sparklines,
    get_macro_sparklines,
    query_dataset_table,
)
from briefing import build_morning_brief
from security import causal_security_middleware, clear_mem_cache, mem_cached
from connectors.macro_feeds import get_latest_macro_snapshot, get_latest_market_regime, get_macro_series_history
from connectors.market_prices import (
    classify_priced_in_status,
    get_company_price_history,
    is_within_earnings_window,
)
from db import get_db_connection, init_db, search_companies_fts, search_events_fts, utc_now_iso
from historical_analogs import find_analogs_for_dossier
from hf_sync import merge_collector_vault_into_analyst, restore_from_hf_dataset
from impact import preview_exposed_companies
from local_models import get_space_role, model_ram_budget_report
import quant_engine
import daily_sim
import v8_analogs
import v8_analytics
import v8_digest
import v8_events
import v8_intel
import v8_research_engine
import v8_risk
import v9_calibration
import chatbot_engine
import semantic_index
from playground import (
    build_company_event_pins,
    build_correlation_playground,
    build_heatmap_data,
    build_network_graph,
    build_sector_replay_frames,
    get_fx_rates,
)
from proof_ledger import (
    build_fun_100_tracker,
    build_proof_dashboard_data,
    export_daily_proof_csv,
    export_graded_predictions_csv,
    verify_proof_chain,
)
from scorecard import compute_signal_lab_metrics
from source_governance import admit_source_to_sandbox, transition_source_stage
from vault_api import build_vault_manifest, export_vault_table
from watchlist_seed import seed_watchlist


def _jload(raw: Any, default: Any) -> Any:
    if isinstance(raw, (list, dict)):
        return raw
    try:
        v = json.loads(str(raw or ""))
        return v if isinstance(v, type(default)) else default
    except Exception:
        return default


_MD_CLEAN_RE = re.compile(r"(\*\*|__|##+|`+)")


def _clean_plain_summary(text: Any) -> str:
    raw = str(text or "")
    if not raw:
        return ""
    cleaned = _MD_CLEAN_RE.sub("", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _hydrate_event(row: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(row)
    d["summary"] = _clean_plain_summary(d.get("summary"))
    d["breakdown"] = _jload(d.get("impact_breakdown_json"), {})
    d["source_origins"] = _jload(d.get("source_origins_json"), [])
    d["countries"] = _jload(d.get("countries_json"), [])
    d["hubs"] = _jload(d.get("hubs_json"), [])
    d["sectors"] = _jload(d.get("sectors_json"), [])
    d["commodities"] = _jload(d.get("commodities_json"), [])
    d["macro_channels"] = _jload(d.get("macro_channels_json"), [])
    d["channel_direction"] = _jload(d.get("channel_direction_json"), {})
    return d


def _hydrate_company(row: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(row)
    d["aliases"] = _jload(d.get("aliases_json"), [])
    d["revenue_geo"] = _jload(d.get("revenue_geo_json"), {})
    d["macro_sensitivities"] = _jload(d.get("macro_sensitivities_json"), {})
    d["upstream_suppliers"] = _jload(d.get("upstream_suppliers_json"), [])
    d["downstream_customers"] = _jload(d.get("downstream_customers_json"), [])
    d["direct_competitors"] = _jload(d.get("direct_competitors_json"), [])
    return d


def _get_stats(db_path: str = "") -> Dict[str, int]:
    def _load() -> Dict[str, int]:
        conn = get_db_connection(db_path)
        try:
            return {
                "events": int(conn.execute("SELECT COUNT(*) FROM event_clusters WHERE status = 'active'").fetchone()[0]),
                "signals": int(conn.execute("SELECT COUNT(*) FROM raw_signals").fetchone()[0]),
                "companies": int(conn.execute("SELECT COUNT(*) FROM companies WHERE active = 1").fetchone()[0]),
                "macro_series": int(conn.execute("SELECT COUNT(*) FROM macro_series").fetchone()[0]),
                "macro_obs": int(conn.execute("SELECT COUNT(*) FROM macro_observations").fetchone()[0]),
                "filings": int(conn.execute("SELECT COUNT(*) FROM corporate_filings").fetchone()[0]),
                "insiders": int(conn.execute("SELECT COUNT(*) FROM insider_transactions").fetchone()[0]),
                "price_bars": int(conn.execute("SELECT COUNT(*) FROM market_prices_daily").fetchone()[0]),
                "dossiers": int(conn.execute("SELECT COUNT(*) FROM causal_dossiers").fetchone()[0]),
                "hypotheses": int(conn.execute("SELECT COUNT(*) FROM paper_hypotheses").fetchone()[0]),
                "grades": int(conn.execute("SELECT COUNT(*) FROM hypothesis_grades").fetchone()[0]),
            }
        finally:
            conn.close()
    return mem_cached(f"stats:{db_path or 'default'}", 30.0, _load)


def _paginate(total: int, page: int, per_page: int) -> Dict[str, Any]:
    pp = max(1, min(int(per_page), 100))
    total_pages = max(1, math.ceil(max(0, int(total)) / pp))
    cur = max(1, min(int(page), total_pages))
    start_page = max(1, cur - 2)
    end_page = min(total_pages, cur + 2)
    return {
        "page": cur,
        "per_page": pp,
        "total": int(total),
        "total_pages": total_pages,
        "offset": (cur - 1) * pp,
        "has_prev": cur > 1,
        "has_next": cur < total_pages,
        "pages": list(range(start_page, end_page + 1)),
    }


def _query_events(
    *,
    hub: str = "",
    origin: str = "",
    channel: str = "",
    tier: str = "",
    convergent_only: bool = False,
    limit: int = 40,
    offset: int = 0,
    db_path: str = "",
) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    try:
        clauses = ["status = 'active'"]
        params: List[Any] = []
        if hub and hub in _cfg.TRADING_HUBS:
            clauses.append("hubs_json LIKE ?")
            params.append(f'%"{hub}"%')
        if origin:
            clauses.append("source_origins_json LIKE ?")
            params.append(f'%"{origin}"%')
        if channel and channel in _cfg.MACRO_CHANNELS:
            clauses.append("macro_channels_json LIKE ?")
            params.append(f'%"{channel}"%')
        if tier in ("HIGH", "MEDIUM", "LOW"):
            clauses.append("impact_tier = ?")
            params.append(tier)
        if convergent_only:
            clauses.append("convergent_origins_count >= 2")

        where_sql = " AND ".join(clauses)
        params.append(max(1, min(int(limit), 100)))
        params.append(max(0, int(offset)))
        rows = conn.execute(
            f"""
            SELECT * FROM event_clusters
            WHERE {where_sql}
            ORDER BY market_impact_score DESC, event_date DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            params,
        ).fetchall()
        return [_hydrate_event(dict(r)) for r in rows]
    finally:
        conn.close()


def _count_events(
    *,
    hub: str = "",
    origin: str = "",
    channel: str = "",
    tier: str = "",
    convergent_only: bool = False,
    db_path: str = "",
) -> int:
    conn = get_db_connection(db_path)
    try:
        clauses = ["status = 'active'"]
        params: List[Any] = []
        if hub and hub in _cfg.TRADING_HUBS:
            clauses.append("hubs_json LIKE ?")
            params.append(f'%"{hub}"%')
        if origin:
            clauses.append("source_origins_json LIKE ?")
            params.append(f'%"{origin}"%')
        if channel and channel in _cfg.MACRO_CHANNELS:
            clauses.append("macro_channels_json LIKE ?")
            params.append(f'%"{channel}"%')
        if tier in ("HIGH", "MEDIUM", "LOW"):
            clauses.append("impact_tier = ?")
            params.append(tier)
        if convergent_only:
            clauses.append("convergent_origins_count >= 2")
        where_sql = " AND ".join(clauses)
        return int(conn.execute(f"SELECT COUNT(*) FROM event_clusters WHERE {where_sql}", params).fetchone()[0])
    finally:
        conn.close()


def _query_companies(
    *,
    hub: str = "",
    sector: str = "",
    db_path: str = "",
) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    try:
        clauses = ["c.active = 1"]
        params: List[Any] = []
        if hub and hub in _cfg.TRADING_HUBS:
            clauses.append("c.hub = ?")
            params.append(hub)
        if sector:
            clauses.append("c.sector = ?")
            params.append(sector)
        where_sql = " AND ".join(clauses)
        rows = conn.execute(
            f"""
            SELECT c.*, e.revenue_geo_json, e.macro_sensitivities_json,
                   e.upstream_suppliers_json, e.downstream_customers_json,
                   e.direct_competitors_json, e.exposure_notes, e.exposure_source,
                   e.filing_basis_period
            FROM companies c
            JOIN company_exposures e ON e.company_id = c.id
            WHERE {where_sql}
            ORDER BY c.hub ASC, c.ticker ASC
            """,
            params,
        ).fetchall()
        return [_hydrate_company(dict(r)) for r in rows]
    finally:
        conn.close()


def _start_optional_refresh_loop() -> Optional[threading.Event]:
    if _cfg.is_testing_mode():
        return None
    try:
        interval_min = int(os.environ.get("CAUSAL_REFRESH_INTERVAL_MIN", "0") or "0")
    except ValueError:
        interval_min = 0
    if interval_min <= 0:
        return None
    stop_event = threading.Event()

    def _loop() -> None:
        while not stop_event.wait(interval_min * 60):
            try:
                from hf_sync import (
                    backup_to_hf_dataset,
                    merge_collector_vault_into_analyst,
                    restore_from_hf_dataset,
                )
                from worker import (
                    run_governance_and_analogs_cycle,
                    run_tier_a_cycle,
                    run_tier_b_cycle,
                    run_tier_c_cycle,
                )
                role = get_space_role()
                if role == "collector":
                    restore_from_hf_dataset(role="collector")
                    run_tier_a_cycle()
                    run_tier_b_cycle()
                elif role == "analyst":
                    # Restore latest analyst scorecard (preserves ZeroGPU LLM dossiers & proof ledger),
                    # then additively merge fresh Tier A/B data from Space 1's vault.
                    restore_from_hf_dataset(role="analyst")
                    merge_collector_vault_into_analyst()
                    run_tier_c_cycle()
                    run_governance_and_analogs_cycle()
                else:
                    run_tier_a_cycle()
                    run_tier_b_cycle()
                    run_tier_c_cycle()
                    run_governance_and_analogs_cycle()
                backup_to_hf_dataset(role=role)
                clear_mem_cache()
                semantic_index.prewarm_analytics_cache(async_bg=True)
            except Exception:
                pass

    t = threading.Thread(target=_loop, name="causal-refresh-loop", daemon=True)
    t.start()
    return stop_event


@asynccontextmanager
async def lifespan(_app: FastAPI):
    role = get_space_role()
    restore_from_hf_dataset(role=role)
    init_db()
    seed_watchlist()
    if role == "analyst":
        merge_collector_vault_into_analyst()
    stop_ev = _start_optional_refresh_loop()
    yield
    if stop_ev is not None:
        stop_ev.set()


app = FastAPI(
    title="Causal Lab — Global Causal Market Intelligence",
    description=_cfg.DISCLAIMER_TEXT,
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=500)
app.middleware("http")(causal_security_middleware)

STATIC_DIR = os.path.join(_cfg.BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(_cfg.BASE_DIR, "templates")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

templates = Jinja2Templates(directory=TEMPLATES_DIR)


def _human_dir(val: Any) -> str:
    v = str(val or "").upper()
    return {"TAILWIND": "Likely Boost", "HEADWIND": "Likely Pressure", "MIXED": "Mixed Impact"}.get(v, v.title() or "Mixed")


def _human_fresh(val: Any) -> str:
    v = str(val or "").upper()
    return {
        "FRESH": "Early (Not Priced In)",
        "ALREADY_PRICED_IN": "Already Moved",
        "PARTIAL": "Partially Moved",
        "UNKNOWN": "Watching",
    }.get(v, v.replace("_", " ").title())


def _human_regime(val: Any) -> str:
    v = str(val or "").upper()
    mapping = {
        "RISK_ON": "Positive Mood",
        "RISK_OFF": "Cautious Mood",
        "NEUTRAL": "Balanced Mood",
        "LOW_VOL": "Calm Swings",
        "NORMAL_VOL": "Normal Swings",
        "HIGH_VOL": "Big Swings",
    }
    if "|" in v:
        parts = [mapping.get(p.strip(), p.strip().replace("_", " ").title()) for p in v.split("|")]
        return " · ".join(parts)
    return mapping.get(v, v.replace("_", " ").title() or "Normal")


def _human_order(val: Any) -> str:
    v = str(val or "").upper()
    return {"1ST_ORDER": "Direct Impact", "2ND_ORDER": "Ripple Effect"}.get(v, v.replace("_", " ").title())


def _human_impact(val: Any) -> str:
    v = str(val or "").upper()
    return {"HIGH": "Major News", "MEDIUM": "Notable", "LOW": "Routine"}.get(v, v.title())


def _human_hub(val: Any) -> str:
    v = str(val or "").upper()
    if v in _cfg.TRADING_HUBS:
        return str(_cfg.TRADING_HUBS[v]["short"])
    return v.replace("_", " ").title() or "Global"


def _human_mech(val: Any) -> str:
    v = str(val or "").upper().strip()
    mapping = {
        "INPUT_COST_SQUEEZE": "Higher Input Costs",
        "MARGIN_EXPANSION": "Profit Margin Boost",
        "FX_TAILWIND": "Currency Boost",
        "FX_HEADWIND": "Currency Pressure",
        "RATE_SENSITIVITY": "Interest Rate Impact",
        "DEMAND_SURGE": "Stronger Demand",
        "EXPORT_RESTRICTION": "Export Curbs",
        "REGULATORY_HIT": "Regulatory Pressure",
        "COMPETITOR_SUBSTITUTION": "Market Share Shift",
        "SUPPLY_CHAIN_DISRUPTION": "Supply Chain Delay",
    }
    return mapping.get(v, v.replace("_", " ").title() or "Market Driver")


def _human_stage(val: Any) -> str:
    v = str(val or "").strip().lower()
    if "p&l" in v or "revenue" in v or "cost" in v:
        return "Company Effect"
    if "event" in v:
        return "What Happened"
    if "channel" in v or "macro" in v:
        return "Market Link"
    if "impact" in v or "expected" in v:
        return "Expected Result"
    return str(val or "").title()


def _fmt_num(val: Any, decimals: int = 0) -> str:
    if val is None or val == "":
        return "—"
    try:
        num = float(val)
        if decimals <= 0:
            return f"{num:,.0f}"
        return f"{num:,.{decimals}f}"
    except (TypeError, ValueError):
        return str(val)


def _human_align(val: Any) -> str:
    v = str(val or "").upper().strip()
    if v.startswith("HIT"):
        return "Matched (" + v.replace("HIT ", "").strip("()") + ")" if "(" in v else "Matched"
    if v.startswith("MISS"):
        return "Missed (" + v.replace("MISS ", "").strip("()") + ")" if "(" in v else "Missed"
    return {
        "TRACKING ALIGNED": "Moving Our Way",
        "TRACKING AGAINST": "Moving Against",
        "AWAITING NEXT CLOSE": "Awaiting Next Open",
        "LIVE (T=0)": "Starting Today",
    }.get(v, v.replace("_", " ").title())


def _match_strength_label(score: Any) -> str:
    try:
        n = int(round(float(score)))
    except (TypeError, ValueError):
        return "Weak"
    if n >= 80:
        return "Strong"
    if n >= 65:
        return "Medium"
    return "Weak"


def _match_strength_tip(score: Any) -> str:
    try:
        n = int(round(float(score)))
    except (TypeError, ValueError):
        n = 0
    lbl = _match_strength_label(n)
    return (
        f"Match strength: {lbl} ({n}/100). Thresholds: Strong 80+, Medium 65–79, Weak <65. "
        "Measures how clearly the news and supply chain link to these companies — not a chance of being right."
    )


_PATHWAY_PLAIN = {
    "DIRECT_MENTION": "named directly in the story",
    "DIRECT_CHANNEL": "direct exposure to this market driver",
    "SUPPLY_CHAIN_UP": "a supplier is affected",
    "SUPPLY_CHAIN_DOWN": "a customer is affected",
    "COMPETITOR_SUB": "a rival is affected",
    "OFFICIAL_FILING": "an official filing",
}


def _clean_chain_detail(text: Any) -> str:
    s = _clean_plain_summary(text)
    if not s:
        return ""
    s = re.sub(
        r"(1ST|2ND)_ORDER via ([A-Za-z0-9_]+) \((.*?)\)",
        lambda m: (
            f"{'Direct impact' if m.group(1) == '1ST' else 'Ripple effect'}: "
            f"{_PATHWAY_PLAIN.get(m.group(2).upper(), m.group(2).lower().replace('_', ' '))} "
            f"(topic: {m.group(3)})"
        ),
        s,
    )
    s = re.sub(
        r"Expected (TAILWIND|HEADWIND|MIXED) \((.*?)\) for",
        lambda m: f"{_human_dir(m.group(1))} ({m.group(2).lower()}) for",
        s,
    )
    s = (
        s.replace("(FRESH)", "(not priced in yet)")
        .replace("(PARTIALLY_PRICED)", "(partly priced in)")
        .replace("(ALREADY_PRICED_IN)", "(already moved)")
        .replace(" ROW ", " Rest of world ")
        .replace("ROW ", "Rest of world ")
        .replace("CHINA ", "China ")
        .replace("INDIA ", "India ")
        .replace("EU ", "Europe ")
    )
    return s


def _short_company_name(name: Any) -> str:
    raw = str(name or "").strip()
    if not raw:
        return ""
    cleaned = re.sub(
        r",?\s+(Inc\.?|Corp(oration)?\.?|Limited|Ltd\.?|plc|S\.A\.|Company|Holdings|N\.V\.|SE|AG)\b.*$",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(r"\s*\([^)]*\)$", "", cleaned).strip()
    if len(cleaned) <= 22:
        return cleaned or raw[:22]
    words = cleaned.split()
    return " ".join(words[:2]) if len(words) >= 2 else cleaned[:22]


def _ordinal(val: Any) -> str:
    try:
        n = int(round(float(val)))
    except Exception:
        return str(val or "—")
    if 10 <= (n % 100) <= 20:
        sfx = "th"
    else:
        sfx = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{sfx}"


def _fmt_spct(val: Any, digits: int = 1) -> str:
    if val is None or val == "":
        return "—"
    try:
        v = float(val)
    except Exception:
        return "—"
    if abs(v) < (0.5 * (10 ** -digits)):
        v = 0.0
    return f"{v:+.{digits}f}%"


templates.env.filters["human_dir"] = _human_dir
templates.env.filters["ordinal"] = _ordinal
templates.env.filters["fmt_spct"] = _fmt_spct
templates.env.filters["human_fresh"] = _human_fresh
templates.env.filters["human_regime"] = _human_regime
templates.env.filters["human_order"] = _human_order
templates.env.filters["human_impact"] = _human_impact
templates.env.filters["human_hub"] = _human_hub
templates.env.filters["human_mech"] = _human_mech
templates.env.filters["human_stage"] = _human_stage
templates.env.filters["human_align"] = _human_align
templates.env.filters["fmt_num"] = _fmt_num
templates.env.filters["match_strength"] = _match_strength_label
templates.env.filters["match_strength_tip"] = _match_strength_tip
templates.env.filters["clean_chain"] = _clean_chain_detail
templates.env.filters["short_co"] = _short_company_name


@app.get("/health")
def health_shortcut():
    return {"status": "ok"}


@app.get("/manifest.json")
def pwa_manifest():
    manifest_path = os.path.join(STATIC_DIR, "manifest.json")
    if os.path.exists(manifest_path):
        return FileResponse(manifest_path, media_type="application/manifest+json")
    raise HTTPException(status_code=404, detail="Manifest not found")


@app.get("/robots.txt", response_class=PlainTextResponse)
def robots_txt():
    return (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /_internal/\n"
        "Disallow: /api/v1/vault/\n"
    )


_DATASET_NAVS = {"dataset", "companies", "macro", "filings", "sources", "methodology"}


def _get_freshness_pill(db_path: str = "") -> Dict[str, Any]:
    def _load() -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        is_weekend = now.weekday() >= 5
        conn = get_db_connection(db_path)
        try:
            row = conn.execute(
                """
                SELECT
                    (SELECT MAX(first_seen_at) FROM raw_signals) AS last_sig,
                    (SELECT MAX(obs_date) FROM macro_observations) AS last_macro
                """
            ).fetchone()
            last_sig = str(row["last_sig"] or "") if row else ""
            last_macro = str(row["last_macro"] or "") if row else ""
        finally:
            conn.close()

        ago_label = ""
        if last_sig:
            try:
                ts = datetime.fromisoformat(last_sig.replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                mins = int(max(0, (now - ts).total_seconds() // 60))
                if mins < 60:
                    ago_label = f"Updated {max(1, mins)}m ago"
                elif mins < 1440:
                    ago_label = f"Updated {mins // 60}h ago"
                else:
                    ago_label = f"Updated {mins // 1440}d ago"
            except Exception:
                ago_label = f"Data {last_macro}" if last_macro else "Live"

        if is_weekend:
            return {
                "label": f"Weekend — Markets Closed" + (f" · {last_macro}" if last_macro else ""),
                "is_closed": True,
                "last_macro": last_macro,
            }
        return {
            "label": ago_label or (f"Updated {last_macro}" if last_macro else "Live"),
            "is_closed": False,
            "last_macro": last_macro,
        }
    return mem_cached(f"fresh_pill:{db_path or 'default'}", 60.0, _load)


def _resolve_nav_section(request: Request, active_nav: str) -> Tuple[str, str]:
    """Maps every existing URL & query-param tab into the 5-item navigation IA (no redirects)."""
    view_q = (request.query_params.get("view") or "").strip().lower()
    tab_q = (request.query_params.get("tab") or "").strip().lower()

    if active_nav in ("desk", "briefing", "daily_sim"):
        return "today", active_nav
    if active_nav in ("companies", "dossiers", "filings", "screener"):
        return "companies", active_nav
    if active_nav in ("macro", "radar"):
        return "markets", active_nav
    if active_nav in ("dataset", "quant", "portfolio", "event_study", "explore"):
        return "explore", active_nav
    if active_nav in ("scorecard", "proof", "lab", "sources", "methodology"):
        return "track_record", active_nav
    if active_nav == "compare":
        if view_q == "companies":
            return "companies", "compare_companies"
        if view_q == "sectors":
            return "markets", "compare_sectors"
        if view_q == "simulator":
            return "explore", "compare_simulator"
        if view_q == "sources":
            return "track_record", "sources"
        return "track_record", "compare_thesis"
    if active_nav == "playground":
        if tab_q in ("", "heatmap"):
            return "markets", "playground_heatmap"
        return "explore", f"playground_{tab_q}"
    return "today", active_nav


def _base_ctx(request: Request, active_nav: str) -> Dict[str, Any]:
    section, subnav_key = _resolve_nav_section(request, active_nav)
    return {
        "request": request,
        "active_nav": active_nav,
        "active_section": section,
        "active_subnav": subnav_key,
        "active_mode": "dataset" if active_nav in _DATASET_NAVS else "analyst",
        "disclaimer": _cfg.DISCLAIMER_TEXT,
        "hubs": _cfg.TRADING_HUBS,
        "channels": _cfg.MACRO_CHANNELS,
        "stats": _get_stats(),
        "freshness": _get_freshness_pill(),
    }


_MACRO_SHORT_LABELS = {
    "IDX_GSPC": "S&P 500",
    "IDX_NSEI": "Nifty 50",
    "IDX_STOXX50E": "STOXX 50",
    "IDX_N225": "Nikkei 225",
    "IDX_HSI": "Hang Seng",
    "BRENT": "Brent oil",
    "GOLD": "Gold",
    "US10Y": "US 10-yr",
    "USD_INR": "USD/INR",
    "VIX": "Fear (VIX)",
}


def _build_today_story_cards(max_cards: int = 5, db_path: str = "") -> List[Dict[str, Any]]:
    """
    Quality-gated 'What moved and why' cards for Today:
    - Includes ONLY active events linked to >= 1 tracked company with a dossier & real mechanism.
    - Never pads if fewer than max_cards pass (e.g. 0, 1, or 2).
    - When >4 companies tie at the top cutoff, marks `is_broad_impact = True`, groups by industry,
      and links to `/events/{slug}#companies` rather than showing tied companies as a fake top 4.
    """
    conn = get_db_connection(db_path)
    try:
        ev_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT e.id, e.slug, e.title, e.summary, e.event_date,
                       e.market_impact_score, e.impact_tier,
                       e.convergent_origins_count, e.source_origins_json, e.source_count,
                       MAX(l.match_confidence) AS max_conf,
                       COUNT(DISTINCT l.company_id) AS linked_cnt
                FROM event_clusters e
                JOIN event_company_links l ON l.event_cluster_id = e.id
                JOIN causal_dossiers d ON d.link_id = l.id
                WHERE e.status = 'active'
                  AND TRIM(COALESCE(d.primary_mechanism, '')) != ''
                GROUP BY e.id
                ORDER BY e.convergent_origins_count DESC, e.market_impact_score DESC, e.event_date DESC, MAX(l.match_confidence) DESC
                LIMIT ?
                """,
                (max(1, min(int(max_cards), 8)),),
            ).fetchall()
        ]
        cards: List[Dict[str, Any]] = []
        for ev in ev_rows:
            cos = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT c.ticker, c.name, c.hub, c.sector,
                           l.inferred_direction AS direction, l.match_confidence, l.order_type,
                           d.id AS dossier_id, d.primary_mechanism, d.priced_in_status,
                           d.priced_in_5d_pct, d.transmission_chain_json
                    FROM event_company_links l
                    JOIN companies c ON c.id = l.company_id
                    JOIN causal_dossiers d ON d.link_id = l.id
                    WHERE l.event_cluster_id = ?
                      AND TRIM(COALESCE(d.primary_mechanism, '')) != ''
                    ORDER BY l.match_confidence DESC,
                             CASE WHEN l.order_type = '1ST_ORDER' THEN 0 ELSE 1 END ASC,
                             c.ticker ASC
                    """,
                    (ev["id"],),
                ).fetchall()
            ]
            if not cos:
                continue

            dirs = {str(x["direction"]) for x in cos}
            ev_dir = next(iter(dirs)) if len(dirs) == 1 else "MIXED"
            dir_verb = {
                "TAILWIND": "may benefit",
                "HEADWIND": "may come under pressure",
                "MIXED": "could go either way",
            }.get(ev_dir, "may be affected")

            # Detect ties or broad multi-company reach so we never present arbitrary names as a fake "top 4"
            conf_counts: Dict[int, int] = {}
            for x in cos:
                cv = int(x.get("match_confidence") or 0)
                conf_counts[cv] = conf_counts.get(cv, 0) + 1
            max_tie = max(conf_counts.values()) if conf_counts else 0
            is_broad = len(cos) > 4 and (
                int(cos[3]["match_confidence"]) == int(cos[4]["match_confidence"])
                or max_tie >= 4
                or len(cos) >= 8
            )
            sector_counts: Dict[str, int] = {}
            for x in cos:
                sec = str(x.get("sector") or "Other")
                sector_counts[sec] = sector_counts.get(sec, 0) + 1
            industry_groups = [
                {"sector": sec, "count": cnt}
                for sec, cnt in sorted(sector_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ]

            lead_d = cos[0]
            raw_chain = _jload(lead_d.get("transmission_chain_json"), [])
            picked = [s for s in raw_chain if int(s.get("step") or 0) in (1, 2, 4)] or raw_chain[:3]
            why_steps = [
                {"num": idx + 1, "text": _clean_chain_detail(s.get("detail") or "")}
                for idx, s in enumerate(picked[:3])
                if str(s.get("detail") or "").strip()
            ]

            max_conf = max(int(x.get("match_confidence") or 0) for x in cos)
            origins = _jload(ev.get("source_origins_json"), [])
            src_n = max(1, len(origins) or int(ev.get("source_count") or 1))

            formatted_cos = [
                {
                    "ticker": str(x["ticker"]),
                    "name": str(x["name"]),
                    "short_name": _short_company_name(x["name"]),
                    "sector": str(x.get("sector") or ""),
                    "direction": str(x["direction"]),
                    "dir_label": _human_dir(x["direction"]),
                    "order_label": "Direct" if str(x.get("order_type")) == "1ST_ORDER" else "Ripple",
                    "match_confidence": int(x.get("match_confidence") or 0),
                    "match_strength": _match_strength_label(x.get("match_confidence")),
                    "dossier_id": int(x["dossier_id"]),
                }
                for x in cos
            ]

            channels = _jload(ev.get("macro_channels_json"), [])
            ch_dirs = _jload(ev.get("channel_direction_json"), {})
            co_ids = [int(x["company_id"]) for x in cos if x.get("company_id") is not None]
            hist_ctx = semantic_index.get_event_historical_context(channels, ch_dirs, co_ids, db_path=db_path)

            cards.append({
                "event_id": int(ev["id"]),
                "slug": str(ev["slug"]),
                "title": str(ev["title"]),
                "event_date": str(ev["event_date"]),
                "source_count": src_n,
                "direction": ev_dir,
                "dir_label": _human_dir(ev_dir),
                "dir_verb": dir_verb,
                "company_count": len(formatted_cos),
                "is_broad_impact": is_broad,
                "top_companies": [] if is_broad else formatted_cos[:4],
                "extra_companies_count": 0 if is_broad else max(0, len(formatted_cos) - 4),
                "industry_groups": industry_groups,
                "all_companies": formatted_cos[:8],
                "match_confidence": max_conf,
                "match_strength": _match_strength_label(max_conf),
                "match_strength_tip": _match_strength_tip(max_conf),
                "priced_in_label": _human_fresh(lead_d.get("priced_in_status")),
                "mechanism_label": _human_mech(lead_d.get("primary_mechanism")),
                "why_steps": why_steps,
                "historical_context": hist_ctx,
                "watch_tickers_csv": ",".join(x["ticker"] for x in formatted_cos),
            })
        return cards
    finally:
        conn.close()


def _build_today_summary(
    macro_by_key: Dict[str, Dict[str, Any]],
    regime: Optional[Dict[str, Any]],
    shocks: List[Dict[str, Any]],
) -> Dict[str, str]:
    """Builds a calm, strictly Number-Locked 1-2 sentence market summary from verified DB rows."""
    risk = str((regime or {}).get("risk_regime") or "NEUTRAL").upper()
    mood_word = {"RISK_ON": "calm and positive", "RISK_OFF": "cautious", "NEUTRAL": "balanced"}.get(risk, "balanced")
    mood_title = {"RISK_ON": "Calm & positive", "RISK_OFF": "Cautious", "NEUTRAL": "Balanced"}.get(risk, "Balanced")

    parts: List[str] = [f"Markets looked {mood_word}."]
    spx = macro_by_key.get("IDX_GSPC")
    nsei = macro_by_key.get("IDX_NSEI")
    idx_bits: List[str] = []
    if spx and spx.get("change_1d_pct") is not None:
        v = float(spx["change_1d_pct"])
        idx_bits.append(f"the S&P 500 {'rose' if v >= 0 else 'fell'} {abs(v):.2f}%")
    if nsei and nsei.get("change_1d_pct") is not None:
        v = float(nsei["change_1d_pct"])
        idx_bits.append(f"India's Nifty 50 {'rose' if v >= 0 else 'fell'} {abs(v):.2f}%")
    if len(idx_bits) == 2:
        parts.append(f"{idx_bits[0][0].upper()}{idx_bits[0][1:]} while {idx_bits[1]}.")
    elif len(idx_bits) == 1:
        parts.append(f"{idx_bits[0][0].upper()}{idx_bits[0][1:]}.")

    vix = macro_by_key.get("VIX")
    vix_val = float(vix["value"]) if (vix and vix.get("value") is not None) else (
        float(regime["vix_close"]) if (regime and regime.get("vix_close") is not None) else None
    )
    if vix_val is not None:
        vix_desc = "low" if vix_val < 20 else ("elevated" if vix_val >= 25 else "moderate")
        parts.append(f"The fear index (VIX) sits at {vix_val:.1f} ({vix_desc}).")

    if shocks:
        s0 = shocks[0]
        ch = float(s0.get("change_1d_pct") or 0.0)
        zs = abs(float(s0.get("zscore_20d") or 0.0))
        parts.append(
            f"One unusual move: {s0['label']} {'rose' if ch >= 0 else 'fell'} {abs(ch):.2f}% (~{zs:.1f}× normal swing)."
        )

    latest_dates = [
        str(m["obs_date"])
        for m in macro_by_key.values()
        if m.get("obs_date")
    ]
    data_date = max(latest_dates) if latest_dates else ""
    return {
        "line": " ".join(parts),
        "mood_title": mood_title,
        "data_date": data_date,
    }


def _get_track_record_strip(db_path: str = "") -> Dict[str, Any]:
    conn = get_db_connection(db_path)
    try:
        total_locked = int(conn.execute("SELECT COUNT(*) FROM paper_hypotheses").fetchone()[0] or 0)
        pending = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM paper_hypotheses h
                WHERE NOT EXISTS (SELECT 1 FROM hypothesis_grades g WHERE g.hypothesis_id = h.id)
                """
            ).fetchone()[0]
            or 0
        )
        g_row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   SUM(CASE WHEN hit_bool = 1 THEN 1 ELSE 0 END) AS hits,
                   SUM(CASE WHEN hit_bool = 0 THEN 1 ELSE 0 END) AS misses
            FROM hypothesis_grades
            WHERE hit_bool IS NOT NULL
            """
        ).fetchone()
        graded = int(g_row["n"] or 0) if g_row else 0
        hits = int(g_row["hits"] or 0) if g_row else 0
        misses = int(g_row["misses"] or 0) if g_row else 0
        hit_rate = round((hits / graded) * 100.0, 1) if graded > 0 else None
        return {
            "total_locked": total_locked,
            "pending": pending,
            "graded": graded,
            "hits": hits,
            "misses": misses,
            "hit_rate_pct": hit_rate,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Editorial HTML Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home_page(
    request: Request,
    hub: str = Query(""),
    origin: str = Query(""),
    channel: str = Query(""),
    tier: str = Query(""),
    convergent: int = Query(0),
    q: str = Query(""),
    page: int = Query(1, ge=1),
):
    macro_rows = mem_cached("macro_snap", 45.0, get_latest_macro_snapshot)
    tape_order = ("IDX_GSPC", "IDX_NSEI", "IDX_STOXX50E", "IDX_N225", "IDX_HSI", "BRENT", "GOLD", "US10Y", "USD_INR", "VIX")
    macro_by_key = {m["series_key"]: m for m in macro_rows}
    macro_tape = []
    for k in tape_order:
        if k in macro_by_key:
            item = dict(macro_by_key[k])
            item["short_label"] = _MACRO_SHORT_LABELS.get(k, item["label"])
            macro_tape.append(item)
    macro_sparks = mem_cached(
        "macro_sparks_20",
        120.0,
        lambda: get_macro_sparklines([m["series_key"] for m in macro_tape], points=20),
    )
    for m in macro_tape:
        m["spark_svg"] = macro_sparks.get(m["series_key"], "")

    shocks = [m for m in macro_rows if m.get("zscore_20d") is not None and abs(float(m["zscore_20d"])) >= 2.0]

    per_page = 24
    if q.strip():
        all_found = [_hydrate_event(r) for r in search_events_fts(q.strip(), limit=100)]
        pager = _paginate(len(all_found), page, per_page)
        events = all_found[pager["offset"]: pager["offset"] + per_page]
    else:
        total_ev = _count_events(
            hub=hub,
            origin=origin,
            channel=channel,
            tier=tier,
            convergent_only=bool(convergent),
        )
        pager = _paginate(total_ev, page, per_page)
        events = _query_events(
            hub=hub,
            origin=origin,
            channel=channel,
            tier=tier,
            convergent_only=bool(convergent),
            limit=per_page,
            offset=pager["offset"],
        )

    # Map linked company tickers onto events for zero-login My Watchlist filtering
    if events:
        eids = [int(ev["id"]) for ev in events]
        ph = ",".join("?" for _ in eids)
        conn = get_db_connection()
        try:
            tk_rows = conn.execute(
                f"""
                SELECT DISTINCT l.event_cluster_id, c.ticker, c.name, l.inferred_direction, d.id AS dossier_id
                FROM event_company_links l
                JOIN companies c ON c.id = l.company_id
                LEFT JOIN causal_dossiers d ON d.link_id = l.id
                WHERE l.event_cluster_id IN ({ph})
                ORDER BY l.match_confidence DESC
                """,
                eids,
            ).fetchall()
            tk_map: Dict[int, List[Dict[str, Any]]] = {}
            for tr in tk_rows:
                tk_map.setdefault(int(tr["event_cluster_id"]), []).append(dict(tr))
        finally:
            conn.close()
        for ev in events:
            links = tk_map.get(int(ev["id"]), [])
            ev["linked_companies"] = links[:5]
            ev["watch_tickers_csv"] = ",".join(x["ticker"] for x in links)
    else:
        for ev in events:
            ev["linked_companies"] = []
            ev["watch_tickers_csv"] = ""

    regime = mem_cached("market_regime", 45.0, get_latest_market_regime)
    today_summary = _build_today_summary(macro_by_key, regime, shocks)
    story_cards = mem_cached("today_story_cards", 45.0, lambda: _build_today_story_cards(max_cards=5))
    track_strip = mem_cached("track_record_strip", 45.0, _get_track_record_strip)
    vol_movers = mem_cached("v8_vol_movers_6", 90.0, lambda: v8_analytics.build_volatility_adjusted_movers(limit=6))
    is_default_home = bool(
        pager["page"] == 1 and not q.strip() and not hub and not origin and not channel and not tier and not convergent
    )

    ctx = _base_ctx(request, "desk")
    ctx.update({
        "macro_tape": macro_tape,
        "shocks": shocks,
        "regime": regime,
        "today_summary": today_summary,
        "story_cards": story_cards if is_default_home else [],
        "track_strip": track_strip,
        "vol_movers": vol_movers,
        "is_default_home": is_default_home,
        "events": events,
        "pager": pager,
        "selected_hub": hub,
        "selected_origin": origin,
        "selected_channel": channel,
        "selected_tier": tier,
        "convergent": bool(convergent),
        "q": q,
    })
    return templates.TemplateResponse(request, "index.html", ctx)


@app.get("/events/{slug}", response_class=HTMLResponse)
def event_detail_page(request: Request, slug: str):
    conn = get_db_connection()
    try:
        ev_row = conn.execute("SELECT * FROM event_clusters WHERE slug = ? LIMIT 1", (slug,)).fetchone()
        if not ev_row:
            raise HTTPException(status_code=404, detail="Event cluster not found")
        ev = _hydrate_event(dict(ev_row))
        sigs = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, source_origin, source_name, source_tier, upstream_section,
                       url, external_url, title, summary, published_at
                FROM raw_signals
                WHERE event_cluster_id = ?
                ORDER BY source_tier ASC, published_at DESC
                """,
                (ev["id"],),
            ).fetchall()
        ]
        linked_dossiers = [
            dict(r)
            for r in conn.execute(
                """
                SELECT d.id, d.direction, d.primary_mechanism, d.priced_in_status,
                       d.confluence_score, c.ticker, c.name AS company_name, c.hub, c.sector,
                       l.order_type, l.match_pathway, l.match_confidence
                FROM causal_dossiers d
                JOIN companies c ON c.id = d.company_id
                JOIN event_company_links l ON l.id = d.link_id
                WHERE d.event_cluster_id = ?
                ORDER BY d.confluence_score DESC, l.match_confidence DESC
                """,
                (ev["id"],),
            ).fetchall()
        ]
    finally:
        conn.close()

    dossiers_by_sector: Dict[str, List[Dict[str, Any]]] = {}
    for d in linked_dossiers:
        sec = str(d.get("sector") or "Other")
        dossiers_by_sector.setdefault(sec, []).append(d)
    sector_groups = [
        {"sector": sec, "dossiers": items}
        for sec, items in sorted(dossiers_by_sector.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]
    conf_counts_ev: Dict[int, int] = {}
    for d in linked_dossiers:
        cv = int(d.get("match_confidence") or 0)
        conf_counts_ev[cv] = conf_counts_ev.get(cv, 0) + 1
    max_tie_ev = max(conf_counts_ev.values()) if conf_counts_ev else 0
    is_broad = len(linked_dossiers) > 4 and (
        int(linked_dossiers[3].get("match_confidence") or 0) == int(linked_dossiers[4].get("match_confidence") or 0)
        or max_tie_ev >= 4
        or len(linked_dossiers) >= 8
    )
    max_conf = max((int(d.get("match_confidence") or 0) for d in linked_dossiers), default=0)

    exposed = preview_exposed_companies(ev, limit=10)
    ctx = _base_ctx(request, "desk")
    ctx.update({
        "event": ev,
        "signals": sigs,
        "linked_dossiers": linked_dossiers,
        "sector_groups": sector_groups,
        "is_broad_impact": is_broad,
        "max_match_confidence": max_conf,
        "exposed_companies": exposed,
    })
    return templates.TemplateResponse(request, "event_detail.html", ctx)


@app.get("/macro", response_class=HTMLResponse)
def macro_page(request: Request):
    snapshot = get_latest_macro_snapshot()
    chart_keys = ["BRENT", "GOLD", "US10Y", "USD_INR", "EUR_USD", "USD_JPY", "IDX_GSPC", "IDX_NSEI", "IDX_N225"]
    meta_map = {m["series_key"]: m for m in snapshot}
    charts = []
    for sk in chart_keys:
        hist = get_macro_series_history(sk, limit=65)
        if not hist:
            continue
        m = meta_map.get(sk, {"label": sk, "unit": "", "value": hist[-1]["value"], "change_1d_pct": hist[-1].get("change_1d_pct")})
        charts.append({
            "series_key": sk,
            "label": m["label"],
            "unit": m.get("unit", ""),
            "latest": m,
            "spec_json": json.dumps({
                "type": "line",
                "label": f"{m['label']} ({m.get('unit', '')})",
                "dates": [p["obs_date"] for p in hist],
                "values": [p["value"] for p in hist],
            }),
        })

    breadth = mem_cached("v8_global_breadth", 120.0, v8_analytics.build_global_market_breadth)
    cusum_breaks = mem_cached("v9_cusum_breaks", 300.0, v8_research_engine.detect_cusum_structural_breaks)
    ctx = _base_ctx(request, "macro")
    ctx.update({"snapshot": snapshot, "charts": charts, "breadth": breadth, "cusum_breaks": cusum_breaks})
    return templates.TemplateResponse(request, "macro.html", ctx)


@app.get("/companies", response_class=HTMLResponse)
def companies_page(
    request: Request,
    hub: str = Query(""),
    sector: str = Query(""),
    q: str = Query(""),
):
    all_cached = mem_cached("companies_list_all", 120.0, lambda: _query_companies())
    if q.strip():
        found = search_companies_fts(q.strip(), limit=60)
        tickers = {r["ticker"] for r in found}
        companies = [dict(c) for c in all_cached if c["ticker"] in tickers]
    else:
        companies = [
            dict(c) for c in all_cached
            if (not hub or str(c["hub"]).upper() == hub.upper())
            and (not sector or str(c["sector"]).lower() == sector.lower())
        ]

    all_sectors = sorted(_cfg.SECTOR_REGISTRY.keys())
    sparks = mem_cached("company_sparks_20", 120.0, lambda: get_company_sparklines(points=20))
    for c in companies:
        c["spark"] = sparks.get(c["ticker"])

    ctx = _base_ctx(request, "companies")
    ctx.update({
        "companies": companies,
        "all_sectors": all_sectors,
        "selected_hub": hub,
        "selected_sector": sector,
        "q": q,
    })
    return templates.TemplateResponse(request, "companies.html", ctx)


_PRICE_RANGE_LIMITS = {"3m": 65, "1y": 252, "5y": 1260}


@app.get("/companies/{ticker}", response_class=HTMLResponse)
def company_detail_page(request: Request, ticker: str, range: str = Query("1y")):
    conn = get_db_connection()
    try:
        row = conn.execute(
            """
            SELECT c.*, e.revenue_geo_json, e.macro_sensitivities_json,
                   e.upstream_suppliers_json, e.downstream_customers_json,
                   e.direct_competitors_json, e.exposure_notes, e.exposure_source,
                   e.filing_basis_period
            FROM companies c
            JOIN company_exposures e ON e.company_id = c.id
            WHERE UPPER(c.ticker) = UPPER(?)
            LIMIT 1
            """,
            (ticker.strip(),),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Company not found in watchlist")
        comp = _hydrate_company(dict(row))
        all_co_rows = conn.execute("SELECT ticker, name FROM companies WHERE active = 1").fetchall()
        all_tickers = {str(r["ticker"]) for r in all_co_rows}
        ticker_names = {str(r["ticker"]): _short_company_name(r["name"]) for r in all_co_rows}
        co_dossiers_raw = [
            dict(r)
            for r in conn.execute(
                """
                SELECT d.*, l.order_type, l.match_pathway, l.match_confidence, l.source_origin
                FROM causal_dossiers d
                JOIN event_company_links l ON l.id = d.link_id
                WHERE d.company_id = ?
                  AND LOWER(d.headline) NOT LIKE '%trading window%'
                  AND LOWER(d.headline) NOT LIKE '%loss of share certificate%'
                  AND LOWER(d.headline) NOT LIKE '%newspaper publication%'
                  AND LOWER(d.headline) NOT LIKE '%analyst%meet%'
                  AND LOWER(d.headline) NOT LIKE '%compliance certificate%'
                ORDER BY CASE WHEN d.event_cluster_id IS NOT NULL THEN 0 ELSE 1 END ASC,
                         l.match_confidence DESC, d.id DESC
                LIMIT 6
                """,
                (comp["id"],),
            ).fetchall()
        ]
    finally:
        conn.close()

    company_dossiers = []
    for d in co_dossiers_raw:
        raw_chain = _jload(d.get("transmission_chain_json"), [])
        d["clean_steps"] = [
            {
                "step": int(s.get("step") or (i + 1)),
                "stage": _human_stage(s.get("stage")),
                "detail": _clean_chain_detail(s.get("detail") or ""),
            }
            for i, s in enumerate(raw_chain)
            if str(s.get("detail") or "").strip()
        ]
        company_dossiers.append(d)
    lead_dossier = company_dossiers[0] if company_dossiers else None

    # Related active events sharing direct ticker/alias or sensitive macro channels
    recent_events = _query_events(limit=60)
    sens_keys = set(comp["macro_sensitivities"].keys())
    related = []
    for ev in recent_events:
        if set(ev["macro_channels"]) & sens_keys:
            related.append(ev)
        elif any(al in f"{ev['title']} {ev['summary']}".lower() for al in comp["aliases"] if len(al) >= 4):
            related.append(ev)
        if len(related) >= 8:
            break

    geo = comp["revenue_geo"]
    geo_chart_json = json.dumps({
        "type": "bar",
        "labels": list(geo.keys()),
        "values": list(geo.values()),
    })

    # Tier B Market Structure, Official GAAP Fundamentals, Filings & Insiders
    active_range = range.lower() if range.lower() in _PRICE_RANGE_LIMITS else "3m"
    price_limit = _PRICE_RANGE_LIMITS[active_range]
    prices = get_company_price_history(int(comp["id"]), limit=price_limit)
    latest_price = prices[-1] if prices else None
    priced_in_label = (
        classify_priced_in_status(
            latest_price.get("return_5d_pct"),
            latest_price.get("excess_5d_vs_bench_pct"),
            latest_price.get("atr_14_pct"),
            direction="TAILWIND",
        )
        if latest_price
        else "UNKNOWN"
    )
    price_dates = [p["trade_date"] for p in prices]
    event_pins = build_company_event_pins(int(comp["id"]), comp["ticker"], price_dates) if prices else []
    price_chart_json = (
        json.dumps({
            "type": "line",
            "label": f"{comp['ticker']} Close",
            "dates": price_dates,
            "values": [p["close_val"] for p in prices],
            "zoom": True,
            "pins": event_pins,
        })
        if prices
        else ""
    )
    # 1-Click Compare with Competitors URL
    tracked_comps = [t for t in comp["direct_competitors"] if t in all_tickers][:3]
    compare_tickers = [comp["ticker"]] + tracked_comps
    compare_competitors_url = "/compare?view=companies&" + "&".join(f"t={tk}" for tk in compare_tickers) + "&days=252"
    ref_day = latest_price["trade_date"] if latest_price else utc_now_iso()[:10]
    in_earn_win, nearest_earn = is_within_earnings_window(int(comp["id"]), ref_day)

    conn = get_db_connection()
    try:
        fundamentals = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM company_fundamentals
                WHERE company_id = ?
                ORDER BY period_end DESC
                LIMIT 6
                """,
                (comp["id"],),
            ).fetchall()
        ]
        company_filings = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, authority, filing_type, event_category, title, summary, filing_date, source_url
                FROM corporate_filings
                WHERE company_id = ?
                ORDER BY filing_date DESC, id DESC
                LIMIT 12
                """,
                (comp["id"],),
            ).fetchall()
        ]
        company_insiders = [
            dict(r)
            for r in conn.execute(
                """
                SELECT insider_name, insider_role, tx_date, tx_code, shares,
                       price_per_share, total_value_usd, is_cluster_signal, source_url
                FROM insider_transactions
                WHERE company_id = ?
                ORDER BY tx_date DESC, id DESC
                LIMIT 10
                """,
                (comp["id"],),
            ).fetchall()
        ]
        empirical_betas = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM company_macro_betas
                WHERE company_id = ?
                ORDER BY ABS(corr_r) DESC
                """,
                (comp["id"],),
            ).fetchall()
        ]
        tw_rev = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM taiwan_monthly_revenue
                WHERE company_id = ?
                ORDER BY ym DESC
                LIMIT 6
                """,
                (comp["id"],),
            ).fetchall()
        ]
        enrichments = [
            dict(r)
            for r in conn.execute(
                """
                SELECT e.*, f.title AS filing_title, f.filing_date, f.authority
                FROM filing_enrichments e
                JOIN corporate_filings f ON f.id = e.filing_id
                WHERE f.company_id = ?
                ORDER BY f.filing_date DESC
                LIMIT 6
                """,
                (comp["id"],),
            ).fetchall()
        ]
    finally:
        conn.close()

    # Deep callout metrics: SEC YoY revenue growth, NSE order wins, TWSE monthly rev chart
    sec_yoy_growth_pct = None
    if len(fundamentals) >= 2:
        cur_rev = fundamentals[0].get("revenue_usd")
        cur_p = str(fundamentals[0].get("fiscal_period") or "")
        for fn in fundamentals[1:]:
            if fn.get("revenue_usd") and (str(fn.get("fiscal_period") or "") == cur_p or fn == fundamentals[-1]):
                if float(fn["revenue_usd"]) > 0 and cur_rev is not None:
                    sec_yoy_growth_pct = round(((float(cur_rev) / float(fn["revenue_usd"])) - 1.0) * 100.0, 1)
                    break

    tw_rev_chart_json = (
        json.dumps({
            "type": "bar",
            "unit": "",
            "labels": [r["ym"] for r in reversed(tw_rev)],
            "values": [round(float(r["revenue_twd_k"]) / 1000.0, 1) for r in reversed(tw_rev)],
        })
        if tw_rev
        else ""
    )
    nse_order_wins = [fe for fe in enrichments if fe.get("extracted_value_inr_cr")]

    _geo_labels = {"US": "US", "EU": "Europe", "INDIA": "India", "CHINA": "China", "ROW": "Rest of world"}
    revenue_geo_rows = [
        {"label": _geo_labels.get(str(k).upper(), str(k).title()), "pct": float(v)}
        for k, v in sorted(comp["revenue_geo"].items(), key=lambda kv: -float(kv[1]))
    ]
    insider_buys_cnt = sum(1 for i in company_insiders if str(i.get("tx_code")) == "P")
    insider_sells_cnt = sum(1 for i in company_insiders if str(i.get("tx_code")) == "S")
    insider_summary = {
        "buys": insider_buys_cnt,
        "sells": insider_sells_cnt,
        "latest_date": company_insiders[0]["tx_date"] if company_insiders else "",
    }

    ctx = _base_ctx(request, "companies")
    ctx.update({
        "company": comp,
        "all_tickers": all_tickers,
        "ticker_names": ticker_names,
        "company_dossiers": company_dossiers,
        "lead_dossier": lead_dossier,
        "revenue_geo_rows": revenue_geo_rows,
        "insider_summary": insider_summary,
        "related_events": related,
        "geo_chart_json": geo_chart_json,
        "latest_price": latest_price,
        "priced_in_label": priced_in_label,
        "price_chart_json": price_chart_json,
        "event_pins": event_pins,
        "active_range": active_range,
        "compare_competitors_url": compare_competitors_url,
        "tracked_competitors_count": len(tracked_comps),
        "in_earnings_window": in_earn_win,
        "nearest_earnings_date": nearest_earn,
        "fundamentals": fundamentals,
        "sec_yoy_growth_pct": sec_yoy_growth_pct,
        "company_filings": company_filings,
        "company_insiders": company_insiders,
        "empirical_betas": empirical_betas,
        "taiwan_revenue": tw_rev,
        "tw_rev_chart_json": tw_rev_chart_json,
        "filing_enrichments": enrichments,
        "nse_order_wins": nse_order_wins,
        "historical_analogs": semantic_index.get_company_historical_analogs(int(comp["id"]), limit=5),
        "quant_profile": quant_engine.get_company_quant_profile(int(comp["id"]), ticker=comp["ticker"]),
        "quality_score": v8_analytics.compute_company_quality_score(int(comp["id"]), ticker=comp["ticker"]),
        "company_track_record": v8_analytics.build_company_track_record(int(comp["id"]), ticker=comp["ticker"]),
        "risk_profile": v8_risk.compute_company_risk_profile(int(comp["id"])),
        "peer_snapshot": v8_risk.build_peer_comparison_snapshot(int(comp["id"]), tracked_comps),
        "conformal_band": mem_cached(f"v9_conformal:{comp['ticker']}", 300.0, lambda: v8_research_engine.compute_split_conformal_band(comp["ticker"], alpha=0.20)),
    })
    return templates.TemplateResponse(request, "company_detail.html", ctx)


def _query_filings(
    *,
    authority: str = "",
    category: str = "",
    ticker: str = "",
    q: str = "",
    limit: int = 50,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        clauses = ["1=1"]
        params: List[Any] = []
        if authority:
            clauses.append("f.authority = ?")
            params.append(authority.upper())
        if category:
            clauses.append("f.event_category = ?")
            params.append(category.upper())
        if ticker:
            clauses.append("UPPER(c.ticker) = UPPER(?)")
            params.append(ticker.strip())
        if q.strip():
            like = f"%{q.strip()}%"
            clauses.append("(f.title LIKE ? OR f.summary LIKE ? OR COALESCE(c.ticker, '') LIKE ? OR COALESCE(c.name, '') LIKE ?)")
            params.extend([like, like, like, like])
        params.append(max(1, min(int(limit), 150)))
        params.append(max(0, int(offset)))
        rows = conn.execute(
            f"""
            SELECT f.*, c.ticker, c.name AS company_name, c.hub
            FROM corporate_filings f
            LEFT JOIN companies c ON c.id = f.company_id
            WHERE {' AND '.join(clauses)}
            ORDER BY f.filing_date DESC, f.id DESC
            LIMIT ? OFFSET ?
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _count_filings(*, authority: str = "", category: str = "", ticker: str = "", q: str = "") -> int:
    conn = get_db_connection()
    try:
        clauses = ["1=1"]
        params: List[Any] = []
        if authority:
            clauses.append("f.authority = ?")
            params.append(authority.upper())
        if category:
            clauses.append("f.event_category = ?")
            params.append(category.upper())
        if ticker:
            clauses.append("UPPER(c.ticker) = UPPER(?)")
            params.append(ticker.strip())
        if q.strip():
            like = f"%{q.strip()}%"
            clauses.append("(f.title LIKE ? OR f.summary LIKE ? OR COALESCE(c.ticker, '') LIKE ? OR COALESCE(c.name, '') LIKE ?)")
            params.extend([like, like, like, like])
        return int(
            conn.execute(
                f"SELECT COUNT(*) FROM corporate_filings f LEFT JOIN companies c ON c.id = f.company_id WHERE {' AND '.join(clauses)}",
                params,
            ).fetchone()[0]
        )
    finally:
        conn.close()


def _query_insiders(*, tx_code: str = "", cluster_only: bool = False, ticker: str = "", limit: int = 40) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        clauses = ["1=1"]
        params: List[Any] = []
        if tx_code.upper() in ("P", "S"):
            clauses.append("i.tx_code = ?")
            params.append(tx_code.upper())
        if cluster_only:
            clauses.append("i.is_cluster_signal = 1")
        if ticker:
            clauses.append("UPPER(c.ticker) = UPPER(?)")
            params.append(ticker.strip())
        params.append(max(1, min(int(limit), 100)))
        rows = conn.execute(
            f"""
            SELECT i.*, c.ticker, c.name AS company_name, c.hub
            FROM insider_transactions i
            JOIN companies c ON c.id = i.company_id
            WHERE {' AND '.join(clauses)}
            ORDER BY i.is_cluster_signal DESC, i.tx_date DESC, i.id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@app.get("/filings", response_class=HTMLResponse)
def filings_page(
    request: Request,
    authority: str = Query(""),
    category: str = Query(""),
    ticker: str = Query(""),
    q: str = Query(""),
    page: int = Query(1, ge=1),
):
    per_page = 30
    total_f = _count_filings(authority=authority, category=category, ticker=ticker, q=q)
    pager = _paginate(total_f, page, per_page)
    filings = _query_filings(authority=authority, category=category, ticker=ticker, q=q, limit=per_page, offset=pager["offset"])
    insiders = _query_insiders(ticker=ticker, limit=25)
    ctx = _base_ctx(request, "filings")
    ctx.update({
        "filings": filings,
        "insiders": insiders,
        "pager": pager,
        "q": q,
        "selected_authority": authority.upper(),
        "selected_category": category.upper(),
        "selected_ticker": ticker.upper(),
    })
    return templates.TemplateResponse(request, "filings.html", ctx)


@app.get("/methodology", response_class=HTMLResponse)
def methodology_page(request: Request):
    ctx = _base_ctx(request, "methodology")
    ctx.update({
        "rss_count": len(_cfg.RSS_FEEDS),
        "macro_count": len(_cfg.MACRO_SERIES_REGISTRY),
    })
    return templates.TemplateResponse(request, "methodology.html", ctx)


# ---------------------------------------------------------------------------
# Phase 3 (Tier C): Causal Impact Dossiers, Immutable Scorecard & Signal Lab
# ---------------------------------------------------------------------------
def _query_dossiers(
    *,
    hub: str = "",
    direction: str = "",
    mechanism: str = "",
    order_type: str = "",
    limit: int = 50,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        clauses = [
            "LOWER(d.headline) NOT LIKE '%trading window%'",
            "LOWER(d.headline) NOT LIKE '%loss of share certificate%'",
            "LOWER(d.headline) NOT LIKE '%newspaper publication%'",
            "LOWER(d.headline) NOT LIKE '%analyst%meet%'",
            "LOWER(d.headline) NOT LIKE '%compliance certificate%'",
        ]
        params: List[Any] = []
        if hub and hub in _cfg.TRADING_HUBS:
            clauses.append("c.hub = ?")
            params.append(hub)
        if direction in ("TAILWIND", "HEADWIND", "MIXED"):
            clauses.append("d.direction = ?")
            params.append(direction)
        if mechanism:
            clauses.append("d.primary_mechanism = ?")
            params.append(mechanism.upper())
        if order_type in ("1ST_ORDER", "2ND_ORDER"):
            clauses.append("l.order_type = ?")
            params.append(order_type)
        params.append(max(1, min(int(limit), 120)))
        params.append(max(0, int(offset)))
        rows = conn.execute(
            f"""
            SELECT d.*, c.ticker, c.name AS company_name, c.hub, c.sector,
                   l.order_type, l.match_pathway, l.matched_channel, l.via_company_ticker,
                   l.match_confidence, l.source_origin, l.source_tier
            FROM causal_dossiers d
            JOIN companies c ON c.id = d.company_id
            JOIN event_company_links l ON l.id = d.link_id
            WHERE {' AND '.join(clauses)}
            ORDER BY l.match_confidence DESC, d.id DESC
            LIMIT ? OFFSET ?
            """,
            params,
        ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["transmission_chain"] = _jload(item.get("transmission_chain_json"), [])
            item["fundamentals_context"] = _jload(item.get("fundamentals_context_json"), {})
            out.append(item)
        return out
    finally:
        conn.close()


def _count_dossiers(*, hub: str = "", direction: str = "", mechanism: str = "", order_type: str = "") -> int:
    conn = get_db_connection()
    try:
        clauses = [
            "LOWER(d.headline) NOT LIKE '%trading window%'",
            "LOWER(d.headline) NOT LIKE '%loss of share certificate%'",
            "LOWER(d.headline) NOT LIKE '%newspaper publication%'",
            "LOWER(d.headline) NOT LIKE '%analyst%meet%'",
            "LOWER(d.headline) NOT LIKE '%compliance certificate%'",
        ]
        params: List[Any] = []
        if hub and hub in _cfg.TRADING_HUBS:
            clauses.append("c.hub = ?")
            params.append(hub)
        if direction in ("TAILWIND", "HEADWIND", "MIXED"):
            clauses.append("d.direction = ?")
            params.append(direction)
        if mechanism:
            clauses.append("d.primary_mechanism = ?")
            params.append(mechanism.upper())
        if order_type in ("1ST_ORDER", "2ND_ORDER"):
            clauses.append("l.order_type = ?")
            params.append(order_type)
        return int(
            conn.execute(
                f"""
                SELECT COUNT(*)
                FROM causal_dossiers d
                JOIN companies c ON c.id = d.company_id
                JOIN event_company_links l ON l.id = d.link_id
                WHERE {' AND '.join(clauses)}
                """,
                params,
            ).fetchone()[0]
        )
    finally:
        conn.close()


def _query_hypotheses(
    *,
    hub: str = "",
    order_type: str = "",
    direction: str = "",
    confounder: str = "",
    limit: int = 80,
) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        clauses = ["1=1"]
        params: List[Any] = []
        if hub and hub in _cfg.TRADING_HUBS:
            clauses.append("h.hub = ?")
            params.append(hub)
        if order_type in ("1ST_ORDER", "2ND_ORDER"):
            clauses.append("h.order_type = ?")
            params.append(order_type)
        if direction in ("TAILWIND", "HEADWIND", "MIXED"):
            clauses.append("h.direction = ?")
            params.append(direction)
        if confounder == "clean":
            clauses.append("h.earnings_confounder_flag = 0")
        elif confounder == "earnings":
            clauses.append("h.earnings_confounder_flag = 1")
        params.append(max(1, min(int(limit), 150)))
        rows = conn.execute(
            f"""
            SELECT h.*, d.headline, d.priced_in_status
            FROM paper_hypotheses h
            JOIN causal_dossiers d ON d.id = h.dossier_id
            WHERE {' AND '.join(clauses)}
            ORDER BY h.locked_at DESC, h.id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        hyps = [dict(r) for r in rows]
        if hyps:
            hids = [int(x["id"]) for x in hyps]
            ph = ",".join("?" for _ in hids)
            g_rows = conn.execute(
                f"SELECT * FROM hypothesis_grades WHERE hypothesis_id IN ({ph})",
                hids,
            ).fetchall()
            g_map: Dict[int, Dict[int, Dict[str, Any]]] = {}
            for gr in g_rows:
                g_map.setdefault(int(gr["hypothesis_id"]), {})[int(gr["horizon_days"])] = dict(gr)
            for x in hyps:
                x["grades"] = g_map.get(int(x["id"]), {})
        return hyps
    finally:
        conn.close()


@app.get("/dossiers", response_class=HTMLResponse)
def dossiers_page(
    request: Request,
    hub: str = Query(""),
    direction: str = Query(""),
    order_type: str = Query(""),
    mechanism: str = Query(""),
    page: int = Query(1, ge=1),
):
    per_page = 24
    total_d = _count_dossiers(hub=hub, direction=direction, order_type=order_type, mechanism=mechanism)
    pager = _paginate(total_d, page, per_page)
    items = _query_dossiers(
        hub=hub, direction=direction, order_type=order_type, mechanism=mechanism,
        limit=per_page, offset=pager["offset"],
    )
    ctx = _base_ctx(request, "dossiers")
    ctx.update({
        "dossiers": items,
        "pager": pager,
        "selected_hub": hub,
        "selected_direction": direction,
        "selected_order": order_type,
        "selected_mechanism": mechanism,
    })
    return templates.TemplateResponse(request, "dossiers.html", ctx)


@app.get("/dossiers/{dossier_id}", response_class=HTMLResponse)
def dossier_detail_page(request: Request, dossier_id: int):
    conn = get_db_connection()
    try:
        row = conn.execute(
            """
            SELECT d.*, c.ticker, c.name AS company_name, c.hub, c.sector, c.benchmark_series_key,
                   e.upstream_suppliers_json, e.downstream_customers_json, e.direct_competitors_json,
                   l.order_type, l.match_pathway, l.matched_channel, l.via_company_ticker,
                   l.match_confidence, l.source_origin, l.source_tier
            FROM causal_dossiers d
            JOIN companies c ON c.id = d.company_id
            JOIN company_exposures e ON e.company_id = c.id
            JOIN event_company_links l ON l.id = d.link_id
            WHERE d.id = ?
            LIMIT 1
            """,
            (dossier_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Causal dossier not found")
        dos = dict(row)
        dos["transmission_chain"] = _jload(dos.get("transmission_chain_json"), [])
        dos["fundamentals_context"] = _jload(dos.get("fundamentals_context_json"), {})
        dos["upstream_suppliers"] = _jload(dos.get("upstream_suppliers_json"), [])
        dos["downstream_customers"] = _jload(dos.get("downstream_customers_json"), [])
        dos["direct_competitors"] = _jload(dos.get("direct_competitors_json"), [])
        all_tickers = {
            str(r["ticker"]) for r in conn.execute("SELECT ticker FROM companies WHERE active = 1").fetchall()
        }
        hyp_row = conn.execute(
            "SELECT * FROM paper_hypotheses WHERE dossier_id = ? LIMIT 1",
            (dossier_id,),
        ).fetchone()
        hyp = dict(hyp_row) if hyp_row else None
        grades = (
            [
                dict(g)
                for g in conn.execute(
                    "SELECT * FROM hypothesis_grades WHERE hypothesis_id = ? ORDER BY horizon_days ASC",
                    (hyp["id"],),
                ).fetchall()
            ]
            if hyp
            else []
        )
    finally:
        conn.close()

    analogs = find_analogs_for_dossier(dossier_id)
    ctx = _base_ctx(request, "dossiers")
    ctx.update({
        "dossier": dos,
        "all_tickers": all_tickers,
        "hypothesis": hyp,
        "grades": grades,
        "analogs": analogs,
    })
    return templates.TemplateResponse(request, "dossier_detail.html", ctx)


@app.get("/scorecard", response_class=HTMLResponse)
def scorecard_page(
    request: Request,
    hub: str = Query(""),
    order_type: str = Query(""),
    direction: str = Query(""),
    confounder: str = Query(""),
    outcome: str = Query(""),
):
    hyps = _query_hypotheses(hub=hub, order_type=order_type, direction=direction, confounder=confounder, limit=100)
    track_summary = _get_track_record_strip()
    miss_rate = round((track_summary["misses"] / track_summary["graded"]) * 100.0, 1) if track_summary["graded"] > 0 else None
    track_summary["miss_rate_pct"] = miss_rate

    for h in hyps:
        grades_map = h.get("grades") or {}
        latest_g = None
        for hz in (60, 20, 5, 1):
            if hz in grades_map:
                latest_g = grades_map[hz]
                break
        if latest_g is None:
            h["overall_outcome"] = "PENDING"
        elif latest_g.get("hit_bool") == 1:
            h["overall_outcome"] = "RIGHT"
        elif latest_g.get("hit_bool") == 0:
            h["overall_outcome"] = "WRONG"
        else:
            h["overall_outcome"] = "MIXED"

    sel_out = outcome.strip().upper()
    if sel_out in ("RIGHT", "WRONG", "PENDING"):
        hyps = [h for h in hyps if h["overall_outcome"] == sel_out]

    ctx = _base_ctx(request, "scorecard")
    ctx.update({
        "hypotheses": hyps,
        "track_summary": track_summary,
        "selected_hub": hub,
        "selected_order": order_type,
        "selected_direction": direction,
        "selected_confounder": confounder,
        "selected_outcome": sel_out.lower() if sel_out in ("RIGHT", "WRONG", "PENDING") else "",
    })
    return templates.TemplateResponse(request, "scorecard.html", ctx)


@app.get("/briefing", response_class=HTMLResponse)
def briefing_page(request: Request):
    brief = build_morning_brief()
    lines = [
        f"Causal Lab 1-Min Brief ({brief.get('date', '')})",
        f"Market Mood: {_human_regime(brief['regime'].get('risk_regime'))} · {_human_regime(brief['regime'].get('vol_regime'))}",
    ]
    if brief["regime"].get("vix_close") is not None:
        lines.append(f"Fear Index (VIX): {brief['regime']['vix_close']:.1f}")
    if brief.get("macro_shocks"):
        sh_txt = ", ".join(f"{s['label']} ({s['change_1d_pct']:+.2f}%)" for s in brief["macro_shocks"][:3])
        lines.append(f"Unusual Moves: {sh_txt}")
    if brief.get("top_dossiers"):
        lines.append("\nTop Companies to Watch:")
        for d in brief["top_dossiers"]:
            lines.append(f"- {d['ticker']} ({_human_dir(d['direction'])} · {_human_mech(d['primary_mechanism'])}): {d['headline']}")
    if brief.get("insider_buys"):
        ib_txt = ", ".join(f"{ib['ticker']} ({ib['insider_name']})" for ib in brief["insider_buys"][:3])
        lines.append(f"\nExecutives Buying Own Stock: {ib_txt}")
    lines.append("\nResearch only — not financial advice.")

    breadth = mem_cached("v8_global_breadth", 120.0, v8_analytics.build_global_market_breadth)
    vol_movers = mem_cached("v8_vol_movers_4", 120.0, lambda: v8_analytics.build_volatility_adjusted_movers(limit=4))
    sim_preview = mem_cached("daily_sim_brief_preview", 120.0, lambda: daily_sim.build_daily_sim_view())
    ctx = _base_ctx(request, "briefing")
    ctx.update({
        "brief": brief,
        "brief_copy_text": "\n".join(lines),
        "breadth": breadth,
        "vol_movers": vol_movers,
        "daily_sim_preview": sim_preview,
    })
    return templates.TemplateResponse(request, "briefing.html", ctx)


@app.get("/sources", response_class=HTMLResponse)
def sources_governance_page(request: Request, stage: str = Query("")):
    conn = get_db_connection()
    try:
        clauses = ["1=1"]
        params: List[Any] = []
        if stage.upper() in ("SANDBOX", "ACTIVE", "ARCHIVED"):
            clauses.append("r.lifecycle_stage = ?")
            params.append(stage.upper())

        sources = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT r.*, t.trust_score, t.accuracy_pts, t.recall_pts, t.speed_pts,
                       t.snr_pts, t.uptime_pts, t.n_pre_move_catches, t.median_lead_hours,
                       t.recommendation
                FROM source_registry r
                LEFT JOIN source_trust_scores t ON t.source_name = r.name AND t.sector = r.sector
                WHERE {' AND '.join(clauses)}
                ORDER BY
                    CASE r.lifecycle_stage WHEN 'SANDBOX' THEN 1 WHEN 'ACTIVE' THEN 2 ELSE 3 END,
                    COALESCE(t.trust_score, 50) DESC,
                    r.name ASC
                """,
                params,
            ).fetchall()
        ]
        proposals = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM source_discovery_proposals WHERE status = 'PENDING' ORDER BY unexplained_gap_count DESC, id DESC LIMIT 30"
            ).fetchall()
        ]
        eod_moves = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM eod_move_attributions ORDER BY move_date DESC, ABS(move_sigma) DESC LIMIT 40"
            ).fetchall()
        ]
        for mv in eod_moves:
            mv["pre_move_sources"] = _jload(mv.get("pre_move_sources_json"), [])
            mv["post_move_sources"] = _jload(mv.get("post_move_sources_json"), [])
    finally:
        conn.close()

    ctx = _base_ctx(request, "sources")
    ctx.update({
        "sources": sources,
        "proposals": proposals,
        "eod_moves": eod_moves,
        "selected_stage": stage.upper(),
    })
    return templates.TemplateResponse(request, "sources.html", ctx)


@app.post("/sources/{source_id}/transition")
def source_transition_action(source_id: int, target_stage: str = Form(...)):
    try:
        transition_source_stage(source_id, target_stage)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return RedirectResponse(url="/sources", status_code=303)


@app.post("/sources/sandbox/add")
def source_sandbox_add_action(
    name: str = Form(...),
    url: str = Form(...),
    sector: str = Form("ALL"),
    hub: str = Form("GLOBAL"),
    notes: str = Form(""),
):
    try:
        admit_source_to_sandbox(
            name, url, sector=sector, hub=hub, notes=notes,
            verify_live=not _cfg.is_testing_mode(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return RedirectResponse(url="/sources?stage=SANDBOX", status_code=303)


@app.post("/sources/proposals/{proposal_id}/decide")
def proposal_decide_action(proposal_id: int, action: str = Form(...)):
    conn = get_db_connection()
    try:
        prop = conn.execute("SELECT * FROM source_discovery_proposals WHERE id = ? LIMIT 1", (proposal_id,)).fetchone()
        if not prop:
            raise HTTPException(status_code=404, detail="Proposal not found")
        if action == "admit" and prop["candidate_url"]:
            admit_source_to_sandbox(
                str(prop["title"]),
                str(prop["candidate_url"]),
                sector=str(prop["target_sector"] or "ALL"),
                notes=str(prop["rationale"]),
                verify_live=not _cfg.is_testing_mode(),
            )
            conn.execute("UPDATE source_discovery_proposals SET status = 'ADMITTED_SANDBOX' WHERE id = ?", (proposal_id,))
        else:
            conn.execute("UPDATE source_discovery_proposals SET status = 'DISMISSED' WHERE id = ?", (proposal_id,))
        conn.commit()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        conn.close()
    return RedirectResponse(url="/sources", status_code=303)


@app.get("/compare", response_class=HTMLResponse)
def compare_studio_page(
    request: Request,
    view: str = Query("thesis"),
    hub: str = Query(""),
    direction: str = Query(""),
    t: List[str] = Query(default=[]),
    days: int = Query(120, ge=20, le=1260),
    brent_pct: float = Query(10.0, ge=-40.0, le=40.0),
    us10y_bps: float = Query(0.0, ge=-150.0, le=150.0),
    usd_inr_pct: float = Query(0.0, ge=-15.0, le=15.0),
    usd_jpy_pct: float = Query(0.0, ge=-15.0, le=15.0),
    copper_pct: float = Query(0.0, ge=-30.0, le=30.0),
):
    active_view = view if view in ("thesis", "companies", "sectors", "sources", "simulator") else "thesis"
    comp_data = build_company_comparison(tickers=t, window_days=days) if active_view == "companies" else None
    if comp_data and comp_data.get("chart"):
        comp_data["chart"]["zoom"] = True

    sec_data = mem_cached("sector_country_board", 45.0, build_sector_country_scoreboard) if active_view == "sectors" else None
    top4_urls: Dict[str, str] = {}
    if sec_data:
        conn = get_db_connection()
        try:
            co_rows = conn.execute("SELECT sector, ticker FROM companies WHERE active = 1 ORDER BY sector ASC, ticker ASC").fetchall()
            sec_tks: Dict[str, List[str]] = {}
            for r in co_rows:
                sec_tks.setdefault(str(r["sector"]), []).append(str(r["ticker"]))
            for sname, tlist in sec_tks.items():
                top4_urls[sname] = "/compare?view=companies&" + "&".join(f"t={tk}" for tk in tlist[:4]) + "&days=252"
        finally:
            conn.close()

    ctx = _base_ctx(request, "compare")
    ctx.update({
        "view": active_view,
        "selected_hub": hub,
        "selected_direction": direction,
        "thesis_data": build_thesis_vs_reality(hub=hub, direction=direction, limit=60) if active_view == "thesis" else None,
        "company_data": comp_data,
        "sector_data": sec_data,
        "top4_urls": top4_urls,
        "source_data": mem_cached("source_leaderboard", 45.0, build_source_live_leaderboard) if active_view == "sources" else None,
        "sim_data": build_what_if_simulation(
            brent_pct=brent_pct,
            us10y_bps=us10y_bps,
            usd_inr_pct=usd_inr_pct,
            usd_jpy_pct=usd_jpy_pct,
            copper_pct=copper_pct,
        ) if active_view == "simulator" else None,
    })
    return templates.TemplateResponse(request, "compare.html", ctx)


@app.get("/playground", response_class=HTMLResponse)
def playground_page(
    request: Request,
    tab: str = Query("heatmap"),
    tf: str = Query("1m"),
    lens: str = Query("price"),
    t: str = Query("NVDA"),
    shock: str = Query("none"),
    m: str = Query("US10Y"),
    days: int = Query(252, ge=30, le=1260),
    years: int = Query(1, ge=1, le=3),
):
    active_tab = tab if tab in ("heatmap", "network", "correlation", "replay") else "heatmap"
    ctx = _base_ctx(request, "playground")
    ctx.update({
        "tab": active_tab,
        "heatmap_data": mem_cached(f"hm:{tf}:{lens}", 60.0, lambda: build_heatmap_data(timeframe=tf, lens=lens)) if active_tab == "heatmap" else None,
        "network_data": build_network_graph(t, shock=shock) if active_tab == "network" else None,
        "corr_data": build_correlation_playground(t, m, window_days=days) if active_tab == "correlation" else None,
        "replay_years": years,
    })
    return templates.TemplateResponse(request, "playground.html", ctx)


@app.get("/dataset", response_class=HTMLResponse)
def dataset_vault_page(
    request: Request,
    table: str = Query("event_clusters"),
    q: str = Query(""),
    offset: int = Query(0, ge=0),
):
    overview = build_dataset_overview()
    try:
        explorer = query_dataset_table(table, q=q, limit=25, offset=offset)
    except ValueError:
        table = "event_clusters"
        explorer = query_dataset_table(table, q=q, limit=25, offset=0)

    ctx = _base_ctx(request, "dataset")
    ctx.update({
        "overview": overview,
        "explorer": explorer,
        "selected_table": explorer["table"],
        "q": q,
        "sector_board": mem_cached("sector_country_board", 45.0, build_sector_country_scoreboard),
        "source_board": mem_cached("source_leaderboard", 45.0, build_source_live_leaderboard),
    })
    return templates.TemplateResponse(request, "dataset.html", ctx)


@app.get("/proof", response_class=HTMLResponse)
def daily_proof_page(request: Request):
    proof = mem_cached("proof_dashboard_data", 120.0, build_proof_dashboard_data)
    ctx = _base_ctx(request, "proof")
    ctx.update({"proof": proof})
    return templates.TemplateResponse(request, "proof.html", ctx)


@app.get("/lab", response_class=HTMLResponse)
def signal_lab_page(request: Request, horizon: Optional[int] = Query(None)):
    lab = mem_cached(f"lab_metrics:{horizon or 'all'}", 90.0, lambda: compute_signal_lab_metrics(horizon=horizon))
    calibration = mem_cached("v8_calibration_report", 90.0, v8_analytics.build_forward_calibration_report)
    v9_metrics = mem_cached("v9_rank_ic_brier", 120.0, v8_research_engine.compute_rank_ic_and_brier)
    v9_cal = mem_cached("v9_platt_mech_cal", 120.0, v9_calibration.build_calibration_and_mechanism_priors)
    triple_barrier = mem_cached("v9_triple_barrier", 180.0, v9_calibration.evaluate_triple_barrier_grades)
    src_chart = json.dumps({
        "type": "bar",
        "labels": [b["label"] for b in lab["by_source"][:8]],
        "values": [b["hit_rate_pct"] or 0 for b in lab["by_source"][:8]],
    }) if lab["by_source"] else ""
    hub_chart = json.dumps({
        "type": "bar",
        "labels": [b["label"] for b in lab["by_hub"]],
        "values": [b["hit_rate_pct"] or 0 for b in lab["by_hub"]],
    }) if lab["by_hub"] else ""

    ctx = _base_ctx(request, "lab")
    ctx.update({
        "lab": lab,
        "calibration": calibration,
        "v9_metrics": v9_metrics,
        "v9_cal": v9_cal,
        "triple_barrier": triple_barrier,
        "selected_horizon": horizon,
        "src_chart_json": src_chart,
        "hub_chart_json": hub_chart,
    })
    return templates.TemplateResponse(request, "lab.html", ctx)


# ---------------------------------------------------------------------------
# Read-Only JSON APIs
# ---------------------------------------------------------------------------
@app.get("/api/v1/health")
def api_health():
    return {
        "status": "ok",
        "phase": "phase_4c_dual_spaces_ready",
        "testing": _cfg.is_testing_mode(),
        "ram_budget": model_ram_budget_report(),
        "semantic_index": semantic_index.get_index_stats(),
        "regime": get_latest_market_regime(),
        "stats": _get_stats(),
        "disclaimer": _cfg.DISCLAIMER_TEXT,
    }


@app.get("/api/v1/compare/thesis")
def api_compare_thesis(hub: str = Query(""), direction: str = Query(""), limit: int = Query(50, ge=1, le=120)):
    return build_thesis_vs_reality(hub=hub, direction=direction, limit=limit)


@app.get("/api/v1/compare/companies")
def api_compare_companies(t: List[str] = Query(default=[]), days: int = Query(120, ge=20, le=1260)):
    return build_company_comparison(tickers=t, window_days=days)


@app.get("/api/v1/compare/sectors")
def api_compare_sectors():
    return build_sector_country_scoreboard()


@app.get("/api/v1/compare/sources")
def api_compare_sources():
    return build_source_live_leaderboard()


@app.get("/api/v1/compare/simulate")
def api_compare_simulate(
    brent_pct: float = Query(0.0, ge=-40.0, le=40.0),
    us10y_bps: float = Query(0.0, ge=-150.0, le=150.0),
    usd_inr_pct: float = Query(0.0, ge=-15.0, le=15.0),
    usd_jpy_pct: float = Query(0.0, ge=-15.0, le=15.0),
    copper_pct: float = Query(0.0, ge=-30.0, le=30.0),
    tickers: str = Query(""),
):
    tk_list = [t.strip().upper() for t in tickers.split(",") if t.strip()][:30] if tickers.strip() else None
    return build_what_if_simulation(
        brent_pct=brent_pct,
        us10y_bps=us10y_bps,
        usd_inr_pct=usd_inr_pct,
        usd_jpy_pct=usd_jpy_pct,
        copper_pct=copper_pct,
        tickers=tk_list,
    )


@app.get("/api/v1/companies/{ticker}/prices")
def api_company_prices(ticker: str, range: str = Query("3m")):
    rng = range.lower() if range.lower() in _PRICE_RANGE_LIMITS else "3m"
    lim = _PRICE_RANGE_LIMITS[rng]
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT id, ticker, name FROM companies WHERE UPPER(ticker) = UPPER(?) LIMIT 1",
            (ticker.strip(),),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Company not found")
        cid = int(row["id"])
        tk = str(row["ticker"])
    finally:
        conn.close()
    prices = get_company_price_history(cid, limit=lim)
    price_dates = [p["trade_date"] for p in prices]
    pins = build_company_event_pins(cid, tk, price_dates) if prices else []
    return {
        "ticker": tk,
        "range": rng,
        "count": len(prices),
        "pins": pins,
        "chart": {
            "type": "line",
            "label": f"{tk} Close",
            "dates": price_dates,
            "values": [p["close_val"] for p in prices],
            "zoom": True,
            "pins": pins,
        },
    }


@app.get("/api/v1/playground/heatmap")
def api_playground_heatmap(tf: str = Query("1m"), lens: str = Query("price")):
    return mem_cached(f"hm:{tf}:{lens}", 60.0, lambda: build_heatmap_data(timeframe=tf, lens=lens))


@app.get("/api/v1/network/{ticker}")
def api_network_graph(ticker: str, shock: str = Query("none")):
    return build_network_graph(ticker, shock=shock)


@app.get("/api/v1/correlation")
def api_correlation_playground(
    t: str = Query("NVDA"),
    m: str = Query("US10Y"),
    days: int = Query(252, ge=30, le=1260),
):
    return build_correlation_playground(t, m, window_days=days)


@app.get("/api/v1/playground/sector-replay")
def api_sector_replay(years: int = Query(1, ge=1, le=3)):
    return mem_cached(f"sec_replay:{years}", 180.0, lambda: build_sector_replay_frames(years=years))


@app.get("/api/v1/dataset/overview")
def api_dataset_overview():
    return build_dataset_overview()


@app.get("/api/v1/dataset/scoring")
def api_dataset_scoring():
    return {
        "sectors_and_countries": build_sector_country_scoreboard(),
        "sources": build_source_live_leaderboard(),
    }


@app.get("/api/v1/dataset/table/{table_name}")
def api_dataset_table(
    table_name: str,
    q: str = Query(""),
    limit: int = Query(30, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    try:
        return query_dataset_table(table_name, q=q, limit=limit, offset=offset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/proof/chain")
def api_proof_chain():
    return build_proof_dashboard_data()


@app.get("/api/v1/proof/verify")
def api_proof_verify():
    return verify_proof_chain()


@app.get("/api/v1/proof/export.csv")
def api_proof_export_csv():
    csv_body = export_daily_proof_csv()
    return PlainTextResponse(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="causal_lab_daily_accuracy_proof.csv"'},
    )


@app.get("/api/v1/proof/grades.csv")
def api_proof_grades_csv():
    csv_body = export_graded_predictions_csv()
    return PlainTextResponse(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="causal_lab_graded_predictions_proof.csv"'},
    )


@app.get("/api/v1/vault/manifest")
def api_vault_manifest():
    return build_vault_manifest()


@app.get("/api/v1/vault/export/{table_name}")
def api_vault_export(
    table_name: str,
    since: str = Query(""),
    limit: int = Query(500, ge=1, le=2000),
    offset: int = Query(0, ge=0),
):
    try:
        return export_vault_table(table_name, since=since, limit=limit, offset=offset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/sources")
def api_sources(stage: str = Query("")):
    conn = get_db_connection()
    try:
        q = """
            SELECT r.*, t.trust_score, t.accuracy_pts, t.recall_pts, t.speed_pts,
                   t.snr_pts, t.uptime_pts, t.recommendation
            FROM source_registry r
            LEFT JOIN source_trust_scores t ON t.source_name = r.name AND t.sector = r.sector
        """
        params: List[Any] = []
        if stage.upper() in ("SANDBOX", "ACTIVE", "ARCHIVED"):
            q += " WHERE r.lifecycle_stage = ?"
            params.append(stage.upper())
        q += " ORDER BY COALESCE(t.trust_score, 50) DESC, r.name ASC"
        rows = [dict(r) for r in conn.execute(q, params).fetchall()]
    finally:
        conn.close()
    return {"count": len(rows), "sources": rows}


@app.get("/api/v1/backtracking")
def api_backtracking(status: str = Query(""), limit: int = Query(50, ge=1, le=200)):
    conn = get_db_connection()
    try:
        clauses = ["1=1"]
        params: List[Any] = []
        if status.upper() in ("PRE_MOVE_CAUGHT", "POST_MOVE_ONLY", "UNEXPLAINED_GAP"):
            clauses.append("attribution_status = ?")
            params.append(status.upper())
        params.append(limit)
        rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT * FROM eod_move_attributions WHERE {' AND '.join(clauses)} ORDER BY move_date DESC, ABS(move_sigma) DESC LIMIT ?",
                params,
            ).fetchall()
        ]
    finally:
        conn.close()
    return {"count": len(rows), "moves": rows}


@app.get("/api/v1/analogs/base-rates")
def api_analog_base_rates(ticker: str = Query(""), macro_key: str = Query(""), limit: int = Query(50, ge=1, le=200)):
    conn = get_db_connection()
    try:
        clauses = ["1=1"]
        params: List[Any] = []
        if ticker:
            clauses.append("UPPER(ticker) = UPPER(?)")
            params.append(ticker.strip())
        if macro_key:
            clauses.append("UPPER(macro_series_key) = UPPER(?)")
            params.append(macro_key.strip())
        params.append(limit)
        rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT * FROM historical_analog_base_rates WHERE {' AND '.join(clauses)} ORDER BY n_events DESC, ABS(COALESCE(avg_alpha_5d, 0)) DESC LIMIT ?",
                params,
            ).fetchall()
        ]
    finally:
        conn.close()
    return {"count": len(rows), "base_rates": rows}


@app.get("/api/v1/briefing")
def api_briefing():
    return build_morning_brief()


@app.get("/api/v1/dossiers")
def api_dossiers(
    hub: str = Query(""),
    direction: str = Query(""),
    order_type: str = Query(""),
    mechanism: str = Query(""),
    limit: int = Query(50, ge=1, le=120),
):
    items = _query_dossiers(hub=hub, direction=direction, order_type=order_type, mechanism=mechanism, limit=limit)
    return {"count": len(items), "dossiers": items}


@app.get("/api/v1/scorecard")
def api_scorecard(
    hub: str = Query(""),
    order_type: str = Query(""),
    direction: str = Query(""),
    confounder: str = Query(""),
    limit: int = Query(80, ge=1, le=150),
):
    items = _query_hypotheses(hub=hub, order_type=order_type, direction=direction, confounder=confounder, limit=limit)
    return {"count": len(items), "hypotheses": items}


@app.get("/api/v1/lab")
def api_signal_lab(horizon: Optional[int] = Query(None)):
    return compute_signal_lab_metrics(horizon=horizon)


@app.get("/api/v1/filings")
def api_filings(
    authority: str = Query(""),
    category: str = Query(""),
    ticker: str = Query(""),
    limit: int = Query(50, ge=1, le=150),
):
    items = _query_filings(authority=authority, category=category, ticker=ticker, limit=limit)
    return {"count": len(items), "filings": items}


@app.get("/api/v1/insiders")
def api_insiders(
    tx_code: str = Query(""),
    cluster_only: bool = Query(False),
    ticker: str = Query(""),
    limit: int = Query(40, ge=1, le=100),
):
    items = _query_insiders(tx_code=tx_code, cluster_only=cluster_only, ticker=ticker, limit=limit)
    return {"count": len(items), "insiders": items}


@app.get("/api/v1/companies/{ticker}")
def api_company_detail(ticker: str):
    conn = get_db_connection()
    try:
        row = conn.execute(
            """
            SELECT c.*, e.revenue_geo_json, e.macro_sensitivities_json,
                   e.upstream_suppliers_json, e.downstream_customers_json,
                   e.direct_competitors_json, e.exposure_notes
            FROM companies c
            JOIN company_exposures e ON e.company_id = c.id
            WHERE UPPER(c.ticker) = UPPER(?)
            LIMIT 1
            """,
            (ticker.strip(),),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Company not found")
        comp = _hydrate_company(dict(row))
        f_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM company_fundamentals WHERE company_id = ? ORDER BY period_end DESC LIMIT 4",
                (comp["id"],),
            ).fetchall()
        ]
    finally:
        conn.close()
    prices = get_company_price_history(int(comp["id"]), limit=30)
    return {
        "company": comp,
        "latest_price": prices[-1] if prices else None,
        "price_history_count": len(prices),
        "fundamentals": f_rows,
    }


@app.get("/api/v1/events")
def api_events(
    hub: str = Query(""),
    origin: str = Query(""),
    channel: str = Query(""),
    tier: str = Query(""),
    convergent: bool = Query(False),
    limit: int = Query(30, ge=1, le=100),
):
    items = _query_events(
        hub=hub, origin=origin, channel=channel, tier=tier,
        convergent_only=convergent, limit=limit,
    )
    return {"count": len(items), "events": items}


@app.get("/api/v1/macro")
def api_macro():
    snap = get_latest_macro_snapshot()
    return {"count": len(snap), "series": snap}


@app.get("/api/v1/macro/{series_key}")
def api_macro_series(series_key: str, limit: int = Query(90, ge=5, le=365)):
    hist = get_macro_series_history(series_key, limit=limit)
    if not hist:
        raise HTTPException(status_code=404, detail="Macro series not found or empty")
    return {"series_key": series_key, "count": len(hist), "observations": hist}


@app.get("/api/v1/companies")
def api_companies(hub: str = Query(""), sector: str = Query("")):
    items = _query_companies(hub=hub, sector=sector)
    return {"count": len(items), "companies": items}


@app.get("/quant", response_class=HTMLResponse)
def quant_lab_page(request: Request, corr_window: int = Query(90), hz: int = Query(20)):
    win = corr_window if corr_window in (30, 90, 252) else 90
    hz_val = hz if hz in (5, 20, 60) else 20
    quant_data = mem_cached("quant_lab_overview", 120.0, lambda: quant_engine.build_quant_lab_overview())
    corr_matrix = mem_cached(f"v8_corr_matrix:{win}", 120.0, lambda: v8_analytics.build_cross_asset_correlation_matrix(window=win))
    vol_movers = mem_cached("v8_vol_movers_12", 120.0, lambda: v8_analytics.build_volatility_adjusted_movers(limit=12))
    playbook = mem_cached(f"v8_regime_playbook:{hz_val}", 300.0, lambda: v8_intel.build_regime_playbook(horizon_days=hz_val))
    ctx = _base_ctx(request, "quant")
    ctx.update({"quant": quant_data, "corr_matrix": corr_matrix, "vol_movers": vol_movers, "playbook": playbook})
    return templates.TemplateResponse(request, "quant.html", ctx)


@app.get("/radar", response_class=HTMLResponse)
def radar_page(request: Request):
    radar = mem_cached("v8_radar", 120.0, v8_intel.build_divergence_and_ripple_radar)
    rrg = mem_cached("v8_rrg", 300.0, v8_risk.build_relative_strength_matrix)
    fdr_causality = mem_cached("v9_fdr_causality", 600.0, v8_research_engine.discover_fdr_supply_chain_causality)
    ctx = _base_ctx(request, "radar")
    ctx.update({"radar": radar, "rrg": rrg, "fdr_causality": fdr_causality})
    return templates.TemplateResponse(request, "radar.html", ctx)


@app.get("/api/v8/radar")
def api_v8_radar():
    return mem_cached("v8_radar", 120.0, v8_intel.build_divergence_and_ripple_radar)


@app.get("/api/v8/rrg")
def api_v8_rrg():
    return mem_cached("v8_rrg", 300.0, v8_risk.build_relative_strength_matrix)


@app.get("/portfolio", response_class=HTMLResponse)
def portfolio_lab_page(request: Request, tickers: str = Query("NVDA,TSM,ASML.AS,TCS.NS,XOM")):
    tk_list = [x.strip().upper() for x in (tickers or "").split(",") if x.strip()][:12]
    pf = v8_risk.analyze_portfolio_stress(tk_list)
    hrp = v8_research_engine.compute_hrp_weights(tk_list) if len(tk_list) >= 2 else {}
    ctx = _base_ctx(request, "portfolio")
    ctx.update({
        "tickers_str": ", ".join(tk_list),
        "pf": pf,
        "hrp": hrp,
        "pf_chart_json": json.dumps(pf.get("equity_chart", {})) if pf.get("count") else "{}",
    })
    return templates.TemplateResponse(request, "portfolio.html", ctx)


@app.get("/explore", response_class=HTMLResponse)
def explore_labs_hub(request: Request):
    ctx = _base_ctx(request, "explore")
    return templates.TemplateResponse(request, "explore.html", ctx)


@app.get("/ask", response_class=HTMLResponse)
def ask_assistant_page(request: Request):
    ctx = _base_ctx(request, "explore")
    return templates.TemplateResponse(request, "ask.html", ctx)


@app.get("/api/chat")
def api_chat_get(q: str = Query(""), ctx: str = Query(""), last: str = Query("")):
    history = []
    ctx_clean = re.sub(r"[^A-Za-z0-9._-]", "", (ctx or "").strip().upper())[:16]
    last_clean = re.sub(r"[^a-z_]", "", (last or "").strip().lower())[:24]
    if ctx_clean:
        history.append({"role": "user", "content": ctx_clean})
    return chatbot_engine.answer_question(q[:400], history=history, last_facet=last_clean)


@app.post("/api/chat")
async def api_chat_post(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    payload = body if isinstance(body, dict) else {}
    question = str(payload.get("question") or "").strip()[:400]
    raw_hist = payload.get("history")
    history = []
    if isinstance(raw_hist, list):
        for h in raw_hist[-6:]:
            if isinstance(h, dict):
                role = "assistant" if h.get("role") == "assistant" else "user"
                content = str(h.get("content") or "").strip()[:500]
                if content:
                    history.append({"role": role, "content": content})
    return chatbot_engine.answer_question(question, history=history)


@app.get("/event-study", response_class=HTMLResponse)
def event_study_page(
    request: Request,
    series: str = Query("BRENT"),
    dir: str = Query("UP"),
    sigma: float = Query(2.0),
):
    sk = (series or "BRENT").strip().upper()
    dr = "DOWN" if (dir or "").strip().upper() == "DOWN" else "UP"
    sg = max(1.0, min(3.5, float(sigma or 2.0)))
    study = mem_cached(
        f"v8_ev_study:{sk}:{dr}:{sg}",
        300.0,
        lambda: v8_events.run_macro_event_study(series_key=sk, direction=dr, threshold_sigma=sg),
    )
    ins_study = mem_cached("v8_insider_study", 300.0, v8_events.build_insider_efficacy_study)
    earn_study = mem_cached("v8_earnings_study", 300.0, v8_analogs.build_earnings_reaction_study)
    macro_analogs = mem_cached("v8_macro_analogs", 300.0, lambda: v8_analogs.find_macro_regime_analogs(top_k=5))
    ctx = _base_ctx(request, "event_study")
    ctx.update({
        "triggers": v8_events.get_trigger_options(),
        "sel_series": study.get("series_key", sk),
        "sel_dir": dr,
        "sel_sigma": sg,
        "study": study,
        "path_chart_json": json.dumps(study.get("path_chart", {})) if study.get("event_count") else "{}",
        "insider_study": ins_study,
        "earnings_study": earn_study,
        "macro_analogs": macro_analogs,
    })
    return templates.TemplateResponse(request, "event_study.html", ctx)


@app.get("/api/v8/earnings-study")
def api_v8_earnings_study():
    return mem_cached("v8_earnings_study", 300.0, v8_analogs.build_earnings_reaction_study)


@app.get("/api/v8/macro-analogs")
def api_v8_macro_analogs(top_k: int = Query(5, ge=3, le=10)):
    return mem_cached(f"v8_macro_analogs:{top_k}", 300.0, lambda: v8_analogs.find_macro_regime_analogs(top_k=top_k))


@app.get("/api/v9/metrics")
def api_v9_metrics():
    return mem_cached("v9_rank_ic_brier", 120.0, v8_research_engine.compute_rank_ic_and_brier)


@app.get("/api/v9/supply-causality")
def api_v9_supply_causality():
    return mem_cached("v9_fdr_causality", 600.0, v8_research_engine.discover_fdr_supply_chain_causality)


@app.get("/api/v9/cusum")
def api_v9_cusum():
    return mem_cached("v9_cusum_breaks", 300.0, v8_research_engine.detect_cusum_structural_breaks)


@app.get("/api/v9/hrp")
def api_v9_hrp(tickers: str = Query("NVDA,TSM,ASML.AS,TCS.NS,XOM")):
    tk_list = [x.strip().upper() for x in (tickers or "").split(",") if x.strip()][:10]
    return v8_research_engine.compute_hrp_weights(tk_list)


@app.get("/api/v9/conformal/{ticker}")
def api_v9_conformal(ticker: str, alpha: float = Query(0.20, ge=0.05, le=0.50)):
    return v8_research_engine.compute_split_conformal_band(ticker, alpha=alpha)


@app.get("/api/v9/calibration")
def api_v9_calibration():
    return mem_cached("v9_platt_mech_cal", 120.0, v9_calibration.build_calibration_and_mechanism_priors)


@app.get("/api/v9/triple-barrier")
def api_v9_triple_barrier():
    return mem_cached("v9_triple_barrier", 180.0, v9_calibration.evaluate_triple_barrier_grades)


@app.get("/api/v9/macro-causality")
def api_v9_macro_causality():
    return mem_cached("v9_var_lag_macro", 300.0, v8_research_engine.discover_variable_lag_macro_causality)


@app.get("/api/v8/event-study.csv", response_class=PlainTextResponse)
def api_v8_event_study_csv(
    series: str = Query("BRENT"),
    dir: str = Query("UP"),
    sigma: float = Query(2.0),
):
    import csv as _csv
    import io as _io

    sk = (series or "BRENT").strip().upper()
    dr = "DOWN" if (dir or "").strip().upper() == "DOWN" else "UP"
    sg = max(1.0, min(3.5, float(sigma or 2.0)))
    study = v8_events.run_macro_event_study(series_key=sk, direction=dr, threshold_sigma=sg)
    buf = _io.StringIO()
    w = _csv.writer(buf)
    w.writerow(["group", "ticker_or_hub", "n_events", "t5_median_pct", "t20_median_pct", "win_20d_pct"])
    for h in study.get("hubs") or []:
        w.writerow([
            "HUB",
            daily_sim._csv_safe(h["hub"]),
            h["t20"]["n"],
            h["t5"]["median"],
            h["t20"]["median"],
            h["t20"]["win_pct"],
        ])
    for grp, lst in (("BEST_20D", study.get("best_companies") or []), ("WORST_20D", study.get("worst_companies") or [])):
        for c in lst:
            w.writerow([
                grp,
                daily_sim._csv_safe(c["ticker"]),
                c["n_events"],
                c["median_5d_pct"],
                c["median_20d_pct"],
                c["win_20d_pct"],
            ])
    safe_sk = re.sub(r"[^A-Z0-9_]", "", sk) or "MACRO"
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="event_study_{safe_sk}_{dr}.csv"'},
    )


@app.get("/api/v8/portfolio-check.csv", response_class=PlainTextResponse)
def api_v8_portfolio_csv(tickers: str = Query("NVDA,TSM,ASML.AS,TCS.NS,XOM")):
    import csv as _csv
    import io as _io

    tk_list = [x.strip().upper() for x in (tickers or "").split(",") if x.strip()][:12]
    pf = v8_risk.analyze_portfolio_stress(tk_list)
    buf = _io.StringIO()
    w = _csv.writer(buf)
    w.writerow(["type", "label", "metric_1", "metric_2", "metric_3"])
    for h in pf.get("holdings") or []:
        w.writerow(["HOLDING", daily_sim._csv_safe(h["ticker"]), h["ann_vol_1y_pct"], h["sharpe_1y"], h["var_95_1y_pct"]])
    for st in pf.get("stress_tests") or []:
        w.writerow(["STRESS_5Y", daily_sim._csv_safe(st["scenario"]), st["avg_port_pct"], st["avg_spx_pct"], st["worst_port_pct"]])
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="portfolio_stress_report.csv"'},
    )


def prewarm_v8_caches() -> None:
    """Best-effort warm-up for V8 institutional caches (runs silently in background on boot)."""
    if _cfg.is_testing_mode():
        return
    try:
        mem_cached("v8_global_breadth", 120.0, v8_analytics.build_global_market_breadth)
        mem_cached("v8_company_screener", 120.0, v8_analytics.build_company_screener)
        mem_cached("v8_radar", 120.0, v8_intel.build_divergence_and_ripple_radar)
        mem_cached("v8_rrg", 300.0, v8_risk.build_relative_strength_matrix)
        mem_cached("v8_calibration_report", 90.0, v8_analytics.build_forward_calibration_report)
        mem_cached("v8_regime_playbook:20", 300.0, lambda: v8_intel.build_regime_playbook(horizon_days=20))
        mem_cached("v8_macro_analogs:5", 300.0, lambda: v8_analogs.find_macro_regime_analogs(top_k=5))
        mem_cached("v8_earnings_study", 300.0, v8_analogs.build_earnings_reaction_study)
    except Exception:
        pass


@app.get("/api/v8/event-study")
def api_v8_event_study(
    series: str = Query("BRENT"),
    dir: str = Query("UP"),
    sigma: float = Query(2.0),
):
    sk = (series or "BRENT").strip().upper()
    dr = "DOWN" if (dir or "").strip().upper() == "DOWN" else "UP"
    sg = max(1.0, min(3.5, float(sigma or 2.0)))
    return mem_cached(
        f"v8_ev_study:{sk}:{dr}:{sg}",
        300.0,
        lambda: v8_events.run_macro_event_study(series_key=sk, direction=dr, threshold_sigma=sg),
    )


@app.get("/api/v8/insider-study")
def api_v8_insider_study():
    return mem_cached("v8_insider_study", 300.0, v8_events.build_insider_efficacy_study)


@app.get("/api/v8/portfolio-check")
def api_v8_portfolio_check(tickers: str = Query("NVDA,TSM,ASML.AS,TCS.NS,XOM")):
    tk_list = [x.strip().upper() for x in (tickers or "").split(",") if x.strip()][:12]
    return v8_risk.analyze_portfolio_stress(tk_list)


@app.get("/api/v8/company/{ticker}/risk")
def api_v8_company_risk(ticker: str):
    tk_key = ticker.strip().upper()
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT id, ticker FROM companies WHERE UPPER(ticker) = ? LIMIT 1", (tk_key,)).fetchone()
    finally:
        conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Company not found")
    return {"ticker": str(row["ticker"]), **v8_risk.compute_company_risk_profile(int(row["id"]))}


@app.get("/api/v8/company/{ticker}/tearsheet.md", response_class=PlainTextResponse)
def api_v8_company_tearsheet(ticker: str):
    md = v8_risk.build_company_tearsheet_markdown(ticker)
    if md is None:
        raise HTTPException(status_code=404, detail="Company not found")
    safe_tk = re.sub(r"[^A-Za-z0-9._-]", "", ticker.strip().upper()) or "company"
    return PlainTextResponse(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_tk}_research_memo.md"'},
    )


@app.get("/api/v8/digest.md", response_class=PlainTextResponse)
def api_v8_daily_digest():
    md = mem_cached("v8_daily_digest_md", 90.0, v8_digest.build_daily_digest_markdown)
    dt = utc_now_iso()[:10]
    return PlainTextResponse(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="causal_lab_digest_{dt}.md"'},
    )


@app.get("/api/v8/playbook")
def api_v8_playbook(hz: int = Query(20)):
    hz_val = hz if hz in (5, 20, 60) else 20
    return mem_cached(f"v8_regime_playbook:{hz_val}", 300.0, lambda: v8_intel.build_regime_playbook(horizon_days=hz_val))


@app.get("/api/v8/correlation-matrix")
def api_v8_corr_matrix(window: int = Query(90)):
    win = window if window in (30, 90, 252) else 90
    return mem_cached(f"v8_corr_matrix:{win}", 120.0, lambda: v8_analytics.build_cross_asset_correlation_matrix(window=win))


@app.get("/api/v8/vol-movers")
def api_v8_vol_movers(limit: int = Query(12, ge=3, le=40)):
    return mem_cached(f"v8_vol_movers:{limit}", 90.0, lambda: v8_analytics.build_volatility_adjusted_movers(limit=limit))


@app.get("/api/v8/calibration")
def api_v8_calibration():
    return mem_cached("v8_calibration_report", 90.0, v8_analytics.build_forward_calibration_report)


@app.get("/screener", response_class=HTMLResponse)
def screener_page(request: Request):
    scr = mem_cached("v8_company_screener", 120.0, v8_analytics.build_company_screener)
    ctx = _base_ctx(request, "screener")
    ctx.update({"screener": scr})
    return templates.TemplateResponse(request, "screener.html", ctx)


@app.get("/api/v8/screener")
def api_v8_screener():
    return mem_cached("v8_company_screener", 120.0, v8_analytics.build_company_screener)


@app.get("/api/v8/breadth")
def api_v8_breadth():
    return mem_cached("v8_global_breadth", 120.0, v8_analytics.build_global_market_breadth)


@app.get("/api/v8/executive-summary")
def api_v8_executive_summary():
    """Single ultra-fast JSON pulse bundling the entire Causal Lab V8 intelligence state."""
    def _build() -> Dict[str, Any]:
        regime = get_latest_market_regime()
        breadth = v8_analytics.build_global_market_breadth()
        movers = v8_analytics.build_volatility_adjusted_movers(limit=5)
        radar = v8_intel.build_divergence_and_ripple_radar()
        rrg = v8_risk.build_relative_strength_matrix()
        cal = v8_analytics.build_forward_calibration_report()
        proof = verify_proof_chain()
        return {
            "generated_at": utc_now_iso(),
            "regime": regime,
            "breadth": {
                "total_companies": breadth["total_companies"],
                "pct_above_200d": breadth["pct_above_200d"],
                "advancers": breadth["advancers"],
                "decliners": breadth["decliners"],
                "ad_ratio": breadth["ad_ratio"],
                "near_52w_high_count": breadth["near_52w_high_count"],
                "bear_20pct_off_high_count": breadth["bear_20pct_off_high_count"],
            },
            "top_vol_movers": [
                {"ticker": m["ticker"], "hub": m["hub"], "return_1d_pct": m["return_1d_pct"], "surprise_sigma": m["surprise_sigma"]}
                for m in (movers.get("movers") or [])[:5]
            ],
            "radar_highlights": {
                "counts": radar["counts"],
                "positive_divergence": [{"ticker": x["ticker"], "score": x["score"], "reasons": x["reasons"]} for x in radar["positive_divergence"][:3]],
                "exhaustion": [{"ticker": x["ticker"], "score": x["score"], "reasons": x["reasons"]} for x in radar["exhaustion"][:3]],
                "supply_ripples": [{"leader": x["leader_ticker"], "peer": x["peer_ticker"], "gap": x["divergence_gap"]} for x in radar["supply_ripples"][:3]],
            },
            "rrg_leaders": rrg["sectors"][:3],
            "rrg_laggards": rrg["sectors"][-3:],
            "forward_calibration": {
                "total_settled": cal["total_settled"],
                "overall": cal["overall"],
                "buckets": cal["calibration_buckets"],
            },
            "proof_chain": proof,
        }
    return mem_cached("v8_exec_summary", 90.0, _build)


@app.get("/api/v8/company/{ticker}/snapshot")
def api_v8_company_snapshot(ticker: str):
    tk_key = ticker.strip().upper()
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT id, ticker, name FROM companies WHERE UPPER(ticker) = ? LIMIT 1", (tk_key,)).fetchone()
    finally:
        conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Company not found")
    cid = int(row["id"])
    return {
        "ticker": str(row["ticker"]),
        "name": str(row["name"]),
        "quality_score": v8_analytics.compute_company_quality_score(cid, ticker=str(row["ticker"])),
        "track_record": v8_analytics.build_company_track_record(cid, ticker=str(row["ticker"])),
        "quant_profile": quant_engine.get_company_quant_profile(cid, ticker=str(row["ticker"])),
    }


@app.get("/daily-sim", response_class=HTMLResponse)
def daily_sim_page(request: Request):
    sim_data = mem_cached("daily_sim_view", 60.0, lambda: daily_sim.build_daily_sim_view())
    ctx = _base_ctx(request, "daily_sim")
    ctx.update({"sim": sim_data})
    return templates.TemplateResponse(request, "daily_sim.html", ctx)


@app.get("/api/v1/daily-sim")
def api_daily_sim():
    return mem_cached("daily_sim_view", 60.0, lambda: daily_sim.build_daily_sim_view())


@app.get("/api/v1/daily-sim/export.csv")
def api_daily_sim_csv():
    csv_text = daily_sim.export_daily_sim_csv()
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="daily_100_sim_log.csv"'},
    )


@app.get("/api/v1/daily-sim/custom-list")
def api_daily_sim_custom_get():
    return {"watchlist": daily_sim.get_custom_watchlist(), "max_custom": daily_sim.MAX_CUSTOM_COMPANIES}


@app.post("/api/v1/daily-sim/custom-list")
async def api_daily_sim_custom_add(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    tickers: List[str] = []
    if isinstance(body, dict):
        if isinstance(body.get("tickers"), list):
            tickers = [str(x) for x in body["tickers"][:20]]
        elif body.get("ticker"):
            tickers = [str(body["ticker"])]
    if not tickers:
        raise HTTPException(status_code=400, detail="Provide ticker or tickers[]")
    res = daily_sim.add_custom_watchlist_tickers(tickers)
    clear_mem_cache()
    return res


@app.post("/api/v1/daily-sim/custom-list/remove")
async def api_daily_sim_custom_remove(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    tk = str((body or {}).get("ticker") or "").strip().upper()
    if not tk:
        raise HTTPException(status_code=400, detail="Provide ticker")
    res = daily_sim.remove_custom_watchlist_ticker(tk)
    clear_mem_cache()
    return res


@app.get("/api/v1/quant/overview")
def api_quant_overview():
    return mem_cached("quant_lab_overview", 120.0, lambda: quant_engine.build_quant_lab_overview())


@app.get("/api/v1/quant/company/{ticker}")
def api_quant_company(ticker: str):
    tk_key = ticker.strip().upper()

    def _load() -> Optional[Dict[str, Any]]:
        conn = get_db_connection()
        try:
            row = conn.execute("SELECT id, ticker FROM companies WHERE UPPER(ticker) = UPPER(?) LIMIT 1", (tk_key,)).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        return quant_engine.get_company_quant_profile(int(row["id"]), ticker=str(row["ticker"]))

    res = mem_cached(f"quant_co:{tk_key}", 90.0, _load)
    if res is None:
        raise HTTPException(status_code=404, detail="Company not found")
    return res


@app.post("/api/v1/internal/reload")
def api_internal_reload(request: Request):
    """
    Authenticated Space 1 -> Space 2 live sync hook.
    Verifies Bearer token in constant time against CAUSAL_SYNC_SECRET / HF_TOKEN,
    pulls the latest scorecard + merges collector vault, clears caches, and pre-warms.
    """
    import hmac

    expected = (os.getenv("CAUSAL_SYNC_SECRET") or os.getenv("HF_TOKEN") or "").strip()
    auth = str(request.headers.get("authorization") or "").strip()
    provided = str(request.headers.get("x-causal-sync-token") or "").strip() or (
        auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    )
    if not expected or not provided or not hmac.compare_digest(expected, provided):
        raise HTTPException(status_code=403, detail="Unauthorized internal sync request")

    if _cfg.is_testing_mode():
        clear_mem_cache()
        return {"status": "reloaded_test_mode"}

    from hf_sync import merge_collector_vault_into_analyst, restore_from_hf_dataset
    from local_models import get_space_role

    role = get_space_role()
    rest = restore_from_hf_dataset(role=role)
    merged = merge_collector_vault_into_analyst() if role == "analyst" else {"status": "skipped"}
    clear_mem_cache()
    if role != "collector":
        semantic_index.prewarm_analytics_cache(async_bg=True)
    return {
        "status": "reloaded",
        "role": role,
        "restore": rest.get("status"),
        "vault_merge": merged.get("status"),
    }


@app.get("/api/v1/search")
def api_search(q: str = Query("", min_length=1), limit: int = Query(20, ge=1, le=50)):
    res = semantic_index.hybrid_search(q, limit=limit)
    hydrated_events = []
    for r in res["events"]:
        ev = _hydrate_event(r)
        ev["match_type"] = r.get("match_type", "exact")
        if r.get("similarity_score") is not None:
            ev["similarity_score"] = r["similarity_score"]
        hydrated_events.append(ev)
    return {
        "query": q,
        "events": hydrated_events,
        "companies": res["companies"],
        "semantic": res["semantic"],
    }
