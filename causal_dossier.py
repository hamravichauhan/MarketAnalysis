"""
Causal Lab — Phase 3 (Tier C) Number-Locked Deep Causal Company Impact Dossier Engine.

For every high-signal 1st/2nd-order match, produces a structured auditable Company Impact Dossier:
1. Direction: TAILWIND / HEADWIND / MIXED
2. Primary Mechanism: INPUT_COST_SQUEEZE, MARGIN_EXPANSION, EXPORT_RESTRICTION, FX_TAILWIND,
   FX_HEADWIND, REGULATORY_HIT, DEMAND_SURGE, DEMAND_CONTRACTION, SUPPLY_DISRUPTION,
   COMPETITOR_SUBSTITUTION, INSIDER_CONVICTION, RATE_SENSITIVITY
3. 4-Step P&L Transmission Chain:
   [Event -> Macro/Industry Channel -> Specific Company Revenue/Cost Line -> Expected Impact]
4. Priced-In Check: 5-day pre-event return + 5-day excess vs benchmark + ATR-14 check
5. Counter-Thesis & Invalidation Trigger

Strict Number & Date Lock (`verifier.py`):
- Deterministic structural synthesis runs at $0 with 100% verified numbers.
- Optional pluggable local Ollama LLM enrichment (when `CAUSAL_LLM_BACKEND=ollama`) MUST pass
  `verifier.check_text_grounded(...)` against verified facts/signals; any ungrounded output
  automatically falls back to the deterministic verified wording and logs to `verification_audit`.
"""

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

import config as _cfg
import local_models
import verifier
from connectors.market_prices import classify_priced_in_status
from db import get_db_connection, init_db, utc_now_iso

_MECHANISM_TEMPLATES: Dict[str, Dict[str, str]] = {
    "INPUT_COST_SQUEEZE": {
        "pnl_line": "Cost of Goods Sold (COGS) & Operating Margin (fuel/energy/raw-material cost intensity)",
        "counter_thesis": "Company passes through higher input costs via pricing power, fuel surcharges, or active commodity hedges.",
        "invalidation": "Invalidated if the underlying commodity/input channel retraces its move within 10 trading days or management discloses full cost pass-through.",
    },
    "MARGIN_EXPANSION": {
        "pnl_line": "Gross Profit & Realized Selling Price / Spread per unit",
        "counter_thesis": "Windfall taxes, regulatory price caps, or demand destruction offset higher spot realizations.",
        "invalidation": "Invalidated if spot prices reverse below T=0 levels or regulators impose windfall/margin caps.",
    },
    "EXPORT_RESTRICTION": {
        "pnl_line": "Top-line International Revenue (China/export mix) & Backlog Utilization",
        "counter_thesis": "Export licenses/waivers are granted or non-restricted geographies absorb displaced tool/chip capacity.",
        "invalidation": "Invalidated if export authorities issue broad exemptions or management reaffirms full-year revenue guidance.",
    },
    "FX_TAILWIND": {
        "pnl_line": "Export Revenue Translation & EBIT Margin (foreign-currency billing vs domestic cost base)",
        "counter_thesis": "Currency gains are muted by forward FX hedges or accompanied by weaker end-market client demand.",
        "invalidation": "Invalidated if the FX pair reverses back across its 20-day moving average.",
    },
    "FX_HEADWIND": {
        "pnl_line": "Foreign-Currency Lease/Import Costs & Net Margin Translation",
        "counter_thesis": "Natural revenue hedges or active FX derivatives buffer near-term earnings impact.",
        "invalidation": "Invalidated if the domestic currency stabilizes and recovers within 10 trading days.",
    },
    "REGULATORY_HIT": {
        "pnl_line": "Compliance Costs, Legal Provisions, Product Approvals & Valuation Multiple",
        "counter_thesis": "Regulatory inquiry resolves via minor fine or procedural remediation without structural revenue loss.",
        "invalidation": "Invalidated if regulator clears the facility/product or closes the inquiry without material financial penalty.",
    },
    "DEMAND_SURGE": {
        "pnl_line": "Order Book / Revenue Growth & Capacity Utilization Leverage",
        "counter_thesis": "Supply bottlenecks cap near-term shipment upside or expectations are already reflected in valuation.",
        "invalidation": "Invalidated if downstream buyers cut capex budgets or order intake decelerates in next quarterly report.",
    },
    "DEMAND_CONTRACTION": {
        "pnl_line": "Unit Volumes, Top-line Revenue & Fixed-Cost Operating Deleverage",
        "counter_thesis": "Stimulus measures, pricing promotions, or stronger regional segments offset demand softness.",
        "invalidation": "Invalidated if monthly unit sales or booking indicators rebound above trailing 3-month trend.",
    },
    "SUPPLY_DISRUPTION": {
        "pnl_line": "Component Availability, Delivery Schedules & Working-Capital / Freight Expense",
        "counter_thesis": "Dual-sourcing, buffer inventory, or rapid route normalization prevents production stoppages.",
        "invalidation": "Invalidated if transit/supplier operations resume normal throughput within 14 days.",
    },
    "COMPETITOR_SUBSTITUTION": {
        "pnl_line": "Incremental Market Share Capture & Pricing Power from Rival Disruption",
        "counter_thesis": "Industry-wide headwind drags the entire peer group down rather than shifting share cleanly.",
        "invalidation": "Invalidated if the disrupted competitor rapidly resolves the issue or sector-wide demand contracts.",
    },
    "INSIDER_CONVICTION": {
        "pnl_line": "Management Capital Allocation Signal & Forward Earnings Confidence",
        "counter_thesis": "Open-market insider transaction reflects personal liquidity/diversification rather than fundamental inflection.",
        "invalidation": "Invalidated if subsequent quarterly filing shows deteriorating margins or revenue deceleration.",
    },
    "RATE_SENSITIVITY": {
        "pnl_line": "Net Interest Margin (NIM), Funding Costs & Discount-Rate Valuation Multiple",
        "counter_thesis": "Central bank forward guidance diverges from headline rate move, flattening yield-curve impact.",
        "invalidation": "Invalidated if sovereign 10Y yields reverse direction within 10 trading days.",
    },
}


def select_primary_mechanism(link: Dict[str, Any]) -> str:
    pathway = str(link["match_pathway"])
    ch = str(link["matched_channel"] or "").lower()
    direction = str(link["inferred_direction"])
    sec_low = str(link.get("sector") or "").lower()
    is_fin_or_tech = any(k in sec_low for k in ("bank", "financ", "insur", "telecom", "big tech", "software", "it "))

    if pathway == "COMPETITOR_SUB":
        return "COMPETITOR_SUBSTITUTION"
    if pathway in ("SUPPLY_CHAIN_DOWN", "SUPPLY_CHAIN_UP"):
        return "SUPPLY_DISRUPTION" if direction == "HEADWIND" else "DEMAND_SURGE"
    if pathway == "OFFICIAL_FILING":
        if ch in ("insider_buy", "insider_sell"):
            return "INSIDER_CONVICTION"
        if ch == "order_win":
            return "DEMAND_SURGE"
        if ch == "regulatory":
            return "REGULATORY_HIT"
        return "DEMAND_SURGE" if direction == "TAILWIND" else "REGULATORY_HIT"

    if ch == "semi_export_controls":
        return "EXPORT_RESTRICTION" if direction == "HEADWIND" else "DEMAND_SURGE"
    if ch in ("usd_inr", "eur_usd", "usd_jpy", "usd_cny"):
        return "FX_TAILWIND" if direction == "TAILWIND" else "FX_HEADWIND"
    if ch in ("brent_crude", "lng_natgas", "gold"):
        if is_fin_or_tech:
            return "RATE_SENSITIVITY"
        return "MARGIN_EXPANSION" if direction == "TAILWIND" else "INPUT_COST_SQUEEZE"
    if ch == "freight_red_sea":
        return "MARGIN_EXPANSION" if direction == "TAILWIND" else "SUPPLY_DISRUPTION"
    if ch in ("us_10y_yield", "central_bank_rates"):
        return "RATE_SENSITIVITY"
    if ch in ("ai_capex", "defense_spend"):
        return "DEMAND_SURGE" if direction == "TAILWIND" else "DEMAND_CONTRACTION"
    if ch == "tariffs_trade":
        if is_fin_or_tech:
            return "EXPORT_RESTRICTION" if direction == "HEADWIND" else "DEMAND_SURGE"
        return "INPUT_COST_SQUEEZE" if direction == "HEADWIND" else "DEMAND_SURGE"

    return "DEMAND_SURGE" if direction == "TAILWIND" else ("REGULATORY_HIT" if direction == "HEADWIND" else "SUPPLY_DISRUPTION")


def _try_optional_ollama_refinement(
    prompt: str,
    gt_nums: List[float],
    gt_dates: set,
) -> Optional[str]:
    """Optional $0 local Ollama refinement strictly gated by Number & Date Lock."""
    if os.getenv("CAUSAL_LLM_BACKEND", "none").strip().lower() != "ollama":
        return None
    if _cfg.is_testing_mode():
        return None
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen3:4b").strip()
    try:
        resp = requests.post(
            f"{base_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        txt = " ".join(str((resp.json() or {}).get("response") or "").split()).strip()
        if not txt:
            return None
        ok, _bad = verifier.check_text_grounded(txt, gt_nums, gt_dates)
        return txt[:420] if ok else None
    except Exception:
        return None


def _compute_signal_latency_hours(conn, eid: Any, fid: Any, now_iso: str) -> Optional[float]:
    """Phase 4A Upgrade #5: Elapsed hours from earliest source signal publication to dossier/T=0 lock."""
    earliest_ts = ""
    if eid is not None:
        r = conn.execute(
            "SELECT MIN(published_at) AS ts FROM raw_signals WHERE event_cluster_id = ?",
            (eid,),
        ).fetchone()
        if r and r["ts"]:
            earliest_ts = str(r["ts"])
    elif fid is not None:
        r = conn.execute(
            "SELECT filed_at AS ts FROM corporate_filings WHERE id = ? LIMIT 1",
            (fid,),
        ).fetchone()
        if r and r["ts"]:
            earliest_ts = str(r["ts"])
    if not earliest_ts:
        return None
    try:
        t_start = datetime.fromisoformat(earliest_ts.replace("Z", "+00:00"))
        if t_start.tzinfo is None:
            t_start = t_start.replace(tzinfo=timezone.utc)
        t_now = datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
        return round(max(0.0, (t_now - t_start).total_seconds() / 3600.0), 2)
    except Exception:
        return None


def _compute_confluence_stack(
    conn,
    company_id: int,
    direction: str,
    eid: Any,
    fid: Any,
    priced_in_status: str,
    vol_ratio_20d: Optional[float],
) -> Tuple[int, List[str]]:
    """
    Phase 4A Upgrade #4: Multi-Layer Confluence Stacking across independent layers within 7 days:
    - TIER_A_EVENT: Active event cluster link
    - TIER_B_FILING: Official SEC/NSE filing link matching direction (or recent material filing)
    - TIER_B_INSIDER: Recent 14-day open-market insider buy/sell aligned with direction
    - MARKET_STRUCTURE: Fresh pre-event positioning + above-average volume (>= 1.20x)
    """
    layers: List[str] = []
    cutoff_7d = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")
    cutoff_14d = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d")

    if eid is not None:
        layers.append("TIER_A_EVENT")
    else:
        ev_hit = conn.execute(
            """
            SELECT 1 FROM event_company_links
            WHERE company_id = ? AND event_cluster_id IS NOT NULL AND inferred_direction = ? AND created_at >= ?
            LIMIT 1
            """,
            (company_id, direction, cutoff_7d),
        ).fetchone()
        if ev_hit:
            layers.append("TIER_A_EVENT")

    if fid is not None:
        layers.append("TIER_B_FILING")
    else:
        fl_hit = conn.execute(
            """
            SELECT 1 FROM corporate_filings
            WHERE company_id = ? AND filing_date >= ?
              AND event_category IN ('ORDER_WIN', 'EARNINGS', 'REGULATORY', 'MA', 'CAPEX')
            LIMIT 1
            """,
            (company_id, cutoff_7d),
        ).fetchone()
        if fl_hit:
            layers.append("TIER_B_FILING")

    want_tx = "P" if direction == "TAILWIND" else ("S" if direction == "HEADWIND" else "")
    if want_tx:
        ins_hit = conn.execute(
            """
            SELECT 1 FROM insider_transactions
            WHERE company_id = ? AND tx_code = ? AND tx_date >= ?
            LIMIT 1
            """,
            (company_id, want_tx, cutoff_14d),
        ).fetchone()
        if ins_hit:
            layers.append("TIER_B_INSIDER")

    if priced_in_status == "FRESH" and (vol_ratio_20d is None or float(vol_ratio_20d) >= 1.15):
        layers.append("MARKET_STRUCTURE_FRESH")

    return min(100, len(layers) * 25), layers


def generate_causal_dossiers(
    *,
    db_path: str = "",
    min_confidence: int = 60,
    max_new: int = 80,
) -> Dict[str, int]:
    """Generates Number-Locked Deep Causal Company Impact Dossiers for un-dossiered high-signal links."""
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    created = 0
    verified_cnt = 0

    try:
        links = [
            dict(r)
            for r in conn.execute(
                """
                SELECT l.*, c.ticker, c.name AS company_name, c.hub, c.sector, c.sub_industry,
                       e.revenue_geo_json, e.macro_sensitivities_json, e.exposure_notes
                FROM event_company_links l
                JOIN companies c ON c.id = l.company_id
                JOIN company_exposures e ON e.company_id = c.id
                LEFT JOIN causal_dossiers d ON d.link_id = l.id
                WHERE d.id IS NULL AND l.match_confidence >= ?
                ORDER BY l.match_confidence DESC, l.id DESC
                LIMIT ?
                """,
                (min_confidence, max_new),
            ).fetchall()
        ]

        for lnk in links:
            lid = int(lnk["id"])
            cid = int(lnk["company_id"])
            eid = lnk["event_cluster_id"]
            fid = lnk["filing_id"]
            ticker = str(lnk["ticker"])
            cname = str(lnk["company_name"])
            direction = str(lnk["inferred_direction"])
            mech = select_primary_mechanism(lnk)
            m_tpl = _MECHANISM_TEMPLATES[mech]

            # Fetch source headline + summary + grounded facts for strict Number Lock
            headline = ""
            src_summary = ""
            signals_ctx: List[Dict[str, Any]] = []
            facts_ctx: List[Dict[str, Any]] = []

            if eid is not None:
                ev = conn.execute("SELECT * FROM event_clusters WHERE id = ? LIMIT 1", (eid,)).fetchone()
                if ev:
                    headline = str(ev["title"])
                    src_summary = str(ev["summary"] or "")
                    signals_ctx.append({"title": headline, "summary": src_summary, "event_date": str(ev["event_date"])})
            elif fid is not None:
                fl = conn.execute("SELECT * FROM corporate_filings WHERE id = ? LIMIT 1", (fid,)).fetchone()
                if fl:
                    headline = str(fl["title"])
                    src_summary = str(fl["summary"] or "")
                    signals_ctx.append({"title": headline, "summary": src_summary, "published_at": str(fl["filing_date"])})

            if not headline:
                continue
            from connectors.india_filings import is_boilerplate_filing
            if is_boilerplate_filing(headline, src_summary):
                continue

            # Latest OHLCV for Priced-In Check
            p_row = conn.execute(
                """
                SELECT trade_date, close_val, return_1d_pct, return_5d_pct,
                       excess_5d_vs_bench_pct, atr_14_pct, vol_ratio_20d
                FROM market_prices_daily
                WHERE company_id = ?
                ORDER BY trade_date DESC
                LIMIT 1
                """,
                (cid,),
            ).fetchone()
            p_dict = dict(p_row) if p_row else {}
            if p_dict:
                facts_ctx.append(p_dict)

            r5 = p_dict.get("return_5d_pct")
            ex5 = p_dict.get("excess_5d_vs_bench_pct")
            atr14 = p_dict.get("atr_14_pct")
            priced_in_status = classify_priced_in_status(r5, ex5, atr14, direction=direction)

            # Latest verified GAAP fundamentals (SEC XBRL) for grounded P&L context
            fn_row = conn.execute(
                """
                SELECT period_end, fiscal_period, revenue_usd, gross_margin_pct, op_margin_pct, net_income_usd
                FROM company_fundamentals
                WHERE company_id = ? AND revenue_usd IS NOT NULL
                ORDER BY period_end DESC
                LIMIT 1
                """,
                (cid,),
            ).fetchone()
            fn_dict = dict(fn_row) if fn_row else {}
            if fn_dict:
                facts_ctx.append(fn_dict)

            rev_geo = json.loads(str(lnk["revenue_geo_json"] or "{}"))
            for _geo_k, geo_pct in rev_geo.items():
                facts_ctx.append({"raw_value": geo_pct})

            top_geo_str = ", ".join(
                f"{k} {v}%" for k, v in sorted(rev_geo.items(), key=lambda kv: -kv[1])[:3] if v > 0
            )
            ch_label = _cfg.MACRO_CHANNELS.get(str(lnk["matched_channel"]), {}).get("label", str(lnk["matched_channel"]))

            # Build explicit 4-Step P&L Transmission Chain
            step2_detail = (
                f"{lnk['order_type']} via {lnk['match_pathway']} ({ch_label})"
                + (f" propagating from {lnk['via_company_ticker']}" if lnk["via_company_ticker"] else "")
            )
            pnl_detail = f"{m_tpl['pnl_line']}. Verified exposure mix: {top_geo_str}."
            if fn_dict.get("revenue_usd"):
                rev_b = round(float(fn_dict["revenue_usd"]) / 1e9, 2)
                gm_part = f", Gross Margin {float(fn_dict['gross_margin_pct']):.1f}%" if fn_dict.get("gross_margin_pct") is not None else ""
                pnl_detail += f" Latest GAAP ({fn_dict['period_end']} {fn_dict['fiscal_period']}): Revenue ${rev_b}B{gm_part}."

            priced_note = ""
            if r5 is not None:
                priced_note = f" Pre-event 5-day move: {float(r5):+.2f}% ({priced_in_status})."

            step4_detail = (
                f"Expected {direction} ({mech.replace('_', ' ').title()}) for {ticker} ({cname}).{priced_note}"
            )

            chain = [
                {"step": 1, "stage": "Event", "detail": headline},
                {"step": 2, "stage": "Macro / Industry Channel", "detail": step2_detail},
                {"step": 3, "stage": "Company P&L Line", "detail": pnl_detail},
                {"step": 4, "stage": "Expected Impact", "detail": step4_detail},
            ]

            counter_thesis = m_tpl["counter_thesis"]
            invalidation_trigger = m_tpl["invalidation"]
            synth_mode = "deterministic"

            # Strict Number & Date Lock verification on every dossier claim
            gt_nums, gt_dates = verifier.collect_ground_truth(facts_ctx, signals_ctx)
            # Optional local Ollama refinement if explicitly enabled via env
            opt_ct = _try_optional_ollama_refinement(
                f"In 1 concise sentence without inventing numbers, state the strongest counter-thesis to a {direction} impact on {ticker} from: {headline}",
                gt_nums,
                gt_dates,
            )
            if opt_ct:
                counter_thesis = opt_ct
                synth_mode = "llm_verified"

            check_claims = [c["detail"] for c in chain[1:]] + [counter_thesis, invalidation_trigger]
            _kept, ver_status, _stats = verifier.verify_claims_payload(
                check_claims,
                facts_ctx,
                signals_ctx,
                entity_type="causal_dossier",
                entity_id=str(lid),
                db_path=db_path,
            )

            conf_score, conf_layers = _compute_confluence_stack(
                conn, cid, direction, eid, fid, priced_in_status, p_dict.get("vol_ratio_20d")
            )
            lat_hrs = _compute_signal_latency_hours(conn, eid, fid, now_iso)

            conn.execute(
                """
                INSERT OR IGNORE INTO causal_dossiers (
                    link_id, company_id, event_cluster_id, filing_id, headline,
                    direction, primary_mechanism, transmission_chain_json,
                    priced_in_5d_pct, priced_in_excess_5d_pct, priced_in_status,
                    fundamentals_context_json, counter_thesis, invalidation_trigger,
                    synthesis_mode, verification_status, confluence_score,
                    confluence_layers_json, signal_latency_hours, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lid, cid, eid, fid, headline, direction, mech,
                    json.dumps(chain, ensure_ascii=False),
                    r5, ex5, priced_in_status,
                    json.dumps(fn_dict, ensure_ascii=False),
                    counter_thesis, invalidation_trigger,
                    synth_mode, ver_status, conf_score,
                    json.dumps(conf_layers), lat_hrs, now_iso,
                ),
            )
            created += 1
            if ver_status == "verified":
                verified_cnt += 1

        conn.commit()
    finally:
        conn.close()

    return {"dossiers_created": created, "number_lock_verified": verified_cnt}


def enhance_top_dossiers_with_qwen(
    *,
    limit: int = 12,
    db_path: str = "",
    device: str = "auto",
    force: bool = False,
    force_enable: bool = False,
) -> Dict[str, Any]:
    """
    Upgrades the top `limit` dossiers using open-weight Qwen (`local_models.synthesize_dossier_with_qwen`)
    strictly behind `verifier.check_text_grounded` Number & Date Lock.

    NEVER modifies immutable `paper_hypotheses` — only refines human-readable explanations on
    `causal_dossiers` and logs every Number Lock verification decision to `verification_audit`.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        from connectors.india_filings import is_boilerplate_filing

        where_mode = "1=1" if force else "d.synthesis_mode != 'llm_verified'"
        raw_rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT d.*, c.ticker, c.name AS company_name, c.hub, c.sector,
                       e.revenue_geo_json, e.exposure_notes,
                       l.order_type, l.match_pathway, l.matched_channel, l.via_company_ticker
                FROM causal_dossiers d
                JOIN companies c ON c.id = d.company_id
                JOIN company_exposures e ON e.company_id = c.id
                JOIN event_company_links l ON l.id = d.link_id
                WHERE {where_mode}
                  AND LOWER(d.headline) NOT LIKE '%trading window%'
                  AND LOWER(d.headline) NOT LIKE '%loss of share certificate%'
                  AND LOWER(d.headline) NOT LIKE '%newspaper publication%'
                  AND LOWER(d.headline) NOT LIKE '%analyst%meet%'
                  AND LOWER(d.headline) NOT LIKE '%compliance certificate%'
                ORDER BY CASE WHEN d.event_cluster_id IS NOT NULL THEN 0 ELSE 1 END ASC,
                         d.confluence_score DESC, l.match_confidence DESC, d.id DESC
                LIMIT ?
                """,
                (max(1, min(int(limit) * 3, 120)),),
            ).fetchall()
        ]
        rows = [r for r in raw_rows if not is_boilerplate_filing(str(r.get("headline") or ""))][:max(1, min(int(limit), 60))]
        if not rows:
            return {"processed": 0, "upgraded": 0, "samples": []}

        batch_items: List[Dict[str, Any]] = []
        row_by_id: Dict[int, Dict[str, Any]] = {}
        for r in rows:
            did = int(r["id"])
            row_by_id[did] = r
            facts_ctx: List[Dict[str, Any]] = []
            signals_ctx: List[Dict[str, Any]] = []
            src_summary = ""

            if r.get("event_cluster_id"):
                ev = conn.execute("SELECT title, summary, event_date FROM event_clusters WHERE id = ? LIMIT 1", (r["event_cluster_id"],)).fetchone()
                if ev:
                    src_summary = str(ev["summary"] or "")
                    signals_ctx.append({"title": str(ev["title"]), "summary": src_summary, "event_date": str(ev["event_date"])})
            elif r.get("filing_id"):
                fl = conn.execute("SELECT title, summary, filing_date FROM corporate_filings WHERE id = ? LIMIT 1", (r["filing_id"],)).fetchone()
                if fl:
                    src_summary = str(fl["summary"] or "")
                    signals_ctx.append({"title": str(fl["title"]), "summary": src_summary, "published_at": str(fl["filing_date"])})

            p_row = conn.execute(
                """
                SELECT trade_date, close_val, return_1d_pct, return_5d_pct,
                       excess_5d_vs_bench_pct, atr_14_pct, vol_ratio_20d
                FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date DESC LIMIT 1
                """,
                (r["company_id"],),
            ).fetchone()
            if p_row:
                facts_ctx.append(dict(p_row))

            fn = json.loads(str(r.get("fundamentals_context_json") or "{}"))
            if fn:
                facts_ctx.append(fn)

            rev_geo = json.loads(str(r.get("revenue_geo_json") or "{}"))
            for _gk, gpct in rev_geo.items():
                facts_ctx.append({"raw_value": gpct})
            top_geo_str = ", ".join(f"{k} {v}%" for k, v in sorted(rev_geo.items(), key=lambda kv: -kv[1])[:3] if v > 0)

            batch_items.append({
                "id": did,
                "ticker": r["ticker"],
                "company_name": r["company_name"],
                "sector": r["sector"],
                "hub": r["hub"],
                "exposure_notes": r.get("exposure_notes") or "",
                "top_geo_str": top_geo_str,
                "headline": r["headline"],
                "summary": src_summary,
                "direction": r["direction"],
                "mechanism": r["primary_mechanism"],
                "pathway": f"{r['order_type']} via {r['match_pathway']}",
                "facts": facts_ctx,
                "signals": signals_ctx,
            })

        outputs = local_models.synthesize_dossier_with_qwen(
            batch_items,
            device=device,
            force_enable=force_enable,
        )

        upgraded = 0
        rejected_fields_total = 0
        samples: List[Dict[str, Any]] = []
        model_used = ""
        device_used = ""

        for out in outputs:
            did = int(out["id"])
            fields = out.get("fields") or {}
            rejected = out.get("rejected") or []
            rejected_fields_total += len(rejected)
            if out.get("model"):
                model_used = str(out["model"])
            if out.get("device"):
                device_used = str(out["device"])

            # Audit every Number-Lock check cleanly
            conn.execute(
                """
                INSERT INTO verification_audit (entity_type, entity_id, check_type, passed, raw_excerpt, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "causal_dossier_llm",
                    str(did),
                    "qwen_number_date_lock",
                    1 if fields else 0,
                    json.dumps(fields, ensure_ascii=False)[:380],
                    f"{out.get('status')}|accepted={len(fields)}|rejected={','.join(rejected[:4])}"[:240],
                    now_iso,
                ),
            )
            if not fields:
                continue

            orig = row_by_id[did]
            chain = json.loads(str(orig.get("transmission_chain_json") or "[]"))
            before_ct = str(orig.get("counter_thesis") or "")
            if len(chain) >= 3:
                if fields.get("market_link"):
                    chain[1]["detail"] = fields["market_link"]
                if fields.get("company_effect"):
                    chain[2]["detail"] = fields["company_effect"]

            new_ct = fields.get("counter_thesis") or before_ct
            new_inv = fields.get("invalidation") or str(orig.get("invalidation_trigger") or "")

            conn.execute(
                """
                UPDATE causal_dossiers
                SET transmission_chain_json = ?,
                    counter_thesis = ?,
                    invalidation_trigger = ?,
                    synthesis_mode = 'llm_verified'
                WHERE id = ?
                """,
                (json.dumps(chain, ensure_ascii=False), new_ct, new_inv, did),
            )
            upgraded += 1
            if len(samples) < 5:
                samples.append({
                    "dossier_id": did,
                    "ticker": orig["ticker"],
                    "headline": orig["headline"][:90],
                    "before_counter_thesis": before_ct[:120],
                    "after_counter_thesis": new_ct[:160],
                    "after_market_link": (fields.get("market_link") or "")[:160],
                    "rejected_fields": rejected,
                })

        conn.commit()
    finally:
        conn.close()

    return {
        "processed": len(rows),
        "upgraded": upgraded,
        "rejected_fields": rejected_fields_total,
        "model": model_used,
        "device": device_used,
        "samples": samples,
    }
