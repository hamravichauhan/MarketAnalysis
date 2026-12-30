"""
Causal Lab — Phase 3 (Tier C) 1st-Order & 2nd-Order Event-to-Company Causal Graph Matcher.

Maps high-signal Tier A++ events & Tier B official filings to watchlist companies across 6 pathways:
1. 1ST_ORDER / DIRECT_MENTION: Explicit ticker/company alias hit in high-signal news event
2. 1ST_ORDER / OFFICIAL_FILING: Authoritative SEC 8-K, Form 4 open-market insider, or NSE filing
3. 2ND_ORDER / MACRO_CHANNEL: Directional macro channel (e.g., brent_crude UP) x Exposure Card sensitivity (-2..+2)
4. 2ND_ORDER / SUPPLY_CHAIN_DOWN: 1-hop propagation from focal company shock -> downstream customers
5. 2ND_ORDER / SUPPLY_CHAIN_UP: 1-hop propagation from focal company shock -> upstream suppliers
6. 2ND_ORDER / COMPETITOR_SUB: Negative idiosyncratic shock -> direct competitors as substitution tailwind
"""

import json
import re
from typing import Any, Dict, List, Set, Tuple

import local_models
from db import get_db_connection, init_db, utc_now_iso

_POS_CUES_RE = re.compile(
    r"\b(beats?|surges?|wins?|awarded|order\s+win|contract\s+award|raises?\s+guidance|"
    r"record\s+revenue|approval|approved|expands?|expansion|boosts?\s+capex|partnership|"
    r"deal\s+win|upgrade[ds]?|breakthrough|launches?|ramps?\s+output|cluster\s+buy)\b",
    re.IGNORECASE,
)

_NEG_CUES_RE = re.compile(
    r"\b(bans?|banned|curbs?|restricts?|restriction|sanction|fine[ds]?|penalty|lawsuit|"
    r"antitrust|probe|investigation|usfda|form\s+483|cuts?\s+guidance|profit\s+warning|"
    r"misses?|delay[sd]?|recall|outage|halt[sd]?|strike|downgrade[ds]?|tariff|slump|drops?)\b",
    re.IGNORECASE,
)


def _jlist(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    try:
        v = json.loads(str(raw or "[]"))
        return [str(x) for x in v if x] if isinstance(v, list) else []
    except Exception:
        return []


def _jdict(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    try:
        v = json.loads(str(raw or "{}"))
        return dict(v) if isinstance(v, dict) else {}
    except Exception:
        return {}


def infer_direct_direction(title: str, summary: str = "") -> str:
    blob = f"{title or ''} {summary or ''}"
    pos = len(_POS_CUES_RE.findall(blob))
    neg = len(_NEG_CUES_RE.findall(blob))
    if pos > neg and pos >= 1:
        return "TAILWIND"
    if neg > pos and neg >= 1:
        return "HEADWIND"
    if local_models.local_models_enabled():
        tone = local_models.analyze_financial_tone(blob)
        if tone.get("engine") == "ProsusAI/finbert" and float(tone.get("score", 0)) >= 0.65:
            if tone.get("label") == "positive":
                return "TAILWIND"
            if tone.get("label") == "negative":
                return "HEADWIND"
    return "MIXED"


_CHANNEL_TO_MACRO_SERIES = {
    "brent_crude": "BRENT",
    "lng_natgas": "NATGAS",
    "gold": "GOLD",
    "copper_metals": "COPPER",
    "us_10y_yield": "US10Y",
    "usd_inr": "USD_INR",
    "usd_jpy": "USD_JPY",
    "eur_usd": "EUR_USD",
}


def _load_company_graph(conn) -> tuple:
    rows = conn.execute(
        """
        SELECT c.id, c.ticker, c.name, c.hub, c.sector, c.aliases_json,
               e.macro_sensitivities_json, e.upstream_suppliers_json,
               e.downstream_customers_json, e.direct_competitors_json
        FROM companies c
        JOIN company_exposures e ON e.company_id = c.id
        WHERE c.active = 1
        """
    ).fetchall()
    betas_by_cid: Dict[int, Dict[str, Tuple[float, float]]] = {}
    try:
        for br in conn.execute(
            "SELECT company_id, macro_series_key, beta, corr_r FROM company_macro_betas"
        ).fetchall():
            betas_by_cid.setdefault(int(br["company_id"]), {})[str(br["macro_series_key"])] = (
                float(br["beta"] or 0.0),
                float(br["corr_r"] or 0.0),
            )
    except Exception:
        pass
    by_ticker: Dict[str, Dict[str, Any]] = {}
    all_cos: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["aliases"] = _jlist(d["aliases_json"])
        d["sens"] = {k: int(v) for k, v in _jdict(d["macro_sensitivities_json"]).items()}
        d["upstream"] = _jlist(d["upstream_suppliers_json"])
        d["downstream"] = _jlist(d["downstream_customers_json"])
        d["competitors"] = _jlist(d["direct_competitors_json"])
        d["emp_betas"] = betas_by_cid.get(int(d["id"]), {})
        by_ticker[d["ticker"]] = d
        all_cos.append(d)
    return all_cos, by_ticker


def match_events_and_filings(
    *,
    db_path: str = "",
    min_event_impact: int = 42,
    max_events: int = 240,
    max_filings: int = 140,
) -> Dict[str, int]:
    """
    Runs deterministic 1st-Order & 2nd-Order causal matching across high-signal events
    and material official filings, persisting idempotently to `event_company_links`.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    inserted = 0
    first_order_cnt = 0
    second_order_cnt = 0

    try:
        companies, by_ticker = _load_company_graph(conn)

        def _save_link(
            *,
            link_key: str,
            event_cluster_id: Any,
            filing_id: Any,
            company_id: int,
            order_type: str,
            match_pathway: str,
            matched_channel: str,
            via_company_ticker: str,
            confidence: int,
            direction: str,
            source_origin: str,
            source_tier: int,
        ) -> None:
            nonlocal inserted, first_order_cnt, second_order_cnt
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO event_company_links (
                    link_key, event_cluster_id, filing_id, company_id, order_type,
                    match_pathway, matched_channel, via_company_ticker, match_confidence,
                    inferred_direction, source_origin, source_tier, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    link_key, event_cluster_id, filing_id, company_id, order_type,
                    match_pathway, matched_channel, via_company_ticker, int(confidence),
                    direction, source_origin, int(source_tier), now_iso,
                ),
            )
            if cur.rowcount > 0:
                inserted += 1
                if order_type == "1ST_ORDER":
                    first_order_cnt += 1
                else:
                    second_order_cnt += 1

        # -------------------------------------------------------------------
        # A. Match High-Signal Event Clusters (1st-Order + 2nd-Order Graph)
        # -------------------------------------------------------------------
        events = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM event_clusters
                WHERE status = 'active' AND market_impact_score >= ?
                ORDER BY market_impact_score DESC, event_date DESC
                LIMIT ?
                """,
                (min_event_impact, max_events),
            ).fetchall()
        ]

        for ev in events:
            eid = int(ev["id"])
            title = str(ev["title"] or "")
            summary = str(ev["summary"] or "")
            blob = f" {title} {summary} ".lower()
            channels = _jlist(ev["macro_channels_json"])
            ch_dirs = _jdict(ev["channel_direction_json"])
            ev_hubs = set(_jlist(ev["hubs_json"]))
            origins = _jlist(ev["source_origins_json"])
            primary_origin = origins[0] if origins else "rss_market"
            imp = int(ev["market_impact_score"] or 50)
            tier = 1 if ("meridian" in origins or "rss_central_bank" in origins or "macro_shock" in origins) else 2

            direct_matched_tickers: Set[str] = set()
            direct_dir = infer_direct_direction(title, summary)
            gliner_names: Set[str] = set()
            if local_models.local_models_enabled() and imp >= 55:
                for ent in local_models.extract_zero_shot_entities(f"{title}. {summary[:300]}"):
                    t_low = str(ent.get("text") or "").strip().lower()
                    if len(t_low) >= 3:
                        gliner_names.add(t_low)

            # 1. 1st-Order Direct Entity Mentions (Regex + optional GLiNER zero-shot NER)
            for c in companies:
                base_tick = c["ticker"].split(".")[0].lower()
                terms = [t.strip().lower() for t in c["aliases"] + [c["ticker"].lower(), base_tick] if len(t.strip()) >= 3]
                matched = any(re.search(rf"\b{re.escape(t)}\b", blob) for t in terms)
                if not matched and gliner_names:
                    cname_low = str(c["name"]).lower()
                    matched = any(gn in cname_low or any(gn == t for t in terms) for gn in gliner_names)
                if matched:
                    direct_matched_tickers.add(c["ticker"])
                    conf = min(98, 70 + int(imp * 0.25))
                    _save_link(
                        link_key=f"ev:{eid}|co:{c['id']}|DIRECT_MENTION",
                        event_cluster_id=eid,
                        filing_id=None,
                        company_id=int(c["id"]),
                        order_type="1ST_ORDER",
                        match_pathway="DIRECT_MENTION",
                        matched_channel=channels[0] if channels else "direct_entity",
                        via_company_ticker="",
                        confidence=conf,
                        direction=direct_dir,
                        source_origin=primary_origin,
                        source_tier=tier,
                    )

                    # 2a. 2nd-Order 1-Hop Supply Chain & Competitor Propagation from focal company
                    if direct_dir in ("TAILWIND", "HEADWIND"):
                        for down_t in c["downstream"]:
                            if down_t in by_ticker and down_t not in direct_matched_tickers:
                                dc = by_ticker[down_t]
                                # Supply disruption or restriction on upstream supplier hurts downstream customer
                                _save_link(
                                    link_key=f"ev:{eid}|co:{dc['id']}|SUPPLY_CHAIN_DOWN|{c['ticker']}",
                                    event_cluster_id=eid,
                                    filing_id=None,
                                    company_id=int(dc["id"]),
                                    order_type="2ND_ORDER",
                                    match_pathway="SUPPLY_CHAIN_DOWN",
                                    matched_channel="supply_chain",
                                    via_company_ticker=c["ticker"],
                                    confidence=max(62, conf - 14),
                                    direction=direct_dir,
                                    source_origin=primary_origin,
                                    source_tier=tier,
                                )
                        for up_t in c["upstream"]:
                            if up_t in by_ticker and up_t not in direct_matched_tickers:
                                uc = by_ticker[up_t]
                                _save_link(
                                    link_key=f"ev:{eid}|co:{uc['id']}|SUPPLY_CHAIN_UP|{c['ticker']}",
                                    event_cluster_id=eid,
                                    filing_id=None,
                                    company_id=int(uc["id"]),
                                    order_type="2ND_ORDER",
                                    match_pathway="SUPPLY_CHAIN_UP",
                                    matched_channel="supply_chain",
                                    via_company_ticker=c["ticker"],
                                    confidence=max(60, conf - 16),
                                    direction=direct_dir,
                                    source_origin=primary_origin,
                                    source_tier=tier,
                                )
                        # Competitor substitution only on negative idiosyncratic shock
                        if direct_dir == "HEADWIND":
                            for comp_t in c["competitors"]:
                                if comp_t in by_ticker and comp_t not in direct_matched_tickers:
                                    rc = by_ticker[comp_t]
                                    _save_link(
                                        link_key=f"ev:{eid}|co:{rc['id']}|COMPETITOR_SUB|{c['ticker']}",
                                        event_cluster_id=eid,
                                        filing_id=None,
                                        company_id=int(rc["id"]),
                                        order_type="2ND_ORDER",
                                        match_pathway="COMPETITOR_SUB",
                                        matched_channel="competitor_substitution",
                                        via_company_ticker=c["ticker"],
                                        confidence=max(60, conf - 18),
                                        direction="TAILWIND",
                                        source_origin=primary_origin,
                                        source_tier=tier,
                                    )

            # 2b. 2nd-Order Directional Macro Channel Propagation (with Empirical 252D Beta Weighting!)
            ev_sectors = {s.lower() for s in _jlist(ev.get("sectors_json"))}
            for ch in channels:
                ch_dir = str(ch_dirs.get(ch) or "NEUTRAL")
                if ch_dir not in ("UP", "DOWN"):
                    continue
                mkey = _CHANNEL_TO_MACRO_SERIES.get(ch, "")
                scored_cands = []
                for c in companies:
                    if c["ticker"] in direct_matched_tickers:
                        continue
                    w = int(c["sens"].get(ch) or 0)
                    sec_low = str(c.get("sector") or "").lower()
                    # Block noisy tariffs/coal/commodity spills into unrelated banks/telecom unless |w| == 2
                    if ch in ("tariffs_trade", "brent_crude", "lng_natgas", "copper_metals") and abs(w) < 2:
                        if any(k in sec_low for k in ("bank", "telecom")) and sec_low not in ev_sectors:
                            continue
                    if abs(w) < 2 and not (abs(w) == 1 and c["hub"] in ev_hubs):
                        continue
                    eff_dir = ("TAILWIND" if w > 0 else "HEADWIND") if ch_dir == "UP" else ("HEADWIND" if w > 0 else "TAILWIND")
                    conf = 52 + abs(w) * 12 + (8 if c["hub"] in ev_hubs else 0) + int(imp * 0.12)
                    # Blend empirical 252D Ridge beta / correlation agreement!
                    if mkey and mkey in c.get("emp_betas", {}):
                        emp_beta, emp_r = c["emp_betas"][mkey]
                        if abs(emp_r) >= 0.12:
                            agrees = (emp_beta > 0 and w > 0) or (emp_beta < 0 and w < 0)
                            if agrees:
                                conf += min(10, int(round(abs(emp_r) * 18)))
                            elif abs(emp_r) >= 0.22:
                                conf -= min(12, int(round(abs(emp_r) * 20)))
                    conf = max(45, min(92, conf))
                    scored_cands.append((conf, c, eff_dir))
                scored_cands.sort(key=lambda x: (-x[0], x[1]["ticker"]))
                for conf, c, eff_dir in scored_cands[:6]:
                    _save_link(
                        link_key=f"ev:{eid}|co:{c['id']}|MACRO_CHANNEL|{ch}",
                        event_cluster_id=eid,
                        filing_id=None,
                        company_id=int(c["id"]),
                        order_type="2ND_ORDER",
                        match_pathway="MACRO_CHANNEL",
                        matched_channel=ch,
                        via_company_ticker="",
                        confidence=conf,
                        direction=eff_dir,
                        source_origin=primary_origin,
                        source_tier=tier,
                    )

            # 2c. Sector-Direct Catalyst Link (high-impact event tagged to a sector hits top hub leaders)
            if imp >= 56 and ev_sectors and direct_dir in ("TAILWIND", "HEADWIND"):
                sec_hits = []
                for c in companies:
                    if c["ticker"] in direct_matched_tickers:
                        continue
                    c_sec = str(c.get("sector") or "").lower()
                    if c_sec in ev_sectors and (not ev_hubs or c["hub"] in ev_hubs):
                        sec_hits.append(c)
                for c in sec_hits[:4]:
                    _save_link(
                        link_key=f"ev:{eid}|co:{c['id']}|SECTOR_CATALYST",
                        event_cluster_id=eid,
                        filing_id=None,
                        company_id=int(c["id"]),
                        order_type="2ND_ORDER",
                        match_pathway="MACRO_CHANNEL",
                        matched_channel=channels[0] if channels else "sector_catalyst",
                        via_company_ticker="",
                        confidence=min(80, 56 + int(imp * 0.22)),
                        direction=direct_dir,
                        source_origin=primary_origin,
                        source_tier=tier,
                    )

        # -------------------------------------------------------------------
        # B. Match Material Official Tier B Filings (1st-Order Official Signals)
        # -------------------------------------------------------------------
        filings = [
            dict(r)
            for r in conn.execute(
                """
                SELECT f.*, c.ticker
                FROM corporate_filings f
                JOIN companies c ON c.id = f.company_id
                WHERE f.company_id IS NOT NULL
                  AND f.event_category IN ('ORDER_WIN', 'INSIDER_BUY', 'INSIDER_SELL', 'REGULATORY', 'MA', 'EARNINGS')
                ORDER BY f.filing_date DESC, f.id DESC
                LIMIT ?
                """,
                (max_filings,),
            ).fetchall()
        ]
        from connectors.india_filings import is_boilerplate_filing

        for fl in filings:
            if is_boilerplate_filing(str(fl.get("title") or ""), str(fl.get("summary") or "")):
                continue
            fid = int(fl["id"])
            cid = int(fl["company_id"])
            cat = str(fl["event_category"])
            auth = str(fl["authority"])
            if cat in ("ORDER_WIN", "INSIDER_BUY"):
                fdir = "TAILWIND"
                conf = 82 if cat == "ORDER_WIN" else 76
            elif cat in ("INSIDER_SELL", "REGULATORY"):
                fdir = "HEADWIND"
                conf = 74 if cat == "REGULATORY" else 68
            else:
                fdir = infer_direct_direction(str(fl["title"]), str(fl["summary"]))
                conf = 70

            _save_link(
                link_key=f"fil:{fid}|co:{cid}|OFFICIAL_FILING",
                event_cluster_id=None,
                filing_id=fid,
                company_id=cid,
                order_type="1ST_ORDER",
                match_pathway="OFFICIAL_FILING",
                matched_channel=cat.lower(),
                via_company_ticker="",
                confidence=conf,
                direction=fdir,
                source_origin=auth,
                source_tier=1,
            )

        conn.commit()
    finally:
        conn.close()

    return {
        "links_created": inserted,
        "first_order": first_order_cnt,
        "second_order": second_order_cnt,
    }
