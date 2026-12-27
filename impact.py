"""
Causal Lab — Deterministic Market Impact Scorer (0–100, Zero LLM Cost)
& Lightweight Exposure Graph Preview Matcher (Phase 1 -> Phase 3 bridge).

4 Transparent 25-Point Axes:
1. Corroboration & Cross-Domain Convergence (0-25): distinct publishers + multi-origin convergence
2. Official / Primary Source Weight (0-25): Tier-1 central banks, regulators, Meridian briefs, macro shocks
3. Global Hub, Chokepoint & Macro Channel Materiality (0-25)
4. Hard Market-Moving Shock Action (0-25): rates, tariffs, export curbs, OPEC+, earnings/capex, outages
"""

import json
import re
from typing import Any, Dict, List, Sequence, Set

import config as _cfg
from db import get_db_connection, init_db

_HARD_MARKET_SHOCK_RE = re.compile(
    r"\b("
    r"rate\s+hike|rate\s+cut|interest\s+rate|repo\s+rate|monetary\s+policy|fomc|"
    r"tariff|tariffs|import\s+duty|customs\s+duty|retaliatory|trade\s+war|"
    r"export\s+control|export\s+ban|chip\s+ban|entity\s+list|sanction|sanctions|embargo|"
    r"opec\+?|output\s+cut|oil\s+cut|pipeline\s+outage|tanker\s+attack|blockade|"
    r"macro\s+shock|surges|plunges|record\s+high|record\s+low|yield\s+surges|"
    r"antitrust|doj\s+sues|fines\s+\$|billion\s+deal|acquisition|merger|order\s+win|"
    r"capex|guidance\s+cut|profit\s+warning|earnings\s+beat|earnings\s+miss|bank\s+crisis|default"
    r")\b",
    re.IGNORECASE,
)

_MODERATE_MARKET_RE = re.compile(
    r"\b("
    r"inflation|cpi|gdp|pmi|unemployment|currency|rupee|yen|euro|yuan|bond\s+yield|"
    r"semiconductor|foundry|data\s+center|ai\s+spending|shipping|freight|red\s+sea|suez|"
    r"defense\s+budget|rearmament|supply\s+chain|refinery|lng|lithium|ev\s+sales|fda|sebi|rbi"
    r")\b",
    re.IGNORECASE,
)

_OPINION_DAMPENER_RE = re.compile(
    r"\b(opinion|editorial|commentary|podcast|newsletter|why\s+investors\s+should|3\s+stocks\s+to\s+buy|top\s+picks)\b",
    re.IGNORECASE,
)


def _jlist(raw: Any) -> List[str]:
    if isinstance(raw, (list, tuple, set)):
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


def compute_market_impact(
    event: Dict[str, Any],
    signals: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes transparent 0–100 Market Impact Score + 4-axis breakdown."""
    distinct_sources: Set[str] = set()
    distinct_origins: Set[str] = set()
    tier1_count = 0
    text_parts: List[str] = [str(event.get("title") or ""), str(event.get("summary") or "")]

    for sig in signals:
        src = str(sig.get("source_name") or "").strip().lower()
        if src:
            distinct_sources.add(src)
        orig = str(sig.get("source_origin") or "").strip().lower()
        if orig:
            distinct_origins.add(orig)
        if int(sig.get("source_tier") or 2) == 1:
            tier1_count += 1
        text_parts.append(str(sig.get("title") or ""))
        text_parts.append(str(sig.get("summary") or "")[:240])

    blob = " ".join(text_parts).lower()
    hubs = set(_jlist(event.get("hubs_json")))
    channels = set(_jlist(event.get("macro_channels_json")))
    n_src = max(len(distinct_sources), int(event.get("source_count") or 1))
    n_orig = max(len(distinct_origins), int(event.get("convergent_origins_count") or 1))

    # Axis 1: Corroboration & Cross-Domain Convergence (0-25)
    if n_orig >= 3 or (n_orig >= 2 and n_src >= 3):
        corrob = 25
    elif n_orig >= 2:
        corrob = 20
    elif n_src >= 3:
        corrob = 16
    elif n_src == 2:
        corrob = 12
    else:
        corrob = 6

    # Axis 2: Official / Primary Authority (0-25)
    if tier1_count >= 2 or ("macro_shock" in distinct_origins and n_src >= 2):
        official = 25
    elif tier1_count == 1 or "macro_shock" in distinct_origins:
        official = 19
    elif "meridian" in distinct_origins:
        official = 15
    else:
        official = 5

    # Axis 3: Global Hub, Chokepoint & Macro Channel Materiality (0-25)
    choke_hits = sum(1 for cp in _cfg.CHOKEPOINTS if cp in blob)
    materiality = min(25, len(hubs) * 7 + len(channels) * 6 + choke_hits * 12)

    # Axis 4: Hard Market-Moving Shock Action (0-25)
    hard_hits = len({m.group(0).lower() for m in _HARD_MARKET_SHOCK_RE.finditer(blob)})
    mod_hits = len({m.group(0).lower() for m in _MODERATE_MARKET_RE.finditer(blob)})
    if hard_hits >= 2:
        shock = 25
    elif hard_hits == 1:
        shock = 19
    elif mod_hits >= 2:
        shock = 13
    elif mod_hits == 1:
        shock = 8
    else:
        shock = 3

    total = max(0, min(100, corrob + official + materiality + shock))
    if _OPINION_DAMPENER_RE.search(str(event.get("title") or "")):
        total = min(total, 42)

    tier = "HIGH" if total >= 65 else ("MEDIUM" if total >= 42 else "LOW")
    return {
        "market_impact_score": total,
        "impact_tier": tier,
        "convergent_origins_count": n_orig,
        "breakdown": {
            "corroboration": corrob,
            "official": official,
            "materiality": materiality,
            "shock": shock,
        },
    }


def score_all_active_events(*, db_path: str = "") -> Dict[str, int]:
    """Scores and persists market_impact_score for all active event clusters."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    scored = 0
    high_cnt = 0
    try:
        events = [
            dict(r)
            for r in conn.execute("SELECT * FROM event_clusters WHERE status = 'active'").fetchall()
        ]
        for ev in events:
            sigs = [
                dict(r)
                for r in conn.execute(
                    "SELECT title, summary, source_name, source_origin, source_tier FROM raw_signals WHERE event_cluster_id = ?",
                    (ev["id"],),
                ).fetchall()
            ]
            res = compute_market_impact(ev, sigs)
            conn.execute(
                """
                UPDATE event_clusters
                SET market_impact_score = ?,
                    impact_tier = ?,
                    impact_breakdown_json = ?,
                    convergent_origins_count = ?
                WHERE id = ?
                """,
                (
                    int(res["market_impact_score"]),
                    str(res["impact_tier"]),
                    json.dumps(res["breakdown"]),
                    int(res["convergent_origins_count"]),
                    int(ev["id"]),
                ),
            )
            scored += 1
            if res["impact_tier"] == "HIGH":
                high_cnt += 1
        conn.commit()
    finally:
        conn.close()
    return {"scored": scored, "high_impact": high_cnt}


def preview_exposed_companies(
    event: Dict[str, Any],
    *,
    db_path: str = "",
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """
    Phase 1 Exposure Graph Preview: surfaces companies directly mentioned OR strongly exposed
    to the event's directional macro channels so analysts see immediate 1st/2nd-order linkages.
    (Formal immutable T=0 hypotheses and 4-step P&L dossiers arrive in Phase 3.)
    """
    init_db(db_path)
    blob = f" {event.get('title', '')} {event.get('summary', '')} ".lower()
    channels = _jlist(event.get("macro_channels_json"))
    ch_dirs = _jdict(event.get("channel_direction_json"))
    event_hubs = set(_jlist(event.get("hubs_json")))

    conn = get_db_connection(db_path)
    matches: List[Dict[str, Any]] = []
    try:
        rows = conn.execute(
            """
            SELECT c.id, c.ticker, c.name, c.hub, c.sector, c.aliases_json,
                   e.macro_sensitivities_json, e.revenue_geo_json
            FROM companies c
            JOIN company_exposures e ON e.company_id = c.id
            WHERE c.active = 1
            """
        ).fetchall()

        for r in rows:
            aliases = _jlist(r["aliases_json"])
            sens_map = _jdict(r["macro_sensitivities_json"])
            ticker_low = str(r["ticker"]).lower()
            base_tick = ticker_low.split(".")[0]

            direct_hit = False
            for al in aliases + [ticker_low, base_tick]:
                al_s = str(al).strip().lower()
                if len(al_s) < 3:
                    continue
                if re.search(rf"\b{re.escape(al_s)}\b", blob):
                    direct_hit = True
                    break

            best_score = 0
            pathway = ""
            matched_ch = ""
            direction_hint = "MIXED"

            if direct_hit:
                best_score = 95
                pathway = "1st-Order Direct Mention"
                matched_ch = "direct_entity"
                direction_hint = "WATCH"
            else:
                for ch in channels:
                    w = int(sens_map.get(ch) or 0)
                    if w == 0:
                        continue
                    ch_dir = str(ch_dirs.get(ch) or "NEUTRAL")
                    sc = abs(w) * 30 + (10 if str(r["hub"]) in event_hubs else 0)
                    if sc > best_score:
                        best_score = sc
                        pathway = f"2nd-Order Macro ({_cfg.MACRO_CHANNELS.get(ch, {}).get('label', ch)})"
                        matched_ch = ch
                        if ch_dir == "UP":
                            direction_hint = "TAILWIND" if w > 0 else "HEADWIND"
                        elif ch_dir == "DOWN":
                            direction_hint = "HEADWIND" if w > 0 else "TAILWIND"
                        else:
                            direction_hint = "MIXED"

            if best_score > 0:
                matches.append({
                    "ticker": str(r["ticker"]),
                    "name": str(r["name"]),
                    "hub": str(r["hub"]),
                    "sector": str(r["sector"]),
                    "pathway": pathway,
                    "matched_channel": matched_ch,
                    "direction_hint": direction_hint,
                    "relevance_score": best_score,
                })
    finally:
        conn.close()

    matches.sort(key=lambda m: (-int(m["relevance_score"]), m["ticker"]))
    return matches[: max(1, min(int(limit), 20))]
