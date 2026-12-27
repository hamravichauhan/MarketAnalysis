"""
Causal Lab — Stage 2 (Phase 4B) Transparent 0–100 Source Trust Scorer,
3-Stage Manual Source Governance Lifecycle (SANDBOX -> ACTIVE -> ARCHIVED)
& Unexplained-Move Gap / Emerging-Sector Scout.

Human-in-the-Loop Rule:
- Candidate feeds enter `SANDBOX` (SSRF + live 200 OK verified) for 14–30 day silent shadow trial.
- Promotion to `ACTIVE` or dropping to `ARCHIVED` is strictly a manual one-click user action.
"""

import json
import re
from collections import Counter
from datetime import datetime, timezone
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

import requests

import config as _cfg
from connectors.tier_c_wires import TIER_C_WIRES
from db import get_db_connection, init_db, resolve_and_validate_external_url, safe_http_request, utc_now_iso

# Curated specialist candidate feeds proposed by the Gap Scout (never auto-activated)
GAP_SCOUT_CANDIDATES: Dict[str, List[Tuple[str, str, str]]] = {
    "Metals & Mining": [
        ("Mining Weekly", "https://www.miningweekly.com/page/rss", "GLOBAL"),
        ("SteelOrbis News", "https://www.steelorbis.com/rss/news.xml", "GLOBAL"),
    ],
    "Power & Utilities": [
        ("Energy Storage News", "https://www.energy-storage.news/feed/", "GLOBAL"),
        ("Recharge News", "https://www.rechargenews.com/rss", "EUROPE"),
    ],
    "Chemicals & Materials": [
        ("ChemAnalyst News", "https://www.chemanalyst.com/rss", "GLOBAL"),
    ],
    "Consumer Staples & Retail": [
        ("Grocery Dive", "https://www.grocerydive.com/feeds/news/", "US"),
    ],
    "Telecom & Digital Infra": [
        ("Telecoms.com", "https://www.telecoms.com/rss.xml", "EUROPE"),
    ],
    "Aviation & Logistics": [
        ("Simple Flying", "https://simpleflying.com/feed/", "GLOBAL"),
    ],
}

EMERGING_SECTOR_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    ("Quantum Computing & Photonics", re.compile(r"\b(quantum\s+computing|qubit|quantum\s+chip|photonics|optical\s+interconnect)\b", re.IGNORECASE), "Emergent post-silicon compute & encryption risk across Big Tech & Semis."),
    ("Humanoid Robotics & Physical AI", re.compile(r"\b(humanoid\s+robot|physical\s+ai|autonomous\s+robot|robotaxi|embodied\s+ai)\b", re.IGNORECASE), "Rapidly scaling industrial & consumer robotics supply chain."),
    ("Commercial Space & Orbital Comms", re.compile(r"\b(starlink|low\s+earth\s+orbit|leo\s+satellite|direct-to-cell|orbital\s+launch|rocket\s+launch)\b", re.IGNORECASE), "Direct disruption to legacy telecom & defense communications."),
    ("Tokenized Assets & Stablecoin Rails", re.compile(r"\b(stablecoin|tokenized\s+treasury|cbdc|digital\s+settlement|rwa\s+tokenization)\b", re.IGNORECASE), "Cross-border payment & banking rail disruption across US/EU/Asia banks."),
]


def sync_source_registry_from_config(*, db_path: str = "") -> Dict[str, int]:
    """Idempotently registers all active Tier A, Tier C, and upstream sources in `source_registry`."""
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    inserted = 0
    try:
        entries: List[Tuple[str, str, str, int, str, str]] = [
            ("Meridian GEO", f"{_cfg.MERIDIAN_BASE_URL}/feed.json", "meridian", 1, "GLOBAL", "Geopolitics & Macro"),
            ("ExtrovertNerd", f"{_cfg.EXTROVERTNERD_BASE_URL}/feed.json", "extrovertnerd", 2, "GLOBAL", "Big Tech & Cloud"),
        ]
        for f in _cfg.RSS_FEEDS:
            entries.append((
                str(f["name"]), str(f["url"]), str(f.get("origin") or "rss_market"),
                int(f.get("tier") or 2), str(f.get("hub") or "GLOBAL"), "ALL",
            ))
        for w in TIER_C_WIRES:
            entries.append((
                str(w["name"]), str(w["url"]), "tier_c_wire",
                int(w.get("tier") or 2), str(w.get("hub") or "GLOBAL"), "Supply Chain",
            ))

        for name, url, origin, tier, hub, sector in entries:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO source_registry (
                    name, url, origin, tier, hub, sector, lifecycle_stage,
                    promoted_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?)
                """,
                (name, url, origin, tier, hub, sector, now_iso, now_iso, now_iso),
            )
            if cur.rowcount > 0:
                inserted += 1
        conn.commit()
    finally:
        conn.close()
    return {"registered_new": inserted, "total_config_sources": len(entries)}


def log_source_fetch(
    source_name: str,
    status_code: int,
    items_fetched: int,
    *,
    error_msg: str = "",
    db_path: str = "",
) -> None:
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO source_fetch_logs (source_name, status_code, items_fetched, ok, error_msg, checked_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (source_name, int(status_code), int(items_fetched), 1 if int(status_code) == 200 else 0, error_msg[:200], utc_now_iso()),
        )
        conn.commit()
    finally:
        conn.close()


def admit_source_to_sandbox(
    name: str,
    url: str,
    *,
    sector: str = "ALL",
    hub: str = "GLOBAL",
    notes: str = "",
    verify_live: bool = True,
    db_path: str = "",
) -> Dict[str, Any]:
    """
    Validates a candidate RSS/API URL with SSRF guard + optional live 200 OK probe,
    then admits it strictly into `SANDBOX` (never directly to `ACTIVE`).
    """
    clean_url, _host, _ips = resolve_and_validate_external_url(url, require_https=False)
    if verify_live:
        resp = safe_http_request(requests.get, clean_url, headers=_cfg.HTTP_HEADERS, timeout=8, max_bytes=2 * 1024 * 1024)
        code = int(getattr(resp, "status_code", 0) or 0)
        if code != 200:
            raise ValueError(f"Candidate URL failed live 200 OK check (HTTP {code}).")

    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO source_registry (
                name, url, origin, tier, hub, sector, lifecycle_stage,
                sandbox_started_at, notes, created_at, updated_at
            ) VALUES (?, ?, 'sandbox_rss', 2, ?, ?, 'SANDBOX', ?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                lifecycle_stage = 'SANDBOX',
                sandbox_started_at = excluded.sandbox_started_at,
                notes = excluded.notes,
                updated_at = excluded.updated_at
            """,
            (name.strip(), clean_url, hub, sector, now_iso, notes[:300], now_iso, now_iso),
        )
        row = conn.execute("SELECT * FROM source_registry WHERE url = ? LIMIT 1", (clean_url,)).fetchone()
        conn.commit()
        return dict(row)
    finally:
        conn.close()


def transition_source_stage(source_id: int, target_stage: str, *, db_path: str = "") -> Dict[str, Any]:
    """Manual one-click human-in-the-loop lifecycle transition: SANDBOX -> ACTIVE -> ARCHIVED."""
    stage = str(target_stage).strip().upper()
    if stage not in ("SANDBOX", "ACTIVE", "ARCHIVED"):
        raise ValueError(f"Invalid lifecycle stage: {stage}")
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM source_registry WHERE id = ? LIMIT 1", (source_id,)).fetchone()
        if not row:
            raise KeyError("Source not found")
        if stage == "ACTIVE":
            conn.execute(
                "UPDATE source_registry SET lifecycle_stage = 'ACTIVE', promoted_at = ?, updated_at = ? WHERE id = ?",
                (now_iso, now_iso, source_id),
            )
        elif stage == "ARCHIVED":
            conn.execute(
                "UPDATE source_registry SET lifecycle_stage = 'ARCHIVED', archived_at = ?, updated_at = ? WHERE id = ?",
                (now_iso, now_iso, source_id),
            )
        else:
            conn.execute(
                "UPDATE source_registry SET lifecycle_stage = 'SANDBOX', sandbox_started_at = ?, updated_at = ? WHERE id = ?",
                (now_iso, now_iso, source_id),
            )
        conn.commit()
        updated = conn.execute("SELECT * FROM source_registry WHERE id = ? LIMIT 1", (source_id,)).fetchone()
        return dict(updated)
    finally:
        conn.close()


def compute_source_trust_scores(*, db_path: str = "") -> Dict[str, int]:
    """
    Computes transparent 0–100 Source Trust Score per source across 5 auditable axes:
    1. Forward Accuracy (0–35, Bayesian-smoothed toward 50% when N < 20)
    2. EOD Pre-Move Backtracking Recall (0–25, strictly pre-open catches only!)
    3. Lead-Time Speed Advantage (0–20, median hours faster than cluster peers)
    4. Signal-to-Noise & Uniqueness (0–10)
    5. Rolling Uptime & Freshness (0–10)
    """
    init_db(db_path)
    sync_source_registry_from_config(db_path=db_path)
    now_iso = utc_now_iso()
    as_of = now_iso[:10]
    conn = get_db_connection(db_path)
    scored = 0

    try:
        reg_rows = [dict(r) for r in conn.execute("SELECT * FROM source_registry").fetchall()]

        # 1. Forward grades grouped by source_origin / source_name
        grade_stats: Dict[str, List[int]] = {}
        for gr in conn.execute(
            """
            SELECT h.source_origin, g.hit_bool
            FROM hypothesis_grades g
            JOIN paper_hypotheses h ON h.id = g.hypothesis_id
            WHERE g.hit_bool IS NOT NULL
            """
        ).fetchall():
            grade_stats.setdefault(str(gr["source_origin"]), []).append(int(gr["hit_bool"]))

        # 2. EOD Pre-Move Backtracking catches (strictly pre_move_sources_json — Post-Move earns 0!)
        total_eod_moves = int(conn.execute("SELECT COUNT(*) FROM eod_move_attributions").fetchone()[0])
        pre_move_catches: Counter = Counter()
        for er in conn.execute("SELECT pre_move_sources_json FROM eod_move_attributions WHERE attribution_status = 'PRE_MOVE_CAUGHT'").fetchall():
            try:
                arr = json.loads(str(er["pre_move_sources_json"] or "[]"))
                for item in arr:
                    if isinstance(item, dict) and item.get("source_name"):
                        pre_move_catches[str(item["source_name"])] += 1
            except Exception:
                continue

        # 3. Lead-Time Speed & SNR across raw_signals + event_clusters
        sig_rows = conn.execute(
            """
            SELECT s.source_name, s.event_cluster_id, s.published_at,
                   COALESCE(e.impact_tier, 'LOW') AS impact_tier,
                   COALESCE(e.source_count, 1) AS cluster_size
            FROM raw_signals s
            LEFT JOIN event_clusters e ON e.id = s.event_cluster_id
            """
        ).fetchall()

        cluster_times: Dict[int, List[float]] = {}
        parsed_sigs: List[Tuple[str, Optional[int], Optional[float], str, int]] = []
        for sr in sig_rows:
            cid = sr["event_cluster_id"]
            ts_f = None
            try:
                dt = datetime.fromisoformat(str(sr["published_at"]).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                ts_f = dt.timestamp()
            except Exception:
                pass
            if cid is not None and ts_f is not None:
                cluster_times.setdefault(int(cid), []).append(ts_f)
            parsed_sigs.append((str(sr["source_name"]), int(cid) if cid is not None else None, ts_f, str(sr["impact_tier"]), int(sr["cluster_size"])))

        cluster_medians = {cid: median(ts_list) for cid, ts_list in cluster_times.items() if len(ts_list) >= 2}
        lead_by_source: Dict[str, List[float]] = {}
        snr_counts: Dict[str, List[int]] = {}  # [total, high_or_med, unique_high]

        for sname, cid, ts_f, itier, csize in parsed_sigs:
            st = snr_counts.setdefault(sname, [0, 0, 0])
            st[0] += 1
            if itier in ("HIGH", "MEDIUM"):
                st[1] += 1
                if csize == 1:
                    st[2] += 1
            if cid in cluster_medians and ts_f is not None:
                lead_hrs = (cluster_medians[cid] - ts_f) / 3600.0
                lead_by_source.setdefault(sname, []).append(lead_hrs)

        # 4. Rolling Uptime logs
        uptime_map: Dict[str, float] = {}
        for ur in conn.execute(
            """
            SELECT source_name, AVG(ok) AS ok_rate
            FROM source_fetch_logs
            GROUP BY source_name
            """
        ).fetchall():
            uptime_map[str(ur["source_name"])] = float(ur["ok_rate"] or 0.0)

        for reg in reg_rows:
            sname = str(reg["name"])
            origin = str(reg["origin"])
            sector = str(reg["sector"] or "ALL")
            stage = str(reg["lifecycle_stage"])

            # Axis 1: Forward Accuracy (0-35, Bayesian prior 10/20 = 50% -> neutral 17.5 pts when N=0)
            hits_list = grade_stats.get(origin, [])
            n_g = len(hits_list)
            smoothed_hr = (sum(hits_list) + 10.0) / (n_g + 20.0)
            acc_pts = round(max(0.0, min(35.0, ((smoothed_hr - 0.30) / 0.40) * 35.0)), 2)

            # Axis 2: EOD Pre-Move Backtracking Recall (0-25)
            catches = int(pre_move_catches.get(sname, 0))
            if total_eod_moves > 0:
                recall_ratio = min(1.0, catches / max(3.0, total_eod_moves * 0.20))
                recall_pts = round(recall_ratio * 25.0, 2)
            else:
                recall_pts = 10.0

            # Axis 3: Lead-Time Speed Advantage (0-20)
            leads = lead_by_source.get(sname, [])
            med_lead = round(median(leads), 2) if leads else None
            if med_lead is None:
                speed_pts = 10.0
            else:
                # +6h faster than peers -> 20 pts; 0h -> 10 pts; -6h slower -> 0 pts
                speed_pts = round(max(0.0, min(20.0, 10.0 + (med_lead / 6.0) * 10.0)), 2)

            # Axis 4: SNR & Uniqueness (0-10)
            tot_s, hm_s, uniq_s = snr_counts.get(sname, [0, 0, 0])
            if tot_s > 0:
                snr_ratio = hm_s / tot_s
                uniq_bonus = min(3.0, uniq_s * 0.5)
                snr_pts = round(min(10.0, snr_ratio * 7.0 + uniq_bonus), 2)
            else:
                snr_pts = 4.0

            # Axis 5: Rolling Uptime (0-10)
            up_rate = uptime_map.get(sname, 1.0)
            uptime_pts = round(up_rate * 10.0, 2)

            total_trust = round(min(100.0, acc_pts + recall_pts + speed_pts + snr_pts + uptime_pts), 1)
            if stage == "SANDBOX" and total_trust >= 60.0:
                rec = "CANDIDATE_PROMOTE"
            elif stage == "ACTIVE" and total_trust < 38.0 and tot_s >= 10:
                rec = "CANDIDATE_DROP"
            elif total_trust < 50.0:
                rec = "WATCH"
            else:
                rec = "KEEP"

            conn.execute(
                """
                INSERT INTO source_trust_scores (
                    source_name, sector, as_of_date, trust_score, accuracy_pts,
                    recall_pts, speed_pts, snr_pts, uptime_pts, n_forward_grades,
                    n_pre_move_catches, median_lead_hours, recommendation, computed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_name, sector) DO UPDATE SET
                    as_of_date = excluded.as_of_date,
                    trust_score = excluded.trust_score,
                    accuracy_pts = excluded.accuracy_pts,
                    recall_pts = excluded.recall_pts,
                    speed_pts = excluded.speed_pts,
                    snr_pts = excluded.snr_pts,
                    uptime_pts = excluded.uptime_pts,
                    n_forward_grades = excluded.n_forward_grades,
                    n_pre_move_catches = excluded.n_pre_move_catches,
                    median_lead_hours = excluded.median_lead_hours,
                    recommendation = excluded.recommendation,
                    computed_at = excluded.computed_at
                """,
                (
                    sname, sector, as_of, total_trust, acc_pts, recall_pts,
                    speed_pts, snr_pts, uptime_pts, n_g, catches, med_lead, rec, now_iso,
                ),
            )
            scored += 1

        conn.commit()
    finally:
        conn.close()
    return {"sources_scored": scored}


def run_gap_and_sector_scout(*, db_path: str = "", verify_candidates_live: bool = False) -> Dict[str, int]:
    """
    Scans `UNEXPLAINED_GAP` moves and high-novelty events to generate human-review proposals
    for candidate specialist feeds (for Sandbox trial) and emerging 16th+ sectors.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    feed_props = 0
    sector_props = 0
    try:
        gap_counts = conn.execute(
            """
            SELECT sector, COUNT(*) AS cnt
            FROM eod_move_attributions
            WHERE attribution_status = 'UNEXPLAINED_GAP' AND sector != ''
            GROUP BY sector
            ORDER BY cnt DESC
            """
        ).fetchall()

        existing_urls = {str(r["url"]) for r in conn.execute("SELECT url FROM source_registry").fetchall()}

        for gr in gap_counts:
            sec = str(gr["sector"])
            cnt = int(gr["cnt"])
            for cname, curl, _hub in GAP_SCOUT_CANDIDATES.get(sec, []):
                if curl in existing_urls:
                    continue
                ok_200 = 0
                if verify_candidates_live:
                    try:
                        resolve_and_validate_external_url(curl, require_https=False)
                        r = safe_http_request(requests.get, curl, headers=_cfg.HTTP_HEADERS, timeout=6, max_bytes=1024 * 1024)
                        if r and r.status_code == 200:
                            ok_200 = 1
                    except Exception:
                        ok_200 = 0
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO source_discovery_proposals (
                        proposal_type, title, target_sector, candidate_url, rationale,
                        unexplained_gap_count, http_verified_200, status, created_at
                    ) VALUES ('CANDIDATE_FEED', ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                    """,
                    (
                        cname,
                        sec,
                        curl,
                        f"{cnt} unexplained >2x ATR moves detected in {sec}; specialist wire recommended for 14-day Sandbox shadow trial.",
                        cnt,
                        ok_200,
                        now_iso,
                    ),
                )
                if cur.rowcount > 0:
                    feed_props += 1

        # Emerging 16th+ sector discovery from active high-novelty event clusters
        ev_rows = conn.execute(
            "SELECT title, summary FROM event_clusters WHERE status = 'active' ORDER BY event_date DESC LIMIT 400"
        ).fetchall()
        corpus = " ".join(f"{r['title']} {r['summary']}" for r in ev_rows)
        for sec_name, rx, rationale in EMERGING_SECTOR_PATTERNS:
            hits = len(rx.findall(corpus))
            if hits >= 2:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO source_discovery_proposals (
                        proposal_type, title, target_sector, candidate_url, rationale,
                        unexplained_gap_count, http_verified_200, status, created_at
                    ) VALUES ('EMERGING_SECTOR', ?, ?, '', ?, ?, 0, 'PENDING', ?)
                    """,
                    (sec_name, sec_name, f"{rationale} ({hits} recent high-signal mentions across active clusters.)", hits, now_iso),
                )
                if cur.rowcount > 0:
                    sector_props += 1

        conn.commit()
    finally:
        conn.close()
    return {"candidate_feed_proposals": feed_props, "emerging_sector_proposals": sector_props}
