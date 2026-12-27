"""
Causal Lab — Pure-Python Sparse TF-IDF + Entity + 72h Time-Window Event Clusterer.

Merges multi-source signals (Meridian GEO + ExtrovertNerd + Global Market/Central-Bank RSS
+ Macro Shocks) into deduplicated `event_clusters` with explicit Cross-Domain Convergence counts.
"""

import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Sequence, Set

import local_models
from db import get_db_connection, init_db, utc_now_iso

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
    "was", "were", "are", "not", "but", "they", "their", "them", "been", "will",
    "would", "could", "should", "into", "over", "after", "before", "about",
    "under", "between", "through", "during", "while", "where", "which", "when",
    "what", "says", "said", "report", "reports", "news", "amid", "new", "more",
    "than", "also", "some", "other", "such", "only", "first", "last", "year",
    "years", "month", "months", "week", "weeks", "day", "days", "market", "markets",
    "stocks", "stock", "shares", "global", "world", "company", "companies",
})


def _parse_dt(raw: str) -> datetime:
    s = str(raw or "").strip()
    if not s:
        return datetime.now(timezone.utc)
    if len(s) == 10 and s[4:5] == "-":
        s = f"{s}T12:00:00+00:00"
    elif s.endswith("Z"):
        s = f"{s[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def _tokenize(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]{3,}", str(text or "").lower())
    return [t for t in toks if t not in _STOPWORDS and not t.isdigit()]


def _tfidf_vectors(docs: Sequence[str]) -> List[Dict[str, float]]:
    n_docs = len(docs)
    if n_docs == 0:
        return []
    tokenized = [_tokenize(d) for d in docs]
    df: Counter = Counter()
    for toks in tokenized:
        for t in set(toks):
            df[t] += 1

    vecs: List[Dict[str, float]] = []
    for toks in tokenized:
        if not toks:
            vecs.append({})
            continue
        tf = Counter(toks)
        vec: Dict[str, float] = {}
        norm_sq = 0.0
        for term, cnt in tf.items():
            idf = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0
            w = (1.0 + math.log(cnt)) * idf
            vec[term] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq) or 1.0
        vecs.append({k: v / norm for k, v in vec.items()})
    return vecs


def _cosine(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    if not v1 or not v2:
        return 0.0
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(val * v2.get(t, 0.0) for t, val in v1.items())


def _jlist(raw: Any) -> Set[str]:
    if isinstance(raw, (list, set, tuple)):
        return {str(x) for x in raw if x}
    try:
        v = json.loads(str(raw or "[]"))
        return {str(x) for x in v if x} if isinstance(v, list) else set()
    except Exception:
        return set()


def _jdict(raw: Any) -> Dict[str, str]:
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    try:
        v = json.loads(str(raw or "{}"))
        return {str(k): str(val) for k, val in v.items()} if isinstance(v, dict) else {}
    except Exception:
        return {}


def _make_slug(title: str, event_date: str, existing_slugs: Set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", str(title or "event").lower()).strip("-")
    base = "-".join(base.split("-")[:8]) or "market-event"
    cand = f"{base}-{event_date[:10]}" if event_date else base
    if cand not in existing_slugs:
        existing_slugs.add(cand)
        return cand
    i = 2
    while f"{cand}-{i}" in existing_slugs:
        i += 1
    final = f"{cand}-{i}"
    existing_slugs.add(final)
    return final


def _merge_directions(d1: Dict[str, str], d2: Dict[str, str]) -> Dict[str, str]:
    out = dict(d1)
    for ch, val in d2.items():
        if ch not in out or out[ch] == "NEUTRAL":
            out[ch] = val
    return out


def cluster_unassigned_signals(*, db_path: str = "", window_hours: int = 72) -> Dict[str, int]:
    """
    Assigns all unclustered `raw_signals` to existing active `event_clusters` (within 72h)
    or creates new `event_clusters` when distinct.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    created = 0
    merged = 0

    try:
        unassigned = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM raw_signals
                WHERE event_cluster_id IS NULL
                ORDER BY source_tier ASC, published_at DESC
                """
            ).fetchall()
        ]
        if not unassigned:
            return {"created": 0, "merged": 0, "processed": 0}

        cutoff_date = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d")
        active_clusters = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM event_clusters
                WHERE status = 'active' AND event_date >= ?
                ORDER BY updated_at DESC
                LIMIT 1000
                """,
                (cutoff_date,),
            ).fetchall()
        ]
        existing_slugs: Set[str] = {
            str(r["slug"]) for r in conn.execute("SELECT slug FROM event_clusters").fetchall()
        }

        # Build joint TF-IDF space (+ optional dense multilingual embeddings when local models enabled)
        docs = [f"{c['title']} {c['title']} {c['summary'][:240]}" for c in active_clusters] + [
            f"{s['title']} {s['title']} {s['summary'][:240]}" for s in unassigned
        ]
        vecs = _tfidf_vectors(docs)
        dense_vecs = local_models.embed_texts(docs) if len(docs) <= 600 else None

        cluster_entries: List[Dict[str, Any]] = []
        for idx, c in enumerate(active_clusters):
            cluster_entries.append({
                "id": int(c["id"]),
                "title": str(c["title"]),
                "summary": str(c["summary"]),
                "event_dt": _parse_dt(str(c["event_date"])),
                "event_date": str(c["event_date"]),
                "vec": vecs[idx],
                "dense_vec": dense_vecs[idx] if dense_vecs else None,
                "origins": _jlist(c["source_origins_json"]),
                "countries": _jlist(c["countries_json"]),
                "hubs": _jlist(c["hubs_json"]),
                "sectors": _jlist(c["sectors_json"]),
                "commodities": _jlist(c["commodities_json"]),
                "channels": _jlist(c["macro_channels_json"]),
                "directions": _jdict(c["channel_direction_json"]),
                "source_count": int(c["source_count"] or 1),
                "dirty": False,
            })

        n_existing = len(active_clusters)
        for s_idx, sig in enumerate(unassigned):
            s_vec = vecs[n_existing + s_idx]
            s_dense = dense_vecs[n_existing + s_idx] if dense_vecs else None
            s_dt = _parse_dt(str(sig["published_at"]))
            s_countries = _jlist(sig["countries_json"])
            s_hubs = _jlist(sig["hubs_json"])
            s_sectors = _jlist(sig["sectors_json"])
            s_comms = _jlist(sig["commodities_json"])
            s_channels = _jlist(sig["macro_channels_json"])
            s_dirs = _jdict(sig["channel_direction_json"])
            s_origin = str(sig["source_origin"])

            best_entry = None
            best_sim = 0.0
            for ce in cluster_entries:
                if abs((s_dt - ce["event_dt"]).total_seconds()) > window_hours * 3600:
                    continue
                sim_tfidf = _cosine(s_vec, ce["vec"])
                if s_dense is not None and ce.get("dense_vec") is not None:
                    sim_dense = local_models.dense_cosine(s_dense, ce["dense_vec"])
                    sim = 0.65 * sim_dense + 0.35 * sim_tfidf
                    threshold = 0.58 if bool((s_channels & ce["channels"]) or (s_countries & ce["countries"]) or (s_comms & ce["commodities"])) else 0.70
                else:
                    sim = sim_tfidf
                    shared_context = bool(
                        (s_channels & ce["channels"])
                        or (s_countries & ce["countries"])
                        or (s_comms & ce["commodities"])
                    )
                    threshold = 0.28 if shared_context else 0.40
                if sim >= threshold and sim > best_sim:
                    best_sim = sim
                    best_entry = ce

            if best_entry is not None:
                best_entry["origins"].add(s_origin)
                best_entry["countries"].update(s_countries)
                best_entry["hubs"].update(s_hubs)
                best_entry["sectors"].update(s_sectors)
                best_entry["commodities"].update(s_comms)
                best_entry["channels"].update(s_channels)
                best_entry["directions"] = _merge_directions(best_entry["directions"], s_dirs)
                best_entry["source_count"] += 1
                best_entry["dirty"] = True

                conn.execute(
                    "UPDATE raw_signals SET event_cluster_id = ? WHERE id = ?",
                    (best_entry["id"], sig["id"]),
                )
                merged += 1
            else:
                ev_date = s_dt.strftime("%Y-%m-%d")
                slug = _make_slug(str(sig["title"]), ev_date, existing_slugs)
                origins = {s_origin}
                # Compute 14-day Headline Novelty Score (0-100) vs prior active clusters
                max_prior_sim = 0.0
                for prev_ce in cluster_entries:
                    sim_p = _cosine(s_vec, prev_ce["vec"])
                    if s_dense is not None and prev_ce.get("dense_vec") is not None:
                        sim_p = 0.65 * local_models.dense_cosine(s_dense, prev_ce["dense_vec"]) + 0.35 * sim_p
                    if sim_p > max_prior_sim:
                        max_prior_sim = sim_p
                nov_score = max(0, min(100, int(round((1.0 - max_prior_sim) * 100.0))))
                nov_tier = "FIRST_SHOCK" if nov_score > 70 else ("DEVELOPING" if nov_score >= 30 else "RECYCLED")

                cur = conn.execute(
                    """
                    INSERT INTO event_clusters (
                        slug, title, summary, event_date, market_impact_score, impact_tier,
                        impact_breakdown_json, convergent_origins_count, source_origins_json,
                        countries_json, hubs_json, sectors_json, commodities_json,
                        macro_channels_json, channel_direction_json, source_count,
                        novelty_score, novelty_tier, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 0, 'LOW', '{}', 1, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 'active', ?, ?)
                    """,
                    (
                        slug,
                        str(sig["title"]),
                        str(sig["summary"] or "")[:1200],
                        ev_date,
                        json.dumps(sorted(origins)),
                        json.dumps(sorted(s_countries)),
                        json.dumps(sorted(s_hubs)),
                        json.dumps(sorted(s_sectors)),
                        json.dumps(sorted(s_comms)),
                        json.dumps(sorted(s_channels)),
                        json.dumps(s_dirs),
                        nov_score,
                        nov_tier,
                        now_iso,
                        now_iso,
                    ),
                )
                new_cid = int(cur.lastrowid)
                conn.execute(
                    "UPDATE raw_signals SET event_cluster_id = ? WHERE id = ?",
                    (new_cid, sig["id"]),
                )
                cluster_entries.append({
                    "id": new_cid,
                    "title": str(sig["title"]),
                    "summary": str(sig["summary"] or "")[:1200],
                    "event_dt": s_dt,
                    "event_date": ev_date,
                    "vec": s_vec,
                    "dense_vec": s_dense,
                    "origins": origins,
                    "countries": set(s_countries),
                    "hubs": set(s_hubs),
                    "sectors": set(s_sectors),
                    "commodities": set(s_comms),
                    "channels": set(s_channels),
                    "directions": dict(s_dirs),
                    "source_count": 1,
                    "dirty": False,
                })
                created += 1

        # Persist updated metadata for merged clusters
        for ce in cluster_entries:
            if not ce["dirty"]:
                continue
            conn.execute(
                """
                UPDATE event_clusters
                SET convergent_origins_count = ?,
                    source_origins_json = ?,
                    countries_json = ?,
                    hubs_json = ?,
                    sectors_json = ?,
                    commodities_json = ?,
                    macro_channels_json = ?,
                    channel_direction_json = ?,
                    source_count = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    len(ce["origins"]),
                    json.dumps(sorted(ce["origins"])),
                    json.dumps(sorted(ce["countries"])),
                    json.dumps(sorted(ce["hubs"])),
                    json.dumps(sorted(ce["sectors"])),
                    json.dumps(sorted(ce["commodities"])),
                    json.dumps(sorted(ce["channels"])),
                    json.dumps(ce["directions"]),
                    int(ce["source_count"]),
                    now_iso,
                    int(ce["id"]),
                ),
            )
        conn.commit()
    finally:
        conn.close()

    return {"created": created, "merged": merged, "processed": len(unassigned)}
