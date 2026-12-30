"""
Causal Lab — In-Memory Hybrid Semantic Search, Live 5Y Historical Analogs & Cache Pre-Warmer.

Uses available high-RAM container capacity (96.9 GiB on ZeroGPU Spaces) while staying
strictly $0/month with zero external APIs:
- When `CAUSAL_LOCAL_MODELS_ENABLED=true` (non-testing), builds dense L2-normalized vectors
  using `BAAI/bge-m3` (falling back to `e5-small`) and keeps the index hot in RAM.
- Always pairs dense vectors with a fast financial-domain concept-expanded TF-IDF cosine
  index so semantic search works in <10 ms even in pure-Python / TESTING=1 mode.
- Strictly separates 5-year Historical Analogs from the live immutable T=0 Scorecard.
"""

import json
import math
import re
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import config as _cfg
import local_models
from db import get_db_connection, search_companies_fts, search_events_fts

# Domain concept synonyms so lexical+TF-IDF semantic search bridges paraphrases cleanly
# (e.g. "chip export curbs" <-> "semiconductor lithography licensing restrictions")
_CONCEPT_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("chip", "chips", "semiconductor", "semiconductors", "gpu", "gpus", "foundry", "wafer", "lithography", "asml", "tsmc", "silicon", "hbm", "dram", "ai"),
    ("export", "curb", "curbs", "restriction", "restrictions", "ban", "sanction", "sanctions", "entity", "licensing", "tariff", "tariffs", "duty", "duties", "trade"),
    ("oil", "crude", "brent", "opec", "refining", "refinery", "fuel", "jet", "petrol", "energy", "lng", "gas", "tanker", "hormuz"),
    ("shipping", "freight", "maritime", "container", "suez", "red", "sea", "port", "logistics", "vessel", "maersk", "supply", "chain"),
    ("rate", "rates", "yield", "yields", "fed", "fomc", "rbi", "ecb", "boj", "boe", "central", "bank", "inflation", "hawkish", "dovish", "liquidity"),
    ("rupee", "inr", "dollar", "usd", "yen", "jpy", "euro", "eur", "yuan", "cny", "fx", "currency", "currencies"),
    ("copper", "iron", "steel", "aluminum", "aluminium", "lithium", "uranium", "mining", "metal", "metals", "ore", "smelter"),
    ("defense", "defence", "missile", "aerospace", "fighter", "radar", "nato", "military", "weapons", "fighter"),
    ("pharma", "drug", "fda", "usfda", "clinical", "trial", "biotech", "medicine", "healthcare", "obesity", "glp"),
    ("cloud", "datacenter", "hyperscaler", "capex", "server", "software", "saas", "enterprise", "outsourcing"),
    ("auto", "ev", "electric", "vehicle", "battery", "batteries", "car", "cars", "hybrid", "automotive"),
    ("power", "grid", "nuclear", "turbine", "utility", "utilities", "electricity", "renewable", "solar", "transformer"),
    ("telecom", "5g", "spectrum", "tower", "fiber", "broadband", "carrier", "colocation"),
    ("chemical", "chemicals", "fertilizer", "fertilizers", "polymer", "adhesives", "industrial", "agrochemical"),
    ("retail", "consumer", "fmcg", "staples", "grocery", "apparel", "luxury", "ecommerce"),
    ("insider", "executive", "ceo", "cfo", "buyback", "order", "contract", "earnings", "guidance", "merger", "acquisition"),
)

_TOKEN_TO_CONCEPTS: Dict[str, List[str]] = {}
for _g_idx, _grp in enumerate(_CONCEPT_GROUPS):
    _cid = f"__c{_g_idx}"
    for _tok in _grp:
        _TOKEN_TO_CONCEPTS.setdefault(_tok, []).append(_cid)

_WORD_RE = re.compile(r"[a-z0-9]{2,}")

_MACRO_LABELS: Dict[str, str] = {
    "BRENT": "Brent Oil",
    "COPPER": "Copper",
    "GOLD": "Gold",
    "USD_INR": "USD/INR",
    "USD_JPY": "USD/JPY",
    "US10Y": "US 10Y Yield",
    "DXY": "US Dollar (DXY)",
    "VIX": "Fear Index (VIX)",
}

_CHANNEL_TO_MACRO: Dict[str, str] = {
    "brent_crude": "BRENT",
    "copper_metals": "COPPER",
    "gold": "GOLD",
    "usd_inr": "USD_INR",
    "usd_jpy": "USD_JPY",
    "us_10y_yield": "US10Y",
    "us_dollar_dxy": "DXY",
    "volatility_vix": "VIX",
}


def _tokenize_with_concepts(text: str) -> Counter:
    toks = _WORD_RE.findall(str(text or "").lower())
    counts: Counter = Counter()
    for t in toks:
        counts[t] += 1.0
        for cid in _TOKEN_TO_CONCEPTS.get(t, ()):
            counts[cid] += 0.65
    return counts


class _InMemorySemanticIndex:
    """Thread-safe hybrid TF-IDF + optional dense BGE-M3 in-memory index."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._db_key: str = ""
        self._signature: Tuple[int, int, str] = (0, 0, "")
        self._engine: str = "tfidf_concepts"
        self._build_ms: float = 0.0
        self._built_at: float = 0.0
        self._idf: Dict[str, float] = {}
        self._event_docs: List[Dict[str, Any]] = []
        self._company_docs: List[Dict[str, Any]] = []
        self._event_tfidf: List[Dict[str, float]] = []
        self._company_tfidf: List[Dict[str, float]] = []
        self._event_dense: Optional[List[List[float]]] = None
        self._company_dense: Optional[List[List[float]]] = None
        self._dense_building: bool = False

    def _compute_signature(self, db_path: str) -> Tuple[int, int, str]:
        conn = get_db_connection(db_path)
        try:
            ec = int(conn.execute("SELECT COUNT(*) FROM event_clusters WHERE status = 'active'").fetchone()[0])
            cc = int(conn.execute("SELECT COUNT(*) FROM companies WHERE active = 1").fetchone()[0])
            lu = str(conn.execute("SELECT COALESCE(MAX(updated_at), '') FROM event_clusters").fetchone()[0] or "")
            return (ec, cc, lu)
        finally:
            conn.close()

    def ensure_fresh(self, db_path: str = "", force: bool = False, include_dense: bool = False) -> Dict[str, Any]:
        resolved = db_path or _cfg.get_db_path()
        sig = self._compute_signature(resolved)
        with self._lock:
            if not force and self._db_key == resolved and self._signature == sig and (self._event_docs or self._company_docs):
                return self.stats()
        return self.rebuild(db_path=resolved, include_dense=include_dense)

    def _build_dense_bg(self, resolved: str, sig: Tuple[int, int, str], ev_texts: List[str], co_texts: List[str]) -> None:
        try:
            # Cap dense encode at 400 most recent/impactful events + all companies so CPU build stays snappy (~15-25s)
            ev_dense_sub = local_models.embed_texts(ev_texts[:400]) if ev_texts else None
            co_dense = local_models.embed_texts(co_texts) if co_texts else None
            if ev_dense_sub is None and co_dense is None:
                return
            ev_dense: Optional[List[Optional[List[float]]]] = None
            if ev_dense_sub is not None:
                ev_dense = list(ev_dense_sub) + [None] * max(0, len(ev_texts) - len(ev_dense_sub))
            with self._lock:
                if self._db_key == resolved and self._signature == sig:
                    self._event_dense = ev_dense  # type: ignore[assignment]
                    self._company_dense = co_dense
                    self._engine = f"hybrid_{local_models.model_ram_budget_report()['embed_model']}"
            # Immediately warm the cross-encoder reranker on Analyst Space so even the first search is fast
            if local_models.keep_nlp_warm_enabled() and local_models.get_space_role() == "analyst":
                try:
                    local_models.rerank_pairs("semiconductor export curbs", ["US tightens chip export licensing"])
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            with self._lock:
                self._dense_building = False

    def rebuild(self, db_path: str = "", include_dense: bool = True) -> Dict[str, Any]:
        t0 = time.monotonic()
        resolved = db_path or _cfg.get_db_path()
        sig = self._compute_signature(resolved)

        conn = get_db_connection(resolved)
        try:
            ev_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, slug, title, summary, event_date, market_impact_score,
                           impact_tier, hubs_json, sectors_json, commodities_json,
                           macro_channels_json, source_origins_json, source_count,
                           convergent_origins_count, novelty_score, novelty_tier,
                           channel_direction_json, impact_breakdown_json
                    FROM event_clusters
                    WHERE status = 'active'
                    ORDER BY event_date DESC, market_impact_score DESC
                    LIMIT 1500
                    """
                ).fetchall()
            ]
            co_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT c.id, c.ticker, c.name, c.hub, c.sector, c.sub_industry, c.aliases_json,
                           e.exposure_notes, e.upstream_suppliers_json, e.downstream_customers_json
                    FROM companies c
                    JOIN company_exposures e ON e.company_id = c.id
                    WHERE c.active = 1
                    ORDER BY c.id ASC
                    """
                ).fetchall()
            ]
        finally:
            conn.close()

        ev_texts: List[str] = []
        for r in ev_rows:
            ev_texts.append(
                f"{r['title']} {str(r.get('summary') or '')[:320]} "
                f"{r.get('sectors_json') or ''} {r.get('commodities_json') or ''} {r.get('macro_channels_json') or ''}"
            )
        co_texts: List[str] = []
        for r in co_rows:
            co_texts.append(
                f"{r['ticker']} {r['name']} {r['sector']} {r['sub_industry']} "
                f"{r.get('aliases_json') or ''} {r.get('exposure_notes') or ''} "
                f"{r.get('upstream_suppliers_json') or ''} {r.get('downstream_customers_json') or ''}"
            )

        # 1. Publish fast TF-IDF + concept vectors IMMEDIATELY (<15 ms) so live HTTP requests never block
        all_tfs = [_tokenize_with_concepts(t) for t in ev_texts] + [_tokenize_with_concepts(t) for t in co_texts]
        df: Counter = Counter()
        for tf in all_tfs:
            for tok in tf.keys():
                df[tok] += 1
        n_docs = max(1, len(all_tfs))
        idf = {tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}

        def _vec(tf: Counter) -> Dict[str, float]:
            raw = {tok: w * idf.get(tok, 1.0) for tok, w in tf.items()}
            norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
            return {tok: v / norm for tok, v in raw.items()}

        n_ev = len(ev_rows)
        ev_tfidf = [_vec(tf) for tf in all_tfs[:n_ev]]
        co_tfidf = [_vec(tf) for tf in all_tfs[n_ev:]]

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        start_dense = False
        with self._lock:
            self._db_key = resolved
            self._signature = sig
            self._engine = "tfidf_concepts"
            self._build_ms = elapsed_ms
            self._built_at = time.time()
            self._idf = idf
            self._event_docs = ev_rows
            self._company_docs = co_rows
            self._event_tfidf = ev_tfidf
            self._company_tfidf = co_tfidf
            self._event_dense = None
            self._company_dense = None
            # Keep Space 1 (collector) parent process 100% PyTorch/CUDA-free so ZeroGPU forks stay healthy
            if (
                include_dense
                and not self._dense_building
                and not _cfg.is_testing_mode()
                and local_models.local_models_enabled()
                and local_models.get_space_role() != "collector"
            ):
                self._dense_building = True
                start_dense = True

        # 2. Kick off dense BGE-M3 encoding strictly in a background daemon thread
        if start_dense:
            threading.Thread(
                target=self._build_dense_bg,
                args=(resolved, sig, ev_texts, co_texts),
                name="causal-dense-embed-bg",
                daemon=True,
            ).start()

        return self.stats()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "engine": self._engine,
                "events_indexed": len(self._event_docs),
                "companies_indexed": len(self._company_docs),
                "dense_active": bool(self._event_dense or self._company_dense),
                "dense_warming": self._dense_building,
                "build_ms": self._build_ms,
            }

    def _query_vec(self, query: str) -> Dict[str, float]:
        tf = _tokenize_with_concepts(query)
        raw = {tok: w * self._idf.get(tok, 1.5) for tok, w in tf.items()}
        norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
        return {tok: v / norm for tok, v in raw.items()}

    @staticmethod
    def _sparse_dot(a: Dict[str, float], b: Dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b[k] for k, v in a.items() if k in b)

    def search_semantic(
        self,
        query: str,
        *,
        limit: int = 12,
        db_path: str = "",
        min_score: float = 0.14,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        self.ensure_fresh(db_path=db_path)
        clean_q = " ".join(str(query or "").split()).strip()
        if not clean_q:
            return [], []

        q_dense: Optional[List[float]] = None
        with self._lock:
            has_dense = bool((self._event_dense or self._company_dense) and not self._dense_building)
        if has_dense and not _cfg.is_testing_mode() and local_models.local_models_enabled():
            try:
                vecs = local_models.embed_texts([clean_q])
                if vecs:
                    q_dense = vecs[0]
            except Exception:
                q_dense = None

        with self._lock:
            q_sparse = self._query_vec(clean_q)
            ev_scored: List[Tuple[float, Dict[str, Any]]] = []
            for idx, doc in enumerate(self._event_docs):
                s_lex = self._sparse_dot(q_sparse, self._event_tfidf[idx])
                ev_dvec = self._event_dense[idx] if (self._event_dense and idx < len(self._event_dense)) else None
                s_den = local_models.dense_cosine(q_dense, ev_dvec) if (q_dense and ev_dvec) else 0.0
                score = (0.65 * s_den + 0.35 * s_lex) if (q_dense and ev_dvec) else s_lex
                if score >= min_score:
                    ev_scored.append((round(score, 4), doc))

            co_scored: List[Tuple[float, Dict[str, Any]]] = []
            for idx, doc in enumerate(self._company_docs):
                s_lex = self._sparse_dot(q_sparse, self._company_tfidf[idx])
                co_dvec = self._company_dense[idx] if (self._company_dense and idx < len(self._company_dense)) else None
                s_den = local_models.dense_cosine(q_dense, co_dvec) if (q_dense and co_dvec) else 0.0
                score = (0.65 * s_den + 0.35 * s_lex) if (q_dense and co_dvec) else s_lex
                if score >= min_score:
                    co_scored.append((round(score, 4), doc))

        ev_scored.sort(key=lambda x: (-x[0], -int(x[1].get("market_impact_score") or 0)))
        co_scored.sort(key=lambda x: -x[0])

        ev_out = []
        for sc, d in ev_scored[:limit]:
            row = dict(d)
            row["similarity_score"] = sc
            row["match_type"] = "semantic"
            ev_out.append(row)

        co_out = []
        for sc, d in co_scored[:limit]:
            co_out.append({
                "id": d["id"],
                "ticker": d["ticker"],
                "name": d["name"],
                "hub": d["hub"],
                "sector": d["sector"],
                "sub_industry": d["sub_industry"],
                "similarity_score": sc,
                "match_type": "semantic",
            })
        return ev_out, co_out


_GLOBAL_INDEX = _InMemorySemanticIndex()


def get_index_stats(db_path: str = "") -> Dict[str, Any]:
    try:
        return _GLOBAL_INDEX.ensure_fresh(db_path=db_path, include_dense=False)
    except Exception:
        return {"engine": "unavailable", "events_indexed": 0, "companies_indexed": 0, "dense_active": False, "dense_warming": False, "build_ms": 0.0}


def rebuild_semantic_index(db_path: str = "") -> Dict[str, Any]:
    return _GLOBAL_INDEX.rebuild(db_path=db_path)


def hybrid_search(
    query: str,
    *,
    limit: int = 12,
    db_path: str = "",
) -> Dict[str, Any]:
    """
    Merges exact FTS5 results first, then appends related semantic vector hits
    (marked `match_type="semantic"`) so non-exact queries still find relevant news & stocks.
    """
    resolved = db_path or _cfg.get_db_path()
    exact_events = search_events_fts(query, limit=limit, db_path=resolved)
    exact_companies = search_companies_fts(query, limit=limit, db_path=resolved)

    sem_events, sem_companies = _GLOBAL_INDEX.search_semantic(query, limit=limit, db_path=resolved)

    merged_events: List[Dict[str, Any]] = []
    seen_ev = set()
    for ev in exact_events:
        eid = ev.get("id")
        if eid in seen_ev:
            continue
        seen_ev.add(eid)
        row = dict(ev)
        row["match_type"] = "exact"
        merged_events.append(row)
    for ev in sem_events:
        if len(merged_events) >= limit:
            break
        eid = ev.get("id")
        if eid in seen_ev:
            continue
        seen_ev.add(eid)
        merged_events.append(ev)

    # Cross-encoder rerank top merged events when warm BGE-Reranker is loaded (skipped on Collector parent & TESTING=1)
    if (
        len(merged_events) >= 3
        and not _cfg.is_testing_mode()
        and local_models.local_models_enabled()
        and local_models.get_space_role() != "collector"
    ):
        try:
            top_k = merged_events[: min(16, len(merged_events))]
            cand_texts = [f"{e.get('title', '')}. {str(e.get('summary') or '')[:180]}" for e in top_k]
            rr_scores = local_models.rerank_pairs(query, cand_texts)
            if len(rr_scores) == len(top_k):
                ranked = sorted(
                    zip(rr_scores, top_k),
                    key=lambda pair: (
                        1 if pair[1].get("match_type") == "exact" else 0,
                        pair[0],
                    ),
                    reverse=True,
                )
                merged_events = [item for _sc, item in ranked] + merged_events[len(top_k):]
        except Exception:
            pass

    merged_cos: List[Dict[str, Any]] = []
    seen_tk = set()
    for co in exact_companies:
        tk = str(co.get("ticker") or "")
        if tk in seen_tk:
            continue
        seen_tk.add(tk)
        row = dict(co)
        row["match_type"] = "exact"
        merged_cos.append(row)
    for co in sem_companies:
        if len(merged_cos) >= limit:
            break
        tk = str(co.get("ticker") or "")
        if tk in seen_tk:
            continue
        seen_tk.add(tk)
        merged_cos.append(co)

    return {
        "query": query,
        "events": merged_events,
        "companies": merged_cos,
        "semantic": _GLOBAL_INDEX.stats(),
    }


def get_company_historical_analogs(
    company_id: int,
    *,
    limit: int = 5,
    db_path: str = "",
) -> List[Dict[str, Any]]:
    """
    Returns verified 5-year deterministic macro-shock base rates for a company.
    Strictly labeled as historical context (never mixed into live forward scorecard).
    """
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT macro_series_key, trigger_direction, n_events,
                   avg_alpha_1d, avg_alpha_5d, avg_alpha_20d, avg_alpha_60d,
                   hit_rate_5d_pct, hit_rate_20d_pct, lookback_years
            FROM historical_analog_base_rates
            WHERE company_id = ? AND n_events >= 3
            ORDER BY ABS(COALESCE(avg_alpha_5d, 0)) DESC, n_events DESC
            LIMIT ?
            """,
            (int(company_id), int(limit)),
        ).fetchall()
    finally:
        conn.close()

    out: List[Dict[str, Any]] = []
    for r in rows:
        skey = str(r["macro_series_key"] or "")
        tdir = str(r["trigger_direction"] or "UP").upper()
        lbl = _MACRO_LABELS.get(skey, skey.replace("_", " ").title())
        verb = "jumped" if tdir == "UP" else "dropped"
        a5 = r["avg_alpha_5d"]
        a20 = r["avg_alpha_20d"]
        out.append({
            "macro_series_key": skey,
            "macro_label": lbl,
            "trigger_direction": tdir,
            "trigger_text": f"When {lbl} {verb} sharply",
            "n_events": int(r["n_events"]),
            "avg_alpha_1d": r["avg_alpha_1d"],
            "avg_alpha_5d": a5,
            "avg_alpha_20d": a20,
            "avg_alpha_60d": r["avg_alpha_60d"],
            "hit_rate_5d_pct": r["hit_rate_5d_pct"],
            "hit_rate_20d_pct": r["hit_rate_20d_pct"],
            "lookback_years": int(r["lookback_years"] or 5),
            "tone": "up" if (a5 is not None and float(a5) > 0) else ("down" if (a5 is not None and float(a5) < 0) else "neutral"),
        })
    return out


def get_event_historical_context(
    channels: Sequence[str],
    channel_dirs: Dict[str, str],
    company_ids: Sequence[int],
    *,
    db_path: str = "",
) -> Optional[Dict[str, Any]]:
    """
    Finds the strongest verified 5-year macro shock base rate matching an active event's
    primary macro channel and linked companies.
    """
    if not channels or not company_ids:
        return None
    target_pairs: List[Tuple[str, str]] = []
    for ch in channels:
        mkey = _CHANNEL_TO_MACRO.get(str(ch or "").lower())
        if mkey:
            d = str(channel_dirs.get(ch, "UP") or "UP").upper()
            if d not in ("UP", "DOWN"):
                d = "UP"
            target_pairs.append((mkey, d))
    if not target_pairs:
        return None

    placeholders = ",".join("?" for _ in company_ids[:8])
    conn = get_db_connection(db_path)
    try:
        for mkey, d in target_pairs:
            row = conn.execute(
                f"""
                SELECT ticker, macro_series_key, trigger_direction, n_events,
                       avg_alpha_5d, avg_alpha_20d, hit_rate_5d_pct, lookback_years
                FROM historical_analog_base_rates
                WHERE macro_series_key = ? AND trigger_direction = ?
                  AND company_id IN ({placeholders}) AND n_events >= 3
                ORDER BY ABS(COALESCE(avg_alpha_5d, 0)) DESC, n_events DESC
                LIMIT 1
                """,
                [mkey, d, *[int(x) for x in company_ids[:8]]],
            ).fetchone()
            if row and row["avg_alpha_5d"] is not None:
                lbl = _MACRO_LABELS.get(mkey, mkey)
                verb = "jumped" if d == "UP" else "dropped"
                a5 = float(row["avg_alpha_5d"])
                return {
                    "ticker": str(row["ticker"]),
                    "macro_label": lbl,
                    "n_events": int(row["n_events"]),
                    "avg_alpha_5d": round(a5, 2),
                    "avg_alpha_20d": row["avg_alpha_20d"],
                    "summary": (
                        f"5Y context: when {lbl} {verb} sharply (N={int(row['n_events'])}), "
                        f"{row['ticker']} averaged {a5:+.1f}% vs. its index over 1 week."
                    ),
                }
    finally:
        conn.close()
    return None


def prewarm_analytics_cache(*, db_path: str = "", async_bg: bool = False) -> Dict[str, Any]:
    """
    Pre-warms the in-memory semantic index and heavy analytics caches
    (sectors scoreboard, heat grid, sector replay, source leaderboard) so first
    requests after startup or sync return in <50 ms.
    """
    def _run() -> Dict[str, Any]:
        t0 = time.monotonic()
        idx_stats = rebuild_semantic_index(db_path=db_path)
        warmed: List[str] = ["semantic_index"]
        try:
            from analytics_compare import (
                build_market_heatmap,
                build_sector_country_scoreboard,
                build_sector_replay_frames,
                build_source_leaderboard,
                get_company_sparklines,
            )
            from quant_engine import build_quant_lab_overview
            from security import mem_cached

            mem_cached("sectors_board", 120.0, lambda: build_sector_country_scoreboard(db_path=db_path))
            warmed.append("sectors_board")
            mem_cached("sources_board", 120.0, lambda: build_source_leaderboard(db_path=db_path))
            warmed.append("sources_board")
            mem_cached("heatmap:1m:price", 120.0, lambda: build_market_heatmap(timeframe="1m", lens="price", db_path=db_path))
            warmed.append("heatmap:1m:price")
            mem_cached("sector_replay:1", 300.0, lambda: build_sector_replay_frames(years=1, db_path=db_path))
            warmed.append("sector_replay:1")
            mem_cached("company_sparks_20", 120.0, lambda: get_company_sparklines(points=20, db_path=db_path))
            warmed.append("company_sparks_20")
            mem_cached("quant_lab_overview", 120.0, lambda: build_quant_lab_overview(db_path=db_path))
            warmed.append("quant_lab_overview")

            # Warm always-on CPU NLP models in background (zero GPU quota) on high-RAM Spaces
            if local_models.keep_nlp_warm_enabled():
                role = local_models.get_space_role()
                if role == "collector":
                    local_models.analyze_financial_tone("Quarterly revenue beats expectations amid strong demand.")
                    warmed.append("finbert_warm")
                elif role == "analyst":
                    local_models.rerank_pairs("semiconductor export curbs", ["US tightens chip export licensing"])
                    warmed.append("bge_reranker_warm")
        except Exception:
            pass
        return {
            "warmed": warmed,
            "semantic_index": idx_stats,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    if async_bg:
        t = threading.Thread(target=_run, name="causal-prewarm-cache", daemon=True)
        t.start()
        return {"status": "started_background"}
    return _run()
