"""
Causal Lab — Unified Tier A++ Harvester (Meridian + ExtrovertNerd + 29 Verified RSS + Macro Shocks).

Performs URL canonicalization, HTML sanitization, noise filtering, fuzzy wire deduplication,
and deterministic tagging of countries, 5 trading hubs, sectors, commodities, and directional
14-channel macro vectors.
"""

import difflib
import hashlib
import json
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import feedparser
import requests
from bs4 import BeautifulSoup

import config as _cfg
from connectors.macro_feeds import detect_macro_shocks
from connectors.upstream_feeds import fetch_extrovertnerd_signals, fetch_meridian_signals
from db import get_db_connection, init_db, safe_http_request, sanitize_http_url, utc_now_iso

_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "source", "at_medium", "at_campaign",
}

_NOISE_TITLE_RE = re.compile(
    r"\b("
    r"horoscope|celebrity|bollywood|box\s+office|cricket\s+score|football\s+match|"
    r"weather\s+forecast|obituary|travel\s+advice|weekly\s+calendar|media\s+advisory|"
    r"commemorative\s+coin|call\s+for\s+papers|wordle|crossword|recipe|best\s+deals|"
    r"amazon\s+prime\s+day\s+deals|black\s+friday\s+deals|gift\s+guide|streaming\s+guide|"
    r"enforcement\s+action\s+with\s+former\s+employee|prohibition\s+order|"
    r"treasury\s+bills\s+auction|underwriting\s+auction|variable\s+rate\s+repo"
    r")\b",
    re.IGNORECASE,
)


def is_noise_title(title: str) -> bool:
    return bool(_NOISE_TITLE_RE.search(str(title or "")))


def canonicalize_url(raw_url: str) -> str:
    clean = sanitize_http_url(raw_url)
    if not clean:
        return ""
    parsed = urllib.parse.urlsplit(clean)
    qs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    filtered_qs = [(k, v) for k, v in qs if k.lower() not in _TRACKING_PARAMS]
    path = parsed.path.rstrip("/") or "/"
    return urllib.parse.urlunsplit((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        path,
        urllib.parse.urlencode(filtered_qs, doseq=True),
        parsed.fragment if parsed.fragment.startswith("shock-") else "",
    ))


def signal_id_for_url(canonical_url: str) -> str:
    return hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()[:24]


def normalize_title(title: str) -> str:
    s = " ".join(str(title or "").split()).strip()
    s = re.sub(r"\s+[-|—–]\s+[A-Za-z0-9 .&]{2,35}$", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return " ".join(s.split())


def clean_html_text(raw_html: str, max_chars: int = 1600) -> str:
    if not raw_html or not isinstance(raw_html, str):
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "iframe", "noscript", "form", "svg"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ").split()).strip()
    if len(text) > max_chars:
        cut = text[:max_chars]
        text = re.sub(r"\s+\S*$", "", cut).strip() or cut
    return text


def parse_published_iso(raw_val: Any) -> str:
    if not raw_val:
        return utc_now_iso()
    s = str(raw_val).strip()
    m = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", s)
    if m:
        return f"{m.group(1)}+00:00"
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return f"{s}T12:00:00+00:00"
    try:
        dt = parsedate_to_datetime(s)
        if dt:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        pass
    return utc_now_iso()


def _kw_match(hay: str, kw: str) -> bool:
    k = kw.lower()
    if " " in k or "-" in k or "/" in k or "$" in k:
        return k in hay
    return bool(re.search(rf"\b{re.escape(k)}\b", hay))


def tag_countries_and_hubs(
    title: str,
    summary: str = "",
    *,
    default_hub: str = "GLOBAL",
    upstream_tags: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Deterministically tags ISO3 countries and maps them into the 5 major trading hubs."""
    hay = f" {title or ''} {summary or ''} ".lower()
    countries: Set[str] = set()
    hubs: Set[str] = set()

    for tag in (upstream_tags or []):
        t_up = str(tag).strip().upper()
        if t_up in _cfg.COUNTRY_REGISTRY:
            countries.add(t_up)
            h = str(_cfg.COUNTRY_REGISTRY[t_up]["hub"])
            if h in _cfg.TRADING_HUBS:
                hubs.add(h)
        elif t_up in _cfg.TRADING_HUBS:
            hubs.add(t_up)

    for iso3, meta in _cfg.COUNTRY_REGISTRY.items():
        for alias in meta["aliases"]:
            if _kw_match(hay, str(alias)):
                countries.add(iso3)
                h = str(meta["hub"])
                if h in _cfg.TRADING_HUBS:
                    hubs.add(h)
                break

    if not hubs and default_hub in _cfg.TRADING_HUBS:
        hubs.add(default_hub)

    return sorted(countries), sorted(hubs)


def tag_sectors(title: str, summary: str = "") -> List[str]:
    hay = f" {title or ''} {summary or ''} ".lower()
    matched: List[str] = []
    for sec, kws in _cfg.SECTOR_REGISTRY.items():
        if any(_kw_match(hay, kw) for kw in kws):
            matched.append(sec)
    return matched


def tag_commodities(title: str, summary: str = "") -> List[str]:
    hay = f" {title or ''} {summary or ''} ".lower()
    matched: List[str] = []
    for comm, kws in _cfg.COMMODITY_REGISTRY.items():
        if any(_kw_match(hay, kw) for kw in kws):
            matched.append(comm)
    return matched


def tag_macro_channels(
    title: str,
    summary: str = "",
    *,
    forced_channel: str = "",
    forced_direction: str = "",
) -> Tuple[List[str], Dict[str, str]]:
    """
    Tags canonical 14 macro/industry channels AND infers directional signal (UP / DOWN / NEUTRAL)
    so Part C can multiply channel direction against each company's signed Exposure Card.
    """
    hay = f" {title or ''} {title or ''} {summary or ''} ".lower()
    channels: List[str] = []
    directions: Dict[str, str] = {}

    for ch_key, meta in _cfg.MACRO_CHANNELS.items():
        kws = meta["keywords"]
        if any(_kw_match(hay, str(kw)) for kw in kws):
            channels.append(ch_key)
            up_hits = sum(1 for c in meta["up_cues"] if str(c).lower() in hay)
            dn_hits = sum(1 for c in meta["down_cues"] if str(c).lower() in hay)
            if up_hits > dn_hits:
                directions[ch_key] = "UP"
            elif dn_hits > up_hits:
                directions[ch_key] = "DOWN"
            else:
                directions[ch_key] = "NEUTRAL"

    if forced_channel and forced_channel in _cfg.MACRO_CHANNELS:
        if forced_channel not in channels:
            channels.append(forced_channel)
        if forced_direction in ("UP", "DOWN", "NEUTRAL"):
            directions[forced_channel] = forced_direction

    return sorted(set(channels)), directions


def _fetch_single_rss(feed_cfg: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], str]:
    name = str(feed_cfg["name"])
    url = str(feed_cfg["url"])
    try:
        resp = safe_http_request(
            requests.get,
            url,
            headers=_cfg.HTTP_HEADERS,
            timeout=10,
            max_bytes=5 * 1024 * 1024,
        )
        if not resp or int(getattr(resp, "status_code", 0)) != 200:
            return name, [], f"http_{getattr(resp, 'status_code', 0)}"
        parsed = feedparser.parse(resp.content)
        out: List[Dict[str, Any]] = []
        for entry in (parsed.entries or [])[:25]:
            link = sanitize_http_url(entry.get("link") or entry.get("id"))
            title = clean_html_text(str(entry.get("title") or ""), max_chars=320)
            if not link or not title or is_noise_title(title):
                continue
            raw_sum = str(entry.get("summary") or entry.get("description") or "")
            summary = clean_html_text(raw_sum, max_chars=1200)
            pub_raw = entry.get("published") or entry.get("updated") or entry.get("created") or ""
            out.append({
                "source_origin": str(feed_cfg.get("origin") or "rss_market"),
                "source_name": name,
                "source_tier": int(feed_cfg.get("tier") or 2),
                "upstream_section": str(feed_cfg.get("hub") or "GLOBAL"),
                "url": link,
                "external_url": link,
                "title": title,
                "summary": summary,
                "published_at": parse_published_iso(pub_raw),
                "default_hub": str(feed_cfg.get("hub") or "GLOBAL"),
                "upstream_tags": [],
            })
        return name, out, ""
    except Exception as exc:
        return name, [], str(exc)[:100]


def ingest_signal_records(records: Sequence[Dict[str, Any]], *, db_path: str = "") -> Dict[str, int]:
    """
    Deduplicates (canonical URL + fuzzy wire title within 48h from same source_origin)
    and inserts verified signals into `raw_signals`.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    cutoff_iso = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
    conn = get_db_connection(db_path)
    inserted = 0
    skipped_dup = 0
    skipped_noise = 0

    try:
        recent_rows = conn.execute(
            "SELECT url, source_origin, title_norm FROM raw_signals WHERE first_seen_at >= ?",
            (cutoff_iso,),
        ).fetchall()
        seen_urls: Set[str] = {str(r["url"]) for r in recent_rows}
        recent_norms_by_origin: Dict[str, List[str]] = {}
        for r in recent_rows:
            recent_norms_by_origin.setdefault(str(r["source_origin"]), []).append(str(r["title_norm"]))

        for rec in records:
            title = " ".join(str(rec.get("title") or "").split()).strip()
            if not title or is_noise_title(title):
                skipped_noise += 1
                continue

            canon_url = canonicalize_url(str(rec.get("url") or ""))
            if not canon_url:
                skipped_noise += 1
                continue

            if canon_url in seen_urls:
                skipped_dup += 1
                continue

            # Also check exact URL in DB beyond 48h window
            if conn.execute("SELECT 1 FROM raw_signals WHERE url = ? LIMIT 1", (canon_url,)).fetchone():
                seen_urls.add(canon_url)
                skipped_dup += 1
                continue

            t_norm = normalize_title(title)
            origin = str(rec.get("source_origin") or "rss_market")
            is_fuzzy_dup = False
            for prev_norm in recent_norms_by_origin.get(origin, [])[-250:]:
                if prev_norm == t_norm or (
                    len(t_norm) >= 24
                    and len(prev_norm) >= 24
                    and difflib.SequenceMatcher(None, t_norm, prev_norm).ratio() >= 0.88
                ):
                    is_fuzzy_dup = True
                    break
            if is_fuzzy_dup:
                skipped_dup += 1
                continue

            summary = " ".join(str(rec.get("summary") or "").split()).strip()[:1600]
            default_hub = str(rec.get("forced_hub") or rec.get("default_hub") or "GLOBAL")
            countries, hubs = tag_countries_and_hubs(
                title,
                summary,
                default_hub=default_hub,
                upstream_tags=rec.get("upstream_tags") or [],
            )
            sectors = tag_sectors(title, summary)
            commodities = tag_commodities(title, summary)
            channels, ch_dirs = tag_macro_channels(
                title,
                summary,
                forced_channel=str(rec.get("forced_channel") or ""),
                forced_direction=str(rec.get("forced_direction") or ""),
            )

            sig_id = signal_id_for_url(canon_url)
            content_hash = hashlib.sha256(f"{t_norm}|{summary[:200]}".encode("utf-8")).hexdigest()[:24]
            pub_iso = parse_published_iso(rec.get("published_at"))

            conn.execute(
                """
                INSERT OR IGNORE INTO raw_signals (
                    id, source_origin, source_name, source_tier, upstream_section,
                    url, external_url, title, summary, published_at, first_seen_at,
                    title_norm, content_hash, countries_json, hubs_json, sectors_json,
                    commodities_json, macro_channels_json, channel_direction_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sig_id,
                    origin,
                    str(rec.get("source_name") or "Wire"),
                    int(rec.get("source_tier") or 2),
                    str(rec.get("upstream_section") or ""),
                    canon_url,
                    sanitize_http_url(rec.get("external_url") or canon_url) or canon_url,
                    title,
                    summary,
                    pub_iso,
                    now_iso,
                    t_norm,
                    content_hash,
                    json.dumps(countries),
                    json.dumps(hubs),
                    json.dumps(sectors),
                    json.dumps(commodities),
                    json.dumps(channels),
                    json.dumps(ch_dirs),
                ),
            )
            seen_urls.add(canon_url)
            recent_norms_by_origin.setdefault(origin, []).append(t_norm)
            inserted += 1

        conn.commit()
    finally:
        conn.close()

    return {"inserted": inserted, "skipped_dup": skipped_dup, "skipped_noise": skipped_noise}


def harvest_all_sources(*, db_path: str = "", include_rss: bool = True) -> Dict[str, Any]:
    """Harvests read-only Meridian + ExtrovertNerd + 29 verified RSS feeds + Macro Shocks."""
    all_records: List[Dict[str, Any]] = []
    source_counts: Dict[str, int] = {}
    feed_errors: List[str] = []

    meridian_recs = fetch_meridian_signals(db_path=db_path)
    source_counts["meridian"] = len(meridian_recs)
    all_records.extend(meridian_recs)

    en_recs = fetch_extrovertnerd_signals(db_path=db_path)
    source_counts["extrovertnerd"] = len(en_recs)
    all_records.extend(en_recs)

    shock_recs = detect_macro_shocks(db_path=db_path, z_threshold=2.0)
    source_counts["macro_shock"] = len(shock_recs)
    all_records.extend(shock_recs)

    rss_total = 0
    if include_rss:
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(_fetch_single_rss, f) for f in _cfg.RSS_FEEDS]
            for fut in as_completed(futs):
                fname, items, err = fut.result()
                if err:
                    feed_errors.append(f"{fname}:{err}")
                else:
                    rss_total += len(items)
                    all_records.extend(items)
    source_counts["rss_verified"] = rss_total

    ingest_stats = ingest_signal_records(all_records, db_path=db_path)
    return {
        "fetched": source_counts,
        "ingest": ingest_stats,
        "feed_errors": feed_errors,
    }
