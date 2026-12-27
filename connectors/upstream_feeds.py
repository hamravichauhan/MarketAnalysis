"""
Causal Lab — Read-Only Upstream Project Feed Adapters.

STRICTLY READ-ONLY consumers of:
1. Meridian (Geopolitical Intelligence):
   - https://meridian-geo.ravichauhanbhai26.workers.dev/feed.json
   - /rss.xml, /daily.xml (with custom User-Agent + Accept-Language)
   - Optional read-only HF Dataset snapshot (Ravi486chauhan/meridian-vault) via HF_TOKEN
2. ExtrovertNerd (6-Section Tech/Business News):
   - https://ravi486chauhan-new-gen-data.hf.space/feed.json
   - /api/v1/public/feed?sector={ai,security,business,cloud,space,hardware}&limit=30
"""

from typing import Any, Dict, List, Optional

import feedparser

import config as _cfg
from connectors import fetch_json_cached, fetch_text_cached
from db import sanitize_http_url, utc_now_iso


def parse_meridian_json_feed(payload: Any) -> List[Dict[str, Any]]:
    """Normalizes Meridian JSON Feed 1.1 payload into Causal Lab signal dicts."""
    if not isinstance(payload, dict):
        return []
    items = payload.get("items") or []
    out: List[Dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        url = sanitize_http_url(it.get("url") or it.get("id"))
        title = " ".join(str(it.get("title") or "").split()).strip()
        if not url or not title:
            continue
        tags = [str(t).strip() for t in (it.get("tags") or []) if str(t).strip()]
        section = tags[0] if tags else "geopolitics"
        out.append({
            "source_origin": "meridian",
            "source_name": "Meridian GEO",
            "source_tier": 1,
            "upstream_section": section,
            "url": url,
            "external_url": url,
            "title": title,
            "summary": " ".join(str(it.get("summary") or "").split()).strip()[:1600],
            "published_at": str(it.get("date_published") or utc_now_iso()),
            "upstream_tags": tags,
        })
    return out


def parse_meridian_xml_feed(xml_text: str, *, section_label: str = "rss") -> List[Dict[str, Any]]:
    """Normalizes Meridian /rss.xml or /daily.xml into Causal Lab signal dicts."""
    if not xml_text:
        return []
    parsed = feedparser.parse(xml_text)
    out: List[Dict[str, Any]] = []
    for entry in (parsed.entries or [])[:40]:
        url = sanitize_http_url(entry.get("link") or entry.get("id"))
        title = " ".join(str(entry.get("title") or "").split()).strip()
        if not url or not title:
            continue
        summary = " ".join(str(entry.get("summary") or entry.get("description") or "").split()).strip()[:1600]
        pub = str(entry.get("published") or entry.get("updated") or utc_now_iso())
        tags = [str(t.get("term") or "").strip() for t in (entry.get("tags") or []) if isinstance(t, dict) and t.get("term")]
        out.append({
            "source_origin": "meridian",
            "source_name": "Meridian GEO",
            "source_tier": 1,
            "upstream_section": section_label,
            "url": url,
            "external_url": url,
            "title": title,
            "summary": summary,
            "published_at": pub,
            "upstream_tags": tags,
        })
    return out


def fetch_meridian_signals(*, db_path: str = "", ttl_minutes: int = 15) -> List[Dict[str, Any]]:
    """Fetches read-only geopolitical signals from Meridian public endpoints."""
    base = _cfg.MERIDIAN_BASE_URL
    collected: Dict[str, Dict[str, Any]] = {}

    json_payload = fetch_json_cached(
        "meridian_json",
        f"{base}/feed.json",
        ttl_minutes=ttl_minutes,
        timeout=12,
        db_path=db_path,
    )
    for row in parse_meridian_json_feed(json_payload):
        collected[row["url"]] = row

    for ep, label in (("/daily.xml", "daily"), ("/rss.xml", "rss")):
        xml_txt = fetch_text_cached(
            f"meridian_{label}",
            f"{base}{ep}",
            ttl_minutes=ttl_minutes,
            timeout=12,
            db_path=db_path,
        )
        for row in parse_meridian_xml_feed(xml_txt or "", section_label=label):
            if row["url"] not in collected:
                collected[row["url"]] = row

    return list(collected.values())


def parse_extrovertnerd_json_feed(payload: Any) -> List[Dict[str, Any]]:
    """Normalizes ExtrovertNerd /feed.json payload into Causal Lab signal dicts."""
    if not isinstance(payload, dict):
        return []
    items = payload.get("items") or []
    out: List[Dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        url = sanitize_http_url(it.get("url") or it.get("external_url"))
        ext_url = sanitize_http_url(it.get("external_url") or "")
        title = " ".join(str(it.get("title") or "").split()).strip()
        if not url or not title:
            continue
        tags = [str(t).strip() for t in (it.get("tags") or []) if str(t).strip()]
        out.append({
            "source_origin": "extrovertnerd",
            "source_name": "ExtrovertNerd",
            "source_tier": 2,
            "upstream_section": tags[0] if tags else "all",
            "url": url,
            "external_url": ext_url or url,
            "title": title,
            "summary": " ".join(str(it.get("summary") or "").split()).strip()[:1600],
            "published_at": str(it.get("date_published") or utc_now_iso()),
            "upstream_tags": tags,
        })
    return out


def parse_extrovertnerd_sector_feed(payload: Any, sector: str) -> List[Dict[str, Any]]:
    """Normalizes ExtrovertNerd /api/v1/public/feed?sector=... payload."""
    if not isinstance(payload, dict):
        return []
    base = _cfg.EXTROVERTNERD_BASE_URL
    stories = payload.get("stories") or []
    out: List[Dict[str, Any]] = []
    for s in stories:
        if not isinstance(s, dict):
            continue
        sid = str(s.get("id") or "").strip()
        ext_url = sanitize_http_url(s.get("link") or "")
        story_url = sanitize_http_url(f"{base}/story/{sid}") if sid else ext_url
        if not story_url:
            continue
        title = " ".join(str(s.get("title") or "").split()).strip()
        if not title:
            continue
        why = str(s.get("why_it_matters") or "").strip()
        raw_sum = str(s.get("summary") or "").strip()
        summary = " ".join(f"{why} {raw_sum}".split()).strip()[:1600]
        cat = str(s.get("category") or sector).strip()
        src = str(s.get("source") or "ExtrovertNerd").strip()
        out.append({
            "source_origin": "extrovertnerd",
            "source_name": f"ExtrovertNerd ({src})" if src and src != "ExtrovertNerd" else "ExtrovertNerd",
            "source_tier": 2,
            "upstream_section": sector,
            "url": story_url,
            "external_url": ext_url or story_url,
            "title": title,
            "summary": summary,
            "published_at": str(s.get("harvested_at") or s.get("published_at") or utc_now_iso()),
            "upstream_tags": [sector, cat] if cat else [sector],
        })
    return out


def fetch_extrovertnerd_signals(
    *,
    db_path: str = "",
    ttl_minutes: int = 15,
    per_sector_limit: int = 25,
) -> List[Dict[str, Any]]:
    """Fetches read-only signals across all 6 ExtrovertNerd sections + main /feed.json."""
    base = _cfg.EXTROVERTNERD_BASE_URL
    collected: Dict[str, Dict[str, Any]] = {}

    main_json = fetch_json_cached(
        "en_feed_json",
        f"{base}/feed.json",
        ttl_minutes=ttl_minutes,
        timeout=12,
        db_path=db_path,
    )
    for row in parse_extrovertnerd_json_feed(main_json):
        collected[row["url"]] = row

    for sec in _cfg.EXTROVERTNERD_SECTORS:
        sec_url = f"{base}/api/v1/public/feed?sector={sec}&limit={max(1, min(int(per_sector_limit), 30))}"
        sec_json = fetch_json_cached(
            f"en_sec_{sec}",
            sec_url,
            ttl_minutes=ttl_minutes,
            timeout=12,
            db_path=db_path,
        )
        for row in parse_extrovertnerd_sector_feed(sec_json, sector=sec):
            if row["url"] not in collected:
                collected[row["url"]] = row

    return list(collected.values())
