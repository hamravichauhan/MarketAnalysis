"""
Causal Lab — Phase 3 (Tier C) Live-Verified Corporate Press & Supply-Chain Wire Harvester.

All 7 feeds live-verified 200 OK:
- PR Newswire All RSS
- BusinessWire Tech RSS
- SEC 8-K Live Current Atom
- The Loadstar (Global Maritime & Air Freight)
- SemiWiki (Semiconductor Supply Chain)
- Defense News
- Supply Chain Dive
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import feedparser
import requests

import config as _cfg
from db import safe_http_request, sanitize_http_url
from harvester import clean_html_text, ingest_signal_records, is_noise_title, parse_published_iso

TIER_C_WIRES: List[Dict[str, object]] = [
    {"name": "PR Newswire", "url": "https://www.prnewswire.com/rss/news-releases-list.rss", "tier": 2, "hub": "US"},
    {"name": "BusinessWire Tech", "url": "https://feed.businesswire.com/rss/home/?rss=G1QFDERJXkJeGVtSWg==", "tier": 2, "hub": "US"},
    {"name": "SEC 8-K Live Wire", "url": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&owner=include&count=20&output=atom", "tier": 1, "hub": "US"},
    {"name": "The Loadstar Freight", "url": "https://theloadstar.com/feed/", "tier": 2, "hub": "GLOBAL"},
    {"name": "SemiWiki Supply Chain", "url": "https://semiwiki.com/feed/", "tier": 2, "hub": "JAPAN_TW_KR"},
    {"name": "Defense News", "url": "https://www.defensenews.com/arc/outboundfeeds/rss/?outputType=xml", "tier": 2, "hub": "US"},
    {"name": "Supply Chain Dive", "url": "https://www.supplychaindive.com/feeds/news/", "tier": 2, "hub": "US"},
]


def _fetch_wire(wire_cfg: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], str]:
    name = str(wire_cfg["name"])
    url = str(wire_cfg["url"])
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
        items: List[Dict[str, Any]] = []
        for entry in (parsed.entries or [])[:20]:
            link = sanitize_http_url(entry.get("link") or entry.get("id"))
            title = clean_html_text(str(entry.get("title") or ""), max_chars=320)
            if not link or not title or is_noise_title(title):
                continue
            summary = clean_html_text(str(entry.get("summary") or entry.get("description") or ""), max_chars=1200)
            pub = parse_published_iso(entry.get("published") or entry.get("updated") or "")
            items.append({
                "source_origin": "tier_c_wire",
                "source_name": name,
                "source_tier": int(wire_cfg.get("tier") or 2),
                "upstream_section": str(wire_cfg.get("hub") or "GLOBAL"),
                "url": link,
                "external_url": link,
                "title": title,
                "summary": summary,
                "published_at": pub,
                "default_hub": str(wire_cfg.get("hub") or "GLOBAL"),
                "upstream_tags": [],
            })
        return name, items, ""
    except Exception as exc:
        return name, [], str(exc)[:100]


def harvest_tier_c_wires(*, db_path: str = "") -> Dict[str, Any]:
    """Harvests all 7 live-verified Tier C supply-chain & corporate press wires into raw_signals."""
    all_items: List[Dict[str, Any]] = []
    errors: List[str] = []
    with ThreadPoolExecutor(max_workers=7) as ex:
        futs = [ex.submit(_fetch_wire, w) for w in TIER_C_WIRES]
        for fut in as_completed(futs):
            wname, items, err = fut.result()
            if err:
                errors.append(f"{wname}:{err}")
            else:
                all_items.extend(items)
    ing = ingest_signal_records(all_items, db_path=db_path)
    return {"fetched": len(all_items), "ingest": ing, "errors": errors}
