"""
Causal Lab — Shared SSRF-Safe HTTP & SQLite TTL Cache Layer for Connectors.
"""

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import requests

import config as _cfg
from db import get_db_connection, init_db, safe_http_request, utc_now_iso


def make_cache_key(provider: str, params: Dict[str, Any]) -> str:
    raw = f"{provider}:{json.dumps(params, sort_keys=True, ensure_ascii=False)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def cache_get(cache_key: str, *, db_path: str = "") -> Optional[Any]:
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        row = conn.execute(
            "SELECT payload_json, expires_at FROM api_cache WHERE cache_key = ? LIMIT 1",
            (cache_key,),
        ).fetchone()
        if not row:
            return None
        if str(row["expires_at"]) <= now_iso:
            return None
        return json.loads(str(row["payload_json"]))
    except Exception:
        return None
    finally:
        conn.close()


def cache_set(
    cache_key: str,
    provider: str,
    payload: Any,
    source_url: str,
    *,
    ttl_minutes: int = 30,
    db_path: str = "",
) -> None:
    init_db(db_path)
    now_dt = datetime.now(timezone.utc)
    exp_iso = (now_dt + timedelta(minutes=max(1, int(ttl_minutes)))).isoformat()
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO api_cache (cache_key, provider, payload_json, source_url, fetched_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                source_url = excluded.source_url,
                fetched_at = excluded.fetched_at,
                expires_at = excluded.expires_at
            """,
            (cache_key, provider, json.dumps(payload, ensure_ascii=False), source_url, now_dt.isoformat(), exp_iso),
        )
        conn.commit()
    finally:
        conn.close()


def fetch_json_cached(
    provider: str,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    *,
    ttl_minutes: int = 30,
    timeout: int = 12,
    max_bytes: int = 8 * 1024 * 1024,
    skip_cache: bool = False,
    extra_headers: Optional[Dict[str, str]] = None,
    db_path: str = "",
) -> Optional[Any]:
    key = make_cache_key(provider, {"url": url, **(params or {})})
    if not skip_cache:
        cached = cache_get(key, db_path=db_path)
        if cached is not None:
            return cached

    headers = dict(_cfg.HTTP_HEADERS)
    if extra_headers:
        headers.update(extra_headers)

    try:
        resp = safe_http_request(
            requests.get,
            url,
            headers=headers,
            timeout=timeout,
            max_bytes=max_bytes,
        )
        if not resp or int(getattr(resp, "status_code", 0)) != 200:
            return None
        data = resp.json()
        if not skip_cache:
            cache_set(key, provider, data, url, ttl_minutes=ttl_minutes, db_path=db_path)
        return data
    except Exception:
        return None


def fetch_text_cached(
    provider: str,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    *,
    ttl_minutes: int = 30,
    timeout: int = 12,
    extra_headers: Optional[Dict[str, str]] = None,
    db_path: str = "",
) -> Optional[str]:
    key = make_cache_key(provider, {"url": url, **(params or {})})
    cached = cache_get(key, db_path=db_path)
    if isinstance(cached, dict) and isinstance(cached.get("text"), str):
        return cached["text"]

    headers = dict(_cfg.HTTP_HEADERS)
    if extra_headers:
        headers.update(extra_headers)

    try:
        resp = safe_http_request(
            requests.get,
            url,
            headers=headers,
            timeout=timeout,
            max_bytes=8 * 1024 * 1024,
        )
        if not resp or int(getattr(resp, "status_code", 0)) != 200:
            return None
        text = resp.text
        cache_set(key, provider, {"text": text}, url, ttl_minutes=ttl_minutes, db_path=db_path)
        return text
    except Exception:
        return None
