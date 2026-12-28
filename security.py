"""
Causal Lab — Meridian-Grade Security Middleware, WAF, Rate Limiter & TTL Cache.

Features ported cleanly from Meridian's battle-tested production hardening:
  1. HTTP method allowlist (405), max query length (414), max POST payload (413)
  2. Vulnerability probe shield (/.env, /.git, /wp-admin, /phpmyadmin, .. -> 404)
  3. WAF attack pattern blocker (<script, union select, /etc/passwd, jndi -> 403)
  4. Honeypot trap (/_internal/* -> 1-hour IP ban + 403)
  5. Automated scraper UA shield (blocks AI/headless scrapers; allows browsers & legitimate bots)
  6. Sliding-window per-IP rate limiting (API 60/min -> 429; POST 30/hr -> 429)
  7. Same-origin API harvest guard (exempts /api/v1/health, CSV exports, and Bearer-authed vault API)
  8. Full defense-in-depth HTTP headers (HF-Space-aware CSP, nosniff, Referrer-Policy,
     Permissions-Policy, COOP, HSTS, X-Frame-Options, X-Robots-Tag on raw .hf.space, immutable /static)
  9. Thread-safe in-process TTL cache (automatically bypassed under TESTING=1)
"""

import os
import threading
import time
import urllib.parse
from collections import defaultdict, deque
from typing import Any, Callable, Deque, Dict

from fastapi import Request
from fastapi.responses import JSONResponse, PlainTextResponse

import config as _cfg

# ---------------------------------------------------------------------------
# Thread-Safe In-Process TTL Cache (Bypassed under TESTING=1)
# ---------------------------------------------------------------------------
_MEM_CACHE_LOCK = threading.Lock()
_MEM_CACHE: Dict[str, Any] = {}


def mem_cached(key: str, ttl_sec: float, builder: Callable[[], Any]) -> Any:
    if _cfg.is_testing_mode():
        return builder()
    now = time.monotonic()
    with _MEM_CACHE_LOCK:
        hit = _MEM_CACHE.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]
    val = builder()
    with _MEM_CACHE_LOCK:
        if len(_MEM_CACHE) > 256:
            expired = [k for k, v in _MEM_CACHE.items() if v[0] <= now]
            for k in expired:
                _MEM_CACHE.pop(k, None)
            if len(_MEM_CACHE) > 256:
                _MEM_CACHE.clear()
        _MEM_CACHE[key] = (now + ttl_sec, val)
    return val


def clear_mem_cache() -> None:
    with _MEM_CACHE_LOCK:
        _MEM_CACHE.clear()


# ---------------------------------------------------------------------------
# Sliding-Window Rate Limiter, IP Ban List & Security Rules
# ---------------------------------------------------------------------------
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)
_BANNED_IPS: Dict[str, float] = {}

_ALLOWED_METHODS = frozenset({"GET", "HEAD", "POST", "OPTIONS"})
_MAX_POST_BYTES = 65536
_MAX_QUERY_LEN = 512

_PROBE_PATH_PARTS = (
    "/.env",
    "/.git",
    "/.aws",
    "/wp-admin",
    "/wp-login",
    "/wp-content",
    "/xmlrpc.php",
    "/phpmyadmin",
    "/config.php",
    "/cgi-bin/",
    "..",
    "%2e%2e",
)

_WAF_ATTACK_PATTERNS = (
    "<script",
    "%3cscript",
    "javascript:",
    "union select",
    "union%20select",
    "information_schema",
    "sleep(",
    "benchmark(",
    "/etc/passwd",
    "cmd.exe",
    "${jndi:",
    "base64_decode(",
    "../",
    "..\\",
)

_ALLOW_BOT_SUBSTRS = (
    "googlebot",
    "bingbot",
    "duckduckbot",
    "applebot",
    "telegrambot",
    "twitterbot",
    "linkedinbot",
    "slackbot",
    "discordbot",
    "causallab",
)

_BLOCK_SCRAPER_SUBSTRS = (
    "gptbot",
    "chatgpt-user",
    "ccbot",
    "bytespider",
    "claudebot",
    "anthropic-ai",
    "perplexitybot",
    "amazonbot",
    "meta-externalagent",
    "google-extended",
    "scrapy",
    "headlesschrome",
    "phantomjs",
    "selenium",
    "playwright",
    "puppeteer",
    "python-requests",
    "python-urllib",
    "aiohttp",
    "go-http-client",
    "wget/",
    "libwww-perl",
    "ahrefsbot",
    "semrushbot",
    "mj12bot",
    "dotbot",
    "dataforseobot",
)


def real_client_ip(request: Request) -> str:
    real_ip = (request.headers.get("x-real-ip") or "").strip()
    if real_ip:
        return real_ip[:64]
    xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if xff:
        return xff[:64]
    return request.client.host if request.client else "unknown"


def is_ip_banned(client_ip: str) -> bool:
    if not client_ip or client_ip == "unknown":
        return False
    now = time.monotonic()
    with _RATE_LOCK:
        exp = _BANNED_IPS.get(client_ip)
        if exp is None:
            return False
        if exp <= now:
            _BANNED_IPS.pop(client_ip, None)
            return False
        return True


def ban_ip(client_ip: str, duration_sec: float = 3600.0) -> None:
    if not client_ip or client_ip == "unknown":
        return
    with _RATE_LOCK:
        if len(_BANNED_IPS) > 4000:
            _BANNED_IPS.clear()
        _BANNED_IPS[client_ip] = time.monotonic() + duration_sec


def check_rate_limit(bucket_key: str, limit: int, window_sec: float) -> bool:
    now = time.monotonic()
    cutoff = now - window_sec
    with _RATE_LOCK:
        dq = _RATE_BUCKETS[bucket_key]
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= limit:
            return False
        dq.append(now)
        return True


def reset_security_state() -> None:
    with _RATE_LOCK:
        _RATE_BUCKETS.clear()
        _BANNED_IPS.clear()
    clear_mem_cache()


def is_vulnerability_probe_path(path: str) -> bool:
    p = str(path or "").lower()
    return any(part in p for part in _PROBE_PATH_PARTS)


def is_waf_attack_payload(path: str, query: str) -> bool:
    blob = f"{path}?{query}".lower()
    return any(pat in blob for pat in _WAF_ATTACK_PATTERNS)


def is_blocked_scraper_ua(user_agent: str) -> bool:
    ua = str(user_agent or "").strip().lower()
    if not ua:
        return False
    if any(ok in ua for ok in _ALLOW_BOT_SUBSTRS):
        return False
    return any(bad in ua for bad in _BLOCK_SCRAPER_SUBSTRS)


def _public_base_url(request: Request) -> str:
    env_base = os.getenv("CAUSAL_PUBLIC_URL", "").strip().rstrip("/")
    if env_base:
        return env_base
    fwd_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
    if fwd_host:
        fwd_proto = (request.headers.get("x-forwarded-proto") or "https").split(",")[0].strip()
        return f"{fwd_proto}://{fwd_host}".rstrip("/")
    return str(request.base_url).rstrip("/")


async def causal_security_middleware(request: Request, call_next):
    method = request.method.upper()
    if method not in _ALLOWED_METHODS:
        return PlainTextResponse("Method not allowed", status_code=405)

    path = request.url.path or "/"
    query_str = request.url.query or ""
    if len(query_str) > _MAX_QUERY_LEN:
        return PlainTextResponse("Query string too long", status_code=414)

    if is_vulnerability_probe_path(path):
        return PlainTextResponse("Not found", status_code=404)

    if is_waf_attack_payload(path, query_str):
        return PlainTextResponse("Blocked by security policy.", status_code=403)

    is_health = path in ("/health", "/api/v1/health")
    is_testing = _cfg.is_testing_mode()
    cip = real_client_ip(request)

    # Honeypot trap
    if path.startswith("/_internal/"):
        if not is_testing:
            ban_ip(cip, 3600.0)
        return PlainTextResponse("Forbidden", status_code=403)

    if not is_health and not is_testing and is_ip_banned(cip):
        return PlainTextResponse("Access temporarily restricted.", status_code=403)

    if method == "POST":
        cl_raw = request.headers.get("content-length") or ""
        try:
            if cl_raw and int(cl_raw) > _MAX_POST_BYTES:
                return PlainTextResponse("Payload too large", status_code=413)
        except ValueError:
            return PlainTextResponse("Invalid content-length", status_code=400)
        if not is_testing and not check_rate_limit(f"post:{cip}", limit=30, window_sec=3600.0):
            return PlainTextResponse("Too many requests.", status_code=429, headers={"Retry-After": "3600"})

    is_public_meta = path in ("/robots.txt", "/manifest.json")
    ua = request.headers.get("user-agent") or ""
    if not is_health and not is_public_meta and is_blocked_scraper_ua(ua):
        return PlainTextResponse("Automated scraping is not permitted.", status_code=403)

    # API rate limit & same-origin harvest guard (exempts health, CSV downloads, and Bearer-authed vault sync)
    if path.startswith("/api/v1/") and not is_health and not is_testing:
        is_download = path.endswith(".csv") or path in ("/api/v1/proof/verify", "/api/v1/proof/chain")
        has_bearer = (
            (request.headers.get("authorization") or "").lower().startswith("bearer ")
            or bool((request.headers.get("x-causal-sync-token") or "").strip())
        )
        is_vault_sync = (path.startswith("/api/v1/vault/") or path == "/api/v1/internal/reload") and has_bearer
        if not is_download and not is_vault_sync:
            fetch_site = (request.headers.get("sec-fetch-site") or "").lower()
            referer = request.headers.get("referer") or ""
            pub_base = _public_base_url(request)
            req_base = str(request.base_url).rstrip("/")
            ref_host = urllib.parse.urlparse(referer).netloc.lower() if referer else ""
            allowed_hosts = {
                h
                for h in (
                    urllib.parse.urlparse(pub_base).netloc.lower(),
                    urllib.parse.urlparse(req_base).netloc.lower(),
                    (request.headers.get("x-forwarded-host") or "").split(",")[0].strip().lower(),
                    (request.headers.get("host") or "").split(",")[0].strip().lower(),
                )
                if h
            }
            same_ref = (
                referer.startswith(pub_base + "/")
                or referer == pub_base
                or referer.startswith(req_base + "/")
                or referer == req_base
                or (bool(ref_host) and ref_host in allowed_hosts)
            )
            if fetch_site != "same-origin" and not same_ref:
                return JSONResponse(
                    {"detail": "Direct API harvesting is not permitted."},
                    status_code=403,
                )
        if not check_rate_limit(f"api60:{cip}", limit=60, window_sec=60.0):
            return JSONResponse(
                {"detail": "Rate limit exceeded. Please slow down."},
                status_code=429,
                headers={"Retry-After": "60"},
            )

    response = await call_next(request)

    # Defense-in-depth headers + HF-Space-aware CSP
    in_hf_space = bool((os.getenv("SPACE_ID") or "").strip())
    frame_anc = "'self' https://huggingface.co https://*.hf.space" if in_hf_space else "'none'"
    csp = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "font-src 'self'; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        f"frame-ancestors {frame_anc};"
    )
    response.headers["Content-Security-Policy"] = csp
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"

    raw_host = (request.headers.get("host") or "").lower()
    fwd_host = (request.headers.get("x-forwarded-host") or "").lower()
    if raw_host.endswith(".hf.space") and not fwd_host:
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
    if (request.headers.get("x-forwarded-proto") or request.url.scheme) == "https":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if not in_hf_space:
        response.headers["X-Frame-Options"] = "DENY"
    if path.startswith("/static/") and response.status_code == 200:
        response.headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
    return response
