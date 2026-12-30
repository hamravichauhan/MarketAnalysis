"""
Causal Lab — SQLite WAL + FTS5 Database Layer & DNS-Pinned SSRF Guard.
"""

import contextlib
import ipaddress
import os
import re
import socket
import sqlite3
import threading
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import config as _cfg

# ---------------------------------------------------------------------------
# DNS Pinning (Thread-Local) to Prevent DNS Rebinding Between Validation & Fetch
# ---------------------------------------------------------------------------
_DNS_PIN_LOCAL = threading.local()
_ORIG_GETADDRINFO = socket.getaddrinfo
_DNS_HOOK_LOCK = threading.Lock()
_DNS_HOOK_INSTALLED = False

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


def _pinned_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    pins = getattr(_DNS_PIN_LOCAL, "pins", None)
    if pins and isinstance(host, str):
        key = host.strip().lower().rstrip(".")
        if key in pins and pins[key]:
            results = []
            for ip_str in pins[key]:
                try:
                    results.extend(_ORIG_GETADDRINFO(ip_str, port, family, type, proto, flags))
                except socket.gaierror:
                    continue
            if results:
                return results
    return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)


def _ensure_dns_hook() -> None:
    global _DNS_HOOK_INSTALLED
    if not _DNS_HOOK_INSTALLED:
        with _DNS_HOOK_LOCK:
            if not _DNS_HOOK_INSTALLED:
                socket.getaddrinfo = _pinned_getaddrinfo  # type: ignore[assignment]
                _DNS_HOOK_INSTALLED = True


@contextlib.contextmanager
def _pinned_dns_context(host: str, ips: List[str]):
    _ensure_dns_hook()
    prev = getattr(_DNS_PIN_LOCAL, "pins", None)
    new_pins = dict(prev) if isinstance(prev, dict) else {}
    if host and ips:
        new_pins[host.strip().lower().rstrip(".")] = list(ips)
    _DNS_PIN_LOCAL.pins = new_pins
    try:
        yield
    finally:
        _DNS_PIN_LOCAL.pins = prev


def _is_disallowed_ip(ip_obj: ipaddress._BaseAddress, allow_private: bool = False) -> bool:
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if mapped is not None:
        return _is_disallowed_ip(mapped, allow_private=allow_private)
    if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_reserved or ip_obj.is_unspecified:
        return True
    if not allow_private:
        if ip_obj.is_private or ip_obj.is_loopback or not ip_obj.is_global:
            return True
        if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
            return True
    return False


def resolve_and_validate_external_url(
    url: Any,
    *,
    require_https: Optional[bool] = None,
    allow_private: bool = False,
    fail_closed_dns: Optional[bool] = None,
) -> Tuple[str, str, List[str]]:
    """Validates an external URL against SSRF vectors (metadata, loopback, RFC1918, CGNAT)."""
    clean = str(url or "").strip()
    parsed = urllib.parse.urlparse(clean)
    is_prod = os.getenv("ENV", "dev").lower() == "production"
    must_https = is_prod if require_https is None else bool(require_https)
    strict_dns = is_prod if fail_closed_dns is None else bool(fail_closed_dns)

    if parsed.scheme not in ("https", "http") or parsed.username or parsed.password:
        raise ValueError("URL must use http/https without embedded credentials.")
    if must_https and parsed.scheme != "https":
        raise ValueError("Production URLs require https://.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("URL missing hostname.")
    if (
        host in (
            "169.254.169.254",
            "169.254.170.2",
            "metadata.google.internal",
            "metadata.azure.internal",
            "localhost",
            "localhost.localdomain",
        )
        or host.endswith((".internal", ".local", ".localhost", ".localdomain"))
    ):
        raise ValueError("Metadata and internal endpoints are not allowed.")

    resolved_ips: List[str] = []
    try:
        ip = ipaddress.ip_address(host)
        if _is_disallowed_ip(ip, allow_private=allow_private):
            raise ValueError("Private/internal IP addresses are not allowed.")
        resolved_ips = [str(ip)]
    except ValueError as ve:
        if "not allowed" in str(ve):
            raise
        try:
            infos = _ORIG_GETADDRINFO(host, None)
            seen: Set[str] = set()
            for info in infos:
                resolved_ip = info[4][0].split("%", 1)[0]
                ip_obj = ipaddress.ip_address(resolved_ip)
                if _is_disallowed_ip(ip_obj, allow_private=allow_private):
                    raise ValueError("Private/internal IP addresses are not allowed.")
                if resolved_ip not in seen:
                    seen.add(resolved_ip)
                    resolved_ips.append(resolved_ip)
        except ValueError as dns_ve:
            if "not allowed" in str(dns_ve):
                raise
        except socket.gaierror:
            if strict_dns:
                raise ValueError("External hostname could not be resolved.")
    return clean, host, resolved_ips


def sanitize_http_url(url: Any) -> str:
    """Returns a safe http/https URL string for template hrefs, else empty string."""
    s = str(url or "").strip()
    if not s or "\n" in s or "\r" in s:
        return ""
    parsed = urllib.parse.urlparse(s)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return s
    return ""


def safe_http_request(
    requester: Callable[..., Any],
    url: str,
    *,
    max_redirects: int = 3,
    max_bytes: int = 10 * 1024 * 1024,
    require_https: Optional[bool] = None,
    allow_private: bool = False,
    fail_closed_dns: Optional[bool] = None,
    strip_sensitive_on_cross_origin: bool = True,
    **kwargs: Any,
):
    """Executes an HTTP request with SSRF validation on every hop, DNS pinning, and byte cap."""
    current_url = str(url or "").strip()
    orig_netloc = urllib.parse.urlparse(current_url).netloc.lower()
    req_kwargs = dict(kwargs)
    req_kwargs["allow_redirects"] = False
    if max_bytes and "stream" not in req_kwargs:
        req_kwargs["stream"] = True

    resp = None
    for _hop in range(max_redirects + 1):
        clean_url, host, ips = resolve_and_validate_external_url(
            current_url,
            require_https=require_https,
            allow_private=allow_private,
            fail_closed_dns=fail_closed_dns,
        )
        hop_kwargs = dict(req_kwargs)
        if _hop > 0 and strip_sensitive_on_cross_origin:
            cur_netloc = urllib.parse.urlparse(clean_url).netloc.lower()
            if cur_netloc != orig_netloc and isinstance(hop_kwargs.get("headers"), dict):
                hop_kwargs["headers"] = {
                    k: v
                    for k, v in hop_kwargs["headers"].items()
                    if str(k).lower() not in ("authorization", "x-api-key", "cookie")
                }

        with _pinned_dns_context(host, ips):
            resp = requester(clean_url, **hop_kwargs)

        code = int(getattr(resp, "status_code", 0) or 0)
        loc = ""
        if 300 <= code < 400 and hasattr(resp, "headers") and resp.headers:
            loc = str(resp.headers.get("location") or resp.headers.get("Location") or "").strip()
        if loc and _hop < max_redirects:
            try:
                if hasattr(resp, "close"):
                    resp.close()
            except Exception:
                pass
            current_url = urllib.parse.urljoin(clean_url, loc)
            continue

        if max_bytes:
            existing_buf = getattr(resp, "_content", None)
            if isinstance(existing_buf, (bytes, bytearray)):
                if len(existing_buf) > max_bytes:
                    raise ValueError(f"Response exceeded {max_bytes} bytes limit.")
            elif callable(getattr(resp, "iter_content", None)):
                chunks = []
                total_len = 0
                try:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        total_len += len(chunk)
                        if total_len > max_bytes:
                            raise ValueError(f"Response exceeded {max_bytes} bytes limit.")
                        chunks.append(chunk)
                    if chunks:
                        resp._content = b"".join(chunks)
                except ValueError:
                    try:
                        if hasattr(resp, "close"):
                            resp.close()
                    except Exception:
                        pass
                    raise
        return resp
    return resp


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# SQLite WAL + FTS5 Connection & Schema Initialization
# ---------------------------------------------------------------------------
_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: Set[Tuple[str, int]] = set()


def reset_init_db_cache() -> None:
    with _INIT_LOCK:
        _INITIALIZED_DBS.clear()


def get_db_connection(db_path: str = "") -> sqlite3.Connection:
    target = _cfg.get_db_path(db_path)
    parent = os.path.dirname(os.path.abspath(target))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(target, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=15000;")
    try:
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-16000;")
    except sqlite3.OperationalError:
        pass
    return conn


def init_db(db_path: str = "", *, force: bool = False) -> str:
    """Initializes the Causal Lab Phase 1 SQLite schema (WAL + FTS5 + triggers) idempotently."""
    target = _cfg.get_db_path(db_path)
    abs_target = os.path.abspath(target)
    if not force:
        try:
            st = os.stat(abs_target)
            if st.st_size > 0 and (abs_target, int(st.st_ino)) in _INITIALIZED_DBS:
                return target
        except OSError:
            pass

    conn = get_db_connection(target)
    try:
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
        except sqlite3.OperationalError:
            pass
        cur = conn.cursor()

        cur.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version      TEXT PRIMARY KEY,
            applied_at   TEXT NOT NULL,
            notes        TEXT DEFAULT ''
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS event_clusters (
            id                       INTEGER PRIMARY KEY AUTOINCREMENT,
            slug                     TEXT UNIQUE NOT NULL,
            title                    TEXT NOT NULL,
            summary                  TEXT NOT NULL DEFAULT '',
            event_date               TEXT NOT NULL,
            market_impact_score      INTEGER NOT NULL DEFAULT 0,
            impact_tier              TEXT NOT NULL DEFAULT 'LOW' CHECK (impact_tier IN ('HIGH', 'MEDIUM', 'LOW')),
            impact_breakdown_json    TEXT NOT NULL DEFAULT '{}',
            convergent_origins_count INTEGER NOT NULL DEFAULT 1,
            source_origins_json      TEXT NOT NULL DEFAULT '[]',
            countries_json           TEXT NOT NULL DEFAULT '[]',
            hubs_json                TEXT NOT NULL DEFAULT '[]',
            sectors_json             TEXT NOT NULL DEFAULT '[]',
            commodities_json         TEXT NOT NULL DEFAULT '[]',
            macro_channels_json      TEXT NOT NULL DEFAULT '[]',
            channel_direction_json   TEXT NOT NULL DEFAULT '{}',
            source_count             INTEGER NOT NULL DEFAULT 1,
            status                   TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')),
            created_at               TEXT NOT NULL,
            updated_at               TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS raw_signals (
            id                     TEXT PRIMARY KEY,
            source_origin          TEXT NOT NULL,
            source_name            TEXT NOT NULL,
            source_tier            INTEGER NOT NULL DEFAULT 2,
            upstream_section       TEXT NOT NULL DEFAULT '',
            url                    TEXT UNIQUE NOT NULL,
            external_url           TEXT NOT NULL DEFAULT '',
            title                  TEXT NOT NULL,
            summary                TEXT NOT NULL DEFAULT '',
            published_at           TEXT NOT NULL,
            first_seen_at          TEXT NOT NULL,
            title_norm             TEXT NOT NULL,
            content_hash           TEXT NOT NULL,
            countries_json         TEXT NOT NULL DEFAULT '[]',
            hubs_json              TEXT NOT NULL DEFAULT '[]',
            sectors_json           TEXT NOT NULL DEFAULT '[]',
            commodities_json       TEXT NOT NULL DEFAULT '[]',
            macro_channels_json    TEXT NOT NULL DEFAULT '[]',
            channel_direction_json TEXT NOT NULL DEFAULT '{}',
            event_cluster_id       INTEGER REFERENCES event_clusters(id) ON DELETE SET NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS macro_series (
            series_key   TEXT PRIMARY KEY,
            provider     TEXT NOT NULL,
            symbol       TEXT NOT NULL,
            label        TEXT NOT NULL,
            category     TEXT NOT NULL CHECK (category IN ('commodity', 'rate', 'fx', 'benchmark', 'macro')),
            hub          TEXT NOT NULL DEFAULT 'GLOBAL',
            unit         TEXT NOT NULL DEFAULT '',
            source_url   TEXT NOT NULL DEFAULT '',
            updated_at   TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS macro_observations (
            series_key     TEXT NOT NULL REFERENCES macro_series(series_key) ON DELETE CASCADE,
            obs_date       TEXT NOT NULL,
            value          REAL NOT NULL,
            open_val       REAL,
            high_val       REAL,
            low_val        REAL,
            volume         REAL,
            change_1d_pct  REAL,
            change_5d_pct  REAL,
            change_20d_pct REAL,
            zscore_20d     REAL,
            fetched_at     TEXT NOT NULL,
            PRIMARY KEY (series_key, obs_date)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS companies (
            id                   INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker               TEXT UNIQUE NOT NULL,
            exchange             TEXT NOT NULL,
            name                 TEXT NOT NULL,
            hub                  TEXT NOT NULL CHECK (hub IN ('US', 'INDIA', 'EUROPE', 'JAPAN_TW_KR', 'CHINA_HK')),
            country_iso3         TEXT NOT NULL,
            sector               TEXT NOT NULL,
            sub_industry         TEXT NOT NULL DEFAULT '',
            benchmark_series_key TEXT NOT NULL,
            sec_cik              TEXT NOT NULL DEFAULT '',
            nse_symbol           TEXT NOT NULL DEFAULT '',
            aliases_json         TEXT NOT NULL DEFAULT '[]',
            active               INTEGER NOT NULL DEFAULT 1,
            updated_at           TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS company_exposures (
            company_id               INTEGER PRIMARY KEY REFERENCES companies(id) ON DELETE CASCADE,
            revenue_geo_json         TEXT NOT NULL DEFAULT '{}',
            macro_sensitivities_json TEXT NOT NULL DEFAULT '{}',
            upstream_suppliers_json  TEXT NOT NULL DEFAULT '[]',
            downstream_customers_json TEXT NOT NULL DEFAULT '[]',
            direct_competitors_json  TEXT NOT NULL DEFAULT '[]',
            exposure_notes           TEXT NOT NULL DEFAULT '',
            exposure_source          TEXT NOT NULL DEFAULT 'curated_baseline',
            filing_basis_period      TEXT NOT NULL DEFAULT 'FY2025/2026 baseline',
            updated_at               TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS api_cache (
            cache_key    TEXT PRIMARY KEY,
            provider     TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            source_url   TEXT NOT NULL,
            fetched_at   TEXT NOT NULL,
            expires_at   TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS verification_audit (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_type  TEXT NOT NULL,
            entity_id    TEXT NOT NULL DEFAULT '',
            check_type   TEXT NOT NULL,
            passed       INTEGER NOT NULL,
            raw_excerpt  TEXT NOT NULL DEFAULT '',
            reason       TEXT NOT NULL DEFAULT '',
            created_at   TEXT NOT NULL
        );
        """)

        # -------------------------------------------------------------------
        # Phase 2 (Tier B): Official Corporate Filings, Insiders, GAAP & OHLCV
        # -------------------------------------------------------------------
        cur.execute("""
        CREATE TABLE IF NOT EXISTS corporate_filings (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id     INTEGER REFERENCES companies(id) ON DELETE SET NULL,
            authority      TEXT NOT NULL,
            filing_type    TEXT NOT NULL,
            item_codes_json TEXT NOT NULL DEFAULT '[]',
            event_category TEXT NOT NULL DEFAULT 'GENERAL',
            title          TEXT NOT NULL,
            summary        TEXT NOT NULL DEFAULT '',
            filing_date    TEXT NOT NULL,
            filed_at       TEXT NOT NULL,
            source_url     TEXT UNIQUE NOT NULL,
            raw_meta_json  TEXT NOT NULL DEFAULT '{}',
            created_at     TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS insider_transactions (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id        INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            filing_id         INTEGER REFERENCES corporate_filings(id) ON DELETE CASCADE,
            insider_name      TEXT NOT NULL,
            insider_role      TEXT NOT NULL DEFAULT '',
            tx_date           TEXT NOT NULL,
            tx_code           TEXT NOT NULL CHECK (tx_code IN ('P', 'S')),
            shares            REAL NOT NULL,
            price_per_share   REAL,
            total_value_usd   REAL,
            is_cluster_signal INTEGER NOT NULL DEFAULT 0,
            source_url        TEXT NOT NULL,
            created_at        TEXT NOT NULL,
            UNIQUE(company_id, insider_name, tx_date, tx_code, shares)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS company_fundamentals (
            company_id           INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            period_end           TEXT NOT NULL,
            fiscal_period        TEXT NOT NULL,
            revenue_usd          REAL,
            gross_profit_usd     REAL,
            operating_income_usd REAL,
            net_income_usd       REAL,
            capex_usd            REAL,
            gross_margin_pct     REAL,
            op_margin_pct        REAL,
            source_authority     TEXT NOT NULL,
            source_url           TEXT NOT NULL,
            fetched_at           TEXT NOT NULL,
            PRIMARY KEY (company_id, period_end, fiscal_period)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS market_prices_daily (
            company_id             INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            trade_date             TEXT NOT NULL,
            open_val               REAL,
            high_val               REAL,
            low_val                REAL,
            close_val              REAL NOT NULL,
            volume                 REAL,
            return_1d_pct          REAL,
            return_5d_pct          REAL,
            excess_5d_vs_bench_pct REAL,
            atr_14_pct             REAL,
            vol_ratio_20d          REAL,
            fetched_at             TEXT NOT NULL,
            PRIMARY KEY (company_id, trade_date)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS earnings_calendar (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id       INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            earnings_date    TEXT NOT NULL,
            fiscal_quarter   TEXT NOT NULL DEFAULT '',
            source_authority TEXT NOT NULL,
            confirmed        INTEGER NOT NULL DEFAULT 1,
            created_at       TEXT NOT NULL,
            UNIQUE(company_id, earnings_date)
        );
        """)

        # -------------------------------------------------------------------
        # Phase 3 (Tier C): Causal Graph Links, Number-Locked Dossiers & Immutable Scorecard
        # -------------------------------------------------------------------
        cur.execute("""
        CREATE TABLE IF NOT EXISTS event_company_links (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            link_key           TEXT UNIQUE NOT NULL,
            event_cluster_id   INTEGER REFERENCES event_clusters(id) ON DELETE CASCADE,
            filing_id          INTEGER REFERENCES corporate_filings(id) ON DELETE CASCADE,
            company_id         INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            order_type         TEXT NOT NULL CHECK (order_type IN ('1ST_ORDER', '2ND_ORDER')),
            match_pathway      TEXT NOT NULL,
            matched_channel    TEXT NOT NULL DEFAULT '',
            via_company_ticker TEXT NOT NULL DEFAULT '',
            match_confidence   INTEGER NOT NULL DEFAULT 50,
            inferred_direction TEXT NOT NULL CHECK (inferred_direction IN ('TAILWIND', 'HEADWIND', 'MIXED')),
            source_origin      TEXT NOT NULL DEFAULT '',
            source_tier        INTEGER NOT NULL DEFAULT 2,
            created_at         TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS causal_dossiers (
            id                        INTEGER PRIMARY KEY AUTOINCREMENT,
            link_id                   INTEGER UNIQUE NOT NULL REFERENCES event_company_links(id) ON DELETE CASCADE,
            company_id                INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            event_cluster_id          INTEGER REFERENCES event_clusters(id) ON DELETE SET NULL,
            filing_id                 INTEGER REFERENCES corporate_filings(id) ON DELETE SET NULL,
            headline                  TEXT NOT NULL,
            direction                 TEXT NOT NULL CHECK (direction IN ('TAILWIND', 'HEADWIND', 'MIXED')),
            primary_mechanism         TEXT NOT NULL,
            transmission_chain_json   TEXT NOT NULL DEFAULT '[]',
            priced_in_5d_pct          REAL,
            priced_in_excess_5d_pct   REAL,
            priced_in_status          TEXT NOT NULL DEFAULT 'UNKNOWN',
            fundamentals_context_json TEXT NOT NULL DEFAULT '{}',
            counter_thesis            TEXT NOT NULL,
            invalidation_trigger      TEXT NOT NULL,
            synthesis_mode            TEXT NOT NULL DEFAULT 'deterministic',
            verification_status       TEXT NOT NULL DEFAULT 'verified',
            created_at                TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS paper_hypotheses (
            id                       INTEGER PRIMARY KEY AUTOINCREMENT,
            dossier_id               INTEGER UNIQUE NOT NULL REFERENCES causal_dossiers(id) ON DELETE CASCADE,
            company_id               INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            ticker                   TEXT NOT NULL,
            hub                      TEXT NOT NULL,
            benchmark_series_key     TEXT NOT NULL,
            locked_at                TEXT NOT NULL,
            t0_status                TEXT NOT NULL DEFAULT 'PENDING_NEXT_CLOSE' CHECK (t0_status IN ('PENDING_NEXT_CLOSE', 'LOCKED')),
            t0_trade_date            TEXT NOT NULL DEFAULT '',
            stock_price_t0           REAL,
            benchmark_price_t0       REAL,
            atr_14_t0                REAL,
            direction                TEXT NOT NULL CHECK (direction IN ('TAILWIND', 'HEADWIND', 'MIXED')),
            order_type               TEXT NOT NULL,
            primary_mechanism        TEXT NOT NULL,
            source_origin            TEXT NOT NULL,
            source_tier              INTEGER NOT NULL DEFAULT 2,
            market_impact_score      INTEGER NOT NULL DEFAULT 0,
            match_confidence         INTEGER NOT NULL DEFAULT 0,
            priced_in_5d_pct         REAL,
            priced_in_flag           INTEGER NOT NULL DEFAULT 0,
            earnings_confounder_flag INTEGER NOT NULL DEFAULT 0,
            status                   TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'GRADED_COMPLETE'))
        );
        """)

        # Hard Immutability Trigger: once T=0 is LOCKED, thesis fields & T=0 prices can NEVER be altered
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS paper_hypotheses_immutable_t0
        BEFORE UPDATE ON paper_hypotheses
        WHEN old.t0_status = 'LOCKED' AND (
            new.locked_at != old.locked_at OR
            new.t0_status != old.t0_status OR
            new.t0_trade_date != old.t0_trade_date OR
            COALESCE(new.stock_price_t0, -1) != COALESCE(old.stock_price_t0, -1) OR
            COALESCE(new.benchmark_price_t0, -1) != COALESCE(old.benchmark_price_t0, -1) OR
            new.direction != old.direction OR
            new.primary_mechanism != old.primary_mechanism OR
            new.source_origin != old.source_origin
        )
        BEGIN
            SELECT RAISE(ABORT, 'IMMUTABLE T=0 VIOLATION: locked paper hypothesis cannot be altered');
        END;
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS hypothesis_grades (
            hypothesis_id        INTEGER NOT NULL REFERENCES paper_hypotheses(id) ON DELETE CASCADE,
            horizon_days         INTEGER NOT NULL CHECK (horizon_days IN (1, 5, 20, 60)),
            target_trade_date    TEXT NOT NULL,
            stock_price_tn       REAL NOT NULL,
            benchmark_price_tn   REAL NOT NULL,
            stock_return_pct     REAL NOT NULL,
            benchmark_return_pct REAL NOT NULL,
            excess_alpha_pct     REAL NOT NULL,
            vol_adj_alpha        REAL,
            hit_bool             INTEGER,
            earnings_overlap     INTEGER NOT NULL DEFAULT 0,
            graded_at            TEXT NOT NULL,
            PRIMARY KEY (hypothesis_id, horizon_days)
        );
        """)

        # -------------------------------------------------------------------
        # Phase 4A: Market Regimes, Empirical 252D Betas, Deep Filings & TWSE Rev
        # -------------------------------------------------------------------
        cur.execute("""
        CREATE TABLE IF NOT EXISTS market_regimes (
            regime_date     TEXT PRIMARY KEY,
            vix_close       REAL,
            dxy_close       REAL,
            t10y2y_spread   REAL,
            spx_vs_200d_pct REAL,
            nifty_vs_200d_pct REAL,
            risk_regime     TEXT NOT NULL DEFAULT 'NEUTRAL',
            vol_regime      TEXT NOT NULL DEFAULT 'NORMAL_VOL',
            regime_tag      TEXT NOT NULL DEFAULT 'NEUTRAL|NORMAL_VOL',
            updated_at      TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS company_macro_betas (
            company_id         INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            macro_series_key   TEXT NOT NULL,
            as_of_date         TEXT NOT NULL,
            window_days        INTEGER NOT NULL DEFAULT 252,
            beta               REAL NOT NULL,
            corr_r             REAL NOT NULL,
            r_squared          REAL NOT NULL,
            n_obs              INTEGER NOT NULL,
            theoretical_weight INTEGER NOT NULL DEFAULT 0,
            alignment_status   TEXT NOT NULL DEFAULT 'WEAK',
            computed_at        TEXT NOT NULL,
            PRIMARY KEY (company_id, macro_series_key)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS taiwan_monthly_revenue (
            company_id     INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            ym             TEXT NOT NULL,
            revenue_twd_k  REAL NOT NULL,
            mom_pct        REAL,
            yoy_pct        REAL,
            ytd_yoy_pct    REAL,
            source_url     TEXT NOT NULL,
            fetched_at     TEXT NOT NULL,
            PRIMARY KEY (company_id, ym)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS filing_enrichments (
            filing_id               INTEGER PRIMARY KEY REFERENCES corporate_filings(id) ON DELETE CASCADE,
            extracted_value_inr_cr  REAL,
            extracted_client        TEXT NOT NULL DEFAULT '',
            exhibit_url             TEXT NOT NULL DEFAULT '',
            risk_diff_summary       TEXT NOT NULL DEFAULT '',
            added_risk_terms_json   TEXT NOT NULL DEFAULT '[]',
            removed_risk_terms_json TEXT NOT NULL DEFAULT '[]',
            extracted_at            TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS nse_block_deals (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id         INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            deal_date          TEXT NOT NULL,
            client_name        TEXT NOT NULL DEFAULT '',
            deal_type          TEXT NOT NULL DEFAULT 'BLOCK',
            quantity           REAL NOT NULL,
            trade_price        REAL,
            total_value_inr_cr REAL,
            source_url         TEXT NOT NULL,
            created_at         TEXT NOT NULL,
            UNIQUE(company_id, deal_date, client_name, quantity)
        );
        """)

        # -------------------------------------------------------------------
        # Phase 4B: EOD Backtracking, Source Trust Governance & 5Y Analogs
        # -------------------------------------------------------------------
        cur.execute("""
        CREATE TABLE IF NOT EXISTS eod_move_attributions (
            id                     INTEGER PRIMARY KEY AUTOINCREMENT,
            move_key               TEXT UNIQUE NOT NULL,
            entity_type            TEXT NOT NULL CHECK (entity_type IN ('EQUITY', 'MACRO')),
            ticker_or_key          TEXT NOT NULL,
            hub                    TEXT NOT NULL,
            sector                 TEXT NOT NULL DEFAULT '',
            move_date              TEXT NOT NULL,
            session_open_utc       TEXT NOT NULL,
            return_1d_pct          REAL NOT NULL,
            excess_1d_vs_bench_pct REAL,
            move_sigma             REAL NOT NULL,
            direction              TEXT NOT NULL CHECK (direction IN ('UP', 'DOWN')),
            attribution_status     TEXT NOT NULL CHECK (attribution_status IN ('PRE_MOVE_CAUGHT', 'POST_MOVE_ONLY', 'UNEXPLAINED_GAP')),
            pre_move_sources_json  TEXT NOT NULL DEFAULT '[]',
            post_move_sources_json TEXT NOT NULL DEFAULT '[]',
            created_at             TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS source_registry (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            name               TEXT UNIQUE NOT NULL,
            url                TEXT UNIQUE NOT NULL,
            origin             TEXT NOT NULL DEFAULT 'rss_sector',
            tier               INTEGER NOT NULL DEFAULT 2,
            hub                TEXT NOT NULL DEFAULT 'GLOBAL',
            sector             TEXT NOT NULL DEFAULT 'ALL',
            lifecycle_stage    TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (lifecycle_stage IN ('SANDBOX', 'ACTIVE', 'ARCHIVED')),
            sandbox_started_at TEXT NOT NULL DEFAULT '',
            promoted_at        TEXT NOT NULL DEFAULT '',
            archived_at        TEXT NOT NULL DEFAULT '',
            notes              TEXT NOT NULL DEFAULT '',
            created_at         TEXT NOT NULL,
            updated_at         TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS source_fetch_logs (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            source_name   TEXT NOT NULL,
            status_code   INTEGER NOT NULL,
            items_fetched INTEGER NOT NULL DEFAULT 0,
            ok            INTEGER NOT NULL DEFAULT 1,
            error_msg     TEXT NOT NULL DEFAULT '',
            checked_at    TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS source_trust_scores (
            source_name        TEXT NOT NULL,
            sector             TEXT NOT NULL DEFAULT 'ALL',
            as_of_date         TEXT NOT NULL,
            trust_score        REAL NOT NULL,
            accuracy_pts       REAL NOT NULL,
            recall_pts         REAL NOT NULL,
            speed_pts          REAL NOT NULL,
            snr_pts            REAL NOT NULL,
            uptime_pts         REAL NOT NULL,
            n_forward_grades   INTEGER NOT NULL DEFAULT 0,
            n_pre_move_catches INTEGER NOT NULL DEFAULT 0,
            median_lead_hours  REAL,
            recommendation     TEXT NOT NULL DEFAULT 'KEEP',
            computed_at        TEXT NOT NULL,
            PRIMARY KEY (source_name, sector)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS source_discovery_proposals (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            proposal_type         TEXT NOT NULL CHECK (proposal_type IN ('CANDIDATE_FEED', 'EMERGING_SECTOR')),
            title                 TEXT NOT NULL,
            target_sector         TEXT NOT NULL DEFAULT '',
            candidate_url         TEXT NOT NULL DEFAULT '',
            rationale             TEXT NOT NULL,
            unexplained_gap_count INTEGER NOT NULL DEFAULT 0,
            http_verified_200     INTEGER NOT NULL DEFAULT 0,
            status                TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'ADMITTED_SANDBOX', 'DISMISSED')),
            created_at            TEXT NOT NULL,
            UNIQUE(proposal_type, title)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS historical_analog_base_rates (
            rate_key          TEXT PRIMARY KEY,
            trigger_type      TEXT NOT NULL,
            macro_series_key  TEXT NOT NULL,
            trigger_direction TEXT NOT NULL CHECK (trigger_direction IN ('UP', 'DOWN')),
            company_id        INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            ticker            TEXT NOT NULL,
            n_events          INTEGER NOT NULL,
            avg_alpha_1d      REAL,
            avg_alpha_5d      REAL,
            avg_alpha_20d     REAL,
            avg_alpha_60d     REAL,
            hit_rate_5d_pct   REAL,
            hit_rate_20d_pct  REAL,
            lookback_years    INTEGER NOT NULL DEFAULT 5,
            computed_at       TEXT NOT NULL
        );
        """)

        # -------------------------------------------------------------------
        # Phase 4E: Tamper-Evident Daily Real-Market Accuracy Proof Ledger
        # -------------------------------------------------------------------
        cur.execute("""
        CREATE TABLE IF NOT EXISTS daily_accuracy_proof_ledger (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            proof_date            TEXT UNIQUE NOT NULL,
            created_at            TEXT NOT NULL,
            regime_tag            TEXT NOT NULL DEFAULT 'UNKNOWN',
            vix_close             REAL,
            benchmarks_json       TEXT NOT NULL DEFAULT '{}',
            total_hypotheses      INTEGER NOT NULL DEFAULT 0,
            locked_t0_count       INTEGER NOT NULL DEFAULT 0,
            pending_t0_count      INTEGER NOT NULL DEFAULT 0,
            new_hypotheses_today  INTEGER NOT NULL DEFAULT 0,
            graded_1d_count       INTEGER NOT NULL DEFAULT 0,
            hit_rate_1d_pct       REAL,
            median_alpha_1d_pct   REAL,
            graded_5d_count       INTEGER NOT NULL DEFAULT 0,
            hit_rate_5d_pct       REAL,
            median_alpha_5d_pct   REAL,
            payoff_ratio_5d       REAL,
            binomial_p_5d         REAL,
            graded_20d_count      INTEGER NOT NULL DEFAULT 0,
            hit_rate_20d_pct      REAL,
            median_alpha_20d_pct  REAL,
            graded_60d_count      INTEGER NOT NULL DEFAULT 0,
            hit_rate_60d_pct      REAL,
            median_alpha_60d_pct  REAL,
            eod_total_moves       INTEGER NOT NULL DEFAULT 0,
            eod_pre_move_caught   INTEGER NOT NULL DEFAULT 0,
            eod_pre_move_pct      REAL,
            eod_unexplained_gaps  INTEGER NOT NULL DEFAULT 0,
            top_source_name       TEXT NOT NULL DEFAULT '',
            top_source_score      REAL,
            top_sector_name       TEXT NOT NULL DEFAULT '',
            top_sector_20d_pct    REAL,
            hub_accuracy_json     TEXT NOT NULL DEFAULT '{}',
            sector_accuracy_json  TEXT NOT NULL DEFAULT '{}',
            source_accuracy_json  TEXT NOT NULL DEFAULT '{}',
            notable_grades_json   TEXT NOT NULL DEFAULT '[]',
            payload_sha256        TEXT NOT NULL,
            prev_chain_hash       TEXT NOT NULL,
            chain_hash            TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS daily_proof_immutable_update
        BEFORE UPDATE ON daily_accuracy_proof_ledger
        BEGIN
            SELECT RAISE(ABORT, 'IMMUTABLE PROOF LEDGER VIOLATION: sealed daily accuracy proof cannot be modified');
        END;
        """)

        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS daily_proof_immutable_delete
        BEFORE DELETE ON daily_accuracy_proof_ledger
        BEGIN
            SELECT RAISE(ABORT, 'IMMUTABLE PROOF LEDGER VIOLATION: sealed daily accuracy proof cannot be deleted');
        END;
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS source_trust_history (
            as_of_date         TEXT NOT NULL,
            source_name        TEXT NOT NULL,
            sector             TEXT NOT NULL DEFAULT 'ALL',
            trust_score        REAL NOT NULL,
            accuracy_pts       REAL NOT NULL,
            recall_pts         REAL NOT NULL,
            speed_pts          REAL NOT NULL,
            snr_pts            REAL NOT NULL,
            uptime_pts         REAL NOT NULL,
            n_forward_grades   INTEGER NOT NULL DEFAULT 0,
            n_pre_move_catches INTEGER NOT NULL DEFAULT 0,
            recorded_at        TEXT NOT NULL,
            PRIMARY KEY (as_of_date, source_name, sector)
        );
        """)

        cur.execute("CREATE INDEX IF NOT EXISTS idx_proof_ledger_date ON daily_accuracy_proof_ledger(proof_date DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_trust_hist_date ON source_trust_history(as_of_date DESC, trust_score DESC);")

        # Phase 6: Deep Quantitative Decomposition, Cross-Timezone Lead-Lag, Regime Bootstrap & Sentiment Drift
        cur.execute("""
        CREATE TABLE IF NOT EXISTS company_factor_models (
            company_id              INTEGER PRIMARY KEY REFERENCES companies(id) ON DELETE CASCADE,
            ticker                  TEXT NOT NULL,
            as_of_date              TEXT NOT NULL,
            window_days             INTEGER NOT NULL DEFAULT 252,
            alpha                   REAL NOT NULL DEFAULT 0.0,
            beta_index              REAL NOT NULL DEFAULT 0.0,
            beta_brent              REAL NOT NULL DEFAULT 0.0,
            beta_us10y              REAL NOT NULL DEFAULT 0.0,
            beta_fx                 REAL NOT NULL DEFAULT 0.0,
            fx_series_key           TEXT NOT NULL DEFAULT 'DXY',
            beta_copper             REAL NOT NULL DEFAULT 0.0,
            r_squared               REAL NOT NULL DEFAULT 0.0,
            resid_std_pct           REAL NOT NULL DEFAULT 0.0,
            latest_total_1d_pct     REAL,
            latest_market_1d_pct    REAL,
            latest_macro_1d_pct     REAL,
            latest_news_resid_1d_pct REAL,
            resid_zscore            REAL,
            n_obs                   INTEGER NOT NULL DEFAULT 0,
            computed_at             TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS cross_timezone_lead_lag (
            pair_key                TEXT PRIMARY KEY,
            leader_ticker           TEXT NOT NULL,
            follower_ticker         TEXT NOT NULL,
            leader_hub              TEXT NOT NULL,
            follower_hub            TEXT NOT NULL,
            relation_type           TEXT NOT NULL,
            trigger_dir             TEXT NOT NULL,
            n_events                INTEGER NOT NULL DEFAULT 0,
            avg_next_excess_pct     REAL,
            median_next_excess_pct  REAL,
            hit_rate_pct            REAL,
            p_value                 REAL,
            corr_30d                REAL,
            corr_252d               REAL,
            corr_delta              REAL,
            is_decoupled            INTEGER NOT NULL DEFAULT 0,
            computed_at             TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS regime_bootstrap_stats (
            company_id              INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            ticker                  TEXT NOT NULL,
            regime_key              TEXT NOT NULL,
            n_days                  INTEGER NOT NULL DEFAULT 0,
            p05_5d                  REAL,
            p10_5d                  REAL,
            p50_5d                  REAL,
            p90_5d                  REAL,
            p05_20d                 REAL,
            p50_20d                 REAL,
            p90_20d                 REAL,
            computed_at             TEXT NOT NULL,
            PRIMARY KEY (company_id, regime_key)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS sentiment_momentum_daily (
            entity_type             TEXT NOT NULL,
            entity_key              TEXT NOT NULL,
            as_of_date              TEXT NOT NULL,
            tone_7d                 REAL NOT NULL DEFAULT 0.0,
            tone_30d                REAL NOT NULL DEFAULT 0.0,
            tone_delta              REAL NOT NULL DEFAULT 0.0,
            n_7d                    INTEGER NOT NULL DEFAULT 0,
            n_30d                   INTEGER NOT NULL DEFAULT 0,
            inflection_label        TEXT NOT NULL DEFAULT 'STEADY',
            engine                  TEXT NOT NULL DEFAULT 'deterministic',
            computed_at             TEXT NOT NULL,
            PRIMARY KEY (entity_type, entity_key)
        );
        """)

        cur.execute("CREATE INDEX IF NOT EXISTS idx_factor_resid_z ON company_factor_models(resid_zscore);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_lead_lag_sig ON cross_timezone_lead_lag(p_value, n_events DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_lead_lag_decouple ON cross_timezone_lead_lag(is_decoupled, corr_delta);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_sent_mom_delta ON sentiment_momentum_daily(entity_type, tone_delta);")

        # Phase 7: Immutable Daily Dummy-$100 Simulation & Outcome Diary
        cur.execute("""
        CREATE TABLE IF NOT EXISTS daily_dummy_picks (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            pick_date               TEXT NOT NULL,
            slot_type               TEXT NOT NULL DEFAULT 'LONG' CHECK (slot_type IN ('LONG', 'WATCH_OUT')),
            target_date             TEXT NOT NULL,
            company_id              INTEGER REFERENCES companies(id) ON DELETE SET NULL,
            ticker                  TEXT NOT NULL,
            company_name            TEXT NOT NULL,
            hub                     TEXT NOT NULL DEFAULT 'US',
            currency                TEXT NOT NULL DEFAULT 'USD',
            direction               TEXT NOT NULL CHECK (direction IN ('TAILWIND', 'HEADWIND', 'CASH')),
            stake_usd               REAL NOT NULL DEFAULT 100.0,
            entry_date              TEXT NOT NULL,
            entry_price             REAL,
            benchmark_series_key    TEXT NOT NULL DEFAULT 'IDX_GSPC',
            benchmark_entry_price   REAL,
            dossier_id              INTEGER,
            hypothesis_id           INTEGER,
            confidence_score        REAL NOT NULL DEFAULT 0.0,
            confidence_label        TEXT NOT NULL DEFAULT 'Weak',
            confluence_score        INTEGER NOT NULL DEFAULT 0,
            priced_in_status        TEXT NOT NULL DEFAULT '',
            earnings_warning        INTEGER NOT NULL DEFAULT 0,
            finbert_tone_7d         REAL,
            predicted_low_usd       REAL,
            predicted_high_usd      REAL,
            reason_summary          TEXT NOT NULL,
            evidence_json           TEXT NOT NULL DEFAULT '[]',
            status                  TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'GRADED', 'CASH')),
            exit_date               TEXT,
            exit_price              REAL,
            benchmark_exit_price    REAL,
            actual_return_pct       REAL,
            benchmark_return_pct    REAL,
            alpha_pct               REAL,
            final_value_usd         REAL,
            profit_usd              REAL,
            verdict                 TEXT NOT NULL DEFAULT 'PENDING' CHECK (verdict IN ('PENDING', 'RIGHT', 'MISS', 'FLAT', 'CASH')),
            actual_summary          TEXT NOT NULL DEFAULT '',
            entry_hash              TEXT NOT NULL,
            created_at              TEXT NOT NULL,
            graded_at               TEXT,
            UNIQUE(pick_date, slot_type)
        );
        """)

        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS daily_dummy_picks_immutable_update
        BEFORE UPDATE ON daily_dummy_picks
        BEGIN
            SELECT CASE
                WHEN OLD.status = 'GRADED' THEN
                    RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: graded prediction cannot be altered')
                WHEN OLD.pick_date != NEW.pick_date
                  OR OLD.slot_type != NEW.slot_type
                  OR OLD.target_date != NEW.target_date
                  OR IFNULL(OLD.ticker, '') != IFNULL(NEW.ticker, '')
                  OR OLD.direction != NEW.direction
                  OR OLD.stake_usd != NEW.stake_usd
                  OR OLD.entry_date != NEW.entry_date
                  OR IFNULL(OLD.entry_price, -1) != IFNULL(NEW.entry_price, -1)
                  OR OLD.benchmark_series_key != NEW.benchmark_series_key
                  OR IFNULL(OLD.benchmark_entry_price, -1) != IFNULL(NEW.benchmark_entry_price, -1)
                  OR OLD.reason_summary != NEW.reason_summary
                  OR OLD.confidence_score != NEW.confidence_score
                  OR IFNULL(OLD.predicted_low_usd, -1) != IFNULL(NEW.predicted_low_usd, -1)
                  OR IFNULL(OLD.predicted_high_usd, -1) != IFNULL(NEW.predicted_high_usd, -1)
                  OR OLD.entry_hash != NEW.entry_hash
                  OR OLD.created_at != NEW.created_at THEN
                    RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: locked prediction fields cannot be modified')
            END;
        END;
        """)

        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS daily_dummy_picks_immutable_delete
        BEFORE DELETE ON daily_dummy_picks
        BEGIN
            SELECT RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: daily simulation log cannot be deleted');
        END;
        """)

        cur.execute("CREATE INDEX IF NOT EXISTS idx_dummy_picks_date ON daily_dummy_picks(pick_date DESC, slot_type);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dummy_picks_status ON daily_dummy_picks(status, target_date);")

        # Phase 7B: Multi-company immutable daily dummy basket (Top 5 Likely Up + Top 5 Watch Out)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS daily_dummy_basket (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            pick_date               TEXT NOT NULL,
            slot_type               TEXT NOT NULL CHECK (slot_type IN ('LONG', 'WATCH_OUT')),
            rank_num                INTEGER NOT NULL CHECK (rank_num BETWEEN 1 AND 10),
            target_date             TEXT NOT NULL,
            company_id              INTEGER REFERENCES companies(id) ON DELETE SET NULL,
            ticker                  TEXT NOT NULL,
            company_name            TEXT NOT NULL,
            hub                     TEXT NOT NULL DEFAULT 'US',
            sector                  TEXT NOT NULL DEFAULT '',
            currency                TEXT NOT NULL DEFAULT 'USD',
            direction               TEXT NOT NULL CHECK (direction IN ('TAILWIND', 'HEADWIND', 'CASH')),
            stake_usd               REAL NOT NULL DEFAULT 100.0,
            entry_date              TEXT NOT NULL,
            entry_price             REAL,
            benchmark_series_key    TEXT NOT NULL DEFAULT 'IDX_GSPC',
            benchmark_entry_price   REAL,
            dossier_id              INTEGER,
            hypothesis_id           INTEGER,
            confidence_score        REAL NOT NULL DEFAULT 0.0,
            confidence_label        TEXT NOT NULL DEFAULT 'Weak',
            confluence_score        INTEGER NOT NULL DEFAULT 0,
            priced_in_status        TEXT NOT NULL DEFAULT '',
            earnings_warning        INTEGER NOT NULL DEFAULT 0,
            finbert_tone_7d         REAL,
            expected_lo_pct         REAL,
            expected_hi_pct         REAL,
            predicted_low_usd       REAL,
            predicted_high_usd      REAL,
            reason_summary          TEXT NOT NULL,
            evidence_json           TEXT NOT NULL DEFAULT '[]',
            status                  TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'GRADED', 'CASH')),
            exit_date               TEXT,
            exit_price              REAL,
            benchmark_exit_price    REAL,
            actual_return_pct       REAL,
            benchmark_return_pct    REAL,
            alpha_pct               REAL,
            final_value_usd         REAL,
            profit_usd              REAL,
            verdict                 TEXT NOT NULL DEFAULT 'PENDING' CHECK (verdict IN ('PENDING', 'RIGHT', 'MISS', 'FLAT', 'CASH')),
            actual_summary          TEXT NOT NULL DEFAULT '',
            entry_hash              TEXT NOT NULL,
            created_at              TEXT NOT NULL,
            graded_at               TEXT,
            UNIQUE(pick_date, slot_type, rank_num)
        );
        """)

        cur.execute("DROP TRIGGER IF EXISTS daily_dummy_basket_immutable_update;")
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS daily_dummy_basket_immutable_update
        BEFORE UPDATE ON daily_dummy_basket
        BEGIN
            SELECT CASE
                WHEN OLD.pick_date != NEW.pick_date
                  OR OLD.slot_type != NEW.slot_type
                  OR OLD.rank_num != NEW.rank_num
                  OR OLD.target_date != NEW.target_date
                  OR IFNULL(OLD.ticker, '') != IFNULL(NEW.ticker, '')
                  OR OLD.direction != NEW.direction
                  OR OLD.stake_usd != NEW.stake_usd
                  OR OLD.entry_date != NEW.entry_date
                  OR IFNULL(OLD.entry_price, -1) != IFNULL(NEW.entry_price, -1)
                  OR OLD.benchmark_series_key != NEW.benchmark_series_key
                  OR IFNULL(OLD.benchmark_entry_price, -1) != IFNULL(NEW.benchmark_entry_price, -1)
                  OR OLD.reason_summary != NEW.reason_summary
                  OR OLD.confidence_score != NEW.confidence_score
                  OR OLD.entry_hash != NEW.entry_hash
                  OR OLD.created_at != NEW.created_at THEN
                    RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: locked basket prediction fields cannot be modified')
                WHEN OLD.status = 'GRADED' AND (
                    IFNULL(OLD.exit_date, '') != IFNULL(NEW.exit_date, '')
                    OR IFNULL(OLD.exit_price, -1) != IFNULL(NEW.exit_price, -1)
                    OR IFNULL(OLD.actual_return_pct, -9999) != IFNULL(NEW.actual_return_pct, -9999)
                    OR IFNULL(OLD.profit_usd, -9999) != IFNULL(NEW.profit_usd, -9999)
                    OR OLD.verdict != NEW.verdict
                    OR IFNULL(OLD.graded_at, '') != IFNULL(NEW.graded_at, '')
                ) THEN
                    RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: graded basket 1D outcome cannot be altered')
                WHEN OLD.graded_5d_at IS NOT NULL AND (
                    IFNULL(OLD.ret_5d_pct, -9999) != IFNULL(NEW.ret_5d_pct, -9999)
                    OR IFNULL(OLD.verdict_5d, '') != IFNULL(NEW.verdict_5d, '')
                ) THEN
                    RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: graded basket 5D outcome cannot be altered')
                WHEN OLD.graded_20d_at IS NOT NULL AND (
                    IFNULL(OLD.ret_20d_pct, -9999) != IFNULL(NEW.ret_20d_pct, -9999)
                    OR IFNULL(OLD.verdict_20d, '') != IFNULL(NEW.verdict_20d, '')
                ) THEN
                    RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: graded basket 20D outcome cannot be altered')
            END;
        END;
        """)

        # Phase 7C: User-Selected Daily Tracked Companies + Immutable Multi-Horizon Predictions
        cur.execute("""
        CREATE TABLE IF NOT EXISTS daily_custom_watchlist (
            ticker      TEXT PRIMARY KEY,
            company_id  INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            active      INTEGER NOT NULL DEFAULT 1,
            added_at    TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS daily_custom_predictions (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            pick_date               TEXT NOT NULL,
            target_date             TEXT NOT NULL,
            company_id              INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
            ticker                  TEXT NOT NULL,
            company_name            TEXT NOT NULL,
            hub                     TEXT NOT NULL DEFAULT 'US',
            sector                  TEXT NOT NULL DEFAULT '',
            currency                TEXT NOT NULL DEFAULT 'USD',
            direction               TEXT NOT NULL CHECK (direction IN ('TAILWIND', 'HEADWIND', 'MIXED')),
            signal_source           TEXT NOT NULL DEFAULT 'dossier',
            entry_date              TEXT NOT NULL,
            entry_price             REAL,
            benchmark_series_key    TEXT NOT NULL DEFAULT 'IDX_GSPC',
            benchmark_entry_price   REAL,
            dossier_id              INTEGER,
            confidence_score        REAL NOT NULL DEFAULT 0.0,
            confidence_label        TEXT NOT NULL DEFAULT 'Weak',
            confluence_score        INTEGER NOT NULL DEFAULT 0,
            priced_in_status        TEXT NOT NULL DEFAULT '',
            earnings_warning        INTEGER NOT NULL DEFAULT 0,
            finbert_tone_7d         REAL,
            expected_lo_pct         REAL,
            expected_hi_pct         REAL,
            predicted_low_usd       REAL,
            predicted_high_usd      REAL,
            reason_summary          TEXT NOT NULL,
            counter_thesis          TEXT NOT NULL DEFAULT '',
            analog_note             TEXT NOT NULL DEFAULT '',
            evidence_json           TEXT NOT NULL DEFAULT '[]',
            status                  TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'GRADED')),
            exit_date               TEXT,
            exit_price              REAL,
            benchmark_exit_price    REAL,
            actual_return_pct       REAL,
            benchmark_return_pct    REAL,
            alpha_pct               REAL,
            final_value_usd         REAL,
            profit_usd              REAL,
            verdict                 TEXT NOT NULL DEFAULT 'PENDING' CHECK (verdict IN ('PENDING', 'RIGHT', 'MISS', 'FLAT', 'NEUTRAL')),
            actual_summary          TEXT NOT NULL DEFAULT '',
            graded_at               TEXT,
            ret_5d_pct              REAL,
            bench_5d_pct            REAL,
            alpha_5d_pct            REAL,
            verdict_5d              TEXT NOT NULL DEFAULT 'PENDING',
            graded_5d_at            TEXT,
            ret_20d_pct             REAL,
            bench_20d_pct           REAL,
            alpha_20d_pct           REAL,
            verdict_20d             TEXT NOT NULL DEFAULT 'PENDING',
            graded_20d_at           TEXT,
            entry_hash              TEXT NOT NULL,
            created_at              TEXT NOT NULL,
            UNIQUE(pick_date, ticker)
        );
        """)

        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS daily_custom_pred_immutable_update
        BEFORE UPDATE ON daily_custom_predictions
        BEGIN
            SELECT CASE
                WHEN OLD.pick_date != NEW.pick_date
                  OR OLD.target_date != NEW.target_date
                  OR OLD.ticker != NEW.ticker
                  OR OLD.direction != NEW.direction
                  OR OLD.entry_date != NEW.entry_date
                  OR IFNULL(OLD.entry_price, -1) != IFNULL(NEW.entry_price, -1)
                  OR OLD.reason_summary != NEW.reason_summary
                  OR OLD.confidence_score != NEW.confidence_score
                  OR OLD.entry_hash != NEW.entry_hash
                  OR OLD.created_at != NEW.created_at THEN
                    RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: locked custom prediction fields cannot be modified')
                WHEN OLD.status = 'GRADED' AND (
                    IFNULL(OLD.exit_date, '') != IFNULL(NEW.exit_date, '')
                    OR IFNULL(OLD.actual_return_pct, -9999) != IFNULL(NEW.actual_return_pct, -9999)
                    OR OLD.verdict != NEW.verdict
                    OR IFNULL(OLD.graded_at, '') != IFNULL(NEW.graded_at, '')
                ) THEN
                    RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: graded custom 1D outcome cannot be altered')
                WHEN OLD.graded_5d_at IS NOT NULL AND IFNULL(OLD.ret_5d_pct, -9999) != IFNULL(NEW.ret_5d_pct, -9999) THEN
                    RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: graded custom 5D outcome cannot be altered')
                WHEN OLD.graded_20d_at IS NOT NULL AND IFNULL(OLD.ret_20d_pct, -9999) != IFNULL(NEW.ret_20d_pct, -9999) THEN
                    RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: graded custom 20D outcome cannot be altered')
            END;
        END;
        """)

        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS daily_custom_pred_immutable_delete
        BEFORE DELETE ON daily_custom_predictions
        BEGIN
            SELECT RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: custom prediction log cannot be deleted');
        END;
        """)

        cur.execute("CREATE INDEX IF NOT EXISTS idx_custom_pred_date ON daily_custom_predictions(pick_date DESC, ticker);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_custom_pred_status ON daily_custom_predictions(status, target_date);")
        # V8 composite query-speed indexes
        cur.execute("CREATE INDEX IF NOT EXISTS idx_links_co_conf ON event_company_links(company_id, match_confidence DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dossiers_co_dir_dt ON causal_dossiers(company_id, direction, created_at DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_grades_hz_hit ON hypothesis_grades(horizon_days, hit_bool);")

        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS daily_dummy_basket_immutable_delete
        BEFORE DELETE ON daily_dummy_basket
        BEGIN
            SELECT RAISE(ABORT, 'IMMUTABLE DAILY SIM VIOLATION: daily basket log cannot be deleted');
        END;
        """)

        cur.execute("CREATE INDEX IF NOT EXISTS idx_dummy_basket_date ON daily_dummy_basket(pick_date DESC, slot_type, rank_num);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dummy_basket_status ON daily_dummy_basket(status, target_date);")

        cur.execute("CREATE INDEX IF NOT EXISTS idx_eod_attr_date ON eod_move_attributions(move_date DESC, attribution_status);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_src_reg_stage ON source_registry(lifecycle_stage, sector);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_src_logs_name ON source_fetch_logs(source_name, checked_at DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_base_rates_co ON historical_analog_base_rates(company_id, macro_series_key);")

        # Idempotent additive column upgrades for Phase 4A on existing SQLite DBs
        def _ensure_col(tbl: str, col: str, col_def: str) -> None:
            existing = {str(r[1]) for r in cur.execute(f"PRAGMA table_info({tbl})").fetchall()}
            if col not in existing:
                cur.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} {col_def};")

        _ensure_col("event_clusters", "novelty_score", "INTEGER NOT NULL DEFAULT 100")
        _ensure_col("event_clusters", "novelty_tier", "TEXT NOT NULL DEFAULT 'FIRST_SHOCK'")
        _ensure_col("event_clusters", "finbert_label", "TEXT NOT NULL DEFAULT ''")
        _ensure_col("event_clusters", "finbert_score", "REAL")
        # Phase 7C additive multi-horizon + explanation columns on daily_dummy_basket
        _ensure_col("daily_dummy_basket", "counter_thesis", "TEXT NOT NULL DEFAULT ''")
        _ensure_col("daily_dummy_basket", "analog_note", "TEXT NOT NULL DEFAULT ''")
        _ensure_col("daily_dummy_basket", "ret_5d_pct", "REAL")
        _ensure_col("daily_dummy_basket", "bench_5d_pct", "REAL")
        _ensure_col("daily_dummy_basket", "alpha_5d_pct", "REAL")
        _ensure_col("daily_dummy_basket", "verdict_5d", "TEXT NOT NULL DEFAULT 'PENDING'")
        _ensure_col("daily_dummy_basket", "graded_5d_at", "TEXT")
        _ensure_col("daily_dummy_basket", "ret_20d_pct", "REAL")
        _ensure_col("daily_dummy_basket", "bench_20d_pct", "REAL")
        _ensure_col("daily_dummy_basket", "alpha_20d_pct", "REAL")
        _ensure_col("daily_dummy_basket", "verdict_20d", "TEXT NOT NULL DEFAULT 'PENDING'")
        _ensure_col("daily_dummy_basket", "graded_20d_at", "TEXT")
        _ensure_col("market_prices_daily", "sma_200", "REAL")
        _ensure_col("market_prices_daily", "dist_200d_pct", "REAL")
        _ensure_col("market_prices_daily", "pct_from_52w_high", "REAL")
        _ensure_col("causal_dossiers", "confluence_score", "INTEGER NOT NULL DEFAULT 0")
        _ensure_col("causal_dossiers", "confluence_layers_json", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_col("causal_dossiers", "signal_latency_hours", "REAL")
        _ensure_col("paper_hypotheses", "regime_tag", "TEXT NOT NULL DEFAULT 'UNKNOWN'")
        _ensure_col("paper_hypotheses", "confluence_score", "INTEGER NOT NULL DEFAULT 0")
        _ensure_col("paper_hypotheses", "signal_latency_hours", "REAL")

        # Indexes
        cur.execute("CREATE INDEX IF NOT EXISTS idx_betas_company ON company_macro_betas(company_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_tw_rev_company ON taiwan_monthly_revenue(company_id, ym DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_block_deals_co ON nse_block_deals(company_id, deal_date DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_signals_cluster ON raw_signals(event_cluster_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_signals_origin_pub ON raw_signals(source_origin, published_at DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_signals_title_norm ON raw_signals(title_norm);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_events_score_date ON event_clusters(status, market_impact_score DESC, event_date DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_macro_obs_date ON macro_observations(series_key, obs_date DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_companies_hub_sector ON companies(hub, sector);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_entity ON verification_audit(entity_type, entity_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_filings_company_date ON corporate_filings(company_id, filing_date DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_filings_auth_cat ON corporate_filings(authority, event_category, filing_date DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_insiders_company_date ON insider_transactions(company_id, tx_date DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_prices_company_date ON market_prices_daily(company_id, trade_date DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_earnings_company_date ON earnings_calendar(company_id, earnings_date DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_links_company ON event_company_links(company_id, match_confidence DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dossiers_company ON causal_dossiers(company_id, created_at DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_hypotheses_status ON paper_hypotheses(t0_status, status, locked_at DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_grades_horizon ON hypothesis_grades(horizon_days, hit_bool);")

        # FTS5 Virtual Tables
        cur.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS event_clusters_fts USING fts5(
            title, summary, hubs_json, sectors_json, macro_channels_json,
            content='event_clusters', content_rowid='id'
        );
        """)
        cur.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS raw_signals_fts USING fts5(
            title, summary, source_name, source_origin,
            content='raw_signals', content_rowid='rowid'
        );
        """)
        cur.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS companies_fts USING fts5(
            ticker, name, sector, sub_industry, aliases_json,
            content='companies', content_rowid='id'
        );
        """)

        # FTS5 Triggers — event_clusters
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS event_clusters_ai AFTER INSERT ON event_clusters BEGIN
            INSERT INTO event_clusters_fts(rowid, title, summary, hubs_json, sectors_json, macro_channels_json)
            VALUES (new.id, COALESCE(new.title, ''), COALESCE(new.summary, ''), COALESCE(new.hubs_json, ''), COALESCE(new.sectors_json, ''), COALESCE(new.macro_channels_json, ''));
        END;
        """)
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS event_clusters_ad AFTER DELETE ON event_clusters BEGIN
            INSERT INTO event_clusters_fts(event_clusters_fts, rowid, title, summary, hubs_json, sectors_json, macro_channels_json)
            VALUES ('delete', old.id, COALESCE(old.title, ''), COALESCE(old.summary, ''), COALESCE(old.hubs_json, ''), COALESCE(old.sectors_json, ''), COALESCE(old.macro_channels_json, ''));
        END;
        """)
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS event_clusters_au AFTER UPDATE ON event_clusters BEGIN
            INSERT INTO event_clusters_fts(event_clusters_fts, rowid, title, summary, hubs_json, sectors_json, macro_channels_json)
            VALUES ('delete', old.id, COALESCE(old.title, ''), COALESCE(old.summary, ''), COALESCE(old.hubs_json, ''), COALESCE(old.sectors_json, ''), COALESCE(old.macro_channels_json, ''));
            INSERT INTO event_clusters_fts(rowid, title, summary, hubs_json, sectors_json, macro_channels_json)
            VALUES (new.id, COALESCE(new.title, ''), COALESCE(new.summary, ''), COALESCE(new.hubs_json, ''), COALESCE(new.sectors_json, ''), COALESCE(new.macro_channels_json, ''));
        END;
        """)

        # FTS5 Triggers — raw_signals
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS raw_signals_ai AFTER INSERT ON raw_signals BEGIN
            INSERT INTO raw_signals_fts(rowid, title, summary, source_name, source_origin)
            VALUES (new.rowid, COALESCE(new.title, ''), COALESCE(new.summary, ''), COALESCE(new.source_name, ''), COALESCE(new.source_origin, ''));
        END;
        """)
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS raw_signals_ad AFTER DELETE ON raw_signals BEGIN
            INSERT INTO raw_signals_fts(raw_signals_fts, rowid, title, summary, source_name, source_origin)
            VALUES ('delete', old.rowid, COALESCE(old.title, ''), COALESCE(old.summary, ''), COALESCE(old.source_name, ''), COALESCE(old.source_origin, ''));
        END;
        """)
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS raw_signals_au AFTER UPDATE ON raw_signals BEGIN
            INSERT INTO raw_signals_fts(raw_signals_fts, rowid, title, summary, source_name, source_origin)
            VALUES ('delete', old.rowid, COALESCE(old.title, ''), COALESCE(old.summary, ''), COALESCE(old.source_name, ''), COALESCE(old.source_origin, ''));
            INSERT INTO raw_signals_fts(rowid, title, summary, source_name, source_origin)
            VALUES (new.rowid, COALESCE(new.title, ''), COALESCE(new.summary, ''), COALESCE(new.source_name, ''), COALESCE(new.source_origin, ''));
        END;
        """)

        # FTS5 Triggers — companies
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS companies_ai AFTER INSERT ON companies BEGIN
            INSERT INTO companies_fts(rowid, ticker, name, sector, sub_industry, aliases_json)
            VALUES (new.id, COALESCE(new.ticker, ''), COALESCE(new.name, ''), COALESCE(new.sector, ''), COALESCE(new.sub_industry, ''), COALESCE(new.aliases_json, ''));
        END;
        """)
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS companies_ad AFTER DELETE ON companies BEGIN
            INSERT INTO companies_fts(companies_fts, rowid, ticker, name, sector, sub_industry, aliases_json)
            VALUES ('delete', old.id, COALESCE(old.ticker, ''), COALESCE(old.name, ''), COALESCE(old.sector, ''), COALESCE(old.sub_industry, ''), COALESCE(old.aliases_json, ''));
        END;
        """)
        cur.execute("""
        CREATE TRIGGER IF NOT EXISTS companies_au AFTER UPDATE ON companies BEGIN
            INSERT INTO companies_fts(companies_fts, rowid, ticker, name, sector, sub_industry, aliases_json)
            VALUES ('delete', old.id, COALESCE(old.ticker, ''), COALESCE(old.name, ''), COALESCE(old.sector, ''), COALESCE(old.sub_industry, ''), COALESCE(old.aliases_json, ''));
            INSERT INTO companies_fts(rowid, ticker, name, sector, sub_industry, aliases_json)
            VALUES (new.id, COALESCE(new.ticker, ''), COALESCE(new.name, ''), COALESCE(new.sector, ''), COALESCE(new.sub_industry, ''), COALESCE(new.aliases_json, ''));
        END;
        """)

        conn.commit()
    finally:
        conn.close()

    try:
        st = os.stat(abs_target)
        with _INIT_LOCK:
            _INITIALIZED_DBS.add((abs_target, int(st.st_ino)))
    except OSError:
        pass
    return target


def _safe_fts_query(raw_query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]{2,}", str(raw_query or ""))
    if not tokens:
        return ""
    return " ".join(f'"{t}"*' for t in tokens[:8])


def search_events_fts(query: str, limit: int = 20, db_path: str = "") -> List[Dict[str, Any]]:
    fts_q = _safe_fts_query(query)
    if not fts_q:
        return []
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT e.*
            FROM event_clusters_fts f
            JOIN event_clusters e ON e.id = f.rowid
            WHERE event_clusters_fts MATCH ? AND e.status = 'active'
            ORDER BY bm25(event_clusters_fts), e.market_impact_score DESC, e.updated_at DESC
            LIMIT ?
            """,
            (fts_q, max(1, min(int(limit), 100))),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def search_companies_fts(query: str, limit: int = 20, db_path: str = "") -> List[Dict[str, Any]]:
    fts_q = _safe_fts_query(query)
    if not fts_q:
        return []
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT c.*
            FROM companies_fts f
            JOIN companies c ON c.id = f.rowid
            WHERE companies_fts MATCH ? AND c.active = 1
            ORDER BY bm25(companies_fts), c.ticker ASC
            LIMIT ?
            """,
            (fts_q, max(1, min(int(limit), 100))),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
