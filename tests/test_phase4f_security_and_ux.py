"""
Causal Lab — Phase 4F Meridian-Grade Security Middleware, Rate Limit, WAF & UX Test Suite.
Runs strictly under TESTING=1 with isolated temporary DBs.
"""

import pytest
from fastapi.testclient import TestClient

import app as _app_mod
import security
from db import init_db
from watchlist_seed import seed_watchlist


@pytest.fixture()
def sec_client(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_phase4f_sec.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    security.reset_security_state()
    init_db(db_file)
    seed_watchlist(db_file)
    return TestClient(_app_mod.app)


def test_security_headers_csp_and_static_cache(sec_client):
    r = sec_client.get("/")
    assert r.status_code == 200
    assert "Content-Security-Policy" in r.headers
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "camera=()" in (r.headers.get("Permissions-Policy") or "")
    assert r.headers.get("Cross-Origin-Opener-Policy") == "same-origin"
    assert r.headers.get("X-Frame-Options") == "DENY"

    # Static assets receive immutable 1-year cache headers
    r_js = sec_client.get("/static/ux.js")
    assert r_js.status_code == 200
    assert "immutable" in (r_js.headers.get("Cache-Control") or "")

    # PWA manifest & robots.txt & /health work cleanly
    assert sec_client.get("/health").status_code == 200
    assert sec_client.get("/manifest.json").status_code == 200
    r_rob = sec_client.get("/robots.txt")
    assert r_rob.status_code == 200
    assert "Disallow: /_internal/" in r_rob.text


def test_waf_probe_honeypot_method_and_scraper_shield(sec_client):
    # Vulnerability probes -> 404
    for probe in ("/.env", "/.git/config", "/wp-admin/install.php", "/phpmyadmin"):
        assert sec_client.get(probe).status_code == 404, f"Expected 404 on {probe}"

    # WAF attack payloads -> 403
    for attack in ("/?q=<script>alert(1)</script>", "/?q=1%20UNION%20SELECT%20*", "/?q=/etc/passwd"):
        assert sec_client.get(attack).status_code == 403, f"Expected 403 on {attack}"

    # Honeypot -> 403
    assert sec_client.get("/_internal/archive-dump").status_code == 403

    # Disallowed HTTP method -> 405
    assert sec_client.delete("/").status_code == 405

    # Oversized query string -> 414
    assert sec_client.get("/?q=" + "a" * 600).status_code == 414

    # Blocked scraper UAs -> 403 (while legitimate browsers & CausalLab UA allowed)
    assert sec_client.get("/", headers={"User-Agent": "GPTBot/1.0"}).status_code == 403
    assert sec_client.get("/", headers={"User-Agent": "python-requests/2.31.0"}).status_code == 403
    assert sec_client.get("/", headers={"User-Agent": "CausalLab/1.0"}).status_code == 200
    assert sec_client.get("/", headers={"User-Agent": "Mozilla/5.0 Chrome/125.0"}).status_code == 200


def test_sliding_window_rate_limiter_and_ux_chrome(sec_client):
    security.reset_security_state()
    for _ in range(3):
        assert security.check_rate_limit("unit_bucket", limit=3, window_sec=60.0) is True
    assert security.check_rate_limit("unit_bucket", limit=3, window_sec=60.0) is False

    # UX chrome present in rendered HTML
    r = sec_client.get("/")
    assert r.status_code == 200
    assert 'id="navProgressBar"' in r.text
    assert 'class="skip-link"' in r.text
    assert 'id="cmdOverlay"' in r.text
    assert 'type="speculationrules"' in r.text
    assert 'href="/manifest.json"' in r.text
    assert 'href="/_internal/archive-dump"' in r.text
    assert 'src="/static/ux.js' in r.text
