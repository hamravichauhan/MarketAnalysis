"""
Causal Lab — Phase 1 (Tier A++) Comprehensive Isolated Test Suite.

Enforces strict TESTING=1 isolation (never touches production data/causal_lab.db).
"""

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import config as _cfg
import db
import migrations
import verifier
from clusterer import cluster_unassigned_signals
from connectors.macro_feeds import (
    _upsert_series_and_obs,
    detect_macro_shocks,
    parse_frankfurter_rates,
    parse_fred_csv,
    parse_yahoo_v8_chart,
)
from connectors.upstream_feeds import (
    parse_extrovertnerd_json_feed,
    parse_extrovertnerd_sector_feed,
    parse_meridian_json_feed,
    parse_meridian_xml_feed,
)
from harvester import ingest_signal_records, tag_macro_channels
from impact import preview_exposed_companies, score_all_active_events
from watchlist_seed import COMPANIES_SEED, seed_watchlist


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    """Creates a strictly isolated temporary SQLite DB for every test."""
    test_db = str(tmp_path / "test_causal_lab.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", test_db)
    db.reset_init_db_cache()
    db.init_db(test_db, force=True)
    return test_db


# ---------------------------------------------------------------------------
# 1. Strict Test-DB Isolation Guard & SSRF Guard
# ---------------------------------------------------------------------------
def test_db_isolation_guard_blocks_production_path(monkeypatch):
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.delenv("CAUSAL_DB_PATH", raising=False)
    with pytest.raises(RuntimeError, match="TEST DB GUARD TRIPPED"):
        _cfg.get_db_path()

    with pytest.raises(RuntimeError, match="TEST DB GUARD TRIPPED"):
        _cfg.assert_test_db_isolated(_cfg.DEFAULT_DB_PATH)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost:8000/admin",
        "http://127.0.0.1/secret",
        "http://10.0.0.5/internal",
        "http://100.64.0.10/cgnat",
        "file:///etc/passwd",
        "https://user:pass@example.com/feed",
    ],
)
def test_ssrf_guard_blocks_unsafe_urls(bad_url):
    with pytest.raises(ValueError):
        db.resolve_and_validate_external_url(bad_url, require_https=False)


# ---------------------------------------------------------------------------
# 2. Reversible Migrations & Integrity Check
# ---------------------------------------------------------------------------
def test_migrations_up_and_down_preserve_integrity(isolated_db):
    seed_watchlist(isolated_db)
    res_up = migrations.up(isolated_db, create_backup=True)
    assert res_up["status"] == "applied"
    assert os.path.exists(res_up["backup_path"])

    # Idempotent re-run
    res_up2 = migrations.up(isolated_db, create_backup=False)
    assert res_up2["status"] == "already_applied"

    # Reversible down
    res_down = migrations.down(isolated_db, create_backup=True)
    assert res_down["status"] == "reverted"
    assert os.path.exists(res_down["backup_path"])

    conn = sqlite3.connect(isolated_db)
    try:
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        assert conn.execute("SELECT COUNT(*) FROM companies").fetchone()[0] == 150
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 3. 78-Company Global Exposure Graph Integrity (15 Sectors, 5 Hubs)
# ---------------------------------------------------------------------------
def test_watchlist_seed_48_companies_balanced_and_valid(isolated_db):
    res1 = seed_watchlist(isolated_db)
    assert res1["total_seeded"] == 150
    assert res1["inserted"] == 150

    # Idempotent second run
    res2 = seed_watchlist(isolated_db)
    assert res2["inserted"] == 0
    assert res2["updated"] == 150

    valid_benchmarks = {m["series_key"] for m in _cfg.MACRO_SERIES_REGISTRY}
    hub_counts = {}
    sectors_seen = set()
    for c in COMPANIES_SEED:
        hub_counts[c["hub"]] = hub_counts.get(c["hub"], 0) + 1
        sectors_seen.add(c["sector"])
        assert sum(c["revenue_geo"].values()) == 100, f"{c['ticker']} geo does not sum to 100"
        assert c["benchmark_series_key"] in valid_benchmarks, f"Bad benchmark on {c['ticker']}"
        for ch, w in c["macro_sensitivities"].items():
            assert ch in _cfg.MACRO_CHANNELS, f"Unknown channel {ch} on {c['ticker']}"
            assert w in (-2, -1, 1, 2), f"Invalid weight {w} on {c['ticker']}"

    assert len(sectors_seen) == 15
    assert hub_counts == {
        "US": 48,
        "INDIA": 42,
        "EUROPE": 26,
        "JAPAN_TW_KR": 22,
        "CHINA_HK": 12,
    }


# ---------------------------------------------------------------------------
# 4. Upstream & Macro Parsers + Z-Score Shock Detector
# ---------------------------------------------------------------------------
def test_upstream_feed_parsers():
    meridian_sample = {
        "version": "https://jsonfeed.org/version/1.1",
        "items": [{
            "id": "https://meridian-geo.ravichauhanbhai26.workers.dev/brief/hormuz-2026-12-26",
            "url": "https://meridian-geo.ravichauhanbhai26.workers.dev/brief/hormuz-2026-12-26",
            "title": "Tanker attack near Strait of Hormuz pushes Brent crude higher",
            "summary": "Shipping insurers raise war-risk premiums as oil tankers reroute.",
            "date_published": "2026-12-26",
            "tags": ["energy", "MENA", "IRN", "SAU"],
        }],
    }
    m_rows = parse_meridian_json_feed(meridian_sample)
    assert len(m_rows) == 1
    assert m_rows[0]["source_origin"] == "meridian"
    assert m_rows[0]["source_tier"] == 1

    xml_sample = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Meridian</title>
      <item><title>EU expands semiconductor export controls</title>
      <link>https://meridian-geo.ravichauhanbhai26.workers.dev/brief/eu-chips</link>
      <description>Dutch lithography curbs tightened.</description></item>
    </channel></rss>"""
    x_rows = parse_meridian_xml_feed(xml_sample, section_label="daily")
    assert len(x_rows) == 1
    assert x_rows[0]["upstream_section"] == "daily"

    en_json = {
        "items": [{
            "id": "rss_1",
            "url": "https://ravi486chauhan-new-gen-data.hf.space/story/rss_1",
            "external_url": "https://example.com/nvda-capex",
            "title": "Hyperscalers raise AI data center capex for Blackwell clusters",
            "summary": "Microsoft and Meta expand GPU server orders.",
            "date_published": "2026-12-26T10:00:00+00:00",
            "tags": ["AI & Innovation"],
        }]
    }
    assert len(parse_extrovertnerd_json_feed(en_json)) == 1

    en_sec = {
        "stories": [{
            "id": "hw_99",
            "title": "TSMC ramps 2nm wafer output for Apple and NVIDIA",
            "link": "https://example.com/tsmc-2nm",
            "why_it_matters": "Boosts foundry utilization and EUV lithography tool demand.",
            "category": "Hardware",
            "source": "Tom's Hardware",
            "harvested_at": "2026-12-26T11:00:00+00:00",
        }]
    }
    sec_rows = parse_extrovertnerd_sector_feed(en_sec, sector="hardware")
    assert len(sec_rows) == 1
    assert sec_rows[0]["upstream_section"] == "hardware"


def test_macro_parsers_and_zscore_shock_detector(isolated_db):
    # Synthetic 25-day Yahoo v8 series with a huge +7% spike on day 25
    base_dt = datetime(2026, 11, 1, 16, 0, tzinfo=timezone.utc)
    ts_list = []
    close_list = []
    for i in range(25):
        ts_list.append(int((base_dt + timedelta(days=i)).timestamp()))
        close_list.append(75.0 + (0.15 if i % 2 == 0 else -0.10) if i < 24 else 81.5)

    yahoo_payload = {
        "chart": {
            "result": [{
                "timestamp": ts_list,
                "indicators": {"quote": [{"close": close_list, "open": close_list, "high": close_list, "low": close_list, "volume": [1000] * 25}]},
            }]
        }
    }
    parsed = parse_yahoo_v8_chart(yahoo_payload)
    assert len(parsed) == 25
    assert parsed[-1]["zscore_20d"] is not None
    assert parsed[-1]["zscore_20d"] > 3.0

    # Persist into DB and verify synthetic shock detector fires
    brent_meta = [m for m in _cfg.MACRO_SERIES_REGISTRY if m["series_key"] == "BRENT"][0]
    conn = db.get_db_connection(isolated_db)
    try:
        _upsert_series_and_obs(conn, brent_meta, "https://query1.finance.yahoo.com/v8/finance/chart/BZ=F", parsed, db.utc_now_iso())
        conn.commit()
    finally:
        conn.close()

    shocks = detect_macro_shocks(db_path=isolated_db, z_threshold=2.0)
    assert len(shocks) == 1
    assert shocks[0]["forced_channel"] == "brent_crude"
    assert shocks[0]["forced_direction"] == "UP"

    # Frankfurter EUR/GBP inversion test
    fx_payload = {
        "rates": {
            "2026-12-23": {"INR": 85.0, "EUR": 0.95, "JPY": 155.0, "GBP": 0.80, "CNY": 7.20, "KRW": 1400.0},
            "2026-12-24": {"INR": 85.85, "EUR": 0.94, "JPY": 156.5, "GBP": 0.79, "CNY": 7.25, "KRW": 1410.0},
        }
    }
    fx_parsed = parse_frankfurter_rates(fx_payload)
    assert abs(fx_parsed["EUR_USD"][0]["value"] - round(1.0 / 0.95, 4)) < 1e-4
    assert fx_parsed["USD_INR"][-1]["change_1d_pct"] == pytest.approx(1.0, abs=0.01)

    # FRED CSV parser test
    fred_csv = "observation_date,DGS10\n2026-12-22,4.25\n2026-12-23,.\n2026-12-24,4.35\n"
    fred_rows = parse_fred_csv(fred_csv)
    assert len(fred_rows) == 2
    assert fred_rows[-1]["value"] == 4.35


# ---------------------------------------------------------------------------
# 5. Directional Channel Tagging, Clustering, Convergence & Exposure Preview
# ---------------------------------------------------------------------------
def test_directional_channels_clustering_convergence_and_exposure_preview(isolated_db):
    seed_watchlist(isolated_db)

    chs_up, dirs_up = tag_macro_channels("Brent crude oil surges 6% after tanker attack near Strait of Hormuz")
    assert "brent_crude" in chs_up
    assert dirs_up["brent_crude"] == "UP"

    chs_dn, dirs_dn = tag_macro_channels("OPEC+ hikes output unexpectedly, Brent crude plunges 5%")
    assert dirs_dn["brent_crude"] == "DOWN"

    # Feed two cross-origin stories about the same Hormuz Brent spike
    records = [
        {
            "source_origin": "meridian",
            "source_name": "Meridian GEO",
            "source_tier": 1,
            "url": "https://meridian-geo.ravichauhanbhai26.workers.dev/brief/hormuz-brent-spike",
            "title": "Strait of Hormuz tanker attack sends Brent crude oil surging sharply",
            "summary": "Iranian naval tensions disrupt oil shipping in Hormuz, raising global crude prices.",
            "published_at": "2026-12-26T09:00:00+00:00",
            "upstream_tags": ["energy", "IRN", "IND"],
        },
        {
            "source_origin": "rss_market",
            "source_name": "Economic Times Markets",
            "source_tier": 2,
            "url": "https://economictimes.indiatimes.com/markets/hormuz-brent-crude-surges",
            "title": "Brent crude oil surges on Strait of Hormuz tanker attack, India refiners watch closely",
            "summary": "Indian airlines and oil marketing companies face higher crude input costs as Brent rises.",
            "published_at": "2026-12-26T10:30:00+00:00",
            "default_hub": "INDIA",
        },
        {
            "source_origin": "rss_market",
            "source_name": "Noise Feed",
            "source_tier": 2,
            "url": "https://example.com/horoscope-daily",
            "title": "Daily Horoscope and Bollywood Box Office Roundup",
            "summary": "Entertainment fluff",
            "published_at": "2026-12-26T11:00:00+00:00",
        },
    ]
    ing = ingest_signal_records(records, db_path=isolated_db)
    assert ing["inserted"] == 2
    assert ing["skipped_noise"] == 1

    cl = cluster_unassigned_signals(db_path=isolated_db)
    assert cl["created"] == 1
    assert cl["merged"] == 1

    sc = score_all_active_events(db_path=isolated_db)
    assert sc["scored"] == 1
    assert sc["high_impact"] == 1

    conn = db.get_db_connection(isolated_db)
    try:
        ev = dict(conn.execute("SELECT * FROM event_clusters LIMIT 1").fetchone())
    finally:
        conn.close()

    assert ev["convergent_origins_count"] == 2
    assert ev["market_impact_score"] >= 70

    exposed = preview_exposed_companies(ev, db_path=isolated_db, limit=12)
    by_ticker = {e["ticker"]: e for e in exposed}
    # Verify signed macro direction works: Brent UP -> ONGC/XOM TAILWIND, INDIGO/BPCL HEADWIND
    assert by_ticker["ONGC.NS"]["direction_hint"] == "TAILWIND"
    assert by_ticker["INDIGO.NS"]["direction_hint"] == "HEADWIND"
    assert by_ticker["BPCL.NS"]["direction_hint"] == "HEADWIND"


# ---------------------------------------------------------------------------
# 6. Strict Number & Date Lock Verifier
# ---------------------------------------------------------------------------
def test_number_and_date_lock_strips_hallucinated_claims(isolated_db):
    facts = [
        {"obs_date": "2026-12-24", "value": 74.50, "change_1d_pct": 3.20},
        {"revenue_usd": 130_500_000_000.0, "period": "2026-10-31"},
    ]
    signals = [
        {"title": "Brent rallies 3.2% to $74.50 on 2026-12-24", "summary": "NVIDIA annual revenue hit $130.5 billion."}
    ]

    claims = [
        "Brent closed at $74.50 (+3.2%) on 2026-12-24.",  # Grounded -> KEEP
        "Annual revenue reached $130.5 billion.",          # Grounded scaled -> KEEP
        "Stock is projected to surge 42.7% to $999.00.",   # Hallucinated numbers -> STRIP
        "Policy shift occurred on 2026-08-19.",            # Invented ISO date -> STRIP
    ]

    kept, status, stats = verifier.verify_claims_payload(
        claims, facts, signals, entity_type="test_dossier", entity_id="1", db_path=isolated_db
    )
    assert status == "stripped_partial"
    assert stats["kept"] == 2
    assert stats["stripped"] == 2
    assert len(kept) == 2

    conn = db.get_db_connection(isolated_db)
    try:
        audit_cnt = conn.execute("SELECT COUNT(*) FROM verification_audit WHERE entity_type = 'test_dossier'").fetchone()[0]
    finally:
        conn.close()
    assert audit_cnt == 4


# ---------------------------------------------------------------------------
# 7. FastAPI Editorial UI & JSON API Smoke Tests
# ---------------------------------------------------------------------------
def test_fastapi_routes_and_fts_search(isolated_db):
    import app as causal_app

    seed_watchlist(isolated_db)
    ingest_signal_records([{
        "source_origin": "meridian",
        "source_name": "Meridian GEO",
        "source_tier": 1,
        "url": "https://meridian-geo.ravichauhanbhai26.workers.dev/brief/asml-export-curbs",
        "title": "Netherlands and US tighten EUV semiconductor export controls affecting ASML and TSMC",
        "summary": "New export restrictions limit lithography shipments to China foundries.",
        "published_at": "2026-12-26T08:00:00+00:00",
        "upstream_tags": ["trade", "NLD", "USA", "CHN", "TWN"],
    }], db_path=isolated_db)
    cluster_unassigned_signals(db_path=isolated_db)
    score_all_active_events(db_path=isolated_db)

    with TestClient(causal_app.app) as client:
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        h_data = r_health.json()
        assert h_data["testing"] is True
        assert h_data["stats"]["companies"] == 150
        assert h_data["stats"]["events"] == 1

        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "NOT financial advice" in r_home.text
        assert "ASML" in r_home.text

        ev_slug = client.get("/api/v1/events").json()["events"][0]["slug"]
        r_ev = client.get(f"/events/{ev_slug}")
        assert r_ev.status_code == 200
        assert "ASML.AS" in r_ev.text

        for path in ("/macro", "/companies", "/companies/NVDA", "/companies/INDIGO.NS", "/methodology"):
            resp = client.get(path)
            assert resp.status_code == 200, f"Failed route {path}"

        r_search = client.get("/api/v1/search?q=lithography")
        assert r_search.status_code == 200
        assert len(r_search.json()["events"]) == 1

        r_co_search = client.get("/api/v1/search?q=IndiGo")
        assert r_co_search.status_code == 200
        assert r_co_search.json()["companies"][0]["ticker"] == "INDIGO.NS"
