"""
Causal Lab — Two-Part Website (Live Market Analyst & Compare Studio + Dataset Vault & Live Scoring)
Isolated Test Suite (TESTING=1). Never touches production data/causal_lab.db.
"""

import pytest
from fastapi.testclient import TestClient

import app as _app_mod
from db import get_db_connection, init_db, utc_now_iso
from watchlist_seed import seed_watchlist


@pytest.fixture()
def isolated_db(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_phase4d.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    init_db(db_file)
    seed_watchlist(db_file)

    conn = get_db_connection(db_file)
    try:
        now = utc_now_iso()
        nvda_id = conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()[0]
        tsm_id = conn.execute("SELECT id FROM companies WHERE ticker = 'TSM'").fetchone()[0]
        for idx, dt in enumerate(["2026-12-18", "2026-12-19", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"]):
            conn.execute(
                """
                INSERT INTO market_prices_daily (
                    company_id, trade_date, open_val, high_val, low_val, close_val, volume,
                    return_1d_pct, return_5d_pct, sma_200, dist_200d_pct, atr_14_pct, vol_ratio_20d, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (nvda_id, dt, 130 + idx, 132 + idx, 129 + idx, 131 + idx * 2, 1000000, 1.5, 6.2, 120.0, 12.5, 2.4, 1.2, now),
            )
            conn.execute(
                """
                INSERT INTO market_prices_daily (
                    company_id, trade_date, open_val, high_val, low_val, close_val, volume,
                    return_1d_pct, return_5d_pct, sma_200, dist_200d_pct, atr_14_pct, vol_ratio_20d, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (tsm_id, dt, 180 + idx, 182 + idx, 179 + idx, 181 + idx, 800000, 0.6, 2.8, 170.0, 9.4, 1.8, 1.0, now),
            )

        cur = conn.execute(
            """
            INSERT INTO event_clusters (
                slug, title, summary, event_date, market_impact_score, impact_tier,
                impact_breakdown_json, convergent_origins_count, source_origins_json,
                countries_json, hubs_json, sectors_json, commodities_json,
                macro_channels_json, channel_direction_json, source_count,
                novelty_score, novelty_tier, status, created_at, updated_at
            ) VALUES (
                'test-semi-boom', 'AI chip demand accelerates',
                '**BOTTOM LINE:** Cloud capex rises. **Impact:** Strong orders.',
                '2026-12-25', 82, 'HIGH', '{}', 2, '["meridian", "extrovertnerd"]',
                '["USA", "TWN"]', '["US", "JAPAN_TW_KR"]', '["Semiconductors"]', '[]',
                '["ai_datacenter_capex"]', '{"ai_datacenter_capex": "UP"}', 2,
                88, 'FIRST_SHOCK', 'active', ?, ?
            )
            """,
            (now, now),
        )
        cluster_id = cur.lastrowid

        conn.execute(
            """
            INSERT INTO raw_signals (
                id, source_origin, source_name, source_tier, url, title, summary,
                published_at, first_seen_at, title_norm, content_hash, event_cluster_id
            ) VALUES ('sig-1', 'extrovertnerd', 'ExtrovertNerd AI', 1, 'https://example.com/1',
                      'AI chip demand accelerates', 'Summary', ?, ?, 'ai chip demand accelerates', 'h1', ?)
            """,
            (now, now, cluster_id),
        )
        conn.execute(
            """
            INSERT INTO source_registry (
                name, url, origin, tier, hub, sector, lifecycle_stage, created_at, updated_at
            ) VALUES ('ExtrovertNerd AI', 'https://example.com/feed', 'extrovertnerd', 1, 'US', 'Semiconductors', 'ACTIVE', ?, ?)
            """,
            (now, now),
        )
        conn.execute(
            """
            INSERT INTO source_trust_scores (
                source_name, sector, as_of_date, trust_score, accuracy_pts, recall_pts,
                speed_pts, snr_pts, uptime_pts, n_pre_move_catches, recommendation, computed_at
            ) VALUES ('ExtrovertNerd AI', 'Semiconductors', '2026-12-25', 78.5, 24.0, 18.0, 17.5, 9.0, 10.0, 5, 'KEEP', ?)
            """,
            (now,),
        )
        l_cur = conn.execute(
            """
            INSERT INTO event_company_links (
                link_key, event_cluster_id, company_id, order_type, match_pathway,
                match_confidence, inferred_direction, source_origin, source_tier, created_at
            ) VALUES ('lk-1', ?, ?, '1ST_ORDER', 'direct_mention', 85, 'TAILWIND', 'extrovertnerd', 1, ?)
            """,
            (cluster_id, nvda_id, now),
        )
        link_id = l_cur.lastrowid

        d_cur = conn.execute(
            """
            INSERT INTO causal_dossiers (
                link_id, company_id, event_cluster_id, headline, direction, primary_mechanism,
                transmission_chain_json, priced_in_status, counter_thesis,
                invalidation_trigger, confluence_score, verification_status, created_at
            ) VALUES (?, ?, ?, 'AI chip demand accelerates', 'TAILWIND', 'Demand Surge', '[]', 'FRESH',
                      'Capex slows', 'Capex drops', 76, 'verified', ?)
            """,
            (link_id, nvda_id, cluster_id, now),
        )
        dossier_id = d_cur.lastrowid

        conn.execute(
            """
            INSERT INTO paper_hypotheses (
                dossier_id, company_id, ticker, hub, benchmark_series_key, locked_at,
                t0_status, t0_trade_date, stock_price_t0, benchmark_price_t0, direction,
                order_type, primary_mechanism, source_origin, source_tier, confluence_score
            ) VALUES (?, ?, 'NVDA', 'US', 'IDX_GSPC', ?, 'LOCKED', '2026-12-25', 135.0, 6000.0,
                      'TAILWIND', '1ST_ORDER', 'Demand Surge', 'extrovertnerd', 1, 76)
            """,
            (dossier_id, nvda_id, now),
        )
        conn.commit()
    finally:
        conn.close()
    return db_file


def test_two_part_navigation_and_markdown_sanitization(isolated_db):
    client = TestClient(_app_mod.app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    # 5-item primary navigation (desktop top bar + phone bottom bar) & self-hosted fonts
    for label in ("Today", "Companies", "Markets", "Labs", "Track record"):
        assert label in r_home.text
    assert 'class="nav-primary"' in r_home.text
    assert 'class="bottom-nav"' in r_home.text
    assert "/static/fonts/inter-var-latin.woff2" in r_home.text
    assert "/static/fonts/newsreader-logo-latin.woff2" in r_home.text
    assert "fonts.googleapis.com" not in r_home.text
    assert "**BOTTOM LINE:**" not in r_home.text
    assert "BOTTOM LINE:" in r_home.text

    # Verify self-hosted fonts are served cleanly
    assert client.get("/static/fonts/inter-var-latin.woff2").status_code == 200
    assert client.get("/static/fonts/newsreader-logo-latin.woff2").status_code == 200

    # Verify approved section placement across existing URLs (zero redirects)
    r_co = client.get("/dossiers")
    assert r_co.status_code == 200
    assert "All company impacts" in r_co.text
    assert "Filings" in r_co.text

    r_src = client.get("/sources")
    assert r_src.status_code == 200
    assert "News sources" in r_src.text
    assert "Daily proof" in r_src.text

    r_ds = client.get("/dataset")
    assert r_ds.status_code == 200
    assert "All tools" in r_ds.text
    r_ex = client.get("/explore")
    assert r_ex.status_code == 200
    assert "$100 fun tracker" in r_ex.text
    assert "Global Market Scoreboard &amp; Data" in r_ds.text
    assert "Best News Source for Each Company" in r_ds.text
    assert "All 15 Industries" in r_ds.text
    assert "Regions &amp; Countries" in r_ds.text
    assert "ExtrovertNerd AI" in r_ds.text


def test_compare_studio_all_four_lenses(isolated_db):
    client = TestClient(_app_mod.app)

    for url in (
        "/compare?view=thesis",
        "/compare?view=companies&t=NVDA&t=TSM&days=60",
        "/compare?view=sectors",
        "/compare?view=sources",
    ):
        resp = client.get(url)
        assert resp.status_code == 200, f"Failed {url}"

    assert client.get("/api/v1/compare/thesis").json()["summary"]["total"] == 1
    comp_json = client.get("/api/v1/compare/companies?t=NVDA&t=TSM&days=60").json()
    assert comp_json["selected_tickers"] == ["NVDA", "TSM"]
    assert comp_json["chart"]["type"] == "multiline"
    assert len(comp_json["chart"]["series"]) == 2

    sec_json = client.get("/api/v1/compare/sectors").json()
    assert len(sec_json["sectors"]) == 15
    assert len(sec_json["hubs"]) == 5
    assert len(sec_json["countries"]) >= 5

    src_json = client.get("/api/v1/compare/sources").json()
    assert any(row["ticker"] == "NVDA" and row["top_source"] == "ExtrovertNerd AI" for row in src_json["company_source_leaders"])


def test_dataset_explorer_whitelist_and_scoring_api(isolated_db):
    client = TestClient(_app_mod.app)

    ok = client.get("/api/v1/dataset/table/companies?q=NVDA")
    assert ok.status_code == 200
    assert ok.json()["total_matched"] >= 1

    bad = client.get("/api/v1/dataset/table/sqlite_master")
    assert bad.status_code == 400

    scoring = client.get("/api/v1/dataset/scoring")
    assert scoring.status_code == 200
    body = scoring.json()
    assert "sectors_and_countries" in body
    assert "sources" in body
