"""
Causal Lab — Build Step 2 (Today, 1-Minute Brief, Event Detail) Isolated Test Suite.
Verifies quality gate, zero padding, tied broad-impact grouping, Strong/Medium/Weak
match strength, no $100 teaser on Today, and zero raw enum leakage.
"""

from fastapi.testclient import TestClient

import app as _app_mod
from db import get_db_connection, init_db, utc_now_iso
from watchlist_seed import seed_watchlist


def test_today_quality_gate_no_padding_no_100_teaser_and_match_strength(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_step2_gate.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    init_db(db_file)
    seed_watchlist(db_file)

    now = utc_now_iso()
    conn = get_db_connection(db_file)
    try:
        nvda_id = conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()[0]
        # 1) Unlinked regulatory notice with high score -> MUST NOT become a Today company card, MUST stay in All stories
        conn.execute(
            """
            INSERT INTO event_clusters (
                slug, title, summary, event_date, market_impact_score, impact_tier,
                impact_breakdown_json, convergent_origins_count, source_origins_json,
                countries_json, hubs_json, sectors_json, commodities_json,
                macro_channels_json, channel_direction_json, source_count, status, created_at, updated_at
            ) VALUES (
                'sebi-recovery-notice', 'SEBI Release Order under Recovery Certificate 9999',
                'Administrative notice.', '2026-12-26', 88, 'HIGH', '{}', 1, '["rss_central_bank"]',
                '["IND"]', '["INDIA"]', '[]', '[]', '[]', '{}', 1, 'active', ?, ?
            )
            """,
            (now, now),
        )
        # 2) Real linked event with dossier & mechanism -> ONLY 1 passes (must NOT pad!)
        ev_id = conn.execute(
            """
            INSERT INTO event_clusters (
                slug, title, summary, event_date, market_impact_score, impact_tier,
                impact_breakdown_json, convergent_origins_count, source_origins_json,
                countries_json, hubs_json, sectors_json, commodities_json,
                macro_channels_json, channel_direction_json, source_count, status, created_at, updated_at
            ) VALUES (
                'chip-export-curb', 'New AI chip export rules target server accelerators',
                'Export curbs announced.', '2026-12-25', 75, 'HIGH', '{}', 1, '["extrovertnerd"]',
                '["USA"]', '["US"]', '["Semiconductors"]', '[]', '["semi_export_controls"]',
                '{"semi_export_controls":"UP"}', 1, 'active', ?, ?
            )
            """,
            (now, now),
        ).lastrowid
        lk_id = conn.execute(
            """
            INSERT INTO event_company_links (
                link_key, event_cluster_id, company_id, order_type, match_pathway,
                match_confidence, inferred_direction, source_origin, source_tier, created_at
            ) VALUES ('lk-s2-1', ?, ?, '1ST_ORDER', 'DIRECT_MENTION', 84, 'HEADWIND', 'extrovertnerd', 1, ?)
            """,
            (ev_id, nvda_id, now),
        ).lastrowid
        conn.execute(
            """
            INSERT INTO causal_dossiers (
                link_id, company_id, event_cluster_id, headline, direction, primary_mechanism,
                transmission_chain_json, priced_in_status, priced_in_5d_pct,
                counter_thesis, invalidation_trigger, confluence_score, verification_status, created_at
            ) VALUES (
                ?, ?, ?, 'New AI chip export rules target server accelerators', 'HEADWIND', 'EXPORT_RESTRICTION',
                '[{"step":1,"stage":"Event","detail":"New AI chip export rules"},{"step":2,"stage":"Macro","detail":"1ST_ORDER via DIRECT_MENTION (Export Controls)"},{"step":4,"stage":"Impact","detail":"Expected HEADWIND (Export Restriction) for NVDA (FRESH)."}]',
                'FRESH', 1.2, 'Licenses granted', 'Rules eased', 50, 'verified', ?
            )
            """,
            (lk_id, nvda_id, ev_id, now),
        )
        conn.commit()
    finally:
        conn.close()

    # Check helper directly: strictly 1 card returned (no padding!)
    cards = _app_mod._build_today_story_cards(max_cards=5, db_path=db_file)
    assert len(cards) == 1
    assert cards[0]["slug"] == "chip-export-curb"
    assert cards[0]["match_strength"] == "Strong"
    assert "not a chance of being right" in cards[0]["match_strength_tip"]
    # Zero raw enum tokens in cleaned why steps
    joined_why = " ".join(s["text"] for s in cards[0]["why_steps"])
    assert "1ST_ORDER" not in joined_why
    assert "DIRECT_MENTION" not in joined_why
    assert "(FRESH)" not in joined_why

    client = TestClient(_app_mod.app)
    r = client.get("/")
    assert r.status_code == 200
    assert "What moved markets" in r.text
    assert "New AI chip export rules target server accelerators" in r.text
    # Excluded SEBI notice remains in All stories below
    assert "SEBI Release Order under Recovery Certificate 9999" in r.text
    # No $100 teaser on Today home page
    assert "Just for Fun ($100)" not in r.text
    assert "Play $100 Race" not in r.text
    # Match strength shown cleanly
    assert "Match strength:" in r.text
    assert "Strong" in r.text
    assert "not a chance of being right" in r.text

    # Briefing & Event detail work cleanly with Strong/Medium/Weak labels
    r_br = client.get("/briefing")
    assert r_br.status_code == 200
    assert "1-minute brief" in r_br.text
    assert "Match strength:" in r_br.text

    r_ev = client.get("/events/chip-export-curb")
    assert r_ev.status_code == 200
    assert "Likely Pressure" in r_ev.text


def test_today_broad_impact_groups_tied_companies_by_industry(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_step2_broad.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    init_db(db_file)
    seed_watchlist(db_file)

    now = utc_now_iso()
    conn = get_db_connection(db_file)
    try:
        ev_id = conn.execute(
            """
            INSERT INTO event_clusters (
                slug, title, summary, event_date, market_impact_score, impact_tier,
                impact_breakdown_json, convergent_origins_count, source_origins_json,
                countries_json, hubs_json, sectors_json, commodities_json,
                macro_channels_json, channel_direction_json, source_count, status, created_at, updated_at
            ) VALUES (
                'rbi-bulletin-broad', 'RBI Bulletin highlights tighter liquidity',
                'Broad rate impact across Indian equities.', '2026-12-24', 65, 'MEDIUM', '{}', 1,
                '["rss_central_bank"]', '["IND"]', '["INDIA"]', '["Banking"]', '[]',
                '["central_bank_rates"]', '{"central_bank_rates":"UP"}', 1, 'active', ?, ?
            )
            """,
            (now, now),
        ).lastrowid
        # Link 6 companies ALL tied at 79/100 (Medium)
        cos = conn.execute("SELECT id, ticker FROM companies WHERE active = 1 ORDER BY id ASC LIMIT 6").fetchall()
        for idx, co in enumerate(cos):
            lk_id = conn.execute(
                """
                INSERT INTO event_company_links (
                    link_key, event_cluster_id, company_id, order_type, match_pathway,
                    match_confidence, inferred_direction, source_origin, source_tier, created_at
                ) VALUES (?, ?, ?, '2ND_ORDER', 'DIRECT_CHANNEL', 79, 'HEADWIND', 'rss_central_bank', 1, ?)
                """,
                (f"lk-broad-{idx}", ev_id, co["id"], now),
            ).lastrowid
            conn.execute(
                """
                INSERT INTO causal_dossiers (
                    link_id, company_id, event_cluster_id, headline, direction, primary_mechanism,
                    transmission_chain_json, priced_in_status, counter_thesis, invalidation_trigger,
                    confluence_score, verification_status, created_at
                ) VALUES (?, ?, ?, 'RBI Bulletin highlights tighter liquidity', 'HEADWIND', 'RATE_SENSITIVITY',
                          '[{"step":1,"stage":"Event","detail":"RBI Bulletin"},{"step":2,"stage":"Macro","detail":"Higher rates"},{"step":4,"stage":"Impact","detail":"Margin pressure"}]',
                          'FRESH', 'Rates ease', 'Policy shifts', 25, 'verified', ?)
                """,
                (lk_id, co["id"], ev_id, now),
            )
        conn.commit()
    finally:
        conn.close()

    cards = _app_mod._build_today_story_cards(max_cards=5, db_path=db_file)
    assert len(cards) == 1
    assert cards[0]["is_broad_impact"] is True
    assert cards[0]["top_companies"] == []
    assert cards[0]["match_strength"] == "Medium"
    assert len(cards[0]["industry_groups"]) >= 1

    client = TestClient(_app_mod.app)
    r = client.get("/")
    assert r.status_code == 200
    assert "Broad impact: 6 companies" in r.text
    assert "/events/rbi-bulletin-broad#companies" in r.text

    r_ev = client.get("/events/rbi-bulletin-broad")
    assert r_ev.status_code == 200
    assert "Broad impact: 6 companies (grouped by industry)" in r_ev.text


def test_step3_companies_section_verdict_clean_chain_and_match_strength(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_step3_co.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    init_db(db_file)
    seed_watchlist(db_file)

    now = utc_now_iso()
    conn = get_db_connection(db_file)
    try:
        nvda_id = conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()[0]
        conn.execute(
            """
            INSERT INTO market_prices_daily (
                company_id, trade_date, open_val, high_val, low_val, close_val, volume,
                return_1d_pct, return_5d_pct, excess_5d_vs_bench_pct, atr_14_pct, vol_ratio_20d, fetched_at
            ) VALUES (?, '2026-12-24', 140.0, 143.0, 139.0, 141.83, 1000000, 0.72, 2.95, 1.8, 4.9, 1.1, ?)
            """,
            (nvda_id, now),
        )
        ev_id = conn.execute(
            """
            INSERT INTO event_clusters (
                slug, title, summary, event_date, market_impact_score, impact_tier,
                impact_breakdown_json, convergent_origins_count, source_origins_json,
                countries_json, hubs_json, sectors_json, commodities_json,
                macro_channels_json, channel_direction_json, source_count, status, created_at, updated_at
            ) VALUES (
                'nvda-entity-list', 'US adds three AI firms to Entity List', 'Chip rules tightened.',
                '2026-12-21', 64, 'MEDIUM', '{}', 1, '["extrovertnerd"]', '["USA"]', '["US"]',
                '["Semiconductors"]', '[]', '["semi_export_controls"]', '{"semi_export_controls":"UP"}',
                1, 'active', ?, ?
            )
            """,
            (now, now),
        ).lastrowid
        lk_id = conn.execute(
            """
            INSERT INTO event_company_links (
                link_key, event_cluster_id, company_id, order_type, match_pathway,
                match_confidence, inferred_direction, source_origin, source_tier, created_at
            ) VALUES ('lk-s3-1', ?, ?, '1ST_ORDER', 'DIRECT_MENTION', 84, 'MIXED', 'extrovertnerd', 1, ?)
            """,
            (ev_id, nvda_id, now),
        ).lastrowid
        dos_id = conn.execute(
            """
            INSERT INTO causal_dossiers (
                link_id, company_id, event_cluster_id, headline, direction, primary_mechanism,
                transmission_chain_json, priced_in_status, priced_in_5d_pct,
                counter_thesis, invalidation_trigger, confluence_score, verification_status, created_at
            ) VALUES (
                ?, ?, ?, 'US adds three AI firms to Entity List', 'MIXED', 'DEMAND_SURGE',
                '[{"step":1,"stage":"Event","detail":"US adds three AI firms to Entity List"},{"step":2,"stage":"Macro / Industry Channel","detail":"1ST_ORDER via DIRECT_MENTION (Semiconductor Export Controls)"},{"step":3,"stage":"Company P&L Line","detail":"Verified exposure mix: US 47%, ROW 26%, CHINA 13%."},{"step":4,"stage":"Expected Impact","detail":"Expected MIXED (Demand Surge) for NVDA (FRESH)."}]',
                'FRESH', 2.95, 'Other buyers absorb chips', 'Orders decelerate', 50, 'verified', ?
            )
            """,
            (lk_id, nvda_id, ev_id, now),
        ).lastrowid
        conn.commit()
    finally:
        conn.close()

    client = TestClient(_app_mod.app)

    # Company page: answer-first verdict, clean steps (zero raw enums), proper geo labels, no tabs inside tabs
    r_nvda = client.get("/companies/NVDA")
    assert r_nvda.status_code == 200
    assert "Our read" in r_nvda.text
    assert "US adds three AI firms to Entity List" in r_nvda.text
    assert "Match strength:" in r_nvda.text
    assert "Strong" in r_nvda.text
    assert "What would prove this wrong?" in r_nvda.text
    assert "Where sales come from" in r_nvda.text
    assert "Rest of world" in r_nvda.text
    assert "1ST_ORDER" not in r_nvda.text
    assert "DIRECT_MENTION" not in r_nvda.text
    assert "(FRESH)" not in r_nvda.text
    assert "Compare with Competitors" in r_nvda.text
    assert "Supply Chain &amp; Connected Companies" in r_nvda.text

    # Companies directory, All company impacts, Dossier detail, and Filings
    assert client.get("/companies").status_code == 200
    r_dos_list = client.get("/dossiers")
    assert r_dos_list.status_code == 200
    assert "All company impacts" in r_dos_list.text
    assert "Strong" in r_dos_list.text
    assert "not a chance of being right" in r_dos_list.text

    r_dos = client.get(f"/dossiers/{dos_id}")
    assert r_dos.status_code == 200
    assert "1ST_ORDER" not in r_dos.text
    assert "What would prove this wrong" in r_dos.text

    r_fil = client.get("/filings")
    assert r_fil.status_code == 200
    assert "Filings &amp; executive trades" in r_fil.text


def test_step4_track_record_timeline_misses_sample_sizes_and_toy_label(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_step4_tr.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    init_db(db_file)
    seed_watchlist(db_file)

    now = utc_now_iso()
    conn = get_db_connection(db_file)
    try:
        cos = conn.execute("SELECT id, ticker FROM companies WHERE ticker IN ('NVDA', 'TSM', 'AAPL')").fetchall()
        cid_map = {r["ticker"]: r["id"] for r in cos}
        ev_id = conn.execute(
            """
            INSERT INTO event_clusters (
                slug, title, summary, event_date, market_impact_score, impact_tier,
                impact_breakdown_json, convergent_origins_count, source_origins_json,
                countries_json, hubs_json, sectors_json, commodities_json,
                macro_channels_json, channel_direction_json, source_count, status, created_at, updated_at
            ) VALUES (
                's4-ev', 'Semiconductor supply test', 'Test event.', '2026-12-20', 80, 'HIGH', '{}',
                1, '["extrovertnerd"]', '["USA"]', '["US"]', '["Semiconductors"]', '[]',
                '["ai_capex"]', '{"ai_capex":"UP"}', 1, 'active', ?, ?
            )
            """,
            (now, now),
        ).lastrowid

        # Create 3 hypotheses: 1 Right (NVDA), 1 Wrong/Miss (TSM), 1 Pending (AAPL)
        for tk, hit_val, alpha in [("NVDA", 1, 4.2), ("TSM", 0, -3.5), ("AAPL", None, None)]:
            cid = cid_map[tk]
            lk_id = conn.execute(
                """
                INSERT INTO event_company_links (
                    link_key, event_cluster_id, company_id, order_type, match_pathway,
                    match_confidence, inferred_direction, source_origin, source_tier, created_at
                ) VALUES (?, ?, ?, '1ST_ORDER', 'DIRECT_MENTION', 85, 'TAILWIND', 'extrovertnerd', 1, ?)
                """,
                (f"lk-s4-{tk}", ev_id, cid, now),
            ).lastrowid
            dos_id = conn.execute(
                """
                INSERT INTO causal_dossiers (
                    link_id, company_id, event_cluster_id, headline, direction, primary_mechanism,
                    transmission_chain_json, priced_in_status, counter_thesis, invalidation_trigger,
                    confluence_score, verification_status, created_at
                ) VALUES (?, ?, ?, ?, 'TAILWIND', 'DEMAND_SURGE', '[]', 'FRESH', 'Counter', 'Invalid', 50, 'verified', ?)
                """,
                (lk_id, cid, ev_id, f"{tk} demand thesis", now),
            ).lastrowid
            h_id = conn.execute(
                """
                INSERT INTO paper_hypotheses (
                    dossier_id, company_id, ticker, hub, benchmark_series_key, locked_at,
                    t0_status, t0_trade_date, stock_price_t0, benchmark_price_t0, direction,
                    order_type, primary_mechanism, source_origin, source_tier
                ) VALUES (?, ?, ?, 'US', 'IDX_GSPC', ?, 'LOCKED', '2026-12-20', 100.0, 6000.0,
                          'TAILWIND', '1ST_ORDER', 'DEMAND_SURGE', 'extrovertnerd', 1)
                """,
                (dos_id, cid, tk, now),
            ).lastrowid
            if hit_val is not None:
                conn.execute(
                    """
                    INSERT INTO hypothesis_grades (
                        hypothesis_id, horizon_days, target_trade_date, stock_price_tn,
                        benchmark_price_tn, stock_return_pct, benchmark_return_pct,
                        excess_alpha_pct, hit_bool, graded_at
                    ) VALUES (?, 5, '2026-12-25', 104.0, 6000.0, ?, 0.0, ?, ?, ?)
                    """,
                    (h_id, alpha, alpha, hit_val, now),
                )
        conn.commit()
    finally:
        conn.close()

    client = TestClient(_app_mod.app)

    # Unified timeline shows Right, Wrong (Misses), and Pending together with sample size
    r_sc = client.get("/scorecard")
    assert r_sc.status_code == 200
    assert "Wrong (Misses)" in r_sc.text
    assert "50.0%" in r_sc.text
    assert "1 of 2 graded" in r_sc.text
    assert "NVDA" in r_sc.text and "TSM" in r_sc.text and "AAPL" in r_sc.text

    # Outcome filters work cleanly
    r_wrong = client.get("/scorecard?outcome=wrong")
    assert r_wrong.status_code == 200
    assert "TSM demand thesis" in r_wrong.text and "NVDA demand thesis" not in r_wrong.text

    r_pending = client.get("/scorecard?outcome=pending")
    assert r_pending.status_code == 200
    assert "AAPL demand thesis" in r_pending.text and "TSM demand thesis" not in r_pending.text

    # Lab shows sample size (N=2) beside every percentage and shows Wrong % alongside Right %
    r_lab = client.get("/lab")
    assert r_lab.status_code == 200
    assert "(N=2)" in r_lab.text
    assert "Wrong % (N)" in r_lab.text

    # Proof labels $100 section clearly as Toy; Sources and Methodology render cleanly
    r_proof = client.get("/proof")
    assert r_proof.status_code == 200
    assert "Toy:" in r_proof.text
    assert "paper math only, not advice" in r_proof.text

    assert client.get("/sources").status_code == 200
    assert client.get("/methodology").status_code == 200


def test_step5_markets_and_explore_no_nested_tabs_and_preserved_hooks(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_step5_mkt.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    init_db(db_file)
    seed_watchlist(db_file)

    now = utc_now_iso()
    conn = get_db_connection(db_file)
    try:
        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, updated_at) VALUES ('BRENT', 'test', 'BZ=F', 'Brent Crude', 'commodity', 'GLOBAL', 'USD', ?)",
            (now,),
        )
        conn.execute(
            "INSERT OR IGNORE INTO macro_observations (series_key, obs_date, value, change_1d_pct, change_5d_pct, change_20d_pct, zscore_20d, fetched_at) VALUES ('BRENT', '2026-12-25', 82.5, 3.1, 5.2, 7.4, 2.4, ?)",
            (now,),
        )
        conn.commit()
    finally:
        conn.close()

    client = TestClient(_app_mod.app)

    # Global markets (/macro)
    r_macro = client.get("/macro")
    assert r_macro.status_code == 200
    assert "Global markets" in r_macro.text
    assert 'id="macroCatFilter"' in r_macro.text
    assert 'id="macroTable"' in r_macro.text
    assert "1 unusual swing" in r_macro.text

    # Compare views: NO nested .compare-tab-sticky tab bar, all JS hooks intact
    r_sec = client.get("/compare?view=sectors")
    assert r_sec.status_code == 200
    assert "compare-tab-sticky" not in r_sec.text
    assert 'id="secBarChart"' in r_sec.text
    assert 'id="secReplayToggle"' in r_sec.text
    assert 'id="slicePillWrap"' in r_sec.text

    r_sim = client.get("/compare?view=simulator")
    assert r_sim.status_code == 200
    assert "compare-tab-sticky" not in r_sim.text
    assert "Test a Market Shock Scenario" in r_sim.text
    assert 'id="sl_brent_pct"' in r_sim.text
    assert 'id="simChart"' in r_sim.text

    r_comp = client.get("/compare?view=companies")
    assert r_comp.status_code == 200
    assert "compare-tab-sticky" not in r_comp.text
    assert 'id="compFilterInput"' in r_comp.text

    # Playground tabs: NO nested segmented tablist, all JS hooks intact
    for tab, expected_id in [
        ("heatmap", 'class="hm-wrap"'),
        ("network", 'id="netTickerSel"'),
        ("correlation", 'id="corrForm"'),
        ("replay", 'id="rpPlayBtn"'),
    ]:
        r_pg = client.get(f"/playground?tab={tab}")
        assert r_pg.status_code == 200
        assert 'role="tablist"' not in r_pg.text
        assert expected_id in r_pg.text

    # Dataset page uses hairline metric-strip and keeps required scoreboard hooks
    r_ds = client.get("/dataset")
    assert r_ds.status_code == 200
    assert 'class="metric-strip"' in r_ds.text
    assert 'id="dsSectorChart"' in r_ds.text
    assert 'id="dsSecTable"' in r_ds.text


def test_step6_all_routes_accessibility_fonts_and_css_hygiene(tmp_path, monkeypatch):
    import os

    db_file = str(tmp_path / "test_step6_a11y.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    init_db(db_file)
    seed_watchlist(db_file)

    client = TestClient(_app_mod.app)
    all_routes = [
        "/",
        "/briefing",
        "/companies",
        "/companies/NVDA",
        "/dossiers",
        "/filings",
        "/macro",
        "/compare?view=thesis",
        "/compare?view=companies",
        "/compare?view=sectors",
        "/compare?view=sources",
        "/compare?view=simulator",
        "/playground?tab=heatmap",
        "/playground?tab=network",
        "/playground?tab=correlation",
        "/playground?tab=replay",
        "/dataset",
        "/scorecard",
        "/proof",
        "/lab",
        "/sources",
        "/methodology",
    ]
    for path in all_routes:
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} returned {resp.status_code}"
        html = resp.text
        assert 'class="skip-link"' in html, f"Missing skip-link on {path}"
        assert '<main id="main-content"' in html, f"Missing main landmark on {path}"
        assert 'aria-current="page"' in html, f"Missing aria-current on {path}"
        assert 'role="dialog"' in html and 'aria-modal="true"' in html, f"Missing modal ARIA on {path}"
        assert "fonts.googleapis.com" not in html, f"External Google Font found on {path}"
        assert "NOT financial advice" in html, f"Missing disclaimer on {path}"

    # Verify dead legacy CSS rules and stray --font-serif references are cleaned from style.css
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "static", "style.css"), "r", encoding="utf-8") as f:
        css = f.read()
    for removed in (".spotlight-hero", ".guide-wrap", ".macro-tape", ".sc-flow", "var(--font-serif)"):
        assert removed not in css, f"Legacy CSS selector '{removed}' still in static/style.css"


