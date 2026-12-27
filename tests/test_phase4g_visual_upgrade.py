"""
Causal Lab — Phase 4G Visual Upgrade, Deep Detail Pages & What-If Simulator Tests.
Runs strictly under TESTING=1 with isolated temporary DBs (never touches production DB).
"""

import pytest
from fastapi.testclient import TestClient

import app as _app_mod
from analytics_compare import build_svg_sparkline, build_what_if_simulation
from db import get_db_connection, init_db, utc_now_iso
from watchlist_seed import seed_watchlist


@pytest.fixture()
def upgrade_db(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_phase4g.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    init_db(db_file)
    seed_watchlist(db_file)

    conn = get_db_connection(db_file)
    try:
        now = utc_now_iso()
        nvda_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()[0])
        xom_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'XOM'").fetchone()[0])
        indigo_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'INDIGO.NS'").fetchone()[0])
        tsm_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'TSM'").fetchone()[0])

        # Seed macro series US10Y & BRENT
        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, updated_at) VALUES ('US10Y', 'test', '^TNX', 'US 10Y Yield', 'rate', 'US', '%', ?)",
            (now,),
        )
        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, updated_at) VALUES ('BRENT', 'test', 'BZ=F', 'Brent Crude', 'commodity', 'GLOBAL', 'USD', ?)",
            (now,),
        )
        conn.execute(
            "INSERT INTO macro_observations (series_key, obs_date, value, change_1d_pct, fetched_at) VALUES ('US10Y', '2026-12-25', 4.25, 0.5, ?)",
            (now,),
        )
        for i in range(6):
            conn.execute(
                "INSERT INTO macro_observations (series_key, obs_date, value, change_1d_pct, fetched_at) VALUES ('BRENT', ?, ?, 0.4, ?)",
                (f"2026-12-{19 + i:02d}", 80.0 + i, now),
            )

        # Seed 252D empirical betas for What-If Simulator
        for cid, sk, beta, corr in [
            (xom_id, "BRENT", 0.30, 0.55),
            (indigo_id, "BRENT", -0.25, -0.45),
            (nvda_id, "US10Y", -0.20, -0.35),
            (xom_id, "US10Y", 0.10, 0.20),
        ]:
            conn.execute(
                """
                INSERT INTO company_macro_betas (
                    company_id, macro_series_key, as_of_date, window_days, beta, corr_r, r_squared, n_obs, theoretical_weight, alignment_status, computed_at
                ) VALUES (?, ?, '2026-12-25', 252, ?, ?, ?, 200, 1, 'ALIGNED', ?)
                """,
                (cid, sk, beta, corr, round(corr * corr, 4), now),
            )

        # Seed price bars for NVDA to test 3M/1Y/5Y endpoint
        for i in range(10):
            conn.execute(
                """
                INSERT INTO market_prices_daily (
                    company_id, trade_date, open_val, high_val, low_val, close_val, volume, return_1d_pct, return_5d_pct, atr_14_pct, vol_ratio_20d, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1000000, 1.0, 2.5, 2.2, 1.1, ?)
                """,
                (nvda_id, f"2026-12-{10 + i:02d}", 120 + i, 122 + i, 119 + i, 121 + i, now),
            )

        # Seed Taiwan monthly revenue for TSM
        conn.execute(
            """
            INSERT INTO taiwan_monthly_revenue (company_id, ym, revenue_twd_k, mom_pct, yoy_pct, ytd_yoy_pct, source_url, fetched_at)
            VALUES (?, '2026-11', 343613800, -6.5, 24.5, 32.8, 'https://openapi.twse.com.tw/', ?)
            """,
            (tsm_id, now),
        )

        # Seed event + linked dossier to verify event_detail links directly to dossiers
        ec = conn.execute(
            """
            INSERT INTO event_clusters (
                slug, title, summary, event_date, market_impact_score, impact_tier,
                impact_breakdown_json, convergent_origins_count, source_origins_json,
                countries_json, hubs_json, sectors_json, commodities_json,
                macro_channels_json, channel_direction_json, source_count, status, created_at, updated_at
            ) VALUES (
                'oil-shock-test', 'Oil spikes sharply on tanker halt', 'Crude jumps globally.',
                '2026-12-25', 86, 'HIGH', '{"corroboration":20,"official":20,"materiality":22,"shock":24}',
                2, '["meridian","rss_market"]', '["USA","IND"]', '["US","INDIA"]', '["Energy & Oil"]',
                '["Brent"]', '["brent_crude"]', '{"brent_crude":"UP"}', 2, 'active', ?, ?
            )
            """,
            (now, now),
        )
        ec_id = ec.lastrowid
        lk = conn.execute(
            """
            INSERT INTO event_company_links (
                link_key, event_cluster_id, company_id, order_type, match_pathway,
                match_confidence, inferred_direction, source_origin, source_tier, created_at
            ) VALUES ('lk-4g-1', ?, ?, '1ST_ORDER', 'direct_channel', 82, 'TAILWIND', 'meridian', 1, ?)
            """,
            (ec_id, xom_id, now),
        )
        dos = conn.execute(
            """
            INSERT INTO causal_dossiers (
                link_id, company_id, event_cluster_id, headline, direction, primary_mechanism,
                transmission_chain_json, priced_in_status, counter_thesis, invalidation_trigger,
                confluence_score, verification_status, created_at
            ) VALUES (?, ?, ?, 'Oil spikes sharply on tanker halt', 'TAILWIND', 'MARGIN_EXPANSION',
                      '[{"step":1,"stage":"Event","detail":"Brent jumps"},{"step":2,"stage":"Macro Channel","detail":"Crude rises"},{"step":3,"stage":"Company P&L Line","detail":"Higher revenue"},{"step":4,"stage":"Expected Impact","detail":"Profit boost"}]',
                      'FRESH', 'Supply resumes', 'Oil falls back', 72, 'verified', ?)
            """,
            (lk.lastrowid, xom_id, ec_id, now),
        )
        conn.commit()
    finally:
        conn.close()
    return db_file, dos.lastrowid


def test_fmt_num_and_sparkline_helper():
    assert _app_mod._fmt_num(7430.934, 2) == "7,430.93"
    assert _app_mod._fmt_num(96547, 0) == "96,547"
    assert _app_mod._fmt_num(None) == "—"

    svg_up = build_svg_sparkline([10.0, 11.0, 12.5])
    assert "<svg" in svg_up and "var(--tailwind)" in svg_up
    svg_dn = build_svg_sparkline([12.5, 11.0, 9.5])
    assert "<svg" in svg_dn and "var(--headwind)" in svg_dn


def test_what_if_simulator_engine_and_route(upgrade_db):
    db_file, _dos_id = upgrade_db
    sim = build_what_if_simulation(brent_pct=15.0, us10y_bps=0.0, db_path=db_file)
    assert sim["has_shock"] is True
    assert sim["dominant_factor"] == "BRENT"
    assert sim["beneficiaries"][0]["ticker"] == "XOM"
    assert sim["beneficiaries"][0]["est_move_pct"] == pytest.approx(4.5, abs=0.05)
    assert sim["pressured"][0]["ticker"] == "INDIGO.NS"
    assert sim["pressured"][0]["est_move_pct"] == pytest.approx(-3.75, abs=0.05)

    client = TestClient(_app_mod.app)
    r_api = client.get("/api/v1/compare/simulate?brent_pct=15&us10y_bps=25")
    assert r_api.status_code == 200
    assert r_api.json()["inputs"]["us10y_level"] == 4.25

    r_page = client.get("/compare?view=simulator")
    assert r_page.status_code == 200
    assert "Test a Market Shock Scenario" in r_page.text
    assert "Historical sensitivity estimate" in r_page.text


def test_detail_pages_plain_english_dossier_links_and_price_range(upgrade_db):
    _db_file, dos_id = upgrade_db
    client = TestClient(_app_mod.app)

    # Event detail removes Part C placeholder and links directly to generated dossier
    r_ev = client.get("/events/oil-shock-test")
    assert r_ev.status_code == 200
    assert "unlock in Part C" not in r_ev.text
    assert "48-company watchlist" not in r_ev.text
    assert f"/dossiers/{dos_id}" in r_ev.text
    assert "Likely Boost" in r_ev.text

    # Dossier detail uses plain-English labels (zero raw TAILWIND / NUMBER LOCK / P&L Line)
    r_dos = client.get(f"/dossiers/{dos_id}")
    assert r_dos.status_code == 200
    assert "Likely Boost" in r_dos.text
    assert "Profit Margin Boost" in r_dos.text
    assert "Company Effect" in r_dos.text
    assert "NUMBER LOCK:" not in r_dos.text

    # Company detail interactive 3M/1Y/5Y price endpoint + competitor link + TWSE revenue
    r_co = client.get("/companies/NVDA?range=1y")
    assert r_co.status_code == 200
    assert "48-Company" not in r_co.text
    assert "ATR-14" not in r_co.text
    assert "Compare with Competitors" in r_co.text
    assert "Supply Chain &amp; Connected Companies" in r_co.text

    r_px = client.get("/api/v1/companies/NVDA/prices?range=5y")
    assert r_px.status_code == 200
    assert r_px.json()["range"] == "5y"
    assert r_px.json()["count"] == 10

    r_tsm = client.get("/companies/TSM")
    assert r_tsm.status_code == 200
    assert "Official Monthly Revenue (Taiwan Stock Exchange)" in r_tsm.text


def test_fun_100_tracker_live_and_past(upgrade_db):
    from proof_ledger import build_fun_100_tracker

    db_file, _dos_id = upgrade_db
    conn = get_db_connection(db_file)
    try:
        now = utc_now_iso()
        xom_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'XOM'").fetchone()[0])
        # Add a locked+graded TAILWIND (+10%) call and verify $100 -> $110.00
        dos_id = int(conn.execute("SELECT id FROM causal_dossiers WHERE company_id = ? LIMIT 1", (xom_id,)).fetchone()[0])
        h_cur = conn.execute(
            """
            INSERT INTO paper_hypotheses (
                dossier_id, company_id, ticker, hub, benchmark_series_key, locked_at,
                t0_status, t0_trade_date, stock_price_t0, benchmark_price_t0, direction,
                order_type, primary_mechanism, source_origin, source_tier, confluence_score
            ) VALUES (?, ?, 'XOM', 'US', 'IDX_GSPC', '2026-12-18T12:00:00Z', 'LOCKED',
                      '2026-12-18', 100.0, 6000.0, 'TAILWIND', '1ST_ORDER', 'MARGIN_EXPANSION', 'meridian', 1, 72)
            """,
            (dos_id, xom_id),
        )
        conn.execute(
            """
            INSERT INTO hypothesis_grades (
                hypothesis_id, horizon_days, target_trade_date, stock_price_tn, benchmark_price_tn,
                stock_return_pct, benchmark_return_pct, excess_alpha_pct, hit_bool, graded_at
            ) VALUES (?, 5, '2026-12-25', 110.0, 6120.0, 10.0, 2.0, 8.0, 1, ?)
            """,
            (h_cur.lastrowid, now),
        )
        conn.commit()
    finally:
        conn.close()

    res = build_fun_100_tracker(stake=100.0, db_path=db_file)
    assert res["live"]["count"] == 1
    assert res["live"]["value_usd"] == pytest.approx(110.0, abs=0.01)
    assert res["live"]["profit_usd"] == pytest.approx(10.0, abs=0.01)
    assert res["live"]["bench_value_usd"] == pytest.approx(102.0, abs=0.01)
    assert res["live"]["beat_bench_usd"] == pytest.approx(8.0, abs=0.01)

    client = TestClient(_app_mod.app)
    r_proof = client.get("/proof")
    assert r_proof.status_code == 200
    assert "Toy: What if you put" in r_proof.text
    assert "$110.00" in r_proof.text

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Just for Fun ($100):" not in r_home.text
