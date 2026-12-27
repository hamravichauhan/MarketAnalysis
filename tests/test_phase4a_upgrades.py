"""
Causal Lab — Stage 1 (Phase 4A) Isolated Scientific Upgrades Test Suite.

Validates all 7 scientific upgrades + 15-sector expansion under strict TESTING=1 isolation:
1. Migration 004 up()/down() with verified backup & integrity check
2. 14-day Headline Novelty Score (FIRST_SHOCK vs RECYCLED)
3. Daily Market Regime engine (RISK_ON/RISK_OFF | HIGH_VOL/LOW_VOL)
4. Rolling 252-day Empirical Macro Betas vs Theoretical Exposure Card (ALIGNED vs DIVERGENT)
5. Deep Tier B parsers: TWSE official monthly revenue, NSE Event Calendar, NSE PIT Insiders,
   NSE Block Deals, SEC 10-K/10-Q Risk-Factor textual diff
6. Multi-Layer Confluence Stacking, Alpha Decay Latency, Payoff Ratio & Exact Binomial p-value
7. 60-Second Pre-Market Morning Brief (/briefing + /api/v1/briefing)
"""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import db
import migrations
from briefing import build_morning_brief, format_brief_plain_text
from causal_dossier import generate_causal_dossiers
from causal_matcher import match_events_and_filings
from clusterer import cluster_unassigned_signals
from connectors.empirical_betas import compute_all_empirical_betas, compute_ols_beta
from connectors.india_filings import (
    parse_nse_block_deals,
    parse_nse_event_calendar,
    parse_nse_pit_insiders,
)
from connectors.macro_feeds import compute_daily_market_regime
from connectors.sec_edgar import compute_risk_factor_diff
from connectors.taiwan_revenue import parse_twse_monthly_revenue
from harvester import ingest_signal_records
from impact import score_all_active_events
from scorecard import (
    compute_signal_lab_metrics,
    exact_binomial_two_sided_p,
    grade_open_hypotheses,
    lock_hypotheses_from_dossiers,
)
from watchlist_seed import seed_watchlist


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    test_db = str(tmp_path / "test_phase4a.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", test_db)
    db.reset_init_db_cache()
    db.init_db(test_db, force=True)
    seed_watchlist(test_db)
    return test_db


def test_migration_004_reversible(isolated_db):
    r_up = migrations.up_004(isolated_db, create_backup=True)
    assert r_up["status"] == "applied"
    r_dn = migrations.down_004(isolated_db, create_backup=True)
    assert r_dn["status"] == "reverted"
    r_up2 = migrations.up_004(isolated_db, create_backup=False)
    assert r_up2["status"] == "applied"


def test_headline_novelty_first_shock_vs_recycled(isolated_db):
    now = datetime.now(timezone.utc)
    d_old = (now - timedelta(days=5)).isoformat()
    d_new = now.isoformat()

    # First-time copper mine strike shock 5 days ago
    ingest_signal_records([{
        "source_origin": "meridian",
        "source_name": "Meridian GEO",
        "source_tier": 1,
        "url": "https://example.com/copper-strike-day1",
        "title": "Massive Chilean copper mine strike halts global concentrate exports",
        "summary": "Freeport and global smelters warn of acute copper supply deficit.",
        "published_at": d_old,
    }], db_path=isolated_db)
    cluster_unassigned_signals(db_path=isolated_db)

    # Recycled follow-up 5 days later (outside 72h merge window -> new cluster, low novelty!)
    ingest_signal_records([
        {
            "source_origin": "rss_market",
            "source_name": "Northern Miner",
            "source_tier": 2,
            "url": "https://example.com/copper-strike-day6",
            "title": "Chilean copper mine strike continues halting global concentrate exports",
            "summary": "Freeport and smelters reiterate copper supply deficit warnings.",
            "published_at": d_new,
        },
        {
            "source_origin": "rss_sector",
            "source_name": "Utility Dive",
            "source_tier": 2,
            "url": "https://example.com/nuclear-ppa-fresh",
            "title": "Constellation Energy signs 20-year nuclear reactor PPA for Texas data centers",
            "summary": "Fresh grid electrification contract boosts nuclear power capacity.",
            "published_at": d_new,
        },
    ], db_path=isolated_db)
    cluster_unassigned_signals(db_path=isolated_db)

    conn = db.get_db_connection(isolated_db)
    try:
        rows = {r["title"][:20]: dict(r) for r in conn.execute("SELECT title, novelty_score, novelty_tier FROM event_clusters").fetchall()}
    finally:
        conn.close()

    recycled = [v for k, v in rows.items() if k.startswith("Chilean")][0]
    fresh = [v for k, v in rows.items() if k.startswith("Constellation")][0]
    assert fresh["novelty_score"] >= 80
    assert fresh["novelty_tier"] == "FIRST_SHOCK"
    assert recycled["novelty_score"] < 45
    assert recycled["novelty_score"] < fresh["novelty_score"]


def test_daily_market_regime_and_empirical_252d_betas(isolated_db):
    conn = db.get_db_connection(isolated_db)
    try:
        now = db.utc_now_iso()
        for sk, sym, cat in [
            ("VIX", "^VIX", "rate"),
            ("DXY", "DX-Y.NYB", "fx"),
            ("FRED_T10Y2Y", "T10Y2Y", "macro"),
            ("IDX_GSPC", "^GSPC", "benchmark"),
            ("BRENT", "BZ=F", "commodity"),
        ]:
            conn.execute(
                "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES (?, 'yahoo_v8', ?, ?, ?, 'GLOBAL', '', 'https://y', ?)",
                (sk, sym, sk, cat, now),
            )

        base_d = datetime(2026, 1, 1, tzinfo=timezone.utc).date()
        indigo_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'INDIGO.NS'").fetchone()["id"])
        ongc_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'ONGC.NS'").fetchone()["id"])

        for i in range(60):
            ds = (base_d + timedelta(days=i)).isoformat()
            brent_ret = 2.0 if i % 2 == 0 else -1.5
            # INDIGO moves inversely to Brent (ALIGNED with -2 theory); ONGC moves inversely here (DIVERGENT with +2 theory)
            conn.execute(
                "INSERT INTO macro_observations (series_key, obs_date, value, change_1d_pct, fetched_at) VALUES ('BRENT', ?, ?, ?, ?)",
                (ds, 75.0 + i * 0.1, brent_ret, now),
            )
            conn.execute(
                "INSERT INTO macro_observations (series_key, obs_date, value, change_1d_pct, fetched_at) VALUES ('IDX_GSPC', ?, ?, 0.1, ?)",
                (ds, 6000.0 - i * 8.0, now),  # Downtrend below 200D SMA -> RISK_OFF
            )
            conn.execute(
                "INSERT INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, fetched_at) VALUES (?, ?, ?, ?, ?)",
                (indigo_id, ds, 4000.0, -0.8 * brent_ret, now),
            )
            conn.execute(
                "INSERT INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, fetched_at) VALUES (?, ?, ?, ?, ?)",
                (ongc_id, ds, 250.0, -0.5 * brent_ret, now),
            )
        conn.execute("INSERT INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('VIX', '2026-03-01', 26.5, ?)", (now,))
        conn.execute("INSERT INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('DXY', '2026-03-01', 107.2, ?)", (now,))
        conn.execute("INSERT INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('FRED_T10Y2Y', '2026-03-01', -0.25, ?)", (now,))
        conn.commit()
    finally:
        conn.close()

    reg = compute_daily_market_regime(db_path=isolated_db)
    assert reg["risk_regime"] == "RISK_OFF"
    assert reg["vol_regime"] == "HIGH_VOL"
    assert reg["regime_tag"] == "RISK_OFF|HIGH_VOL"

    ols = compute_ols_beta([1.0, -1.0, 2.0, -2.0] * 10, [-0.5, 0.5, -1.0, 1.0] * 10)
    assert ols is not None and ols[0] == pytest.approx(-0.5, abs=0.01)

    b_res = compute_all_empirical_betas(db_path=isolated_db)
    assert b_res["betas_computed"] == 2
    assert b_res["divergent_count"] == 1


def test_deep_tier_b_parsers_twse_nse_and_sec_risk_diff():
    twse_sample = [{
        "資料年月": "11511",
        "公司代號": "2330",
        "營業收入-當月營收": "314240000",
        "營業收入-上月比較增減(%)": "4.2",
        "營業收入-去年同月增減(%)": "34.1",
        "累計營業收入-前期比較增減(%)": "31.8",
    }]
    tw = parse_twse_monthly_revenue(twse_sample)
    assert len(tw) == 1
    assert tw[0]["ticker"] == "TSM"
    assert tw[0]["ym"] == "2026-11"
    assert tw[0]["yoy_pct"] == pytest.approx(34.1)

    cal = parse_nse_event_calendar(
        [{"symbol": "TCS", "purpose": "Financial Results", "bm_desc": "Q3 earnings", "date": "12-Jan-2027"}],
        {"TCS": {"id": 15}},
    )
    assert len(cal) == 1 and cal[0]["earnings_date"] == "2027-01-12"

    pit = parse_nse_pit_insiders(
        {"data": [{"acqMode": "Market Purchase", "tdpTransactionType": "Buy", "acqName": "Promoter Group", "personCategory": "Promoter", "date": "24-Dec-2026", "secAcq": "50000", "secVal": "42500000"}]},
        company_id=15,
    )
    assert len(pit) == 1 and pit[0]["tx_code"] == "P"

    blk = parse_nse_block_deals(
        {"data": [{"symbol": "RELIANCE", "totalTradedVolume": "1000000", "lastPrice": "1300"}]},
        {"RELIANCE": {"id": 17}},
    )
    assert len(blk) == 1 and blk[0]["total_value_inr_cr"] == pytest.approx(130.0)

    diff = compute_risk_factor_diff(
        "General competition and inflation risks.",
        "New tariff tariff escalation and export controls export controls on Taiwan chips.",
    )
    assert "tariff" in diff["added"]
    assert "export controls" in diff["added"]


def test_confluence_latency_payoff_binomial_and_morning_brief(isolated_db):
    assert exact_binomial_two_sided_p(18, 20) < 0.001
    assert exact_binomial_two_sided_p(10, 20) == pytest.approx(1.0)

    conn = db.get_db_connection(isolated_db)
    try:
        fcx_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'FCX'").fetchone()["id"])
        now = db.utc_now_iso()
        today = now[:10]
        conn.execute(
            "INSERT OR IGNORE INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at) VALUES ('IDX_GSPC', 'yahoo_v8', '^GSPC', 'S&P 500', 'benchmark', 'US', 'pts', 'https://y', ?)",
            (now,),
        )
        conn.execute(
            "INSERT INTO market_regimes (regime_date, vix_close, dxy_close, risk_regime, vol_regime, regime_tag, updated_at) VALUES (?, 15.2, 102.0, 'RISK_ON', 'NORMAL_VOL', 'RISK_ON|NORMAL_VOL', ?)",
            (today, now),
        )
        # Multi-layer alignment on FCX: Tier B Official Filing + Open-Market Insider Buy + Fresh Price/High Volume
        conn.execute(
            "INSERT INTO corporate_filings (company_id, authority, filing_type, event_category, title, summary, filing_date, filed_at, source_url, created_at) VALUES (?, 'SEC_EDGAR', '8-K', 'ORDER_WIN', 'FCX Form 8-K: Copper Supply Agreement', 'Multi-year grid copper contract.', ?, ?, 'https://sec.gov/fcx-8k', ?)",
            (fcx_id, today, now, now),
        )
        conn.execute(
            "INSERT INTO insider_transactions (company_id, insider_name, insider_role, tx_date, tx_code, shares, price_per_share, total_value_usd, is_cluster_signal, source_url, created_at) VALUES (?, 'CEO Copper', 'CEO', ?, 'P', 10000, 45.0, 450000, 1, 'https://sec.gov/f4', ?)",
            (fcx_id, today, now),
        )
        # Seed today + 6 future trading days (FCX wins +5% vs S&P +1%)
        base_d = datetime.now(timezone.utc).date()
        for i in range(7):
            ds = (base_d + timedelta(days=i)).isoformat()
            conn.execute(
                "INSERT INTO market_prices_daily (company_id, trade_date, close_val, return_5d_pct, excess_5d_vs_bench_pct, atr_14_pct, vol_ratio_20d, fetched_at) VALUES (?, ?, ?, 0.5, 0.2, 2.0, 1.5, ?)",
                (fcx_id, ds, 45.0 + i * 0.6, now),
            )
            conn.execute(
                "INSERT INTO macro_observations (series_key, obs_date, value, fetched_at) VALUES ('IDX_GSPC', ?, ?, ?)",
                (ds, 6000.0 + i * 5.0, now),
            )
        conn.commit()
    finally:
        conn.close()

    match_events_and_filings(db_path=isolated_db)
    generate_causal_dossiers(db_path=isolated_db)
    lock_hypotheses_from_dossiers(db_path=isolated_db)
    grade_open_hypotheses(db_path=isolated_db)

    lab = compute_signal_lab_metrics(db_path=isolated_db)
    assert lab["summary"]["total_grades"] == 2  # T+1d and T+5d
    assert lab["by_regime"][0]["label"] == "RISK_ON|NORMAL_VOL"
    assert lab["by_confluence"][0]["label"] == "MULTI_CONFLUENCE (>=2 Layers)"
    assert lab["by_latency"][0]["label"] == "<2h"
    assert lab["by_source"][0]["p_value"] is not None

    brief = build_morning_brief(db_path=isolated_db)
    assert brief["regime"]["regime_tag"] == "RISK_ON|NORMAL_VOL"
    assert len(brief["top_dossiers"]) == 1
    assert brief["top_dossiers"][0]["ticker"] == "FCX"
    assert "CAUSAL LAB" in format_brief_plain_text(brief)

    import app as causal_app
    with TestClient(causal_app.app) as client:
        assert client.get("/briefing").status_code == 200
        assert client.get("/api/v1/briefing").status_code == 200
        assert client.get("/companies/FCX").status_code == 200
        assert client.get("/companies/4063.T").status_code == 200
        assert client.get("/lab").status_code == 200
