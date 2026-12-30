"""
Isolated Sprint 6 tests for V8 Screener, Global Market Breadth, Macro Percentiles,
Briefing V8 sections, Ordinal Jinja filter, CSV formula-injection guard, and XSS safety.

Runs strictly under TESTING=1 against a temporary SQLite DB.
"""

import os
import tempfile
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

os.environ["TESTING"] = "1"

import app as app_mod  # noqa: E402
import config as cfg  # noqa: E402
import daily_sim  # noqa: E402
import db as db_mod  # noqa: E402
import security  # noqa: E402
import v8_analytics  # noqa: E402
from watchlist_seed import seed_watchlist  # noqa: E402


def _seed_sprint6_db(db_path: str) -> None:
    db_mod.init_db(db_path, force=True)
    seed_watchlist(db_path=db_path)
    conn = db_mod.get_db_connection(db_path)
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    now_iso = now.isoformat()
    try:
        rows = conn.execute("SELECT id, ticker FROM companies WHERE ticker IN ('NVDA', 'TCS.NS', 'ASML.AS')").fetchall()
        cids = {str(r["ticker"]): int(r["id"]) for r in rows}

        # 30 daily prices per company
        for tk, cid in cids.items():
            base = 100.0 if tk != "TCS.NS" else 3500.0
            for i in range(30):
                dt = (now - timedelta(days=30 - i)).strftime("%Y-%m-%d")
                drift = 0.6 if tk == "NVDA" else (-0.4 if tk == "TCS.NS" else 0.1)
                close = base + i * drift
                r1 = 1.5 if (tk == "NVDA" and i == 29) else (-1.8 if (tk == "TCS.NS" and i == 29) else 0.2)
                d200 = 12.5 if tk == "NVDA" else (-8.0 if tk == "TCS.NS" else 1.5)
                pf52 = -2.0 if tk == "NVDA" else (-22.0 if tk == "TCS.NS" else -6.0)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO market_prices_daily
                    (company_id, trade_date, open_val, high_val, low_val, close_val, volume,
                     return_1d_pct, return_5d_pct, atr_14_pct, dist_200d_pct, pct_from_52w_high, fetched_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1000000, ?, 2.1, 1.0, ?, ?, ?)
                    """,
                    (cid, dt, close, close * 1.01, close * 0.99, close, r1, d200, pf52, now_iso),
                )

        # Macro series + 25 observations
        for sk, lbl, cat, base_v in [("VIX", "Fear Index (VIX)", "macro", 15.0), ("BRENT", "Brent Crude Oil", "commodity", 72.0)]:
            conn.execute(
                """
                INSERT OR IGNORE INTO macro_series
                (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at)
                VALUES (?, 'yahoo', ?, ?, ?, 'US', 'pts', 'https://example.test', ?)
                """,
                (sk, sk, lbl, cat, now_iso),
            )
            for i in range(25):
                dt = (now - timedelta(days=25 - i)).strftime("%Y-%m-%d")
                val = base_v + i * 0.4
                conn.execute(
                    """
                    INSERT OR IGNORE INTO macro_observations
                    (series_key, obs_date, value, change_1d_pct, change_5d_pct,
                     change_20d_pct, zscore_20d, fetched_at)
                    VALUES (?, ?, ?, 0.5, 1.2, 2.5, 0.4, ?)
                    """,
                    (sk, dt, val, now_iso),
                )

        # Insider cluster buy on NVDA + XSS-attempt headline dossier on ASML.AS
        conn.execute(
            """
            INSERT INTO insider_transactions
            (company_id, insider_name, insider_role, tx_date, tx_code,
             shares, price_per_share, total_value_usd, is_cluster_signal, source_url, created_at)
            VALUES (?, 'Jensen Test', 'CEO', '2026-12-28', 'P',
                    1000, 120.0, 120000.0, 1, 'https://sec.gov/test', ?)
            """,
            (cids["NVDA"], now_iso),
        )
        ev_cur = conn.execute(
            """
            INSERT INTO event_clusters
            (slug, title, summary, event_date, market_impact_score, impact_tier, status, created_at, updated_at)
            VALUES ('xss-test-event', '<script>alert(1)</script> Export news', 'Test summary', '2026-12-30', 80, 'HIGH', 'active', ?, ?)
            """,
            (now_iso, now_iso),
        )
        ev_id = int(ev_cur.lastrowid)
        lk_cur = conn.execute(
            """
            INSERT INTO event_company_links
            (link_key, event_cluster_id, company_id, order_type, match_pathway, match_confidence, inferred_direction, created_at)
            VALUES ('xss-lk-1', ?, ?, '1ST_ORDER', 'DIRECT_MENTION', 85, 'TAILWIND', ?)
            """,
            (ev_id, cids["ASML.AS"], now_iso),
        )
        lk_id = int(lk_cur.lastrowid)
        conn.execute(
            """
            INSERT INTO causal_dossiers
            (link_id, company_id, event_cluster_id, headline, direction, primary_mechanism, transmission_chain_json,
             priced_in_status, counter_thesis, invalidation_trigger,
             synthesis_mode, verification_status, confluence_score, created_at)
            VALUES (?, ?, ?, '<script>alert(1)</script> Export news',
                    'TAILWIND', 'DEMAND_SURGE', '[]', 'FRESH', 'Counter', 'Invalidate',
                    'deterministic', 'verified', 75, ?)
            """,
            (lk_id, cids["ASML.AS"], ev_id, now_iso),
        )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture()
def s6_env(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test_s6.db")
        _seed_sprint6_db(db_path)
        monkeypatch.setenv("CAUSAL_DB_PATH", db_path)
        monkeypatch.setenv("TESTING", "1")
        security.clear_mem_cache()
        yield db_path
        security.clear_mem_cache()


def test_ordinal_filter():
    assert app_mod._ordinal(1) == "1st"
    assert app_mod._ordinal(2) == "2nd"
    assert app_mod._ordinal(3) == "3rd"
    assert app_mod._ordinal(4) == "4th"
    assert app_mod._ordinal(11) == "11th"
    assert app_mod._ordinal(12) == "12th"
    assert app_mod._ordinal(13) == "13th"
    assert app_mod._ordinal(21) == "21st"
    assert app_mod._ordinal(22) == "22nd"
    assert app_mod._ordinal(89) == "89th"
    assert app_mod._ordinal(100) == "100th"


def test_csv_formula_injection_neutralized():
    assert daily_sim._csv_safe("=SUM(A1:A2)") == "'=SUM(A1:A2)"
    assert daily_sim._csv_safe("+cmd|'/c calc'!A0") == "'+cmd|'/c calc'!A0"
    assert daily_sim._csv_safe("@HYPERLINK(\"http://evil\")") == "'@HYPERLINK(\"http://evil\")"
    assert daily_sim._csv_safe("-10+cmd") == "'-10+cmd"
    assert daily_sim._csv_safe("NVDA") == "NVDA"
    assert daily_sim._csv_safe(-3.42) == -3.42


def test_breadth_and_screener_apis_and_pages(s6_env):
    breadth = v8_analytics.build_global_market_breadth(db_path=s6_env)
    assert breadth["total_companies"] == 3
    assert breadth["advancers"] == 2
    assert breadth["decliners"] == 1
    assert breadth["near_52w_high_count"] == 1
    assert breadth["bear_20pct_off_high_count"] == 1
    assert len(breadth["macro_percentiles"]) == 2
    assert breadth["macro_percentiles"][0]["pct_rank"] == 100

    scr = v8_analytics.build_company_screener(db_path=s6_env)
    assert scr["count"] >= 3
    by_tk = {r["ticker"]: r for r in scr["rows"]}
    assert by_tk["NVDA"]["insider_buys"] == 1
    assert by_tk["ASML.AS"]["catalyst_dir"] == "TAILWIND"

    client = TestClient(app_mod.app)
    assert client.get("/api/v8/breadth").status_code == 200
    assert client.get("/api/v8/screener").json()["count"] >= 3

    r_scr = client.get("/screener")
    assert r_scr.status_code == 200
    assert "Company screener" in r_scr.text
    assert "NVDA" in r_scr.text
    assert "<script>alert(1)</script>" not in r_scr.text

    r_macro = client.get("/macro")
    assert r_macro.status_code == 200
    assert "Above 200D average" in r_macro.text
    assert "1-year macro percentiles" in r_macro.text
    assert "100th" in r_macro.text

    r_brief = client.get("/briefing")
    assert r_brief.status_code == 200
    assert "Global breadth snapshot" in r_brief.text
    assert "Open 150-company screener" in r_brief.text


def test_xss_escaped_in_dossier_and_company_detail(s6_env):
    client = TestClient(app_mod.app)
    r_co = client.get("/companies/ASML.AS")
    assert r_co.status_code == 200
    assert "<script>alert(1)</script>" not in r_co.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in r_co.text or "Export news" in r_co.text
