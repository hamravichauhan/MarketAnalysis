"""
Causal Lab — Phase 2 (Tier B) Isolated Test Suite.

Tests SEC EDGAR submissions, Form 4 XML open-market P/S filtering & cluster buy detection,
SEC XBRL GAAP extraction, India NSE announcements classification, global OHLCV metrics
(5D priced-in check, excess return, ATR-14, vol ratio), earnings-week confounder detection,
and Tier B UI/API routes — strictly isolated with TESTING=1.
"""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import db
from connectors.india_filings import classify_nse_announcement, parse_nse_announcements
from connectors.market_prices import (
    classify_priced_in_status,
    compute_equity_metrics,
    is_within_earnings_window,
    parse_yahoo_equity_ohlcv,
)
from connectors.sec_edgar import (
    classify_8k_items,
    flag_insider_clusters,
    parse_form4_xml,
    parse_sec_submissions,
    parse_sec_xbrl_fundamentals,
)
from watchlist_seed import seed_watchlist


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    test_db = str(tmp_path / "test_tier_b.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", test_db)
    db.reset_init_db_cache()
    db.init_db(test_db, force=True)
    seed_watchlist(test_db)
    return test_db


def test_sec_submissions_and_8k_classification():
    cat, desc = classify_8k_items(["2.02", "9.01"])
    assert cat == "EARNINGS"
    assert "Results" in desc

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    sample = {
        "filings": {
            "recent": {
                "form": ["8-K", "4", "10-Q", "S-8"],
                "filingDate": [today, today, today, today],
                "accessionNumber": ["0001-26-000001", "0001-26-000002", "0001-26-000003", "0001-26-000004"],
                "primaryDocument": ["nvda8k.htm", "xslF345X05/form4.xml", "nvda10q.htm", "s8.htm"],
                "items": [["2.02", "9.01"], [], [], []],
                "primaryDocDescription": ["8-K Earnings", "Form 4", "10-Q", "Ignored"],
            }
        }
    }
    filings, f4_refs, earn_dates = parse_sec_submissions(sample, ticker="NVDA", cik="0001045810")
    assert len(filings) == 3  # S-8 ignored
    assert filings[0]["event_category"] == "EARNINGS"
    assert len(f4_refs) == 1
    assert f4_refs[0]["xml_url"].endswith("/form4.xml")  # XSLT prefix stripped cleanly
    assert len(earn_dates) == 2  # 8-K 2.02 + 10-Q


def test_form4_xml_open_market_only_and_cluster_flag(isolated_db):
    xml = """<?xml version="1.0"?>
    <ownershipDocument>
      <reportingOwner>
        <reportingOwnerId><rptOwnerName>Jane Doe</rptOwnerName></reportingOwnerId>
        <reportingOwnerRelationship><officerTitle>CFO</officerTitle></reportingOwnerRelationship>
      </reportingOwner>
      <nonDerivativeTable>
        <nonDerivativeTransaction>
          <transactionDate><value>2026-12-20</value></transactionDate>
          <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
          <transactionAmounts>
            <transactionShares><value>5000</value></transactionShares>
            <transactionPricePerShare><value>140.50</value></transactionPricePerShare>
          </transactionAmounts>
        </nonDerivativeTransaction>
        <nonDerivativeTransaction>
          <transactionDate><value>2026-12-20</value></transactionDate>
          <transactionCoding><transactionCode>A</transactionCode></transactionCoding>
          <transactionAmounts>
            <transactionShares><value>20000</value></transactionShares>
            <transactionPricePerShare><value>0</value></transactionPricePerShare>
          </transactionAmounts>
        </nonDerivativeTransaction>
      </nonDerivativeTable>
    </ownershipDocument>"""

    txs = parse_form4_xml(xml, source_url="https://www.sec.gov/Archives/edgar/data/1/form4.xml")
    assert len(txs) == 1  # RSU grant 'A' strictly excluded
    assert txs[0]["tx_code"] == "P"
    assert txs[0]["total_value_usd"] == pytest.approx(702500.0)

    # Insert 2 distinct insiders buying within 5 days -> Cluster Buy flag = 1
    conn = db.get_db_connection(isolated_db)
    try:
        cid = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()["id"])
        now = db.utc_now_iso()
        conn.execute(
            """
            INSERT INTO insider_transactions (company_id, insider_name, insider_role, tx_date, tx_code, shares, price_per_share, total_value_usd, source_url, created_at)
            VALUES (?, 'Jane Doe', 'CFO', '2026-12-20', 'P', 5000, 140.5, 702500, 'https://sec.gov/1', ?),
                   (?, 'John Smith', 'Director', '2026-12-23', 'P', 3000, 142.0, 426000, 'https://sec.gov/2', ?)
            """,
            (cid, now, cid, now),
        )
        flagged = flag_insider_clusters(conn, cid)
        conn.commit()
        assert flagged == 2
        rows = conn.execute("SELECT is_cluster_signal FROM insider_transactions WHERE company_id = ?", (cid,)).fetchall()
        assert all(int(r["is_cluster_signal"]) == 1 for r in rows)
    finally:
        conn.close()


def test_sec_xbrl_fundamentals_parser():
    sample_xbrl = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "start": "2025-02-01", "end": "2026-01-31", "val": 130_000_000_000},
                            {"form": "10-Q", "fp": "Q3", "start": "2026-08-01", "end": "2026-10-31", "val": 35_000_000_000},
                        ]
                    }
                },
                "GrossProfit": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "start": "2025-02-01", "end": "2026-01-31", "val": 97_500_000_000},
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "start": "2025-02-01", "end": "2026-01-31", "val": 81_900_000_000},
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "start": "2025-02-01", "end": "2026-01-31", "val": 72_800_000_000},
                        ]
                    }
                },
            }
        }
    }
    rows = parse_sec_xbrl_fundamentals(sample_xbrl, source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json")
    assert len(rows) == 2
    fy = [r for r in rows if r["fiscal_period"] == "FY"][0]
    assert fy["revenue_usd"] == 130_000_000_000
    assert fy["gross_margin_pct"] == pytest.approx(75.0)
    assert fy["op_margin_pct"] == pytest.approx(63.0)


def test_india_nse_announcements_parser():
    assert classify_nse_announcement("Award of Order worth Rs 4,200 Cr from Ministry of Defence") == "ORDER_WIN"
    assert classify_nse_announcement("Outcome of Board Meeting - Quarterly Financial Results") == "EARNINGS"
    assert classify_nse_announcement("USFDA Inspection Observation Form 483") == "REGULATORY"

    sym_map = {"HAL": {"id": 12, "ticker": "HAL.NS", "name": "Hindustan Aeronautics"}}
    payload = [
        {
            "symbol": "HAL",
            "desc": "Award of Order for 40 Tejas Aircraft",
            "attchmntText": "HAL bags major defense contract from Indian Air Force.",
            "an_dt": "26-Dec-2026 14:30:00",
            "seq_id": "99101",
            "attchmntFile": "https://nsearchives.nseindia.com/corporate/hal_order.pdf",
        },
        {
            "symbol": "UNKNOWN_CO",
            "desc": "Ignored ticker",
            "an_dt": "26-Dec-2026 15:00:00",
        },
    ]
    filings, _earns = parse_nse_announcements(payload, sym_map)
    assert len(filings) == 1
    assert filings[0]["authority"] == "NSE"
    assert filings[0]["event_category"] == "ORDER_WIN"


def test_equity_ohlcv_priced_in_and_earnings_window(isolated_db):
    base_dt = datetime(2026, 11, 1, 16, 0, tzinfo=timezone.utc)
    bars = []
    for i in range(25):
        close = 100.0 + (i * 0.5) if i < 20 else 110.0 + ((i - 19) * 2.5)
        bars.append({
            "trade_date": (base_dt + timedelta(days=i)).strftime("%Y-%m-%d"),
            "open_val": close - 0.5,
            "high_val": close + 1.2,
            "low_val": close - 1.1,
            "close_val": close,
            "volume": 1_000_000.0 if i < 24 else 2_500_000.0,
        })
    bench_5d = {bars[-1]["trade_date"]: 1.0}
    enriched = compute_equity_metrics(bars, bench_5d)
    last = enriched[-1]
    assert last["return_5d_pct"] > 8.0
    assert last["excess_5d_vs_bench_pct"] > 7.0
    assert last["atr_14_pct"] > 0.5
    assert last["vol_ratio_20d"] == pytest.approx(2.5, abs=0.05)

    assert classify_priced_in_status(last["return_5d_pct"], last["excess_5d_vs_bench_pct"], last["atr_14_pct"], "TAILWIND") == "ALREADY_PRICED_IN"
    assert classify_priced_in_status(0.4, 0.2, 2.0, "TAILWIND") == "FRESH"

    # Earnings window check (+/- 7 calendar days)
    conn = db.get_db_connection(isolated_db)
    try:
        cid = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()["id"])
        conn.execute(
            "INSERT INTO earnings_calendar (company_id, earnings_date, fiscal_quarter, source_authority, confirmed, created_at) VALUES (?, '2026-12-28', 'Q3', 'SEC_EDGAR', 1, ?)",
            (cid, db.utc_now_iso()),
        )
        conn.commit()
    finally:
        conn.close()

    flag_in, ed = is_within_earnings_window(cid, "2026-12-25", db_path=isolated_db)
    assert flag_in is True
    assert ed == "2026-12-28"
    flag_out, _ = is_within_earnings_window(cid, "2026-12-10", db_path=isolated_db)
    assert flag_out is False


def test_tier_b_fastapi_routes(isolated_db):
    import app as causal_app

    conn = db.get_db_connection(isolated_db)
    try:
        cid = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()["id"])
        now = db.utc_now_iso()
        conn.execute(
            """
            INSERT INTO corporate_filings (company_id, authority, filing_type, event_category, title, summary, filing_date, filed_at, source_url, created_at)
            VALUES (?, 'SEC_EDGAR', '8-K', 'EARNINGS', 'NVDA Form 8-K: Results of Operations', 'Quarterly report', '2026-12-20', ?, 'https://www.sec.gov/Archives/test-8k', ?)
            """,
            (cid, now, now),
        )
        conn.execute(
            """
            INSERT INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, return_5d_pct, excess_5d_vs_bench_pct, atr_14_pct, vol_ratio_20d, fetched_at)
            VALUES (?, '2026-12-24', 142.50, 1.8, 4.2, 2.5, 2.4, 1.35, ?)
            """,
            (cid, now),
        )
        conn.commit()
    finally:
        conn.close()

    with TestClient(causal_app.app) as client:
        r_f = client.get("/filings")
        assert r_f.status_code == 200
        assert "NVDA Form 8-K" in r_f.text

        r_c = client.get("/companies/NVDA")
        assert r_c.status_code == 200
        assert "142.50" in r_c.text

        assert client.get("/api/v1/filings").json()["count"] == 1
        co_api = client.get("/api/v1/companies/NVDA").json()
        assert co_api["latest_price"]["close_val"] == 142.50
