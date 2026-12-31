"""Golden evaluation suite for Causal Lab's AI Research Assistant (v4).

Uses an isolated temporary SQLite database (respects TESTING=1 DB isolation guard).
Covers routing accuracy, fuzzy typos, focused company facets, multi-turn ctx
pronoun resolution, compound hub/sector/modifier queries, advice-guard refusals,
site guide lookups, and latency/telemetry fields.
"""

from datetime import datetime, timedelta, timezone

import pytest

import chatbot_engine
import db as db_mod
import security
from watchlist_seed import seed_watchlist


@pytest.fixture(scope="module")
def eval_db_path(tmp_path_factory):
    db_path = str(tmp_path_factory.mktemp("chat_eval") / "eval.db")
    db_mod.init_db(db_path, force=True)
    seed_watchlist(db_path=db_path)
    conn = db_mod.get_db_connection(db_path)
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    now_iso = now.isoformat()
    try:
        rows = conn.execute("SELECT id, ticker FROM companies WHERE active = 1").fetchall()
        for r in rows:
            cid = int(r["id"])
            for i in range(40):
                dt = (now - timedelta(days=40 - i)).strftime("%Y-%m-%d")
                ret = 0.8 if (cid + i) % 2 == 0 else -0.6
                dist = -12.0 if cid % 3 == 0 else 6.0
                conn.execute(
                    "INSERT OR IGNORE INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, return_5d_pct, atr_14_pct, dist_200d_pct, fetched_at) VALUES (?, ?, ?, ?, ?, 2.1, ?, ?)",
                    (cid, dt, 100.0 + i * 0.3, ret, ret * 2.0, dist, now_iso),
                )
        conn.commit()
    finally:
        conn.close()
    security.clear_mem_cache()
    return db_path


@pytest.mark.parametrize(
    "query,expected_intent",
    [
        ("Market mood today", "market_pulse"),
        ("What is the VIX regime right now?", "market_pulse"),
        ("Show US semiconductor stocks", "hub_sector_filter"),
        ("Compare US and India", "hub_compare"),
        ("Oversold Indian banks", "compound_filter"),
        ("High quality US chip stocks", "compound_filter"),
        ("Highest quality stocks", "universe_ranking"),
        ("Biggest movers today", "universe_ranking"),
        ("Most oversold stocks", "universe_ranking"),
        ("Top insider buys", "universe_ranking"),
        ("Daily $100 basket", "daily_sim"),
        ("which company will grow today assume what if i invest 100$", "daily_sim"),
        ("How accurate is Causal Lab?", "track_record"),
        ("What is our Brier score?", "track_record"),
        ("Radar divergences", "radar"),
        ("Leading industries", "radar"),
        ("Oil spike event study", "event_study"),
        ("Stocks hurt by oil spike", "event_study"),
        ("Closest past macro regimes", "macro_analogs"),
        ("Earnings reaction study", "earnings_study"),
        ("What is HRP?", "site_guide"),
        ("How does the screener work?", "site_guide"),
        ("Where are filings?", "site_guide"),
        ("What is CUSUM?", "site_guide"),
        ("What is SHA-256 proof?", "site_guide"),
    ],
)
def test_golden_intent_routing(eval_db_path, query, expected_intent):
    res = chatbot_engine.answer_question(query, db_path=eval_db_path)
    assert res["intent"] == expected_intent, f"Query {query!r} got {res['intent']!r} (expected {expected_intent!r})"
    assert res["answer"].strip()
    assert isinstance(res.get("latency_ms"), int) and res["latency_ms"] >= 0
    assert res["mode"] == "layer1_verified"
    assert res["fallback_reason"] == "testing_mode"


def test_company_facets_and_multiturn_ctx(eval_db_path):
    r_snap = chatbot_engine.answer_question("tell me about nvdia", db_path=eval_db_path)
    assert r_snap["intent"] == "company_snapshot"
    assert r_snap["active_ticker"] == "NVDA"

    r_risk = chatbot_engine.answer_question("What are its risks?", history=[{"role": "user", "content": "NVDA"}], db_path=eval_db_path)
    assert r_risk["intent"] == "company_risk"
    assert r_risk["facet"] == "risk"
    assert "Risk & Downside Profile" in r_risk["answer"]
    assert r_risk["active_ticker"] == "NVDA"

    r_chain = chatbot_engine.answer_question("Who supplies it?", history=[{"role": "user", "content": "NVDA"}], db_path=eval_db_path)
    assert r_chain["intent"] == "company_supply_chain"
    assert r_chain["facet"] == "supply_chain"
    assert r_chain["active_ticker"] == "NVDA"

    r_ins = chatbot_engine.answer_question("Any insider activity?", history=[{"role": "user", "content": "NVDA"}], db_path=eval_db_path)
    assert r_ins["intent"] == "company_insiders"
    assert r_ins["facet"] == "insiders"


def test_advice_guard_appended(eval_db_path):
    res = chatbot_engine.answer_question("Should I buy NVDA right now?", db_path=eval_db_path)
    assert "Research only" in res["answer"]
    assert "cannot tell you to buy or sell" in res["answer"]
