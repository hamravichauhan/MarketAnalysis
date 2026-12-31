"""
Isolated tests for Causal Lab Two-Layer Number-Locked AI Assistant (`chatbot_engine.py`).
"""

import os
import tempfile
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

os.environ["TESTING"] = "1"

import app as app_mod  # noqa: E402
import chatbot_engine  # noqa: E402
import db as db_mod  # noqa: E402
import security  # noqa: E402
from watchlist_seed import seed_watchlist  # noqa: E402


def test_chatbot_all_intents_and_advice_guard(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test_chat.db")
        db_mod.init_db(db_path, force=True)
        seed_watchlist(db_path=db_path)
        conn = db_mod.get_db_connection(db_path)
        now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
        now_iso = now.isoformat()
        try:
            nv_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()["id"])
            am_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'AMD'").fetchone()["id"])
            for i in range(60):
                dt = (now - timedelta(days=60 - i)).strftime("%Y-%m-%d")
                conn.execute(
                    "INSERT OR IGNORE INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, return_5d_pct, atr_14_pct, dist_200d_pct, fetched_at) VALUES (?, ?, ?, 1.2, 3.0, 2.5, 8.0, ?)",
                    (nv_id, dt, 100.0 + i * 0.5, now_iso),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO market_prices_daily (company_id, trade_date, close_val, return_1d_pct, return_5d_pct, atr_14_pct, dist_200d_pct, fetched_at) VALUES (?, ?, ?, -0.4, 0.8, 2.2, 2.0, ?)",
                    (am_id, dt, 120.0 + i * 0.2, now_iso),
                )
            conn.commit()
        finally:
            conn.close()

        monkeypatch.setenv("CAUSAL_DB_PATH", db_path)
        monkeypatch.setenv("TESTING", "1")
        security.clear_mem_cache()

        # 1. Company lookup + no financial advice guard
        r1 = chatbot_engine.answer_question("Should I buy NVDA?", db_path=db_path)
        assert r1["intent"] == "company_snapshot"
        assert "NVDA" in r1["answer"]
        assert "cannot tell you to buy or sell" in r1["answer"]
        assert r1["mode"] == "layer1_verified"

        # 2. Compare 2 companies
        r2 = chatbot_engine.answer_question("Compare NVDA and AMD", db_path=db_path)
        assert r2["intent"] == "compare_companies"
        assert "NVDA" in r2["answer"] and "AMD" in r2["answer"]

        # 3. Site guide
        r3 = chatbot_engine.answer_question("What is HRP?", db_path=db_path)
        assert r3["intent"] == "site_guide"
        assert any(lk["href"] == "/portfolio" for lk in r3["links"])

        # 5. "which company will grow today assume what if i invest 100$" routes to daily_sim (NOT market_pulse!)
        r4 = chatbot_engine.answer_question("which company will grow today assume what if i invest 100$", db_path=db_path)
        assert r4["intent"] == "daily_sim"
        assert "Daily $100 Research Sim" in r4["answer"]
        assert "cannot tell you to buy or sell" in r4["answer"]

        # 6. Multi-turn pronoun resolution ("it" / "its") using history!
        hist = [
            {"role": "user", "content": "Tell me about NVDA"},
            {"role": "assistant", "content": r1["answer"]},
        ]
        r5 = chatbot_engine.answer_question("What are its risks?", history=hist, db_path=db_path)
        assert r5["intent"] == "company_risk"
        assert r5["facet"] == "risk"
        assert "NVDA" in r5["answer"]
        assert "5Y risk" in r5["answer"]
        assert isinstance(r5.get("suggestions"), list) and len(r5["suggestions"]) >= 2

        r6 = chatbot_engine.answer_question("Compare it with AMD", history=hist, db_path=db_path)
        assert r6["intent"] == "compare_companies"
        assert "NVDA" in r6["answer"] and "AMD" in r6["answer"]

        # 7. Cross-universe rankings
        r7 = chatbot_engine.answer_question("What are the highest quality stocks?", db_path=db_path)
        assert r7["intent"] == "universe_ranking"
        assert "Top 6 Highest Quality" in r7["answer"]

        # 8. Fuzzy typo match ("nvdia" -> NVDA)
        r8 = chatbot_engine.answer_question("tell me about nvdia", db_path=db_path)
        assert r8["intent"] == "company_snapshot"
        assert "NVDA" in r8["answer"]

        # 9. Hub/sector filter & hub comparison
        r9 = chatbot_engine.answer_question("Show US semiconductor stocks", db_path=db_path)
        assert r9["intent"] == "hub_sector_filter"
        assert "NVDA" in r9["answer"]

        # 10. Read-only GET /api/chat?q=...&ctx=NVDA (Cloudflare public gateway compatible, avoids 414!)
        client = TestClient(app_mod.app)
        assert client.get("/ask").status_code == 200
        assert "Clear chat" in client.get("/ask").text
        assert "Ask AI" in client.get("/").text
        r_get = client.get("/api/chat", params={"q": "What are its risks?", "ctx": "NVDA"})
        assert r_get.status_code == 200
        assert r_get.json()["intent"] == "company_risk"
        assert "NVDA" in r_get.json()["answer"]
        r_api = client.post("/api/chat", json={"question": "How does the screener work?", "history": hist})
        assert r_api.status_code == 200
        assert r_api.json()["intent"] == "site_guide"
        assert "fallback_reason" in r_api.json()
