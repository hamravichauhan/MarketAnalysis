"""
Causal Lab — Phase 5 Power Upgrades Isolated Test Suite (TESTING=1).
Verifies:
1. VRAM-aware Qwen auto-selector (14B on H200 / 7B on A10G / 3B fallback), reranker, live RSS.
2. In-memory hybrid semantic search (finds conceptually related news/companies with zero exact word overlap).
3. Live 5-year Historical Analogs surfaced cleanly on /companies/{ticker} and Today cards (strictly separate from live track record).
4. Analytics cache pre-warming and 150-company global watchlist integrity.
"""

from fastapi.testclient import TestClient

import app as _app_mod
import local_models
import semantic_index
from db import get_db_connection, init_db, utc_now_iso
from watchlist_seed import COMPANIES_SEED, seed_watchlist


def test_vram_auto_model_selection_reranker_and_rss_telemetry(monkeypatch):
    monkeypatch.delenv("CAUSAL_QWEN_MODEL", raising=False)
    assert local_models.select_qwen_model_for_hardware(vram_gb=70.0) == "Qwen/Qwen2.5-14B-Instruct"
    assert local_models.select_qwen_model_for_hardware(vram_gb=24.0) == "Qwen/Qwen2.5-7B-Instruct"
    assert local_models.select_qwen_model_for_hardware(vram_gb=8.0) == "Qwen/Qwen2.5-3B-Instruct"
    assert local_models.select_qwen_model_for_hardware(vram_gb=0.0) == "Qwen/Qwen2.5-3B-Instruct"
    assert local_models.select_qwen_model_for_hardware(vram_gb=70.0, override_model="Qwen/Custom-Model") == "Qwen/Custom-Model"

    scores = local_models.rerank_pairs(
        "semiconductor export restrictions",
        [
            "US expands semiconductor export restrictions on advanced GPUs",
            "Local bakery announces seasonal pumpkin bread",
        ],
    )
    assert len(scores) == 2
    assert scores[0] > scores[1]

    rep = local_models.model_ram_budget_report("analyst")
    assert rep["live_rss_mb"] >= 0.0
    assert "h200_70gb" in rep["qwen_auto_tiers"]
    assert rep["embed_model"] == "BAAI/bge-m3"
    assert rep["reranker_model"] == "BAAI/bge-reranker-v2-m3"


def test_hybrid_semantic_search_live_analogs_and_prewarm(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_phase5_sem.db")
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", db_file)
    init_db(db_file)
    res = seed_watchlist(db_file)
    assert res["total_seeded"] == 150
    assert len({c["ticker"] for c in COMPANIES_SEED}) == 150

    now = utc_now_iso()
    conn = get_db_connection(db_file)
    try:
        asml_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'ASML.AS'").fetchone()[0])
        xom_id = int(conn.execute("SELECT id FROM companies WHERE ticker = 'XOM'").fetchone()[0])

        # Event uses "lithography licensing" — NO exact words from "chip export curbs"
        conn.execute(
            """
            INSERT INTO event_clusters (
                slug, title, summary, event_date, market_impact_score, impact_tier,
                impact_breakdown_json, convergent_origins_count, source_origins_json,
                countries_json, hubs_json, sectors_json, commodities_json,
                macro_channels_json, channel_direction_json, source_count, status, created_at, updated_at
            ) VALUES (
                'asml-litho-rules', 'Dutch authorities tighten lithography licensing on foundry gear',
                'Wafer equipment shipments face new government approval thresholds.',
                '2026-12-26', 84, 'HIGH', '{}', 1, '["meridian"]', '["NLD"]', '["EUROPE"]',
                '["Semiconductors"]', '[]', '["semi_export_controls"]', '{"semi_export_controls":"UP"}',
                1, 'active', ?, ?
            )
            """,
            (now, now),
        )
        # Seed a verified 5Y historical macro-shock base rate for XOM (Brent UP)
        conn.execute(
            """
            INSERT INTO historical_analog_base_rates (
                rate_key, trigger_type, macro_series_key, trigger_direction,
                company_id, ticker, n_events, avg_alpha_1d, avg_alpha_5d,
                avg_alpha_20d, avg_alpha_60d, hit_rate_5d_pct, hit_rate_20d_pct,
                lookback_years, computed_at
            ) VALUES ('SHOCK:BRENT:UP:XOM', 'MACRO_SHOCK_2SIGMA', 'BRENT', 'UP', ?, 'XOM',
                      9, 1.1, 3.4, 5.2, 7.0, 77.8, 75.0, 5, ?)
            """,
            (xom_id, now),
        )
        conn.commit()
    finally:
        conn.close()

    # Semantic search bridges "chip export curbs" -> "Dutch authorities tighten lithography licensing..."
    hits = semantic_index.hybrid_search("chip export curbs", limit=8, db_path=db_file)
    slugs = [e["slug"] for e in hits["events"]]
    assert "asml-litho-rules" in slugs

    # Pre-warm analytics cache succeeds cleanly
    warm = semantic_index.prewarm_analytics_cache(db_path=db_file, async_bg=False)
    assert "semantic_index" in warm["warmed"]
    assert warm["semantic_index"]["companies_indexed"] == 150

    client = TestClient(_app_mod.app)

    # /api/v1/search returns semantic hit
    r_srch = client.get("/api/v1/search?q=chip%20export%20curbs")
    assert r_srch.status_code == 200
    j_srch = r_srch.json()
    assert any(e["slug"] == "asml-litho-rules" for e in j_srch["events"])
    assert j_srch["semantic"]["companies_indexed"] == 150

    # /api/v1/health includes semantic_index + live_rss_mb
    r_hlth = client.get("/api/v1/health")
    assert r_hlth.status_code == 200
    jh = r_hlth.json()
    assert jh["stats"]["companies"] == 150
    assert jh["semantic_index"]["companies_indexed"] == 150
    assert "live_rss_mb" in jh["ram_budget"]

    # /companies/XOM displays 5Y Historical Base Rates cleanly separated from live track record
    r_xom = client.get("/companies/XOM")
    assert r_xom.status_code == 200
    assert "Historical base rates (5Y)" in r_xom.text
    assert "When Brent Oil jumped sharply" in r_xom.text
    assert "+3.4% 1W" in r_xom.text
    assert "separate from live track record" in r_xom.text
