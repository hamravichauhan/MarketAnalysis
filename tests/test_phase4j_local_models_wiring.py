"""Isolated pytest coverage for Phase 4J open-weight model wiring & Number-Locked Qwen synthesis."""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_qwen_dossier_enhancer_enforces_number_lock_and_preserves_hypotheses(tmp_path, monkeypatch):
    db_file = tmp_path / "test_phase4j.db"
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", str(db_file))

    import db
    import watchlist_seed
    import causal_dossier
    import local_models
    import scorecard

    db.init_db(str(db_file))
    watchlist_seed.seed_watchlist(str(db_file))

    conn = db.get_db_connection(str(db_file))
    try:
        nvda_id = conn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()[0]
        cur = conn.execute(
            """INSERT INTO event_clusters
               (slug, title, summary, event_date, status, source_count, convergent_origins_count,
                market_impact_score, impact_tier, source_origins_json, hubs_json, countries_json,
                sectors_json, commodities_json, macro_channels_json, channel_direction_json,
                impact_breakdown_json, created_at, updated_at)
               VALUES ('nvda-ai-capex', 'Hyperscalers boost AI chip capex by 25%',
                       'Cloud providers expanded AI server budgets.', '2026-12-20', 'active', 2, 2,
                       82, 'HIGH', '["extrovertnerd","meridian"]', '["US"]', '["USA"]',
                       '["Semiconductors"]', '[]', '["ai_capex"]', '{"ai_capex":"UP"}', '{}',
                       '2026-12-20T00:00:00Z', '2026-12-20T00:00:00Z')"""
        )
        eid = cur.lastrowid
        lcur = conn.execute(
            """INSERT INTO event_company_links
               (link_key, event_cluster_id, filing_id, company_id, order_type, match_pathway,
                matched_channel, via_company_ticker, match_confidence, inferred_direction,
                source_origin, source_tier, created_at)
               VALUES ('ev:1|co:nvda', ?, NULL, ?, '1ST_ORDER', 'DIRECT_MENTION', 'ai_capex', '',
                       90, 'TAILWIND', 'extrovertnerd', 1, '2026-12-20T00:00:00Z')""",
            (eid, nvda_id),
        )
        conn.commit()
    finally:
        conn.close()

    gen = causal_dossier.generate_causal_dossiers(db_path=str(db_file))
    assert gen["dossiers_created"] == 1
    scorecard.lock_hypotheses_from_dossiers(db_path=str(db_file))

    # Mock Qwen returning 3 clean grounded fields and 1 hallucinated field ($999 billion)
    def fake_qwen(items, *, model_id="", device="auto", force_enable=False):
        out = []
        for it in items:
            # Verify grounding on a clean field vs hallucinated field via real verifier
            import verifier
            gt_nums, gt_dates = verifier.collect_ground_truth(it["facts"], it["signals"])
            cands = {
                "market_link": "Higher cloud AI infrastructure budgets directly raise accelerator demand across hyperscalers.",
                "company_effect": "Stronger data-center orders support NVIDIA GPU revenue growth without altering pricing.",
                "counter_thesis": "Rival custom silicon could slow orders by $999 billion next quarter.",
                "invalidation": "Invalidated if major cloud providers cut data-center capex guidance next quarter.",
            }
            accepted, rejected = {}, []
            for k, v in cands.items():
                ok, bad = verifier.check_text_grounded(v, gt_nums, gt_dates)
                if ok:
                    accepted[k] = v
                else:
                    rejected.append(f"{k}:{','.join(bad)}")
            out.append({
                "id": it["id"],
                "model": "Qwen/Qwen2.5-3B-Instruct",
                "device": "cuda",
                "fields": accepted,
                "rejected": rejected,
                "status": "llm_verified",
            })
        return out

    monkeypatch.setattr(local_models, "synthesize_dossier_with_qwen", fake_qwen)

    res = causal_dossier.enhance_top_dossiers_with_qwen(limit=5, db_path=str(db_file), force_enable=True)
    assert res["upgraded"] == 1
    assert res["rejected_fields"] == 1  # The hallucinated $999 billion counter-thesis MUST be rejected!

    conn = db.get_db_connection(str(db_file))
    try:
        dos = dict(conn.execute("SELECT * FROM causal_dossiers LIMIT 1").fetchone())
        assert dos["synthesis_mode"] == "llm_verified"
        assert "$999" not in dos["counter_thesis"]  # Kept deterministic verified fallback
        chain = json.loads(dos["transmission_chain_json"])
        assert "hyperscalers" in chain[1]["detail"]
        audit_cnt = conn.execute("SELECT COUNT(*) FROM verification_audit WHERE entity_type = 'causal_dossier_llm'").fetchone()[0]
        assert audit_cnt == 1
        hyp_cnt = conn.execute("SELECT COUNT(*) FROM paper_hypotheses").fetchone()[0]
        assert hyp_cnt == 1
    finally:
        conn.close()


def test_local_models_safe_noop_under_testing(monkeypatch):
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_LOCAL_MODELS_ENABLED", "true")
    import local_models

    assert local_models.local_models_enabled() is False
    assert local_models.embed_texts(["test headline"]) is None
    tone = local_models.analyze_financial_tone("Company beats estimates and raises guidance")
    assert tone["engine"] == "deterministic"
    assert tone["label"] == "positive"
    qres = local_models.synthesize_dossier_with_qwen([{"id": 1}])
    assert qres[0]["status"] == "skipped_disabled"


def test_additive_vault_merge_preserves_analyst_scorecard_and_llm_dossiers(tmp_path, monkeypatch):
    vault_db = tmp_path / "vault_space1.db"
    analyst_db = tmp_path / "analyst_space2.db"
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", str(analyst_db))

    import db
    import hf_sync
    import watchlist_seed
    import causal_dossier
    import scorecard
    import proof_ledger

    # Initialize both isolated DBs
    db.init_db(str(vault_db))
    watchlist_seed.seed_watchlist(str(vault_db))
    db.init_db(str(analyst_db))
    watchlist_seed.seed_watchlist(str(analyst_db))

    # Analyst DB has Event A (id=1), an LLM-verified dossier, a locked hypothesis, and a sealed proof day
    aconn = db.get_db_connection(str(analyst_db))
    try:
        nvda_id = aconn.execute("SELECT id FROM companies WHERE ticker = 'NVDA'").fetchone()[0]
        cur = aconn.execute(
            """INSERT INTO event_clusters
               (slug, title, summary, event_date, status, source_count, convergent_origins_count,
                market_impact_score, impact_tier, source_origins_json, hubs_json, countries_json,
                sectors_json, commodities_json, macro_channels_json, channel_direction_json,
                impact_breakdown_json, created_at, updated_at)
               VALUES ('ev-analyst-only', 'Analyst existing event', 'Existing summary', '2026-12-25', 'active', 1, 1,
                       75, 'HIGH', '["meridian"]', '["US"]', '["USA"]', '["Semiconductors"]', '[]',
                       '["ai_capex"]', '{"ai_capex":"UP"}', '{}', '2026-12-25T00:00:00Z', '2026-12-25T00:00:00Z')"""
        )
        eid = cur.lastrowid
        aconn.execute(
            """INSERT INTO event_company_links
               (link_key, event_cluster_id, filing_id, company_id, order_type, match_pathway,
                matched_channel, via_company_ticker, match_confidence, inferred_direction,
                source_origin, source_tier, created_at)
               VALUES ('ev:a|co:nvda', ?, NULL, ?, '1ST_ORDER', 'DIRECT_MENTION', 'ai_capex', '',
                       88, 'TAILWIND', 'meridian', 1, '2026-12-25T00:00:00Z')""",
            (eid, nvda_id),
        )
        aconn.commit()
    finally:
        aconn.close()

    causal_dossier.generate_causal_dossiers(db_path=str(analyst_db))
    scorecard.lock_hypotheses_from_dossiers(db_path=str(analyst_db))
    proof_ledger.record_daily_accuracy_proof(db_path=str(analyst_db), proof_date="2026-12-26")

    # Mark analyst dossier as llm_verified
    aconn = db.get_db_connection(str(analyst_db))
    try:
        aconn.execute("UPDATE causal_dossiers SET synthesis_mode = 'llm_verified'")
        aconn.commit()
    finally:
        aconn.close()

    # Vault DB (Space 1) has a brand-new event (also id=1 in vault!), a new signal, a new filing + enrichment, and an insider buy
    vconn = db.get_db_connection(str(vault_db))
    try:
        ibe_id = vconn.execute("SELECT id FROM companies WHERE ticker = 'IBE.MC'").fetchone()[0]
        vev_id = vconn.execute(
            """INSERT INTO event_clusters
               (slug, title, summary, event_date, status, source_count, convergent_origins_count,
                market_impact_score, impact_tier, source_origins_json, hubs_json, countries_json,
                sectors_json, commodities_json, macro_channels_json, channel_direction_json,
                impact_breakdown_json, created_at, updated_at)
               VALUES ('ev-vault-new', 'Vault fresh power grid shock', 'New grid capex wave', '2026-12-27', 'active', 2, 2,
                       84, 'HIGH', '["meridian","rss_sector"]', '["EUROPE"]', '["ESP"]', '["Power & Utilities"]', '[]',
                       '["us_10y_yield"]', '{"us_10y_yield":"DOWN"}', '{}', '2026-12-27T01:00:00Z', '2026-12-27T01:00:00Z')"""
        ).lastrowid
        vconn.execute(
            """INSERT INTO raw_signals
               (id, source_origin, source_name, source_tier, upstream_section, url, external_url,
                title, summary, published_at, first_seen_at, title_norm, content_hash, event_cluster_id)
               VALUES ('sig-v1', 'meridian', 'Meridian', 1, 'geo', 'https://example.org/v1', '',
                       'Vault fresh power grid shock', 'Summary', '2026-12-27T01:00:00Z',
                       '2026-12-27T01:05:00Z', 'vault fresh power grid shock', 'hashv1', ?)""",
            (vev_id,),
        )
        vfl_id = vconn.execute(
            """INSERT INTO corporate_filings
               (company_id, authority, filing_type, item_codes_json, event_category, title, summary,
                filing_date, filed_at, source_url, raw_meta_json, created_at)
               VALUES (?, 'SEC_EDGAR', '8-K', '["1.01"]', 'ORDER_WIN', 'Major grid contract win', 'Details',
                       '2026-12-27', '2026-12-27T02:00:00Z', 'https://sec.gov/example-ibe-1', '{}', '2026-12-27T02:00:00Z')""",
            (ibe_id,),
        ).lastrowid
        vconn.execute(
            """INSERT INTO filing_enrichments
               (filing_id, extracted_value_inr_cr, extracted_client, exhibit_url, risk_diff_summary,
                added_risk_terms_json, removed_risk_terms_json, extracted_at)
               VALUES (?, 500.0, 'GridCo', 'https://sec.gov/ex99', 'Low risk diff', '[]', '[]', '2026-12-27T02:05:00Z')""",
            (vfl_id,),
        )
        vconn.execute(
            """INSERT INTO insider_transactions
               (company_id, filing_id, insider_name, insider_role, tx_date, tx_code, shares,
                price_per_share, total_value_usd, is_cluster_signal, source_url, created_at)
               VALUES (?, ?, 'Jane Exec', 'CFO', '2026-12-26', 'P', 1000, 14.5, 14500, 0,
                       'https://sec.gov/form4-ibe-1', '2026-12-27T02:10:00Z')""",
            (ibe_id, vfl_id),
        )
        vconn.commit()
    finally:
        vconn.close()

    # Merge Space 1 vault into Space 2 analyst
    mres = hf_sync.merge_collector_vault_db(str(vault_db), target_db_path=str(analyst_db))
    assert mres["status"] == "merged"
    assert mres["added_events"] == 1
    assert mres["added_signals"] == 1
    assert mres["added_filings"] == 1
    assert mres["added_insiders"] == 1
    assert mres["preserved_hypotheses"] == 1
    assert mres["preserved_llm_dossiers"] == 1
    assert mres["preserved_proof_days"] == 1

    # Verify signal FK remapped cleanly to analyst's new event_cluster_id (not colliding with id=1!)
    aconn = db.get_db_connection(str(analyst_db))
    try:
        ev_map = {r["slug"]: r["id"] for r in aconn.execute("SELECT id, slug FROM event_clusters").fetchall()}
        sig_ev = aconn.execute("SELECT event_cluster_id FROM raw_signals WHERE id = 'sig-v1'").fetchone()[0]
        assert sig_ev == ev_map["ev-vault-new"]
        assert sig_ev != ev_map["ev-analyst-only"]
        assert aconn.execute("SELECT COUNT(*) FROM filing_enrichments").fetchone()[0] == 1
        assert aconn.execute("SELECT COUNT(*) FROM daily_accuracy_proof_ledger").fetchone()[0] == 1
        assert aconn.execute("SELECT COUNT(*) FROM causal_dossiers WHERE synthesis_mode = 'llm_verified'").fetchone()[0] == 1
    finally:
        aconn.close()


def test_hf_sync_guards_protect_llm_verified_dossiers_and_proof_days():
    import hf_sync

    # Shrink guard refuses overwriting remote 10 LLM dossiers with 0
    local_stale = {"events": 1027, "hypotheses": 144, "proof_days": 2, "llm_verified_dossiers": 0}
    remote_rich = {"events": 1027, "hypotheses": 144, "proof_days": 2, "llm_verified_dossiers": 10}
    refuse_up = hf_sync.should_refuse_upload(local_stale, remote_rich)
    assert refuse_up is not None and "llm_verified_dossiers" in refuse_up

    # Freshness guard ALLOWS restoring remote 10 LLM dossiers into stale local process
    assert hf_sync.should_refuse_restore(local_stale, remote_rich) is None
    # And refuses downgrading 10 LLM dossiers back to 0
    refuse_down = hf_sync.should_refuse_restore(remote_rich, local_stale)
    assert refuse_down is not None and "LLM-verified" in refuse_down

    # Proof days shrink guard
    refuse_proof = hf_sync.should_refuse_upload(
        {"events": 100, "hypotheses": 10, "proof_days": 1, "llm_verified_dossiers": 0},
        {"events": 100, "hypotheses": 10, "proof_days": 2, "llm_verified_dossiers": 0},
    )
    assert refuse_proof is not None and "proof_days" in refuse_proof


def test_security_middleware_same_origin_proxy_guard(tmp_path, monkeypatch):
    db_file = tmp_path / "test_sec_proxy.db"
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CAUSAL_DB_PATH", str(db_file))

    import config as _cfg
    import db
    import watchlist_seed
    import security
    from fastapi.testclient import TestClient
    import app as causal_app

    db.init_db(str(db_file))
    watchlist_seed.seed_watchlist(str(db_file))
    security.reset_security_state()

    # Temporarily exercise the production API harvest guard in-memory without touching prod DB
    monkeypatch.setattr(_cfg, "is_testing_mode", lambda: False)
    client = TestClient(causal_app.app)

    # Direct external scrape with no Sec-Fetch-Site / Referer MUST be blocked 403
    r_block = client.get("/api/v1/search?q=nvidia")
    assert r_block.status_code == 403

    # Browser same-origin via Sec-Fetch-Site MUST pass 200
    r_ok_sfs = client.get(
        "/api/v1/search?q=nvidia",
        headers={"Sec-Fetch-Site": "same-origin", "X-Forwarded-Host": "causal-lab.ravichauhanbhai26.workers.dev", "X-Forwarded-Proto": "https"},
    )
    assert r_ok_sfs.status_code == 200

    # Scheme-mismatched Referer matching X-Forwarded-Host MUST pass 200
    r_ok_ref = client.get(
        "/api/v1/search?q=nvidia",
        headers={"Referer": "https://causal-lab.ravichauhanbhai26.workers.dev/companies/IBE.MC", "X-Forwarded-Host": "causal-lab.ravichauhanbhai26.workers.dev"},
    )
    assert r_ok_ref.status_code == 200

    # Cross-site Referer MUST be blocked 403
    r_bad_ref = client.get(
        "/api/v1/search?q=nvidia",
        headers={"Referer": "https://evil-scraper.example/steal"},
    )
    assert r_bad_ref.status_code == 403
