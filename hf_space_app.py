"""
Causal Lab — Hugging Face Gradio SDK Entrypoint (Gradio 4/5/6 & ZeroGPU compatible).

Uses Gradio's native `demo.launch(ssr_mode=False)` lifecycle directly on port 7860
(no Node SSR proxy conflict!) and mounts our full FastAPI workbench onto the FastAPI
instance returned by `demo.launch()` so every route (`/`, `/briefing`, `/compare`,
`/playground`, `/dossiers`, `/proof`, `/dataset`, `/companies`, `/api/v1/*`) serves live.

ZeroGPU Open-Weight Model Slots (`@spaces.GPU`, strictly $0/month, zero external APIs):
  - `run_collector_nlp_batch`: Runs `ProsusAI/finbert` + `GLiNER` + multilingual embeddings
    on high-impact events, updates causal links, and syncs to private HF Dataset vault.
  - `run_analyst_qwen_batch`: Runs `Qwen/Qwen2.5-3B-Instruct` in bf16 on free A10G ZeroGPU
    strictly behind `verifier.check_text_grounded` Number & Date Lock to enrich top dossiers,
    clears in-memory cache, and backs up to private HF Dataset scorecard.
"""

import json
import os
import time
import traceback
from typing import Any, Dict

# IMPORTANT: `import spaces` MUST occur before `torch` / `gradio` / background threads
# so Hugging Face ZeroGPU can patch `torch.cuda` cleanly for forked GPU workers.
try:
    import spaces  # type: ignore[import-not-found]
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _DummySpaces()

import gradio as gr  # type: ignore[import-not-found]

from app import app as fastapi_app
from local_models import get_space_role, model_ram_budget_report

ROLE = get_space_role()
print(f"[Causal Lab] Starting HF Gradio Space | role={ROLE}", flush=True)


def _bootstrap_fastapi_lifespan() -> None:
    try:
        from hf_sync import merge_collector_vault_into_analyst, restore_from_hf_dataset
        from db import init_db
        from watchlist_seed import seed_watchlist
        from app import _start_optional_refresh_loop

        res = restore_from_hf_dataset(role=ROLE)
        print(f"[Causal Lab] HF restore: {res.get('status')} ({res.get('reason', res.get('repo_id', ''))})", flush=True)
        init_db()
        seed_watchlist()
        if ROLE == "analyst":
            mres = merge_collector_vault_into_analyst()
            print(f"[Causal Lab] Vault merge: {mres}", flush=True)
        _start_optional_refresh_loop()
        # Keep Space 1 (collector) parent process 100% PyTorch/CUDA-clean so HF ZeroGPU
        # forked GPU workers (`run_nlp` & `run_qwen`) initialize CUDA cleanly every time.
        # Space 2 (analyst) pre-warms BGE-M3 + BGE-Reranker-v2-m3 + quant caches in CPU RAM.
        if ROLE != "collector":
            import semantic_index
            semantic_index.prewarm_analytics_cache(async_bg=True)
            print(f"[Causal Lab] Bootstrap complete (role={ROLE}). Pre-warming semantic index & caches in background.", flush=True)
        else:
            print(f"[Causal Lab] Bootstrap complete (role={ROLE}). Parent kept CUDA-clean for ZeroGPU workers.", flush=True)
    except Exception:
        print("[Causal Lab] Bootstrap error:\n" + traceback.format_exc(), flush=True)


_bootstrap_fastapi_lifespan()


@spaces.GPU(duration=60)
def _collector_nlp_gpu_worker(sample_limit: int = 25) -> str:
    """Space 1 ZeroGPU/CPU NLP pass: FinBERT tone + GLiNER-large NER + BGE-M3 Embeddings."""
    t0 = time.monotonic()
    import local_models
    from db import get_db_connection, init_db
    from causal_matcher import match_events_and_filings
    from hf_sync import backup_to_hf_dataset, restore_from_hf_dataset
    from security import clear_mem_cache

    restore_from_hf_dataset(role=ROLE)
    init_db(force=True)
    lim = max(3, min(int(sample_limit or 40), 80))
    conn = get_db_connection()
    try:
        ev_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, title, summary, market_impact_score
                FROM event_clusters
                WHERE status = 'active'
                ORDER BY market_impact_score DESC, event_date DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
        ]
    finally:
        conn.close()

    texts = [f"{r['title']}. {str(r['summary'] or '')[:220]}" for r in ev_rows]
    embs = local_models.embed_texts(texts, force_enable=True)
    emb_dim = len(embs[0]) if (embs and embs[0]) else 0

    samples = []
    finbert_hits = 0
    gliner_hits = 0
    finbert_updates = []
    # Score up to 120 recent active events with real ProsusAI/finbert on GPU and persist to SQLite
    conn = get_db_connection()
    try:
        recent_for_fb = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, title, summary
                FROM event_clusters
                WHERE status = 'active'
                ORDER BY event_date DESC, market_impact_score DESC
                LIMIT 120
                """
            ).fetchall()
        ]
    finally:
        conn.close()

    for idx_fb, r in enumerate(recent_for_fb):
        blob = f"{r['title']}. {str(r['summary'] or '')[:240]}"
        tone = local_models.analyze_financial_tone(blob, force_enable=True)
        if tone.get("engine") == "ProsusAI/finbert":
            finbert_hits += 1
            finbert_updates.append((str(tone.get("label", "neutral")).lower(), float(tone.get("score", 0.5)), int(r["id"])))
        if idx_fb < 10:
            ents = local_models.extract_zero_shot_entities(blob, force_enable=True)
            if any(e.get("engine") == "gliner" for e in ents):
                gliner_hits += 1
            samples.append({
                "title": str(r["title"])[:85],
                "tone": tone,
                "entities": [f"{e['text']} ({e['label']})" for e in ents[:5]],
            })

    if finbert_updates:
        conn = get_db_connection()
        try:
            conn.executemany(
                "UPDATE event_clusters SET finbert_label = ?, finbert_score = ? WHERE id = ?",
                finbert_updates,
            )
            conn.commit()
        finally:
            conn.close()

    import quant_engine
    sent_mom = quant_engine.compute_sentiment_momentum()

    # Re-run causal matcher with models active so GLiNER & FinBERT enrich links
    prev_flag = os.environ.get("CAUSAL_LOCAL_MODELS_ENABLED")
    os.environ["CAUSAL_LOCAL_MODELS_ENABLED"] = "true"
    try:
        match_res = match_events_and_filings(max_events=min(lim, 60), max_filings=50)
    finally:
        if prev_flag is None:
            os.environ.pop("CAUSAL_LOCAL_MODELS_ENABLED", None)
        else:
            os.environ["CAUSAL_LOCAL_MODELS_ENABLED"] = prev_flag
        local_models.unload_nlp_models()

    clear_mem_cache()
    backup_res = backup_to_hf_dataset(role=ROLE)
    return json.dumps({
        "role": ROLE,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "events_scanned": len(ev_rows),
        "embeddings_dim": emb_dim,
        "finbert_classified": finbert_hits,
        "finbert_persisted": len(finbert_updates),
        "sentiment_momentum": sent_mom,
        "gliner_extracted": gliner_hits,
        "matcher": match_res,
        "hf_backup_status": backup_res.get("status"),
        "samples": samples[:5],
    }, indent=2)


def _notify_analyst_reload() -> Dict[str, Any]:
    """Pings Space 2 (Analyst) authenticated `/api/v1/internal/reload` so fresh GPU results go live in ~3s."""
    if ROLE != "collector":
        return {"status": "skipped_not_collector"}
    tok = (os.getenv("CAUSAL_SYNC_SECRET") or os.getenv("HF_TOKEN") or "").strip()
    host = (os.getenv("CAUSAL_ANALYST_SPACE_HOST") or "singhkingop-causal-lab-analyst.hf.space").strip()
    if not tok or not host:
        return {"status": "skipped_no_token"}
    try:
        import urllib.request
        req = urllib.request.Request(
            f"https://{host}/api/v1/internal/reload",
            data=b"{}",
            headers={
                "Authorization": f"Bearer {tok}",
                "X-Causal-Sync-Token": tok,
                "Content-Type": "application/json",
                "User-Agent": "CausalLab-CollectorSync/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return {"status": "notified", "http_status": r.status}
    except Exception as exc:
        return {"status": "notify_warn", "error": str(exc)[:120]}


def run_collector_nlp_batch(sample_limit: int = 25) -> str:
    """Runs collector NLP pass on ZeroGPU and syncs the resulting snapshot into the live web process."""
    out = _collector_nlp_gpu_worker(sample_limit)
    try:
        from hf_sync import restore_from_hf_dataset
        from security import clear_mem_cache
        restore_from_hf_dataset(role=ROLE)
        clear_mem_cache()
        if ROLE != "collector":
            import semantic_index
            semantic_index.prewarm_analytics_cache(async_bg=True)
        else:
            _notify_analyst_reload()
    except Exception:
        pass
    return out


@spaces.GPU(duration=60)
def _analyst_qwen_gpu_worker(limit: int = 12) -> str:
    """ZeroGPU pass (60s free-quota-friendly slot): VRAM-auto-sized Number-Locked Qwen synthesis."""
    t0 = time.monotonic()
    from causal_dossier import enhance_top_dossiers_with_qwen
    from db import init_db
    from hf_sync import backup_to_hf_dataset, merge_collector_vault_into_analyst, restore_from_hf_dataset
    from security import clear_mem_cache

    # Always restore scorecard first + merge collector vault so Qwen enriches the live scorecard DB
    restore_from_hf_dataset(role="analyst")
    init_db(force=True)
    merge_res = merge_collector_vault_into_analyst()
    res = enhance_top_dossiers_with_qwen(
        limit=max(1, min(int(limit or 12), 20)),
        device="cuda",
        force_enable=True,
    )
    clear_mem_cache()
    backup_res = backup_to_hf_dataset(role="analyst")
    return json.dumps({
        "role": ROLE,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "vault_merge": merge_res,
        **res,
        "hf_backup_status": backup_res.get("status"),
    }, indent=2)


def run_analyst_qwen_batch(limit: int = 12) -> str:
    """Runs Qwen on ZeroGPU and reloads caches in the web process (and notifies Space 2 when run on Collector)."""
    out = _analyst_qwen_gpu_worker(limit)
    try:
        from hf_sync import restore_from_hf_dataset
        from security import clear_mem_cache
        restore_from_hf_dataset(role=ROLE)
        clear_mem_cache()
        if ROLE != "collector":
            import semantic_index
            semantic_index.prewarm_analytics_cache(async_bg=True)
        else:
            _notify_analyst_reload()
    except Exception:
        pass
    return out


budget = model_ram_budget_report(ROLE)
with gr.Blocks(title=f"Causal Lab ({ROLE})") as demo:
    gr.Markdown(
        f"# Causal Lab — `{ROLE}` Space\n"
        f"Full editorial workbench & APIs are served live at `/`.\n\n"
        f"- **Role:** `{ROLE}` | **Local Models:** `{budget['local_models_enabled']}` | **Warm RAM:** `{budget['keep_nlp_warm']}`\n"
        f"- **Embed Model:** `{budget['embed_model']}` | **Reranker:** `{budget['reranker_model']}` | **Qwen:** Auto VRAM (`14B` H200 / `7B` A10G)\n"
        f"- **External LLM APIs:** None (`$0/month`)\n"
    )
    with gr.Row():
        _nlp_n = gr.Number(value=30, label="Collector NLP Events")
        _nlp_btn = gr.Button("Run BGE-M3 + FinBERT + GLiNER-Large (ZeroGPU)")
    _nlp_out = gr.Code(label="Collector NLP Output", language="json")
    _nlp_btn.click(fn=run_collector_nlp_batch, inputs=_nlp_n, outputs=_nlp_out, api_name="run_nlp")

    with gr.Row():
        _qwen_n = gr.Number(value=18, label="Top Dossiers to Refine")
        _qwen_btn = gr.Button("Run Number-Locked Qwen 14B/7B Batch (ZeroGPU)")
    _qwen_out = gr.Code(label="Analyst Qwen Output", language="json")
    _qwen_btn.click(fn=run_analyst_qwen_batch, inputs=_qwen_n, outputs=_qwen_out, api_name="run_qwen")

# Pass `ssr_mode=False` so Gradio binds Python directly on 0.0.0.0:7860 with no Node SSR proxy
launch_kwargs = {
    "server_name": "0.0.0.0",
    "ssr_mode": False,
    "prevent_thread_lock": True,
}
port_env = os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or ""
if port_env.isdigit():
    launch_kwargs["server_port"] = int(port_env)

demo.queue()
try:
    gr_fastapi, local_url, _share = demo.launch(**launch_kwargs)
except TypeError:
    launch_kwargs.pop("ssr_mode", None)
    gr_fastapi, local_url, _share = demo.launch(**launch_kwargs)

print(f"[Causal Lab] Gradio listening on {local_url} | app={type(gr_fastapi).__name__}", flush=True)

# Attach Causal Lab's full FastAPI app at '/' while keeping ALL Gradio 6 internal API/ZeroGPU routes
try:
    from fastapi.staticfiles import StaticFiles
    from starlette.routing import Mount

    kept_routes = [
        rt for rt in gr_fastapi.routes
        if not (str(getattr(rt, "path", "") or "") == "/" and not isinstance(rt, Mount))
        and not str(getattr(rt, "path", "") or "").startswith("/static")
    ]
    gr_fastapi.routes[:] = kept_routes
    static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
    if os.path.isdir(static_dir):
        gr_fastapi.mount("/static", StaticFiles(directory=static_dir), name="causal_static")
        gr_fastapi.routes.insert(0, gr_fastapi.routes.pop())
    # Appending '/' mount at the END ensures every Gradio 6 /gradio_api/* & ZeroGPU route works first
    gr_fastapi.mount("/", fastapi_app)
    print(f"[Causal Lab] Mounted /static at 0 and FastAPI app at '/' (end of {len(gr_fastapi.routes)} routes).", flush=True)
except Exception:
    print("[Causal Lab] Route mount warning:\n" + traceback.format_exc(), flush=True)

# Keep container alive forever
try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    pass
