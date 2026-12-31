"""
Causal Lab — Self-Contained Local / Hugging Face ZeroGPU Open-Weight Model Adapter.

STRICT ZERO EXTERNAL LLM APIs POLICY:
- Zero OpenAI, Gemini, Anthropic, Groq, or third-party paid/free LLM API calls.
- Supports strictly self-contained open-weight models within a 16 GB RAM ceiling:
  * Space 1 (collector):
    - Multilingual semantic embeddings (`intfloat/multilingual-e5-small` or `BAAI/bge-m3`)
    - Financial tone (`ProsusAI/finbert`)
    - Zero-shot NER (`urchade/gliner_small-v2.1`)
  * Space 2 (analyst — ZeroGPU A10G):
    - Number-Locked causal dossier synthesis via `Qwen/Qwen2.5-3B-Instruct` (bf16 on CUDA,
      load -> batch -> unload via gc.collect() + torch.cuda.empty_cache())
    - Optional local GGUF batch runner (`run_number_locked_gguf_batch`)
- Degrades gracefully to fast deterministic pure-Python fallbacks when `CAUSAL_LOCAL_MODELS_ENABLED`
  is false or `TESTING=1`.
- EVERY model-generated sentence MUST pass `verifier.check_text_grounded` (Strict Number & Date Lock).
"""

import gc
import json
import math
import os
import re
import resource
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import config as _cfg
import verifier

SPACE_RAM_BUDGETS: Dict[str, Dict[str, Any]] = {
    "standalone": {
        "ram_limit_gb": 16.0,
        "target_peak_gb": 2.0,
        "oom_margin_gb": 14.0,
        "components": {
            "fastapi_sqlite_wal": 0.6,
            "tfidf_and_analogs": 0.4,
            "pdf_and_filings_buffer": 1.0,
        },
    },
    "collector": {
        "ram_limit_gb": 16.0,
        "target_peak_gb": 12.2,
        "oom_margin_gb": 3.8,
        "components": {
            "harvester_fastapi_sqlite": 0.6,
            "bge_m3_and_reranker": 2.6,
            "finbert_and_gliner": 1.8,
            "deep_filing_pdf_buffer": 1.5,
            "hnsw_vector_and_parquet": 1.2,
            "background_qwen_gguf": 4.5,
        },
    },
    "analyst": {
        "ram_limit_gb": 16.0,
        "target_peak_gb": 11.2,
        "oom_margin_gb": 4.8,
        "components": {
            "editorial_ui_fastapi_sqlite": 0.8,
            "hot_5y_analog_vector_index": 1.2,
            "batch_qwen3_8b_q4_gguf": 5.5,
            "backtracker_and_scorecard_buf": 1.2,
            "os_and_python_headroom": 2.5,
        },
    },
}

DEFAULT_EMBED_MODEL = "BAAI/bge-m3"
FALLBACK_EMBED_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_GLINER_MODEL = "urchade/gliner_large-v2.1"
FALLBACK_GLINER_MODEL = "urchade/gliner_small-v2.1"
DEFAULT_QWEN_MODEL = "Qwen/Qwen2.5-7B-Instruct"
QWEN_14B_MODEL = "Qwen/Qwen2.5-14B-Instruct"
QWEN_7B_MODEL = "Qwen/Qwen2.5-7B-Instruct"
QWEN_3B_MODEL = "Qwen/Qwen2.5-3B-Instruct"

_HAWKISH_BEARISH_RE = re.compile(
    r"\b(hawkish|rate\s+hike|tightening|inflation\s+surges|recession|downgrade|miss|cut\s+guidance|"
    r"export\s+ban|tariff\s+hike|sanction|shortage|default|slump|plunge|squeeze|warning|probe|fine)\b",
    re.IGNORECASE,
)
_DOVISH_BULLISH_RE = re.compile(
    r"\b(dovish|rate\s+cut|easing|stimulus|beats?|raises?\s+guidance|order\s+win|contract\s+award|"
    r"record\s+revenue|expansion|surges|rally|breakthrough|approval|waiver|truce|cluster\s+buy)\b",
    re.IGNORECASE,
)
_CAP_ENTITY_RE = re.compile(r"\b([A-Z][A-Za-z0-9&-]{2,}(?:\s+[A-Z][A-Za-z0-9&-]{2,}){0,3})\b")
_STOP_ENTITIES = frozenset({
    "The", "This", "That", "With", "From", "After", "Before", "Amid", "Over",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "Global", "Market", "Stocks",
})

_FINBERT_PIPE: Any = None
_GLINER_MODEL: Any = None
_EMBED_MODEL: Any = None
_RERANKER_MODEL: Any = None


def get_space_role() -> str:
    role = os.getenv("CAUSAL_SPACE_ROLE", "standalone").strip().lower()
    return role if role in SPACE_RAM_BUDGETS else "standalone"


def local_models_enabled() -> bool:
    if _cfg.is_testing_mode():
        return False
    return os.getenv("CAUSAL_LOCAL_MODELS_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def keep_nlp_warm_enabled() -> bool:
    """Keep CPU NLP & embedding models hot in RAM on high-RAM ZeroGPU containers (never in TESTING=1)."""
    if _cfg.is_testing_mode() or not local_models_enabled():
        return False
    raw = os.getenv("CAUSAL_KEEP_NLP_WARM", "").strip().lower()
    if raw in ("0", "false", "no"):
        return False
    if raw in ("1", "true", "yes"):
        return True
    return get_space_role() in ("collector", "analyst")


def get_process_rss_mb() -> float:
    """Reads live process resident memory (RSS) in MB without external dependencies."""
    try:
        if os.path.exists("/proc/self/status"):
            with open("/proc/self/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        kb = float(line.split()[1])
                        return round(kb / 1024.0, 1)
    except Exception:
        pass
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes, Linux reports KiB
        return round(ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0, 1)
    except Exception:
        return 0.0


def select_qwen_model_for_hardware(
    *,
    vram_gb: Optional[float] = None,
    override_model: str = "",
) -> str:
    """
    Auto-selects the strongest open-weight Qwen instruct model that fits safely in GPU VRAM:
      - >= 36 GB VRAM (ZeroGPU H200 70 GB) -> Qwen/Qwen2.5-14B-Instruct (~28 GB bf16)
      - >= 18 GB VRAM (ZeroGPU A10G 24 GB) -> Qwen/Qwen2.5-7B-Instruct (~15.2 GB bf16)
      - Else (small GPU / CPU)             -> Qwen/Qwen2.5-3B-Instruct (~6.2 GB bf16)
    """
    explicit = (override_model or os.getenv("CAUSAL_QWEN_MODEL") or "").strip()
    if explicit:
        return explicit
    detected = vram_gb
    if detected is None:
        try:
            import torch  # type: ignore[import-not-found]
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                detected = float(props.total_memory) / (1024.0 ** 3)
        except Exception:
            detected = 0.0
    if detected and detected >= 36.0:
        return QWEN_14B_MODEL
    if detected and detected >= 18.0:
        return QWEN_7B_MODEL
    return QWEN_3B_MODEL


def model_ram_budget_report(role: Optional[str] = None) -> Dict[str, Any]:
    active_role = role if role in SPACE_RAM_BUDGETS else get_space_role()
    spec = SPACE_RAM_BUDGETS[active_role]
    return {
        "space_role": active_role,
        "local_models_enabled": local_models_enabled(),
        "keep_nlp_warm": keep_nlp_warm_enabled(),
        "live_rss_mb": get_process_rss_mb(),
        "loaded_models": [
            nm for nm, obj in (
                ("embed", _EMBED_MODEL),
                ("reranker", _RERANKER_MODEL),
                ("finbert", _FINBERT_PIPE),
                ("gliner", _GLINER_MODEL),
            ) if obj is not None
        ],
        "external_llm_apis": "FORBIDDEN (0 external APIs)",
        "embed_model": os.getenv("CAUSAL_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        "reranker_model": os.getenv("CAUSAL_RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
        "gliner_model": os.getenv("CAUSAL_GLINER_MODEL", DEFAULT_GLINER_MODEL),
        "qwen_model": os.getenv("CAUSAL_QWEN_MODEL", DEFAULT_QWEN_MODEL),
        "qwen_auto_tiers": {"h200_70gb": QWEN_14B_MODEL, "a10g_24gb": QWEN_7B_MODEL, "cpu_or_small": QWEN_3B_MODEL},
        "ram_limit_gb": spec["ram_limit_gb"],
        "target_peak_gb": spec["target_peak_gb"],
        "oom_margin_gb": spec["oom_margin_gb"],
        "components_gb": dict(spec["components"]),
    }


def unload_nlp_models(*, force: bool = False) -> None:
    """Explicitly releases loaded NLP models from RAM/VRAM (skipped when keep_nlp_warm is active unless forced)."""
    global _FINBERT_PIPE, _GLINER_MODEL, _EMBED_MODEL, _RERANKER_MODEL
    if not force and keep_nlp_warm_enabled():
        # Keep warm in CPU RAM; only release temporary CUDA allocations
        try:
            import torch  # type: ignore[import-not-found]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return
    _FINBERT_PIPE = None
    _GLINER_MODEL = None
    _EMBED_MODEL = None
    _RERANKER_MODEL = None
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def dense_cosine(v1: Sequence[float], v2: Sequence[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    return max(0.0, min(1.0, float(dot)))


def embed_texts(
    texts: Sequence[str],
    *,
    model_id: str = "",
    force_enable: bool = False,
) -> Optional[List[List[float]]]:
    """
    Computes L2-normalized multilingual semantic embeddings via SentenceTransformers.
    Returns None cleanly when disabled, in TESTING=1, or if sentence_transformers is absent.
    """
    global _EMBED_MODEL
    if not texts:
        return []
    if _cfg.is_testing_mode() or (not force_enable and not local_models_enabled()):
        return None
    target_model = (model_id or os.getenv("CAUSAL_EMBED_MODEL") or DEFAULT_EMBED_MODEL).strip()
    try:
        if _EMBED_MODEL is None:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
            device = "cpu"
            if not keep_nlp_warm_enabled():
                try:
                    import torch  # type: ignore[import-not-found]
                    if torch.cuda.is_available():
                        device = "cuda"
                except Exception:
                    pass
            try:
                _EMBED_MODEL = SentenceTransformer(target_model, device=device)
            except Exception:
                _EMBED_MODEL = SentenceTransformer(FALLBACK_EMBED_MODEL, device=device)
        clean_inputs = [
            f"passage: {' '.join(str(t or '').split())[:420]}" if "e5" in target_model.lower()
            else " ".join(str(t or "").split())[:420]
            for t in texts
        ]
        vecs = _EMBED_MODEL.encode(
            clean_inputs,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]
    except Exception:
        return None


def rerank_pairs(
    query: str,
    candidates: Sequence[str],
    *,
    model_id: str = "",
    force_enable: bool = False,
) -> List[float]:
    """
    Cross-encoder reranker (`BAAI/bge-reranker-v2-m3`) for precision ranking of top semantic hits.
    Falls back cleanly to fast token-overlap cosine scoring when disabled or in TESTING=1.
    """
    global _RERANKER_MODEL
    if not candidates:
        return []
    q_clean = " ".join(str(query or "").split()).strip()[:320]
    if not q_clean:
        return [0.0 for _ in candidates]

    if not _cfg.is_testing_mode() and (force_enable or local_models_enabled()):
        target_model = (model_id or os.getenv("CAUSAL_RERANKER_MODEL") or DEFAULT_RERANKER_MODEL).strip()
        try:
            if _RERANKER_MODEL is None:
                from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
                _RERANKER_MODEL = CrossEncoder(target_model, device="cpu", max_length=384)
            pairs = [(q_clean, " ".join(str(c or "").split())[:360]) for c in candidates]
            raw_scores = _RERANKER_MODEL.predict(pairs)
            # Sigmoid normalize into [0, 1]
            return [round(1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, float(s))))), 4) for s in raw_scores]
        except Exception:
            pass

    q_toks = set(re.findall(r"[a-z0-9]{2,}", q_clean.lower()))
    if not q_toks:
        return [0.0 for _ in candidates]
    out: List[float] = []
    for c in candidates:
        c_toks = set(re.findall(r"[a-z0-9]{2,}", str(c or "").lower()))
        if not c_toks:
            out.append(0.0)
            continue
        inter = len(q_toks & c_toks)
        out.append(round(inter / math.sqrt(len(q_toks) * len(c_toks)), 4))
    return out


def analyze_financial_tone(text: str, *, force_enable: bool = False) -> Dict[str, Any]:
    """
    Financial tone classifier:
    - Uses local `ProsusAI/finbert` when `CAUSAL_LOCAL_MODELS_ENABLED=true` & `transformers` installed.
    - Falls back cleanly to zero-RAM deterministic financial tone lexicon.
    """
    global _FINBERT_PIPE
    clean = " ".join(str(text or "").split()).strip()[:512]
    if not clean:
        return {"label": "neutral", "score": 0.5, "engine": "deterministic"}

    if not _cfg.is_testing_mode() and (force_enable or local_models_enabled()):
        try:
            if _FINBERT_PIPE is None:
                from transformers import pipeline  # type: ignore[import-not-found]
                dev = -1
                if not keep_nlp_warm_enabled():
                    try:
                        import torch  # type: ignore[import-not-found]
                        if torch.cuda.is_available():
                            dev = 0
                    except Exception:
                        pass
                _FINBERT_PIPE = pipeline("sentiment-analysis", model="ProsusAI/finbert", device=dev, truncation=True, max_length=512)
            res = _FINBERT_PIPE(clean)[0]
            return {
                "label": str(res.get("label", "neutral")).lower(),
                "score": round(float(res.get("score", 0.5)), 3),
                "engine": "ProsusAI/finbert",
            }
        except Exception:
            pass

    bull = len(_DOVISH_BULLISH_RE.findall(clean))
    bear = len(_HAWKISH_BEARISH_RE.findall(clean))
    if bull > bear:
        return {"label": "positive", "score": round(min(0.95, 0.55 + bull * 0.1), 3), "engine": "deterministic"}
    if bear > bull:
        return {"label": "negative", "score": round(min(0.95, 0.55 + bear * 0.1), 3), "engine": "deterministic"}
    return {"label": "neutral", "score": 0.5, "engine": "deterministic"}


def extract_zero_shot_entities(
    text: str,
    labels: Sequence[str] = ("company", "supplier", "regulator"),
    *,
    force_enable: bool = False,
) -> List[Dict[str, str]]:
    """
    Zero-shot entity discovery:
    - Uses local `GLiNER` (`urchade/gliner_small-v2.1`) when enabled & installed.
    - Falls back cleanly to deterministic capitalized organization/regulator NER.
    """
    global _GLINER_MODEL
    clean = " ".join(str(text or "").split()).strip()[:1200]
    if not clean:
        return []

    if not _cfg.is_testing_mode() and (force_enable or local_models_enabled()):
        try:
            if _GLINER_MODEL is None:
                from gliner import GLiNER  # type: ignore[import-not-found]
                gl_id = (os.getenv("CAUSAL_GLINER_MODEL") or DEFAULT_GLINER_MODEL).strip()
                try:
                    _GLINER_MODEL = GLiNER.from_pretrained(gl_id)
                except Exception:
                    _GLINER_MODEL = GLiNER.from_pretrained(FALLBACK_GLINER_MODEL)
                if not keep_nlp_warm_enabled():
                    try:
                        import torch  # type: ignore[import-not-found]
                        if torch.cuda.is_available():
                            _GLINER_MODEL = _GLINER_MODEL.to("cuda")
                    except Exception:
                        pass
            preds = _GLINER_MODEL.predict_entities(clean, list(labels), threshold=0.45)
            return [{"text": str(p["text"]), "label": str(p["label"]), "engine": "gliner"} for p in preds[:15]]
        except Exception:
            pass

    found: List[Dict[str, str]] = []
    seen = set()
    for m in _CAP_ENTITY_RE.finditer(clean):
        cand = m.group(1).strip()
        if cand in _STOP_ENTITIES or cand.lower() in seen or len(cand) < 3:
            continue
        seen.add(cand.lower())
        lbl = "regulator" if any(k in cand.upper() for k in ("SEC", "FDA", "FTC", "RBI", "SEBI", "ECB", "FED", "BOJ", "EU")) else "entity"
        found.append({"text": cand, "label": lbl, "engine": "deterministic"})
        if len(found) >= 10:
            break
    return found


def _extract_json_block(raw_text: str) -> Optional[Dict[str, str]]:
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
        if isinstance(parsed, dict):
            return {str(k): " ".join(str(v or "").split()).strip() for k, v in parsed.items() if isinstance(v, str)}
    except Exception:
        return None
    return None


def synthesize_dossier_with_qwen(
    items: Sequence[Dict[str, Any]],
    *,
    model_id: str = "",
    device: str = "auto",
    force_enable: bool = False,
) -> List[Dict[str, Any]]:
    """
    Runs local Hugging Face `Qwen/Qwen2.5-3B-Instruct` (open-weight, zero external APIs)
    on ZeroGPU A10G CUDA (or CPU fallback) to synthesize plain-English causal dossier text.

    Every single generated field MUST individually pass `verifier.check_text_grounded`
    against verified ground-truth numbers & dates — ungrounded fields are dropped cleanly.
    Explicitly frees GPU VRAM & RAM after batch completion.
    """
    if not items:
        return []
    if _cfg.is_testing_mode() or (not force_enable and not local_models_enabled()):
        return [{"id": it.get("id"), "fields": {}, "rejected": [], "status": "skipped_disabled"} for it in items]

    target_model = select_qwen_model_for_hardware(override_model=model_id)
    model = None
    tokenizer = None
    results: List[Dict[str, Any]] = []

    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        use_cuda = (device == "cuda") or (device == "auto" and torch.cuda.is_available())
        dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else (torch.float16 if use_cuda else torch.float32)

        try:
            tokenizer = AutoTokenizer.from_pretrained(target_model)
            model = AutoModelForCausalLM.from_pretrained(
                target_model,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                device_map="cuda" if use_cuda else "cpu",
            )
        except Exception:
            # Graceful fallback to 7B -> 3B if VRAM is tighter than expected
            fallback = QWEN_7B_MODEL if target_model == QWEN_14B_MODEL else QWEN_3B_MODEL
            target_model = fallback
            tokenizer = AutoTokenizer.from_pretrained(target_model)
            model = AutoModelForCausalLM.from_pretrained(
                target_model,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                device_map="cuda" if use_cuda else "cpu",
            )
        model.eval()

        sys_prompt = (
            "You are a concise, plain-English financial research analyst. "
            "Given verified facts about a news event and a public company, output ONLY a JSON object with 4 short keys: "
            "`market_link` (1 clear sentence explaining the industry/macro channel), "
            "`company_effect` (1 clear sentence explaining how it impacts this company's sales or costs), "
            "`counter_thesis` (1 clear sentence on what could offset this view), and "
            "`invalidation` (1 clear sentence on what specific development would disprove it). "
            "STRICT RULE: NEVER invent any stock price, percentage, dollar amount, or date not explicitly given in the prompt. "
            "Do NOT give investment advice."
        )

        for it in items:
            user_prompt = (
                f"Company: {it.get('company_name')} ({it.get('ticker')}, {it.get('sector')}, {it.get('hub')})\n"
                f"Exposure notes: {str(it.get('exposure_notes') or '')[:260]}\n"
                f"Verified revenue mix: {it.get('top_geo_str') or 'global'}\n"
                f"Event headline: {it.get('headline')}\n"
                f"Event summary: {str(it.get('summary') or '')[:320]}\n"
                f"Direction: {it.get('direction')} | Mechanism: {it.get('mechanism')} | Pathway: {it.get('pathway')}\n"
                f"Return ONLY valid JSON with keys: market_link, company_effect, counter_thesis, invalidation."
            )
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ]
            chat_txt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([chat_txt], return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=240,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_tokens = gen_ids[0][inputs["input_ids"].shape[1]:]
            raw_out = tokenizer.decode(new_tokens, skip_special_tokens=True)
            parsed = _extract_json_block(raw_out) or {}

            gt_nums, gt_dates = verifier.collect_ground_truth(
                it.get("facts") or [],
                it.get("signals") or [],
            )
            accepted: Dict[str, str] = {}
            rejected: List[str] = []
            for key in ("market_link", "company_effect", "counter_thesis", "invalidation"):
                val = parsed.get(key, "").strip()
                if not val or len(val) < 18 or len(val) > 360:
                    continue
                ok, bad = verifier.check_text_grounded(val, gt_nums, gt_dates)
                if ok:
                    accepted[key] = val
                else:
                    rejected.append(f"{key}:{','.join(bad[:3])}")

            results.append({
                "id": it.get("id"),
                "model": target_model,
                "device": "cuda" if use_cuda else "cpu",
                "fields": accepted,
                "rejected": rejected,
                "status": "llm_verified" if accepted else ("rejected_number_lock" if rejected else "parse_empty"),
            })
    except Exception as exc:
        return [{"id": it.get("id"), "fields": {}, "rejected": [], "status": f"error:{str(exc)[:100]}"} for it in items]
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        try:
            import torch  # type: ignore[import-not-found]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return results


_CHAT_QWEN_CACHE: Dict[str, Any] = {"model_id": "", "tokenizer": None, "model": None}


def _qwen_generate_on_device(
    question: str,
    verified_facts: str,
    history: Optional[Sequence[Dict[str, str]]],
    target_model: str,
    max_new_tokens: int,
) -> Tuple[Optional[str], str]:
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except Exception as exc:
        return None, f"import_error:{type(exc).__name__}"

    try:
        use_cuda = torch.cuda.is_available()
        if _CHAT_QWEN_CACHE.get("model") is None or _CHAT_QWEN_CACHE.get("model_id") != target_model:
            dtype = (
                torch.bfloat16
                if (use_cuda and torch.cuda.is_bf16_supported())
                else (torch.float16 if use_cuda else torch.float32)
            )
            tok = AutoTokenizer.from_pretrained(target_model)
            mdl = AutoModelForCausalLM.from_pretrained(
                target_model,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                device_map="cuda" if use_cuda else "cpu",
            )
            mdl.eval()
            _CHAT_QWEN_CACHE["model_id"] = target_model
            _CHAT_QWEN_CACHE["tokenizer"] = tok
            _CHAT_QWEN_CACHE["model"] = mdl

        tok = _CHAT_QWEN_CACHE["tokenizer"]
        mdl = _CHAT_QWEN_CACHE["model"]
        sys_prompt = (
            "You are Causal Lab's senior, plain-English global market research AI. "
            "Synthesize an insightful, direct, well-structured answer using ONLY the verified facts provided. "
            "Explain *what the numbers mean* and compare tradeoffs clearly. "
            "STRICT RULES: "
            "1. Copy EVERY number, percentage, ratio, count, ticker, and date EXACTLY from the verified facts — NEVER invent, estimate, or round new numbers. "
            "2. Lead with a crisp 1-sentence bottom line, then 3–5 tight bullets. "
            "3. Research only — NEVER tell anyone to buy or sell."
        )
        messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        if history:
            for h in list(history)[-4:]:
                role = "assistant" if h.get("role") == "assistant" else "user"
                content = str(h.get("content") or "").strip()[:360]
                if content:
                    messages.append({"role": role, "content": content})
        messages.append({
            "role": "user",
            "content": f"Question: {question}\n\nVerified Facts (use ONLY these numbers & dates):\n{verified_facts}",
        })
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt")
        if use_cuda:
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.no_grad():
            gen = mdl.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        new_tokens = gen[0][inputs["input_ids"].shape[1]:]
        out_txt = tok.decode(new_tokens, skip_special_tokens=True).strip()
        if len(out_txt) >= 24:
            return out_txt, "ok"
        return None, "output_too_short"
    except Exception as exc:
        msg = f"{type(exc).__name__}:{str(exc)[:60]}"
        return None, f"gen_error:{msg}"


def answer_chat_with_qwen_diag(
    question: str,
    verified_facts: str,
    *,
    history: Optional[Sequence[Dict[str, str]]] = None,
    model_id: str = "",
    max_new_tokens: int = 280,
) -> Tuple[Optional[str], str]:
    """
    Diagnostic Layer 2 conversational AI polishing via open-weight local HF
    `Qwen/Qwen2.5-3B-Instruct` (or `CAUSAL_CHAT_MODEL` override).
    Returns `(rewritten_text_or_None, reason_code)` so callers never swallow errors.
    """
    if _cfg.is_testing_mode():
        return None, "testing_mode"
    if not local_models_enabled():
        return None, "models_disabled"
    if os.getenv("CAUSAL_CHAT_LLM", "0").strip() != "1":
        return None, "chat_llm_disabled"

    target_model = (model_id or os.getenv("CAUSAL_CHAT_MODEL") or QWEN_3B_MODEL).strip()
    # Optional HF ZeroGPU dispatch if running inside a ZeroGPU Space with `spaces` installed
    if os.getenv("CAUSAL_CHAT_ZEROGPU", "0").strip() == "1":
        try:
            import spaces  # type: ignore[import-not-found]

            @spaces.GPU(duration=45)
            def _gpu_run() -> Tuple[Optional[str], str]:
                return _qwen_generate_on_device(question, verified_facts, history, target_model, max_new_tokens)

            return _gpu_run()
        except Exception as exc:
            return None, f"zerogpu_error:{type(exc).__name__}"

    return _qwen_generate_on_device(question, verified_facts, history, target_model, max_new_tokens)


def answer_chat_with_qwen(
    question: str,
    verified_facts: str,
    *,
    history: Optional[Sequence[Dict[str, str]]] = None,
    model_id: str = "",
    max_new_tokens: int = 280,
) -> Optional[str]:
    """Backwards-compatible wrapper returning only the generated string or None."""
    text, _reason = answer_chat_with_qwen_diag(
        question,
        verified_facts,
        history=history,
        model_id=model_id,
        max_new_tokens=max_new_tokens,
    )
    return text


def run_number_locked_gguf_batch(
    prompts_with_context: Sequence[Dict[str, Any]],
    *,
    model_path: str = "",
    db_path: str = "",
) -> List[Dict[str, Any]]:
    """
    Batch local GGUF inference (load -> run -> unload with `gc.collect()` to protect 16 GB RAM).
    Strictly enforces `verifier.check_text_grounded` (Number & Date Lock) on every output.
    """
    gguf_file = (model_path or os.getenv("CAUSAL_GGUF_MODEL_PATH") or "").strip()
    if not local_models_enabled() or not gguf_file or not os.path.exists(gguf_file):
        return [
            {"id": p.get("id"), "text": None, "status": "skipped_deterministic_fallback"}
            for p in prompts_with_context
        ]

    results: List[Dict[str, Any]] = []
    llm = None
    try:
        from llama_cpp import Llama  # type: ignore[import-not-found]

        llm = Llama(model_path=gguf_file, n_ctx=2048, n_threads=int(os.getenv("CAUSAL_GGUF_THREADS", "2")), verbose=False)
        for item in prompts_with_context:
            out = llm(
                str(item.get("prompt") or ""),
                max_tokens=160,
                temperature=0.1,
                stop=["\n\n"],
            )
            raw_txt = " ".join(str(((out.get("choices") or [{}])[0]).get("text") or "").split()).strip()
            gt_nums, gt_dates = verifier.collect_ground_truth(
                item.get("facts") or [],
                item.get("signals") or [],
            )
            ok, bad = verifier.check_text_grounded(raw_txt, gt_nums, gt_dates)
            if ok and raw_txt:
                results.append({"id": item.get("id"), "text": raw_txt, "status": "llm_verified"})
            else:
                results.append({"id": item.get("id"), "text": None, "status": f"rejected_number_lock:{','.join(bad[:4])}"})
    except Exception as exc:
        return [{"id": p.get("id"), "text": None, "status": f"error:{str(exc)[:80]}"} for p in prompts_with_context]
    finally:
        if llm is not None:
            del llm
        gc.collect()
    return results
