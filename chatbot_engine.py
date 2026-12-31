"""
Causal Lab — Advanced Two-Layer Number-Locked AI Research Assistant (`chatbot_engine.py`).

Upgrades (v2):
  - Multi-turn conversation memory (`history`) with pronoun resolution ("it", "its", "that stock", "same")
  - Cross-universe 150-stock rankings (top quality, biggest movers, unusual sigma, oversold, insider buys, safest/riskiest)
  - Focused company facets (risk/drawdown, insiders, supply chain/competitors, seasonality, past calls)
  - Dynamic context-aware follow-up suggestion chips returned after every reply
  - Layer 2 native HF `Qwen/Qwen2.5-3B-Instruct` polish with conversation context + strict
    `verifier.check_text_grounded()` Number Lock & honest fallback reason telemetry
"""

from __future__ import annotations

import difflib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import config as _cfg
from connectors.macro_feeds import get_latest_macro_snapshot, get_latest_market_regime
import daily_sim
from db import get_db_connection, search_events_fts
import local_models
from proof_ledger import verify_proof_chain
import v8_analogs
import v8_analytics
import v8_events
import v8_intel
import v8_research_engine
import v8_risk
import v9_calibration
import verifier

_SITE_GUIDE: List[Dict[str, Any]] = [
    {
        "keys": ("screener", "filter stocks", "find stock", "preset"),
        "title": "150-Company Screener",
        "answer": "Use the **Screener** to filter all 150 global companies across 5 hubs and 15 industries with 7 one-click presets (High quality + oversold, Unusual moves, Insider accumulation, Active tailwinds, Pure news shocks, Strong uptrend). You can sort any column and export filtered rows to CSV.",
        "links": [{"label": "Open Screener", "href": "/screener"}],
    },
    {
        "keys": ("radar", "divergence", "stealth", "exhaustion", "ripple"),
        "title": "Divergence & Ripple Radar",
        "answer": "**Radar** highlights where price, news, executive trades, and supply-chain peers disagree: (1) Stealth accumulation (ESOP-filtered insider buys on pullbacks), (2) Exhaustion warnings, (3) Fresh unpriced catalysts, (4) Supply-chain lead-lag ripples, (5) Upcoming earnings (45D), (6) 15-sector Relative Strength Rotation (RRG), and (7) FDR-verified Granger + Transfer Entropy causal links.",
        "links": [{"label": "Open Radar", "href": "/radar"}],
    },
    {
        "keys": ("hrp", "hierarchical risk parity", "portfolio", "stress test", "diversif"),
        "title": "Portfolio Stress Lab & HRP",
        "answer": "**Portfolio lab** stress-tests any 2–12 tracked stocks (or your starred Watchlist). It shows annualized volatility, diversification benefit %, hidden pairwise correlations (`r >= 0.65`), real 5-year macro shock replay (Oil/VIX/US10Y/S&P), VaR/CVaR, and **Hierarchical Risk Parity (HRP)** weights using Ledoit-Wolf shrinkage — which automatically trims risk from tightly correlated sector clusters.",
        "links": [{"label": "Open Portfolio lab", "href": "/portfolio"}],
    },
    {
        "keys": ("event study", "macro shock", "oil spike", "vix panic"),
        "title": "5Y Macro Event-Study Simulator",
        "answer": "**Event study** scans 5 years of real daily closes to measure how all 5 trading hubs and 150 stocks reacted over T+1D, T+5D, T+20D, and T+60D after non-overlapping macro shocks (Oil, VIX, US 10Y, DXY, Gold, Copper, NatGas, FX). It also includes the **Insider Efficacy Study**, **Earnings Reaction & Drift Study**, and **5Y Macro Regime Analog Finder**.",
        "links": [{"label": "Open Event study", "href": "/event-study"}],
    },
    {
        "keys": ("brier", "rank ic", "calibration", "triple barrier", "triple-barrier", "fundamental law"),
        "title": "V9 Proper Scoring & Calibration",
        "answer": "On **Accuracy** (`/lab`), we score predictions honestly using: (1) **Spearman Rank IC**, (2) **Brier Score & Brier Skill Score** (`> 0` beats base-rate guessing), (3) **Platt + Bayesian Mechanism Priors** (fixes overconfidence), and (4) **Triple-Barrier Grading** (checks whether `±1.5× ATR` profit target or stop hit first).",
        "links": [{"label": "Open Accuracy lab", "href": "/lab"}],
    },
    {
        "keys": ("cusum", "structural break", "regime shift"),
        "title": "CUSUM Early Regime-Shift Filter",
        "answer": "**CUSUM** (cumulative sum) tracks sustained deviations in daily macro returns and flags regime shifts days or weeks earlier than slow 200-day moving averages. View the latest 60-day macro breaks on **Global markets**.",
        "links": [{"label": "Open Global markets", "href": "/macro"}],
    },
    {
        "keys": ("conformal", "prediction band", "80% band", "next-day band"),
        "title": "Split Conformal 80% Next-Day Band",
        "answer": "Every company page includes a **Split Conformal 80% band** computed from its volatility-scaled calibration residuals (`|1D return| / ATR-14`) over the last ~259 days — adapting automatically to calm vs. crisis regimes.",
        "links": [{"label": "Browse companies", "href": "/companies"}],
    },
    {
        "keys": ("granger", "transfer entropy", "fdr", "benjamini", "causal highway"),
        "title": "FDR-Verified Supply-Chain Causality",
        "answer": "We test 260 directed supply-chain edges using **linear Granger lag-1 regression** plus **non-linear 3-state Transfer Entropy (bits)**, then apply **Benjamini-Hochberg FDR** (`q < 0.10`) to prune false discoveries.",
        "links": [{"label": "View on Radar", "href": "/radar"}],
    },
    {
        "keys": ("labs", "explore", "all tools", "playground", "heat grid", "time machine", "what-if", "what if"),
        "title": "Labs Hub & Interactive Playgrounds",
        "answer": "The **Labs** hub (`/explore`) puts every analyzer in one place: **Core research labs** (Portfolio, Event study, Quant, What-if simulator), **Visual playgrounds** (Supply-chain graph, Correlation, Time machine replay, World heat grid), and **Data & extras** (Filings, Raw dataset, How it works, `$100` fun tracker).",
        "links": [{"label": "Open Labs hub", "href": "/explore"}],
    },
    {
        "keys": ("filing", "sec", "nse", "8-k", "10-k", "form 4"),
        "title": "Official Filings",
        "answer": "The **Filings** archive tracks SEC EDGAR (`8-K`, `10-K/Q`, `Form 4` open-market insider buys/sells), India NSE order wins, and central-bank/regulatory releases. Routine ESOP welfare-trust rows and boilerplate `Trading Window` notices are filtered out of signals.",
        "links": [{"label": "Open Filings", "href": "/filings"}],
    },
    {
        "keys": ("proof", "sha-256", "sha256", "tamper", "immutable", "how it works", "methodology"),
        "title": "SHA-256 Daily Proof & How It Works",
        "answer": "Every locked call is protected by SQLite `BEFORE UPDATE/DELETE` immutability triggers — past predictions are never altered or backtested with hindsight. Each day's snapshot is chained with **SHA-256** on **Daily proof**.",
        "links": [
            {"label": "Open Daily proof", "href": "/proof"},
            {"label": "How it works", "href": "/methodology"},
        ],
    },
    {
        "keys": ("watchlist", "star", "export", "import", "dark mode", "theme", "shortcut", "search"),
        "title": "Watchlist, Search & Theme",
        "answer": "Click any **☆** star to save companies in your zero-login **Watchlist** drawer (top right) with **Stress-test ★** and **Export/Import JSON**. Press **`/`** or **`Cmd+K`** anytime to search, and toggle Light / **True Obsidian** Dark Mode top right.",
        "links": [{"label": "Browse companies", "href": "/companies"}],
    },
]

_ADVICE_RE = re.compile(
    r"\b(should i buy|should i sell|what should i invest|buy or sell|is .* a buy|give me a trade|guaranteed return|price target|stock tip|which company will grow|which stock will grow|if i invest)\b",
    re.I,
)
_PRONOUN_RE = re.compile(r"\b(it|its|this company|that company|this stock|that stock|same one|same stock|them)\b", re.I)

_MACRO_TRIGGER_MAP = [
    ("BRENT", ("oil", "brent", "crude")),
    ("VIX", ("vix", "fear")),
    ("US10Y", ("10y", "10-year", "yield", "treasury", "rates")),
    ("DXY", ("dxy", "dollar", "usd index")),
    ("GOLD", ("gold",)),
    ("COPPER", ("copper",)),
    ("NATGAS", ("natgas", "natural gas", "gas")),
    ("USD_INR", ("inr", "rupee")),
    ("USD_JPY", ("jpy", "yen")),
    ("EUR_USD", ("eur", "euro")),
]


def _load_company_index(db_path: str = "") -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    try:
        return [
            dict(r)
            for r in conn.execute("SELECT id, ticker, name, hub, sector FROM companies WHERE active = 1 ORDER BY LENGTH(name) DESC").fetchall()
        ]
    finally:
        conn.close()


def _extract_companies(question: str, companies: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    q = question.strip()
    q_low = q.lower()
    found: List[Dict[str, Any]] = []
    seen_ids = set()

    tokens = set(re.findall(r"[A-Za-z0-9.&-]{2,15}", q.upper()))
    for co in companies:
        tk = str(co["ticker"]).upper()
        stem = tk.split(".")[0]
        if tk in tokens or (len(stem) >= 3 and stem in tokens and not stem.isdigit()):
            if co["id"] not in seen_ids:
                seen_ids.add(co["id"])
                found.append(co)
        if len(found) >= 6:
            return found

    # 2. Company name substring match
    for co in companies:
        if co["id"] in seen_ids:
            continue
        nm_low = str(co["name"] or "").lower()
        clean_nm = re.sub(r"\b(inc|corp|corporation|limited|ltd|plc|holdings|company|group|technologies|systems|bank|sa|nv|se|ag)\.?\b", "", nm_low).strip(" ,.")
        if len(clean_nm) >= 4 and re.search(rf"\b{re.escape(clean_nm)}\b", q_low):
            seen_ids.add(co["id"])
            found.append(co)
        else:
            first = clean_nm.split()[0] if clean_nm else ""
            _GENERIC_FIRST_WORDS = {
                "indian", "india", "china", "chinese", "japan", "japanese", "korea", "korean",
                "united", "national", "general", "first", "state", "royal", "british",
                "american", "european", "global", "international", "central", "pacific",
                "power", "energy", "bank", "banking", "capital", "financial", "metal", "metals",
            }
            if len(first) >= 5 and first not in _GENERIC_FIRST_WORDS and re.search(rf"\b{re.escape(first)}\b", q_low):
                seen_ids.add(co["id"])
                found.append(co)
        if len(found) >= 6:
            return found

    # 3. Typo-tolerant fuzzy match (e.g. "nvdia" -> NVDA, "microsft" -> MSFT, "relaince" -> RELIANCE.NS)
    if not found:
        words = [w for w in re.findall(r"[a-z]{4,14}", q_low) if w not in {
            "about", "tell", "what", "when", "where", "which", "with", "that", "this",
            "from", "into", "over", "show", "best", "worst", "most", "high", "risk",
            "risks", "stock", "stocks", "company", "companies", "market", "markets",
            "today", "compare", "india", "indian", "europe", "european", "china", "chinese",
            "japan", "japanese", "korea", "korean", "taiwan", "energy", "banks", "banking",
            "bank", "tech", "auto", "autos", "pharma", "metals", "metal", "power", "chip",
            "chips", "semis", "semiconductor", "semiconductors", "oversold", "undervalued",
            "study", "event", "spike", "crash", "radar", "brier", "score", "quality",
            "growth", "grow", "invest", "money", "should", "would", "could", "their",
            "there", "these", "those", "does", "have", "will", "like", "insider",
            "insiders", "earnings", "earning", "supply", "chain", "price", "american",
        }]
        alias_map: Dict[str, Dict[str, Any]] = {}
        for co in companies:
            stem = str(co["ticker"]).split(".")[0].lower()
            if len(stem) >= 3 and not stem.isdigit():
                alias_map.setdefault(stem, co)
            first = str(co["name"] or "").lower().split()[0].strip(" ,.")
            if len(first) >= 4:
                alias_map.setdefault(first, co)
        alias_keys = list(alias_map.keys())
        for w in words:
            hit = difflib.get_close_matches(w, alias_keys, n=1, cutoff=0.80)
            if hit:
                co = alias_map[hit[0]]
                if co["id"] not in seen_ids:
                    seen_ids.add(co["id"])
                    found.append(co)
            if len(found) >= 2:
                break
    return found


def _resolve_context_company(history: Optional[Sequence[Dict[str, str]]], companies: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not history:
        return None
    recent = list(history)[-6:]
    # Prefer the user's most recently mentioned company so supply-chain peers in bot replies don't hijack context
    for turn in reversed(recent):
        if turn.get("role") == "user":
            found = _extract_companies(str(turn.get("content") or ""), companies)
            if found:
                return found[0]
    for turn in reversed(recent):
        first_line = str(turn.get("content") or "").split("\n", 1)[0]
        found = _extract_companies(first_line, companies)
        if found:
            return found[0]
    return None


def _collect_numbers_from_text(text: str) -> Tuple[List[float], List[str]]:
    nums = [val for _, val, _ in verifier.extract_numeric_tokens(text)]
    return nums, verifier.extract_iso_dates(text)


def _try_layer2_local_llm(
    question: str,
    verified_answer: str,
    *,
    history: Optional[Sequence[Dict[str, str]]] = None,
) -> Tuple[str, str, str]:
    """
    Returns (final_text, mode, fallback_reason).
    Every rewritten number/date MUST pass `verifier.check_text_grounded()`.
    """
    if _cfg.is_testing_mode():
        return verified_answer, "layer1_verified", "testing_mode"
    if os.getenv("CAUSAL_CHAT_LLM", "0").strip() != "1":
        return verified_answer, "layer1_verified", "disabled"
    if not local_models.local_models_enabled():
        return verified_answer, "layer1_verified", "models_disabled"

    gt_nums, gt_dates = _collect_numbers_from_text(verified_answer)
    hf_cand, qwen_reason = local_models.answer_chat_with_qwen_diag(question, verified_answer, history=history)
    if hf_cand:
        ok, _bad = verifier.check_text_grounded(hf_cand, gt_nums, gt_dates)
        if ok:
            return hf_cand, "layer2_qwen_verified", "ok"
        return verified_answer, "layer1_verified", "number_lock_rejected"

    gguf_path = os.getenv("CAUSAL_GGUF_PATH", "").strip()
    if not gguf_path or not os.path.exists(gguf_path):
        return verified_answer, "layer1_verified", (qwen_reason if qwen_reason and qwen_reason != "ok" else "no_local_model")

    try:
        from llama_cpp import Llama  # type: ignore

        llm = Llama(model_path=gguf_path, n_ctx=2048, n_threads=4, verbose=False)
        prompt = (
            "Rewrite the verified facts clearly. NEVER add, alter, or invent any number or date. "
            f"Question: {question}\n\nVerified Facts:\n{verified_answer}\n\nAnswer:"
        )
        out = llm(prompt, max_tokens=260, temperature=0.1, stop=["\n\nQuestion:"])
        cand = str(out["choices"][0]["text"] or "").strip()
        if cand and len(cand) >= 20:
            ok, _bad = verifier.check_text_grounded(cand, gt_nums, gt_dates)
            if ok:
                return cand, "layer2_qwen_verified", "ok"
            return verified_answer, "layer1_verified", "number_lock_rejected"
    except Exception:
        pass
    return verified_answer, "layer1_verified", "llm_error"


def _format_company_answer(co: Dict[str, Any], q_low: str, *, db_path: str = "") -> Dict[str, Any]:
    cid = int(co["id"])
    tk = str(co["ticker"])
    nm = str(co["name"])

    conn = get_db_connection(db_path)
    try:
        px = conn.execute(
            "SELECT trade_date, close_val, return_1d_pct, return_5d_pct, dist_200d_pct, atr_14_pct FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date DESC LIMIT 1",
            (cid,),
        ).fetchone()
        exp = conn.execute(
            "SELECT upstream_suppliers_json, downstream_customers_json, direct_competitors_json FROM company_exposures WHERE company_id = ? LIMIT 1",
            (cid,),
        ).fetchone()
        dos = conn.execute(
            "SELECT id, headline, direction, primary_mechanism, priced_in_status FROM causal_dossiers WHERE company_id = ? ORDER BY confluence_score DESC, id DESC LIMIT 1",
            (cid,),
        ).fetchone()
    finally:
        conn.close()

    qs = v8_analytics.compute_company_quality_score(cid, ticker=tk, db_path=db_path)
    rk = v8_risk.compute_company_risk_profile(cid, db_path=db_path)
    cf = v8_research_engine.compute_split_conformal_band(tk, alpha=0.20, db_path=db_path)
    tr = v8_analytics.build_company_track_record(cid, ticker=tk, db_path=db_path)

    # Detect focused facet questions for sharper, more intelligent answers
    focus_risk = any(k in q_low for k in ("risk", "downside", "headwind", "drawdown", "safe", "volatil", "var", "cvar", "worst", "sharpe", "band"))
    focus_chain = any(k in q_low for k in ("supplier", "customer", "rival", "competitor", "peer", "supply chain", "who supplies"))
    focus_insider = any(k in q_low for k in ("insider", "executive", "ceo", "buying", "selling"))
    focus_quality = any(k in q_low for k in ("quality", "fundamental", "pillar", "financial health"))
    focus_catalyst = any(k in q_low for k in ("catalyst", "headline", "latest news", "bull case", "upside", "tailwind"))

    facet_name = "snapshot"
    intent_name = "company_snapshot"
    if focus_risk:
        facet_name, intent_name = "risk", "company_risk"
        header = f"**{nm} (`{tk}`) — Risk & Downside Profile**"
    elif focus_chain:
        facet_name, intent_name = "supply_chain", "company_supply_chain"
        header = f"**{nm} (`{tk}`) — Supply Chain & Direct Rivals**"
    elif focus_insider:
        facet_name, intent_name = "insiders", "company_insiders"
        header = f"**{nm} (`{tk}`) — Executive Activity & Insiders**"
    elif focus_quality:
        facet_name, intent_name = "quality", "company_quality"
        header = f"**{nm} (`{tk}`) — Quality & Fundamentals**"
    elif focus_catalyst:
        facet_name, intent_name = "catalyst", "company_catalyst"
        header = f"**{nm} (`{tk}`) — Active Catalysts & Market View**"
    else:
        header = f"**{nm} (`{tk}`)** — {co['hub'].replace('_', ' / ')} · {co['sector']}"

    lines = [header]
    if px:
        lines.append(
            f"- **Latest close ({px['trade_date']}):** {px['close_val']:.2f} · **1D:** {(px['return_1d_pct'] or 0):+.2f}% · **5D:** {(px['return_5d_pct'] or 0):+.2f}% · **vs 200D:** {(px['dist_200d_pct'] or 0):+.1f}%"
        )
    if (focus_risk or not (focus_chain or focus_insider or focus_quality or focus_catalyst)) and rk.get("available"):
        r5 = rk["risk_5y"]
        lines.append(
            f"- **5Y risk:** Max drawdown **{rk['dd_5y']['max_dd_pct']}%** · Volatility **{r5['ann_vol_pct']}%** ({rk['vol_regime']}) · Worst 5% avg day **{r5['cvar_95_pct']}%** · Sharpe **{r5['sharpe']}**"
        )
        if rk.get("best_month") and rk.get("worst_month"):
            lines.append(f"- **Seasonality (5Y median):** Best **{rk['best_month']['label']}** ({rk['best_month']['median_pct']:+.1f}%) · Worst **{rk['worst_month']['label']}** ({rk['worst_month']['median_pct']:+.1f}%)")
    if cf.get("next_day_band_pct") and (focus_risk or not (focus_chain or focus_insider or focus_quality or focus_catalyst)):
        lines.append(f"- **Conformal 80% next-day band:** `{cf['next_day_band_pct'][0]:+.2f}%` to `{cf['next_day_band_pct'][1]:+.2f}%` ({cf['conformal_atr_mult']:.2f}× ATR-14)")
    if qs.get("overall_score") is not None and (focus_quality or focus_insider or not focus_chain):
        if focus_insider:
            lines.append(f"- **Open-market insiders:** **{qs['insider_buys']}** buys vs **{qs['insider_sells']}** sells (ESOP/welfare-trust noise filtered out)")
        lines.append(f"- **Quality score:** **{qs['overall_score']}/100** ({qs['coverage_count']}/{qs['coverage_total']} pillars)" + ("" if focus_insider else f" · Insiders: **{qs['insider_buys']}** buys / **{qs['insider_sells']}** sells"))
    if exp and (focus_chain or not (focus_risk or focus_insider or focus_quality or focus_catalyst)):
        up = json.loads(exp["upstream_suppliers_json"] or "[]")[:4]
        dn = json.loads(exp["downstream_customers_json"] or "[]")[:4]
        rivals = json.loads(exp["direct_competitors_json"] or "[]")[:4]
        if up or dn:
            lines.append(f"- **Supply chain:** Suppliers {', '.join(up) or 'broad'} → Customers {', '.join(dn) or 'broad'}")
        if focus_chain and rivals:
            lines.append(f"- **Direct rivals:** {', '.join(rivals)}")
    if dos and not focus_chain:
        lines.append(f"- **Top catalyst ({dos['direction']} · {dos['priced_in_status']}):** {dos['headline']}")
    if tr["total_calls"] > 0 and not focus_chain:
        lines.append(f"- **Past calls on `{tk}`:** {tr['total_calls']} logged ({tr['hits']}/{tr['graded_calls']} right" + (f", {tr['hit_rate_pct']}%" if tr["hit_rate_pct"] is not None else "") + ")")

    first_rival = ""
    if exp:
        rv = json.loads(exp["direct_competitors_json"] or "[]")
        first_rival = str(rv[0]) if rv else ""

    if focus_risk:
        suggestions = [f"Who supplies {tk}?", f"{tk} insiders", f"{tk} vs {first_rival}" if first_rival else f"Tell me about {tk}", "Market mood today"]
    elif focus_chain:
        suggestions = [f"{tk} risks", f"{tk} vs {first_rival}" if first_rival else f"Tell me about {tk}", "Radar divergences", "Market mood today"]
    else:
        suggestions = [f"{tk} risks", f"Who supplies {tk}?", f"{tk} vs {first_rival}" if first_rival else f"Tell me about {tk}", "Market mood today"]

    return {
        "intent": intent_name,
        "facet": facet_name,
        "active_ticker": tk,
        "answer": "\n".join(lines),
        "suggestions": suggestions,
        "links": [
            {"label": f"Open {tk} page", "href": f"/companies/{tk}"},
            {"label": "Download memo (.md)", "href": f"/api/v8/company/{tk}/tearsheet.md"},
            {"label": "Supply-chain graph", "href": f"/playground?tab=network&t={tk}"},
        ],
    }


_HUB_KEYWORDS = [
    ("INDIA", ("india", "indian", "nifty", "sensex", "nse")),
    ("US", ("us ", "u.s.", "american", "nasdaq", "s&p", "sp500", "wall street")),
    ("EUROPE", ("europe", "european", "uk ", "ftse", "stoxx", "germany", "france")),
    ("JAPAN_TW_KR", ("japan", "japanese", "nikkei", "taiwan", "korea", "korean")),
    ("CHINA_HK", ("china", "chinese", "hong kong", "hang seng", "hk ")),
]

_SECTOR_KEYWORDS = [
    ("Semiconductors", ("semiconductor", "semis", "chip", "chips", "foundry")),
    ("Big Tech & Cloud", ("big tech", "cloud", "software", "saas", "ai tech")),
    ("IT Services", ("it service", "outsourcing")),
    ("Banking & Financials", ("bank", "banking", "financial", "finance")),
    ("Energy & Oil", ("energy", "oil stock", "refining", "gas stock")),
    ("Defense & Aerospace", ("defense", "defence", "aerospace")),
    ("Auto & EV", ("auto", "ev ", "car ", "electric vehicle")),
    ("Pharma & Healthcare", ("pharma", "healthcare", "drug", "biotech")),
    ("Metals & Mining", ("metal", "mining", "copper stock", "steel", "lithium")),
    ("Power & Utilities", ("power", "utility", "utilities", "grid")),
    ("Telecom & Digital Infra", ("telecom", "tower", "data center")),
    ("Chemicals & Materials", ("chemical", "fertilizer", "material")),
]


def _answer_hub_or_sector_filter(q_low: str, *, db_path: str = "") -> Optional[Dict[str, Any]]:
    pad_q = f" {q_low} "
    matched_hubs = [hub for hub, kws in _HUB_KEYWORDS if any(k in pad_q for k in kws)]
    matched_secs = [sec for sec, kws in _SECTOR_KEYWORDS if any(k in pad_q for k in kws)]

    # Compare two hubs (e.g. "Compare US and India")
    if len(matched_hubs) >= 2 and any(w in q_low for w in ("compare", "vs", "versus", "better", "diff")):
        br = v8_analytics.build_global_market_breadth(db_path=db_path)
        by_h = {h["label"]: h for h in (br.get("by_hub") or [])}
        lines = ["**Global Trading Hub Comparison**"]
        for hb in matched_hubs[:3]:
            st = by_h.get(hb)
            if st:
                lines.append(f"- **{hb.replace('_', ' / ')}** ({st['n']} stocks): **{st['pct_above_200d']}%** above 200D avg · `{st['adv']}` up / `{st['dec']}` down · avg 1D `{st['avg_1d_pct']:+.2f}%`")
        return {
            "intent": "hub_compare",
            "answer": "\n".join(lines),
            "suggestions": ["Market mood today", "Highest quality stocks", "Leading industries"],
            "links": [
                {"label": "Industries & regions", "href": "/compare?view=sectors"},
                {"label": "Global markets", "href": "/macro"},
            ],
        }

    if not matched_hubs and not matched_secs:
        return None
    # Detect compound modifiers ("oversold Indian banks", "US chip stocks with insider buying", etc.)
    want_oversold = any(w in q_low for w in ("oversold", "below 200", "beaten down", "pullback", "dip"))
    want_insider = any(w in q_low for w in ("insider", "exec buying", "buying"))
    want_quality = any(w in q_low for w in ("high quality", "best quality", "top quality", "quality"))
    want_momentum = any(w in q_low for w in ("uptrend", "momentum", "best return", "top performer", "winner", "1y"))
    if not (want_oversold or want_insider or want_quality or want_momentum) and not any(
        w in q_low for w in ("show", "list", "best", "top", "which", "stock", "stocks", "company", "companies", "leader", "filter", "view")
    ):
        return None

    scr = v8_analytics.build_company_screener(db_path=db_path)
    rows = scr.get("rows") or []
    if matched_hubs:
        rows = [r for r in rows if r.get("hub") == matched_hubs[0]]
    if matched_secs:
        rows = [r for r in rows if r.get("sector") == matched_secs[0]]
    tags: List[str] = []
    if want_oversold:
        sub = [r for r in rows if r.get("dist_200d_pct") is not None and float(r["dist_200d_pct"]) < 0]
        if sub:
            rows = sub
        tags.append("Below 200D")
    if want_insider:
        sub = [r for r in rows if (r.get("insider_buys") or 0) > (r.get("insider_sells") or 0)]
        if sub:
            rows = sub
            tags.append("Net Insider Buying")
    if want_quality:
        tags.append("High Quality")
    if want_momentum:
        tags.append("1Y Momentum")
    if not rows:
        return None

    if want_oversold:
        rows.sort(key=lambda x: (x.get("dist_200d_pct") if x.get("dist_200d_pct") is not None else 999.0))
    elif want_insider:
        rows.sort(key=lambda x: -((x.get("insider_buys") or 0) - (x.get("insider_sells") or 0)))
    elif want_momentum:
        rows.sort(key=lambda x: -(x.get("return_1y_pct") if x.get("return_1y_pct") is not None else -999.0))
    else:
        rows.sort(key=lambda x: -(x.get("quality_score") if x.get("quality_score") is not None else -1))

    lbl = " · ".join(x.replace("_", " / ") for x in (matched_hubs[:1] + matched_secs[:1] + tags))
    lines = [f"**{lbl} — Top {min(6, len(rows))} of {len(rows)} matching companies**"]
    for r in rows[:6]:
        q_str = f"Q `{r['quality_score']}/100`" if r.get("quality_score") is not None else "Q `—`"
        ins_str = f" · Ins `{r.get('insider_buys', 0)}/{r.get('insider_sells', 0)}`" if want_insider else ""
        lines.append(f"- **`{r['ticker']}`** ({r['name'][:26]}): 1D `{r['return_1d_pct']}%` · 1Y `{r['return_1y_pct']}%` · vs 200D `{r['dist_200d_pct']}%` · {q_str}{ins_str}")
    top_tk = rows[0]["ticker"]
    return {
        "intent": "compound_filter" if tags else "hub_sector_filter",
        "active_ticker": top_tk,
        "answer": "\n".join(lines),
        "suggestions": [f"Tell me about {top_tk}", f"{top_tk} risks", "Compare US and India"],
        "links": [
            {"label": "Open 150-Stock Screener", "href": "/screener"},
            {"label": f"Inspect {top_tk}", "href": f"/companies/{top_tk}"},
        ],
    }


def _answer_universe_ranking(q_low: str, *, db_path: str = "") -> Optional[Dict[str, Any]]:
    scr = v8_analytics.build_company_screener(db_path=db_path)
    rows = scr.get("rows") or []
    if not rows:
        return None

    if any(k in q_low for k in ("highest quality", "best quality", "top quality", "strongest fundamental")):
        ranked = sorted([r for r in rows if r.get("quality_score") is not None], key=lambda x: -x["quality_score"])[:6]
        title = "Top 6 Highest Quality-Score Companies"
        body = [f"- **`{r['ticker']}`** ({r['hub'].replace('_', ' / ')}): Quality **{r['quality_score']}/100** · 1Y `{r['return_1y_pct']}%` · vs 200D `{r['dist_200d_pct']}%`" for r in ranked]
    elif any(k in q_low for k in ("biggest mover", "unusual move", "top mover", "biggest swing", "surprise move")):
        vm = v8_analytics.build_volatility_adjusted_movers(limit=6, db_path=db_path)
        title = "Top 6 Unusual Volatility-Adjusted Movers (σ vs ATR-14)"
        body = [f"- **`{m['ticker']}`** ({m['hub'].replace('_', ' / ')}): **{m['return_1d_pct']:+.2f}%** (`{m['surprise_sigma']:+.2f}σ`, ATR `{m['atr_14_pct']:.2f}%`)" for m in (vm.get("movers") or [])[:6]]
    elif any(k in q_low for k in ("most oversold", "oversold", "biggest drop", "beaten down")):
        ranked = sorted([r for r in rows if r.get("dist_200d_pct") is not None], key=lambda x: x["dist_200d_pct"])[:6]
        title = "Top 6 Most Below 200-Day Average (Oversold Watch)"
        body = [f"- **`{r['ticker']}`** ({r['hub'].replace('_', ' / ')}): vs 200D **`{r['dist_200d_pct']:+.1f}%`** · Quality `{r['quality_score']}/100`" for r in ranked]
    elif any(k in q_low for k in ("insider buy", "most insider", "insiders buying", "exec buying")):
        ranked = sorted([r for r in rows if (r.get("insider_buys") or 0) > (r.get("insider_sells") or 0)], key=lambda x: -x["insider_buys"])[:6]
        title = "Top 6 Companies with Net Insider Buying"
        body = [f"- **`{r['ticker']}`** ({r['hub'].replace('_', ' / ')}): **{r['insider_buys']}** buys / `{r['insider_sells']}` sells · 1D `{r['return_1d_pct']}%`" for r in ranked]
    elif any(k in q_low for k in ("top performer", "best 1y", "best return", "strongest uptrend", "leading stock")):
        ranked = sorted([r for r in rows if r.get("return_1y_pct") is not None], key=lambda x: -x["return_1y_pct"])[:6]
        title = "Top 6 Strongest 1-Year Performers"
        body = [f"- **`{r['ticker']}`** ({r['hub'].replace('_', ' / ')}): 1Y **`{r['return_1y_pct']:+.1f}%`** · vs 200D `{r['dist_200d_pct']}%`" for r in ranked]
    else:
        return None

    return {
        "intent": "universe_ranking",
        "answer": "\n".join([f"**{title}**"] + body),
        "suggestions": ["Highest quality stocks", "Biggest movers today", "Most oversold stocks", "Open screener"],
        "links": [{"label": "Open 150-Stock Screener", "href": "/screener"}],
    }


def answer_question(
    question: str,
    *,
    history: Optional[Sequence[Dict[str, str]]] = None,
    last_facet: str = "",
    db_path: str = "",
) -> Dict[str, Any]:
    t0 = time.monotonic()
    q = " ".join(str(question or "").split()).strip()
    if not q:
        return {
            "question": "",
            "intent": "help",
            "mode": "layer1_verified",
            "fallback_reason": "empty",
            "latency_ms": 0,
            "answer": "Ask me anything about **any of the 150 tracked companies**, **top/oversold rankings**, **market breadth & CUSUM shifts**, **Oil/VIX event studies**, **Radar & FDR causal links**, **accuracy/Brier calibration**, or **how any page works**.",
            "links": [
                {"label": "1-min brief", "href": "/briefing"},
                {"label": "Labs hub", "href": "/explore"},
                {"label": "Screener", "href": "/screener"},
            ],
            "suggestions": ["Market mood today", "Tell me about NVDA", "Top quality stocks", "How accurate is Causal Lab?"],
        }

    q_low = q.lower()
    companies = _load_company_index(db_path=db_path)
    matched_cos = _extract_companies(q, companies)

    # Multi-turn pronoun or short facet follow-up resolution ("What is its risk?", "Any insider activity?")
    _is_short_facet = any(k in q_low for k in ("risk", "drawdown", "insider", "supplier", "customer", "rival", "supply chain", "quality", "catalyst", "headwind", "upside")) and len(q_low.split()) <= 6
    if _PRONOUN_RE.search(q_low) or (_is_short_facet and not matched_cos and not any(k in q_low for k in ("top ", "best ", "most ", "which ", "stocks", "companies"))):
        ctx_co = _resolve_context_company(history, companies)
        if ctx_co and all(c["id"] != ctx_co["id"] for c in matched_cos):
            matched_cos.insert(0, ctx_co)

    advice_note = ""
    if _ADVICE_RE.search(q):
        advice_note = "\n\n*Research only — I cannot tell you to buy or sell. Above are verified stored facts to help you judge for yourself.*"

    result: Optional[Dict[str, Any]] = None

    # 1. Portfolio / HRP / Multi-stock stress check (>=2 tickers)
    if len(matched_cos) >= 2 and any(k in q_low for k in ("portfolio", "hrp", "stress", "weight", "risk", "basket", "overlap", "correlation")):
        tks = [str(c["ticker"]) for c in matched_cos[:6]]
        pf = v8_risk.analyze_portfolio_stress(tks, db_path=db_path)
        hrp = v8_research_engine.compute_hrp_weights(tks, db_path=db_path)
        if pf.get("count"):
            w_txt = ", ".join(f"**{t}** {w}%" for t, w in (hrp.get("weights_pct") or {}).items())
            lines = [
                f"**Portfolio Stress & HRP Check (`{', '.join(tks)}`)**",
                f"- **1Y Return:** {pf['port_ret_1y_pct']:+.1f}% vs S&P 500 {pf['spx_ret_1y_pct']:+.1f}% · **Max DD:** {pf['dd_1y']['max_dd_pct']}%",
                f"- **1Y Vol:** {pf['port_1y']['ann_vol_pct']}% (diversification shaved **{pf['diversification_benefit_pct']}%** vs avg single stock)",
            ]
            if w_txt:
                lines.append(f"- **HRP suggested weights (shrinkage δ={hrp.get('shrinkage_delta', '—')}):** {w_txt} (vs equal-weight {hrp.get('equal_weight_pct')}%)")
            if pf.get("alerts"):
                lines.append(f"- **Alerts:** {'; '.join(pf['alerts'][:2])}")
            result = {
                "intent": "portfolio_check",
                "answer": "\n".join(lines),
                "suggestions": ["What is HRP?", "Market mood today", "Radar divergences"],
                "links": [{"label": "Open full Portfolio lab", "href": f"/portfolio?tickers={','.join(tks)}"}],
            }

    # 2. Compare 2 companies
    elif len(matched_cos) >= 2 and any(k in q_low for k in ("compare", "vs", "versus", "better", "diff")):
        t1, t2 = str(matched_cos[0]["ticker"]), str(matched_cos[1]["ticker"])
        snaps = v8_risk.build_peer_comparison_snapshot(int(matched_cos[0]["id"]), [t2], db_path=db_path)
        lines = [f"**Side-by-side: `{t1}` vs `{t2}`**"]
        for s in snaps:
            lines.append(f"- **`{s['ticker']}`**: 5D `{s['ret_5d_pct']}%` · 1Y `{s['ret_1y_pct']}%` · vs 200D `{s['dist_200d_pct']}%` · 1Y Vol `{s['vol_1y_pct']}%` · Quality `{s['quality_score']}/100`")
        result = {
            "intent": "compare_companies",
            "answer": "\n".join(lines),
            "suggestions": [f"Portfolio risk {t1} {t2}", f"{t1} risks", f"{t2} risks"],
            "links": [
                {"label": f"Compare {t1} & {t2}", "href": f"/compare?view=companies&t={t1}&t={t2}&days=252"},
                {"label": "Stress-test together", "href": f"/portfolio?tickers={t1},{t2}"},
            ],
        }

    # 3. Single company deep dive (with focused facet detection)
    elif len(matched_cos) >= 1 and not any(k in q_low for k in ("how do i", "where is", "what is hrp", "what is brier")):
        result = _format_company_answer(matched_cos[0], q_low, db_path=db_path)

    # 3B. Cross-universe 150-company rankings (skip if user named a hub/sector so compound filters win!)
    elif any(k in q_low for k in ("highest quality", "best quality", "top quality", "biggest mover", "unusual move", "top mover", "biggest swing", "surprise move", "most oversold", "oversold", "biggest drop", "beaten down", "insider buy", "most insider", "insiders buying", "exec buying", "top performer", "best 1y", "best return", "strongest uptrend")):
        hub_hit = _answer_hub_or_sector_filter(q_low, db_path=db_path)
        result = hub_hit if hub_hit is not None else _answer_universe_ranking(q_low, db_path=db_path)

    # 3B2. Hub / Country / Industry filter & hub comparisons ("Show Indian stocks", "Compare US and India")
    if result is None and not matched_cos:
        result = _answer_hub_or_sector_filter(q_low, db_path=db_path)

    # 3C0. Definitional Site Guide questions ("What is CUSUM?", "What is SHA-256 proof?", "What is HRP?")
    # Skip when user asks for "our" / "current" / "latest" live stats (e.g. "What is our Brier score?")
    if (
        result is None
        and q_low.startswith(("what is ", "what are ", "how does ", "how do ", "where is ", "where are "))
        and not any(w in q_low for w in ("our ", "current ", "latest ", "today"))
    ):
        for item in _SITE_GUIDE:
            if any(k in q_low for k in item["keys"]):
                result = {
                    "intent": "site_guide",
                    "answer": f"**{item['title']}**\n{item['answer']}",
                    "suggestions": ["Market mood today", "Highest quality stocks", "How accurate is Causal Lab?"],
                    "links": item["links"],
                }
                break

    # 3C. Daily $100 Sim / "which company will grow" / "invest 100$"
    if result is None and any(k in q_low for k in ("daily 100", "daily $100", "$100", "100$", "invest 100", "dummy", "today's pick", "today pick", "top pick", "best pick", "basket", "will grow", "will go up", "which company", "which stock", "what if i invest")):
        sim = daily_sim.build_daily_sim_view(db_path=db_path)
        longs = [x for x in (sim.get("latest_long_basket") or []) if x.get("ticker") != "CASH"]
        watches = [x for x in (sim.get("latest_watch_basket") or [])]
        lines = [f"**Daily $100 Research Sim ({sim.get('latest_date', '')})** — *paper research basket, not a prediction or advice*"]
        if longs:
            lines.append("- **Buy-side watchlist (signals leaning up):** " + ", ".join(f"**`{x['ticker']}`** ({x.get('hub', '').replace('_', ' / ')})" for x in longs[:5]))
        if watches:
            lines.append("- **Watch-out list (signals leaning down):** " + ", ".join(f"`{x['ticker']}`" for x in watches[:5]))
        lines.append(f"- **Track record:** `{sim['summary']['settled_days']}` settled days · **Compounded sim:** `${sim['summary']['compounded_value_usd']}`")
        result = {
            "intent": "daily_sim",
            "answer": "\n".join(lines),
            "suggestions": ["How accurate is Causal Lab?", "Market mood today", "Radar divergences"],
            "links": [
                {"label": "Open Daily $100 Sim", "href": "/daily-sim"},
                {"label": "Open 150-Stock Screener", "href": "/screener"},
                {"label": "Open Radar", "href": "/radar"},
            ],
        }

    # 4. Track record / Accuracy / Calibration / Proof Chain
    if result is None and any(k in q_low for k in ("accura", "track record", "hit rate", "how good", "brier", "rank ic", "proof", "sha", "scorecard", "calibration", "triple barrier")):
        cal = v9_calibration.build_calibration_and_mechanism_priors(db_path=db_path)
        tb = v9_calibration.evaluate_triple_barrier_grades(db_path=db_path)
        proof = verify_proof_chain(db_path=db_path)
        lines = ["**Causal Lab Honest Track Record & Calibration**"]
        if not cal.get("error"):
            lines.append(f"- **Clean settled calls:** `{cal['n_clean']}` (base hit rate **{cal['base_hit_rate_pct']}%**, skipped `{cal['skipped_boilerplate']}` boilerplate rows)")
            lines.append(f"- **Platt + Bayesian calibration:** Brier **{cal['brier_raw']} → {cal['brier_calibrated']}** (ref `{cal['brier_baseline']}`, **BSS `{cal['bss_raw']:+.4f} → {cal['bss_calibrated']:+.4f}`**)")
            top_m = ", ".join(f"{m['mechanism'].replace('_', ' ').title()} ({m['shrunk_prob_pct']}%)" for m in cal["mechanism_priors"][:3])
            lines.append(f"- **Strongest mechanisms (shrunk prior):** {top_m}")
        if tb:
            lines.append(f"- **Triple-barrier (±{tb['atr_mult']}× ATR, {tb['max_days']}D):** `{tb['counts']['PROFIT_TARGET']}` targets hit vs `{tb['counts']['STOP_LOSS']}` stops hit (`{tb['counts']['PENDING']}` pending)")
        lines.append(f"- **SHA-256 Proof Chain:** **{'VALID' if proof.get('valid') else 'CHECK'}** (`{proof.get('days_verified', 0)}` sealed days, `{len(proof.get('breaks', []))}` breaks)")
        result = {
            "intent": "track_record",
            "answer": "\n".join(lines),
            "suggestions": ["What is Brier Score?", "Daily $100 basket", "Market mood today"],
            "links": [
                {"label": "Accuracy & Calibration", "href": "/lab"},
                {"label": "Daily Proof Ledger", "href": "/proof"},
                {"label": "All Calls Timeline", "href": "/scorecard"},
            ],
        }

    # 5. Radar / Divergences / FDR Causality / RRG
    if result is None and any(k in q_low for k in ("radar", "divergence", "stealth", "exhaustion", "ripple", "fdr", "granger", "transfer entropy", "causal link", "rotation", "rrg", "leading sector", "leading industr", "top industr", "best industry")):
        rd = v8_intel.build_divergence_and_ripple_radar(db_path=db_path)
        rrg = v8_risk.build_relative_strength_matrix(db_path=db_path)
        fc = v8_research_engine.discover_fdr_supply_chain_causality(db_path=db_path)
        lines = [f"**Radar, Rotation & Verified Causality ({rd['as_of_date']})**"]
        if rd["positive_divergence"]:
            lines.append("- **Positive divergence:** " + ", ".join(f"`{x['ticker']}` ({x['reasons'][0]})" for x in rd["positive_divergence"][:4]))
        if rd["exhaustion"]:
            lines.append("- **Exhaustion flags:** " + ", ".join(f"`{x['ticker']}` ({x['reasons'][0]})" for x in rd["exhaustion"][:3]))
        if rrg["sectors"]:
            lines.append("- **Leading industries (20D vs global):** " + ", ".join(f"**{s['sector']}** ({s['excess_20d_pct']:+.1f}%)" for s in rrg["sectors"][:3]))
        if fc["top_fdr_edges"]:
            lines.append(f"- **FDR-verified supply-chain links (`q < 0.10`):** `{fc['fdr_verified_q_lt_010']}/{fc['edges_tested']}` (top: `{fc['top_fdr_edges'][0]['src']} → {fc['top_fdr_edges'][0]['dst']}`, t=`{fc['top_fdr_edges'][0]['t_stat']}`)")
        result = {
            "intent": "radar",
            "answer": "\n".join(lines),
            "suggestions": ["Top insider buys", "Oil spike event study", "Most oversold stocks"],
            "links": [{"label": "Open Radar", "href": "/radar"}],
        }

    # 6. Macro Event-Study / Analogs
    if result is None and any(k in q_low for k in ("event study", "spike", "crash", "shock", "when oil", "when vix", "analog", "closest past", "hurt by", "benefit from", "exposed to")):
        if "analog" in q_low or "closest" in q_low or "similar" in q_low:
            an = v8_analogs.find_macro_regime_analogs(top_k=5, db_path=db_path)
            lines = [f"**Closest Past Macro Regimes to `{an.get('today_date', '')}`**"]
            for x in (an.get("analogs") or [])[:5]:
                lines.append(f"- **`{x['date']}`** ({x['similarity_pct']}% sim): S&P +20D `{x['fwd_spx_20d']}%` / +60D `{x['fwd_spx_60d']}%` · Nifty +60D `{x['fwd_nifty_60d']}%`")
            result = {
                "intent": "macro_analogs",
                "answer": "\n".join(lines),
                "suggestions": ["Oil spike event study", "VIX panic event study", "Market mood today"],
                "links": [{"label": "Open Event study", "href": "/event-study"}],
            }
        else:
            trig = "BRENT"
            for sk, kws in _MACRO_TRIGGER_MAP:
                if any(k in q_low for k in kws):
                    trig = sk
                    break
            d_dir = "DOWN" if any(w in q_low for w in ("drop", "crash", "fall", "plunge")) else "UP"
            es = v8_events.run_macro_event_study(series_key=trig, direction=d_dir, threshold_sigma=2.0, db_path=db_path)
            lines = [f"**5Y Event Study: {es.get('series_label', trig)} {d_dir} ≥2.0σ (`N={es.get('event_count', 0)}`)**"]
            for h in (es.get("hubs") or [])[:5]:
                lines.append(f"- **{h['hub'].replace('_', ' / ')}**: T+5D `{h['t5']['median']}%` · T+20D **`{h['t20']['median']}%`** (`{h['t20']['win_pct']}%` up)")
            if es.get("best_companies"):
                lines.append("- **Top 20D winners:** " + ", ".join(f"`{c['ticker']}` ({c['median_20d_pct']:+.1f}%)" for c in es["best_companies"][:3]))
            result = {
                "intent": "event_study",
                "answer": "\n".join(lines),
                "suggestions": ["Closest past macro regimes", "Market mood today", "Biggest movers today"],
                "links": [{"label": "Explore Event study", "href": f"/event-study?series={trig}&dir={d_dir}&sigma=2.0"}],
            }

    # 7. Earnings study
    if result is None and "earning" in q_low:
        ea = v8_analogs.build_earnings_reaction_study(db_path=db_path)
        rd = v8_intel.build_divergence_and_ripple_radar(db_path=db_path)
        lines = [f"**Earnings Reaction Study (`N={ea['events_evaluated']}` stored dates)**"]
        lines.append(f"- **Pre-5D median:** `{ea['pre_5d']['median_pct']}%` · **Post-1D median:** `{ea['post_1d']['median_pct']}%` (avg move `{ea['post_1d']['abs_median_pct']}%`) · **Post-5D:** `{ea['post_5d']['median_pct']}%` (`{ea['post_5d']['win_pct']}%` up)")
        if rd.get("upcoming_earnings"):
            lines.append("- **Next upcoming dates:** " + ", ".join(f"`{e['ticker']}` ({e['earnings_date']})" for e in rd["upcoming_earnings"][:5]))
        result = {
            "intent": "earnings_study",
            "answer": "\n".join(lines),
            "suggestions": ["Radar divergences", "Highest quality stocks", "Market mood today"],
            "links": [
                {"label": "Open Event study", "href": "/event-study"},
                {"label": "Open Radar", "href": "/radar"},
            ],
        }

    # 8. Market Mood / Breadth / CUSUM / VIX
    if result is None and any(k in q_low for k in ("market mood", "regime", "breadth", "cusum", "today", "overview", "macro", "vix", "summary", "how are markets")):
        reg = get_latest_market_regime(db_path=db_path) or {}
        br = v8_analytics.build_global_market_breadth(db_path=db_path)
        cb = v8_research_engine.detect_cusum_structural_breaks(db_path=db_path)
        snap = get_latest_macro_snapshot(db_path=db_path)
        shocks = [m for m in snap if m.get("zscore_20d") is not None and abs(float(m["zscore_20d"])) >= 2.0]
        lines = [
            f"**Global Market Pulse ({reg.get('regime_date', '')})**",
            f"- **Regime:** `{reg.get('risk_regime', 'UNKNOWN')}` / `{reg.get('vol_regime', 'UNKNOWN')}` · **VIX:** `{reg.get('vix_close', '—')}` · **DXY:** `{reg.get('dxy_close', '—')}`",
            f"- **Global Breadth ({br['total_companies']} stocks):** **{br['pct_above_200d']}%** above 200D avg · `{br['advancers']}` up / `{br['decliners']}` down (A/D `{br['ad_ratio']}`)",
            f"- **Unusual macro swings (`≥2σ`):** " + (", ".join(f"{s['label']} ({s['change_1d_pct']:+.2f}%)" for s in shocks[:3]) or "None right now"),
        ]
        if cb.get("latest_breaks"):
            lines.append("- **Latest CUSUM breaks:** " + ", ".join(f"{b['label']} ({b['direction'].replace('_', ' ').lower()})" for b in cb["latest_breaks"][:3]))
        result = {
            "intent": "market_pulse",
            "answer": "\n".join(lines),
            "suggestions": ["Daily $100 basket", "Biggest movers today", "Closest past macro regimes"],
            "links": [
                {"label": "1-min brief", "href": "/briefing"},
                {"label": "Global markets", "href": "/macro"},
            ],
        }

    # 9. Website Guide & Glossary
    if result is None:
        for item in _SITE_GUIDE:
            if any(k in q_low for k in item["keys"]):
                result = {
                    "intent": "site_guide",
                    "answer": f"**{item['title']}**\n{item['answer']}",
                    "suggestions": ["Market mood today", "Highest quality stocks", "How accurate is Causal Lab?"],
                    "links": item["links"],
                }
                break

    # 10. Live News/Event FTS5 fallback search
    if result is None:
        hits = search_events_fts(q, limit=4, db_path=db_path)
        if hits:
            lines = [f"**Matching news events for `{q[:40]}`**"]
            links = []
            for h in hits[:4]:
                lines.append(f"- **{h['event_date']}** — {h['title']}")
                if h.get("slug"):
                    links.append({"label": str(h["title"])[:28] + "…", "href": f"/events/{h['slug']}"})
            result = {
                "intent": "news_search",
                "answer": "\n".join(lines),
                "suggestions": ["Radar divergences", "Market mood today", "Tell me about NVDA"],
                "links": links[:3],
            }

    # 11. Friendly general fallback
    if result is None:
        result = {
            "intent": "help",
            "answer": (
                "Here's what I can answer immediately using **live verified data**:\n"
                "- **Any company:** *\"Tell me about NVDA\"*, *\"What are its risks?\"*, *\"Compare NVDA and AMD\"*\n"
                "- **Rankings:** *\"Highest quality stocks\"*, *\"Biggest movers today\"*, *\"Most oversold stocks\"*, *\"Top insider buys\"*\n"
                "- **Markets & shocks:** *\"Market mood today\"*, *\"Oil spike event study\"*, *\"Closest past macro regimes\"*\n"
                "- **Signals & proof:** *\"Radar divergences\"*, *\"How accurate is Causal Lab?\"*, *\"Daily $100 basket\"*\n"
                "- **Site guide:** *\"What is HRP?\"*, *\"How does the screener work?\"*, *\"Where are filings?\"*"
            ),
            "suggestions": ["Market mood today", "Highest quality stocks", "Daily $100 basket", "How accurate is Causal Lab?"],
            "links": [
                {"label": "Labs hub", "href": "/explore"},
                {"label": "Screener", "href": "/screener"},
                {"label": "1-min brief", "href": "/briefing"},
            ],
        }

    polished, mode, fb_reason = _try_layer2_local_llm(q, result["answer"], history=history)
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    return {
        "question": q,
        "intent": result["intent"],
        "facet": result.get("facet", ""),
        "active_ticker": result.get("active_ticker", ""),
        "mode": mode,
        "fallback_reason": fb_reason,
        "latency_ms": elapsed_ms,
        "answer": polished + advice_note,
        "links": result.get("links", []),
        "suggestions": result.get("suggestions", ["Market mood today", "Radar divergences", "How accurate is Causal Lab?"]),
    }
