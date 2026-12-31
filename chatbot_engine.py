"""
Causal Lab — Two-Layer Number-Locked AI Research Assistant (`chatbot_engine.py`).

Layer 1 (Always-On, <25ms, $0/mo, Zero Hallucinations):
  Deterministic SQLite tool-router + complete website guide covering:
    - All 150 companies (price, quality 2x2, 5Y risk, conformal 80%, peers, supply chain, insiders, past calls)
    - 2-company comparisons & multi-stock Portfolio Stress / HRP allocation
    - Market regime, global breadth, 1Y percentiles, CUSUM regime shifts, macro shocks
    - Divergence Radar, FDR-verified Granger + Transfer Entropy, 15-sector RRG
    - 5Y Macro Event-Study, Macro Regime Analogs, Earnings Drift, Daily $100 Sim
    - Track record, Platt+Bayesian Brier calibration, Rank IC, Triple-Barrier, SHA-256 Proof Chain
    - Live FTS5 news & filings search
    - Complete plain-English website guide & glossary with direct clickable links

Layer 2 (Optional Space 2 Local GGUF Polish, Zero External APIs):
  When `CAUSAL_CHAT_LLM=1` and a local GGUF model is configured, polishes Layer 1's
  verified text into smoother conversational prose and passes it strictly through
  `verifier.check_text_grounded()`. Falls back immediately to Layer 1 if unavailable
  or if even a single number/date is ungrounded.

Strictly research-only — NOT financial advice.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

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

# Complete plain-English Website Guide & Glossary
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
        "answer": "On **Accuracy** (`/lab`), we score predictions honestly using: (1) **Spearman Rank IC** (rank correlation between match strength and realized excess alpha), (2) **Brier Score & Brier Skill Score** (strictly proper probability score; `> 0` beats base-rate guessing), (3) **Platt + Bayesian Mechanism Priors** (fixes overconfidence), and (4) **Triple-Barrier Grading** (checks whether `±1.5× ATR` profit target or stop hit first).",
        "links": [{"label": "Open Accuracy lab", "href": "/lab"}],
    },
    {
        "keys": ("cusum", "structural break", "regime shift"),
        "title": "CUSUM Early Regime-Shift Filter",
        "answer": "**CUSUM** (cumulative sum) tracks sustained deviations in daily macro returns and flags regime shifts days or weeks earlier than slow 200-day moving averages. You can view the latest 60-day macro breaks on the **Global markets** page.",
        "links": [{"label": "Open Global markets", "href": "/macro"}],
    },
    {
        "keys": ("conformal", "prediction band", "80% band", "next-day band"),
        "title": "Split Conformal 80% Next-Day Band",
        "answer": "Every company page includes a **Split Conformal 80% band** computed from its volatility-scaled calibration residuals (`|1D return| / ATR-14`) over the last ~259 days. Unlike rigid Gaussian guesses, conformal bands adapt automatically to calm vs. crisis regimes.",
        "links": [{"label": "Browse companies", "href": "/companies"}],
    },
    {
        "keys": ("granger", "transfer entropy", "fdr", "benjamini", "causal highway"),
        "title": "FDR-Verified Supply-Chain Causality",
        "answer": "We test 260 directed supply-chain edges using **linear Granger lag-1 regression** plus **non-linear 3-state Transfer Entropy (bits)**, then apply **Benjamini-Hochberg FDR** (`q < 0.10`) to prune false discoveries caused by multiple testing.",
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
        "answer": "Every locked call is protected by SQLite `BEFORE UPDATE/DELETE` immutability triggers — past predictions are never altered or backtested with hindsight. Each day's snapshot is chained with **SHA-256** on the **Daily proof** page.",
        "links": [
            {"label": "Open Daily proof", "href": "/proof"},
            {"label": "How it works", "href": "/methodology"},
        ],
    },
    {
        "keys": ("watchlist", "star", "export", "import", "dark mode", "theme", "shortcut", "search"),
        "title": "Watchlist, Search & Theme",
        "answer": "Click any **☆** star to save companies in your browser's zero-login **Watchlist** drawer (top right). From there you can click **Stress-test ★** or **Export/Import JSON**. Press **`/`** or **`Cmd+K`** anytime to search companies/topics, and use the top-right button to toggle Light / **True Obsidian** Dark Mode.",
        "links": [{"label": "Browse companies", "href": "/companies"}],
    },
]

_ADVICE_RE = re.compile(r"\b(should i buy|should i sell|what should i invest|buy or sell|is .* a buy|give me a trade|guaranteed return|price target|stock tip|which company will grow|which stock will grow|if i invest)\b", re.I)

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

    # 1. Exact ticker match (e.g., NVDA, TCS.NS, ASML.AS, 005930.KS)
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

    # 2. Company name substring match (common words avoided by >=4 char check)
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
            if len(first) >= 5 and re.search(rf"\b{re.escape(first)}\b", q_low):
                seen_ids.add(co["id"])
                found.append(co)
        if len(found) >= 6:
            return found

    return found


def _collect_numbers_from_text(text: str) -> Tuple[List[float], List[str]]:
    nums: List[float] = []
    for _, val, _ in verifier.extract_numeric_tokens(text):
        nums.append(val)
    dates = verifier.extract_iso_dates(text)
    return nums, dates


def _try_layer2_local_llm(question: str, verified_answer: str) -> Tuple[str, str]:
    """
    Optional Layer 2 conversational AI polish via open-weight local models on Space 2:
      1. Native Hugging Face `Qwen/Qwen2.5-3B-Instruct` (`local_models.answer_chat_with_qwen`)
      2. Optional local `.gguf` fallback (`CAUSAL_GGUF_PATH`) if configured
    Every single number/date in the rewritten output MUST pass `verifier.check_text_grounded()`.
    Falls back seamlessly to Layer 1 on any error, disabled flag, or ungrounded number/date.
    """
    if _cfg.is_testing_mode():
        return verified_answer, "layer1_verified"
    if os.getenv("CAUSAL_CHAT_LLM", "0").strip() != "1":
        return verified_answer, "layer1_verified"
    if not local_models.local_models_enabled():
        return verified_answer, "layer1_verified"

    gt_nums, gt_dates = _collect_numbers_from_text(verified_answer)

    # Path A: Native HF Qwen (already shipped in Space 2 requirements!)
    hf_cand = local_models.answer_chat_with_qwen(question, verified_answer)
    if hf_cand:
        ok, _bad = verifier.check_text_grounded(hf_cand, gt_nums, gt_dates)
        if ok:
            return hf_cand, "layer2_qwen_verified"

    # Path B: Optional local GGUF fallback
    gguf_path = os.getenv("CAUSAL_GGUF_PATH", "").strip()
    if not gguf_path or not os.path.exists(gguf_path):
        return verified_answer, "layer1_verified"

    try:
        from llama_cpp import Llama  # type: ignore

        llm = Llama(model_path=gguf_path, n_ctx=2048, n_threads=4, verbose=False)
        prompt = (
            "You are Causal Lab's calm research assistant. Rewrite the verified facts below into "
            "a concise, friendly answer to the user's question. NEVER add, round, or invent any "
            "number, percentage, or date not present in the verified facts. Do NOT give financial advice.\n\n"
            f"Question: {question}\n\n"
            f"Verified Facts:\n{verified_answer}\n\nAnswer:"
        )
        out = llm(prompt, max_tokens=260, temperature=0.1, stop=["\n\nQuestion:"])
        cand = str(out["choices"][0]["text"] or "").strip()
        if not cand or len(cand) < 20:
            return verified_answer, "layer1_verified"
        ok, _bad = verifier.check_text_grounded(cand, gt_nums, gt_dates)
        if not ok:
            return verified_answer, "layer1_verified"
        return cand, "layer2_qwen_verified"
    except Exception:
        return verified_answer, "layer1_verified"


def _format_company_answer(co: Dict[str, Any], db_path: str = "") -> Dict[str, Any]:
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

    lines = [f"**{nm} (`{tk}`)** — {co['hub'].replace('_', ' / ')} · {co['sector']}"]
    if px:
        lines.append(
            f"- **Latest close ({px['trade_date']}):** {px['close_val']:.2f} · **1D:** {(px['return_1d_pct'] or 0):+.2f}% · **5D:** {(px['return_5d_pct'] or 0):+.2f}% · **vs 200D:** {(px['dist_200d_pct'] or 0):+.1f}%"
        )
    if qs.get("overall_score") is not None:
        lines.append(f"- **Quality score:** **{qs['overall_score']}/100** ({qs['coverage_count']}/{qs['coverage_total']} pillars) · Insiders: {qs['insider_buys']} buys / {qs['insider_sells']} sells.")
    if rk.get("available"):
        r5 = rk["risk_5y"]
        lines.append(
            f"- **5Y risk:** Max drawdown **{rk['dd_5y']['max_dd_pct']}%** · Volatility **{r5['ann_vol_pct']}%** ({rk['vol_regime']}) · Worst 5% avg day **{r5['cvar_95_pct']}%** · Sharpe **{r5['sharpe']}**."
        )
        if rk.get("best_month") and rk.get("worst_month"):
            lines.append(f"- **Seasonality (5Y median):** Best **{rk['best_month']['label']}** ({rk['best_month']['median_pct']:+.1f}%) · Worst **{rk['worst_month']['label']}** ({rk['worst_month']['median_pct']:+.1f}%).")
    if cf.get("next_day_band_pct"):
        lines.append(f"- **Conformal 80% next-day band:** `{cf['next_day_band_pct'][0]:+.2f}%` to `{cf['next_day_band_pct'][1]:+.2f}%` ({cf['conformal_atr_mult']:.2f}× ATR-14).")
    if exp:
        import json as _j
        up = _j.loads(exp["upstream_suppliers_json"] or "[]")[:4]
        dn = _j.loads(exp["downstream_customers_json"] or "[]")[:4]
        if up or dn:
            lines.append(f"- **Supply chain:** Suppliers {', '.join(up) or 'broad'} → Customers {', '.join(dn) or 'broad'}.")
    if dos:
        lines.append(f"- **Top catalyst ({dos['direction']} · {dos['priced_in_status']}):** {dos['headline']}")
    if tr["total_calls"] > 0:
        lines.append(f"- **Past calls on `{tk}`:** {tr['total_calls']} logged ({tr['hits']}/{tr['graded_calls']} right" + (f", {tr['hit_rate_pct']}%" if tr["hit_rate_pct"] is not None else "") + ").")

    return {
        "intent": "company_snapshot",
        "answer": "\n".join(lines),
        "links": [
            {"label": f"Open {tk} page", "href": f"/companies/{tk}"},
            {"label": "Download memo (.md)", "href": f"/api/v8/company/{tk}/tearsheet.md"},
            {"label": "Supply-chain graph", "href": f"/playground?tab=network&t={tk}"},
        ],
    }


def answer_question(question: str, *, db_path: str = "") -> Dict[str, Any]:
    """Main entry point for `/api/chat` and `/ask`."""
    q = " ".join(str(question or "").split()).strip()
    if not q:
        return {
            "question": "",
            "intent": "help",
            "mode": "layer1_verified",
            "answer": "Ask me anything about **any of the 150 tracked companies**, **market breadth & CUSUM shifts**, **Oil/VIX event studies**, **Radar & FDR causal links**, **track record accuracy**, or **how any page on Causal Lab works**.",
            "links": [
                {"label": "1-min brief", "href": "/briefing"},
                {"label": "Labs hub", "href": "/explore"},
                {"label": "Screener", "href": "/screener"},
            ],
            "suggestions": [
                "What's the market mood today?",
                "Tell me about NVDA",
                "Compare NVDA and AMD",
                "How accurate is Causal Lab?",
            ],
        }

    q_low = q.lower()
    companies = _load_company_index(db_path=db_path)
    matched_cos = _extract_companies(q, companies)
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
                lines.append(f"- **HRP suggested weights:** {w_txt} (vs equal-weight {hrp.get('equal_weight_pct')}%)")
            if pf.get("alerts"):
                lines.append(f"- **Alerts:** {'; '.join(pf['alerts'][:2])}")
            result = {
                "intent": "portfolio_check",
                "answer": "\n".join(lines),
                "links": [{"label": "Open full Portfolio lab", "href": f"/portfolio?tickers={','.join(tks)}"}],
            }

    # 2. Compare 2 companies
    elif len(matched_cos) >= 2 and any(k in q_low for k in ("compare", "vs", "versus", "better", "diff")):
        t1, t2 = str(matched_cos[0]["ticker"]), str(matched_cos[1]["ticker"])
        snaps = v8_risk.build_peer_comparison_snapshot(int(matched_cos[0]["id"]), [t2], db_path=db_path)
        lines = [f"**Side-by-side: `{t1}` vs `{t2}`**"]
        for s in snaps:
            lines.append(
                f"- **`{s['ticker']}`**: 5D `{s['ret_5d_pct']}%` · 1Y `{s['ret_1y_pct']}%` · vs 200D `{s['dist_200d_pct']}%` · 1Y Vol `{s['vol_1y_pct']}%` · Quality `{s['quality_score']}/100`"
            )
        result = {
            "intent": "compare_companies",
            "answer": "\n".join(lines),
            "links": [
                {"label": f"Compare {t1} & {t2}", "href": f"/compare?view=companies&t={t1}&t={t2}&days=252"},
                {"label": "Stress-test together", "href": f"/portfolio?tickers={t1},{t2}"},
            ],
        }

    # 3. Single company deep dive
    elif len(matched_cos) >= 1 and not any(k in q_low for k in ("how do i", "where is", "what is hrp", "what is brier")):
        result = _format_company_answer(matched_cos[0], db_path=db_path)

    # 3B. Daily $100 Sim / "which company will grow" / "invest 100$" (MUST check before generic "today" market_pulse!)
    elif any(k in q_low for k in ("daily 100", "daily $100", "$100", "100$", "invest 100", "dummy", "today's pick", "today pick", "top pick", "best pick", "basket", "will grow", "will go up", "which company", "which stock", "what if i invest")):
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
            "links": [
                {"label": "Open Daily $100 Sim", "href": "/daily-sim"},
                {"label": "Open 150-Stock Screener", "href": "/screener"},
                {"label": "Open Radar", "href": "/radar"},
            ],
        }

    # 4. Track record / Accuracy / Calibration / Proof Chain
    elif any(k in q_low for k in ("accura", "track record", "hit rate", "how good", "brier", "rank ic", "proof", "sha", "scorecard", "calibration", "triple barrier")):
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
            "links": [
                {"label": "Accuracy & Calibration", "href": "/lab"},
                {"label": "Daily Proof Ledger", "href": "/proof"},
                {"label": "All Calls Timeline", "href": "/scorecard"},
            ],
        }

    # 6. Radar / Divergences / FDR Causality / RRG
    elif any(k in q_low for k in ("radar", "divergence", "stealth", "exhaustion", "ripple", "fdr", "granger", "transfer entropy", "causal link", "rotation", "rrg", "leading sector", "best industry")):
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
            "links": [{"label": "Open Radar", "href": "/radar"}],
        }

    # 7. Macro Event-Study (Oil, VIX, US10Y, Copper, etc.)
    elif any(k in q_low for k in ("event study", "spike", "crash", "shock", "when oil", "when vix", "analog", "closest past")):
        if "analog" in q_low or "closest" in q_low or "similar" in q_low:
            an = v8_analogs.find_macro_regime_analogs(top_k=5, db_path=db_path)
            lines = [f"**Closest Past Macro Regimes to `{an.get('today_date', '')}`**"]
            for x in (an.get("analogs") or [])[:5]:
                lines.append(f"- **`{x['date']}`** ({x['similarity_pct']}% sim): S&P +20D `{x['fwd_spx_20d']}%` / +60D `{x['fwd_spx_60d']}%` · Nifty +60D `{x['fwd_nifty_60d']}%`")
            result = {
                "intent": "macro_analogs",
                "answer": "\n".join(lines),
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
                "links": [{"label": "Explore Event study", "href": f"/event-study?series={trig}&dir={d_dir}&sigma=2.0"}],
            }

    # 7B. Earnings reaction study / upcoming earnings
    elif "earning" in q_low:
        ea = v8_analogs.build_earnings_reaction_study(db_path=db_path)
        rd = v8_intel.build_divergence_and_ripple_radar(db_path=db_path)
        lines = [f"**Earnings Reaction Study (`N={ea['events_evaluated']}` stored dates)**"]
        lines.append(f"- **Pre-5D median:** `{ea['pre_5d']['median_pct']}%` · **Post-1D median:** `{ea['post_1d']['median_pct']}%` (avg move `{ea['post_1d']['abs_median_pct']}%`) · **Post-5D:** `{ea['post_5d']['median_pct']}%` (`{ea['post_5d']['win_pct']}%` up)")
        if rd.get("upcoming_earnings"):
            lines.append("- **Next upcoming dates:** " + ", ".join(f"`{e['ticker']}` ({e['earnings_date']})" for e in rd["upcoming_earnings"][:5]))
        result = {
            "intent": "earnings_study",
            "answer": "\n".join(lines),
            "links": [
                {"label": "Open Event study", "href": "/event-study"},
                {"label": "Open Radar", "href": "/radar"},
            ],
        }

    # 8. Market Mood / Breadth / CUSUM / VIX
    elif any(k in q_low for k in ("market mood", "regime", "breadth", "cusum", "today", "overview", "macro", "vix", "summary", "how are markets")):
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
            result = {"intent": "news_search", "answer": "\n".join(lines), "links": links[:3]}

    # 11. Friendly general fallback with complete menu
    if result is None:
        result = {
            "intent": "help",
            "answer": (
                "I didn't find an exact match for that phrasing, so here's what I can answer immediately using **live verified data**:\n"
                "- **Any company:** *\"Tell me about NVDA\"*, *\"TCS.NS risk\"*, *\"Compare NVDA and AMD\"*\n"
                "- **Markets & shocks:** *\"Market mood today\"*, *\"Oil spike event study\"*, *\"Closest past macro regimes\"*\n"
                "- **Signals & proof:** *\"Radar divergences\"*, *\"How accurate is Causal Lab?\"*, *\"Daily $100 basket\"*\n"
                "- **Site guide:** *\"What is HRP?\"*, *\"How does the screener work?\"*, *\"Where are filings?\"*"
            ),
            "links": [
                {"label": "Labs hub", "href": "/explore"},
                {"label": "Screener", "href": "/screener"},
                {"label": "1-min brief", "href": "/briefing"},
            ],
        }

    # Optional Layer 2 local GGUF phrasing (strictly Number-Locked, safe fallback to Layer 1)
    polished, mode = _try_layer2_local_llm(q, result["answer"])
    return {
        "question": q,
        "intent": result["intent"],
        "mode": mode,
        "answer": polished + advice_note,
        "links": result.get("links", []),
        "suggestions": [
            "Market mood today",
            "Radar divergences",
            "How accurate is Causal Lab?",
            "Oil spike event study",
        ],
    }
