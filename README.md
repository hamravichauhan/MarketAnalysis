# Causal Lab — Global Causal Market Intelligence & Hypothesis Testing Lab

**Live Demo:** [causal-lab.ravichauhanbhai26.workers.dev](https://causal-lab.ravichauhanbhai26.workers.dev)

An autonomous, **`$0/month`**, zero-external-API research platform that maps world news, macro shocks, and official corporate filings to **150 global public companies across 15 industries and 5 major trading hubs** — and tests every causal thesis **forward in real time with zero lookahead bias**.

> **Analytical Research Disclaimer:** Personal analytical research & hypothesis-testing platform for studying cause-and-effect between world/industry news, macro shifts, official filings, and public companies. **Strictly NOT financial advice, investment guidance, or trading recommendations.**

---

## Why This Exists

Most AI market tools summarize headlines with generic LLM opinions and zero accountability. **Causal Lab** takes a scientific, verifiable approach:
1. **Never hallucinates numbers or dates:** Every AI-synthesized dossier must pass a deterministic **Number & Date Lock** (`verifier.py`) against verified API/filing facts — ungrounded numbers are automatically stripped and logged to `verification_audit`.
2. **Never backtests LLM opinions on old news:** Every hypothesis is locked at `T=0` inside an append-only SQLite ledger protected by a `BEFORE UPDATE` trigger, then forward-graded at `1D`, `5D`, `20D`, and `60D` excess return vs. the local benchmark index — with misses shown as visibly as hits and sealed daily in a **SHA-256 tamper-evident proof chain**.
3. **100% `$0/month` & Zero External LLM APIs:** Runs entirely on FastAPI + SQLite (WAL + FTS5) + self-contained open-weight models (`Qwen2.5-14B/7B`, `BAAI/bge-m3`, `ProsusAI/finbert`, `GLiNER-Large`) deployed across two Hugging Face ZeroGPU Spaces behind a read-only Cloudflare Worker edge proxy.

---

## System Architecture

```text
  [Read-Only Upstream Feeds]       [Zero-Key Official & Market APIs]
  Meridian GEO · ExtrovertNerd     SEC EDGAR (8-K / 10-K / Form 4 / XBRL)
  ~48 Verified Global RSS Feeds    India NSE (Filings / PDFs / PIT / Blocks)
                                   TWSE Monthly Rev · Yahoo v8 (5Y OHLCV)
                                   Frankfurter ECB FX · FRED Macro
                 │                                  │
                 └──────────────┬───────────────────┘
                                ▼
       ┌────────────────────────────────────────────────────┐
       │  Space 1 — Collector & NLP Vault (ZeroGPU / 16vCPU)│
       │  • BGE-M3 + Reranker + FinBERT + GLiNER-Large      │
       │  • 14D Headline Novelty · 20D Z-Score Shocks       │
       │  • Parallel 16-Thread 5Y OHLCV + SEC/NSE Parsers   │
       └────────────────────────┬───────────────────────────┘
                                │ Integrity/Shrink-Guarded Sync
                                ▼
                   [Private HF Dataset Vault]
                                │ Additive Merge (preserves T=0 & LLM)
                                ▼
       ┌────────────────────────────────────────────────────┐
       │  Space 2 — Causal Analyst & Web UI (ZeroGPU)       │
       │  • 1st/2nd-Order Supply-Chain Matcher (150 Stocks) │
       │  • VRAM-Auto Qwen2.5-14B / 7B behind Number Lock   │
       │  • Immutable T=0 Scorecard & SHA-256 Proof Ledger  │
       │  • In-Memory Hybrid Semantic Search + 5Y Analogs   │
       │  • EOD Reverse Backtracking & Source Trust (0-100) │
       └────────────────────────┬───────────────────────────┘
                                │ Read-Only Edge Proxy + Cache
                                ▼
       [Cloudflare Worker: causal-lab.ravichauhanbhai26.workers.dev]
```

---

## Key Features

### 1. Global Coverage (150 Companies · 15 Industries · 5 Trading Hubs)
- **Hubs:** United States (48), India (42), Europe & UK (26), Japan/Taiwan/South Korea (22), China & Hong Kong (12).
- **Structured Exposure Cards:** Every company stores 100%-normalized geographic revenue mix, signed macro sensitivities, upstream suppliers, downstream customers, direct competitors, SEC CIK / NSE symbol, **5-year daily OHLCV**, and **rolling 252-day empirical macro betas**.

### 2. Three-Tier Intelligence & Proof Pipeline
- **Tier A++ (News & Macro):** Deduplication, TF-IDF + multilingual embedding clustering, 0–100 Market Impact scoring, 14-day Headline Novelty, 26 free macro/FX/commodity series, and Daily Market Regime tagging (`^VIX`, `DXY`, `T10Y2Y`, 200D trend).
- **Tier B (Primary Corporate Filings):** US SEC EDGAR (`8-K` Exhibit 99.1 excerpts, `10-K`/`10-Q` XBRL financials & Risk-Factor term diffs, open-market `Form 4` buys/sells + cluster detection), India NSE (announcements, parallel PDF `₹ Cr` order-win extraction, PIT insiders, block deals, earnings calendar), and Taiwan TWSE official monthly revenue.
- **Tier C (Causal Engine & Scientific Governance):**
  - 1st-order & 2nd-order supply-chain matching with multi-layer confluence stacking and 4-step P&L transmission chains.
  - Immutable `T=0` Paper Scorecard, Signal Lab (hit rate, median excess alpha, win/loss payoff ratio, exact binomial `p-value`, earnings-week confounder isolation), and **SHA-256 chained Daily Accuracy Proof Ledger**.
  - End-of-Day Reverse Move Attribution (strict pre-open vs. post-open causality) feeding a transparent `0–100` 5-axis Source Trust Score and manual Sandbox → Active → Archive governance inbox.
  - **5-Year Historical Analog Base Rates** kept strictly separate from the live forward scorecard.

### 3. Calm "Answer-First" Editorial UI & Interactive Playgrounds
- **5-Section Mobile-First Navigation:** `Today` · `Companies` · `Markets` · `Explore` · `Track record` (top bar on desktop, fixed bottom bar on mobile, self-hosted Inter & Newsreader fonts, Light/Dark modes, zero external CDNs).
- **Interactive Explorers (Local ECharts + Pure Inline SVG):**
  - **What-If Macro Shock Simulator** (`/compare?view=simulator`) using 252-day empirical betas
  - **World Market Heat Grid** (`/playground?tab=heatmap`) across 15 industries with `1D / 1W / 1M / 1Y` and `Price / News Mood / Unusual Swing` lenses
  - **Supply-Chain Ripple Explorer** (`/playground?tab=network`) with clickable 2-hop graph & shock presets
  - **Macro ↔ Stock Correlation Playground** (`/playground?tab=correlation`) with live Pearson `r`, beta, and regression scatter
  - **Sector Time Machine** (`/playground?tab=replay`) replaying 1–3 years of weekly sector rotation
  - **Instant Hybrid Semantic Search** (`/` or `Cmd+K`) combining SQLite FTS5 + in-memory semantic vectors

---

## Engineering & Security Guardrails

| Guardrail | Implementation |
|---|---|
| **Test-DB Isolation** | `TESTING=1` / `CAUSAL_TESTING=1` (`assert_test_db_isolated`) hard-blocks any test from touching production `data/causal_lab.db`. |
| **SSRF Protection** | DNS-pinned `safe_http_request` blocks private/loopback/link-local/CGNAT/metadata IPs across every redirect hop with strict byte caps. |
| **Number & Date Lock** | `verifier.check_text_grounded` validates every numeric/date token in LLM outputs against verified API/filing facts before saving. |
| **Immutable Ledger** | SQLite `BEFORE UPDATE` trigger protects `T=0` prices/directions; daily results are chained with SHA-256 hashes. |
| **Web Security** | Strict CSP (`font-src 'self'`, zero Google Fonts CDN), GZip, WAF/honeypot middleware, sliding-window rate limiter, and read-only Cloudflare proxy. |
| **Automated Tests** | **66/66 isolated tests passing** across Tiers A/B/C, migrations, SSRF, Number Lock, HF sync guards, security headers, UI routes, and semantic search. |

---

## Quick Start (Local)

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Run the full isolated test suite (66 tests — never touches production DB)
TESTING=1 .venv/bin/pytest -v

# 3. Run one complete Tier A++ -> Tier B -> Tier C ingestion cycle
.venv/bin/python worker.py --once

# 4. Launch the local web workbench
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8010 --reload
```

Open [http://127.0.0.1:8010](http://127.0.0.1:8010) in your browser.

---

## Related Projects in This Ecosystem
- **[Meridian (`meridian-geo`)](https://github.com/hamravichauhan/meridian-geo)** — Independent geopolitical intelligence & official data briefs with Number & Quote Lock ([Live Demo](https://meridian-geo.ravichauhanbhai26.workers.dev))
- **[ExtrovertNerd (`extrovertnerd-intel`)](https://github.com/hamravichauhan/extrovertnerd-intel)** — Autonomous 13-vertical tech intelligence portal, MCP server & multi-channel publisher ([Live Demo](https://extrovertnerd.ravichauhanbhai26.workers.dev))

---

## License & Intellectual Property

**Copyright © 2026 Ravi Chauhan — All Rights Reserved.**

This repository is **source-available for portfolio, technical, and hackathon review only**. No permission is granted to copy, redistribute, re-host, modify, or commercialize this codebase without prior written permission. All production databases, private datasets, and credentials remain strictly private and excluded from this repository. See [LICENSE](LICENSE) for full terms.

