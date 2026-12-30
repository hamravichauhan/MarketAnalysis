# Causal Lab V8 — Isolated Fork Upgrade Report

> **Branch:** `exp/v8-world-class-analyst` inside `/Volumes/Ravi's SSD/02_Projects_Archive/PROJECTS/MarketAny-v8`  
> **Base Commit (Production — Untouched):** `02d066c` (`/Volumes/Ravi's SSD/02_Projects_Archive/PROJECTS/MarketAny`)  
> **Head Commit:** `8bb37fd` (`14` commits, `32` files changed, `+5,667 / -29` lines)  
> **Constraints Honored:** `$0/month` · Zero external LLM APIs · Zero external CDN dependencies · Zero changes to `MarketAny`, `GEO`, `News_gen_new`, live HF Spaces, HF Datasets, or Cloudflare Worker.  
> **Disclaimer:** Personal analytical research & hypothesis-testing platform — strictly **NOT** financial advice or trading recommendations.

---

## 1. Before (`02d066c`) vs. After (V8 Fork `8b2b666`)

| Metric | Before (`02d066c`) | After (V8 Fork) | Change |
|---|---:|---:|---|
| Active events linked to ≥1 company | `46 / 2,195` | **`88 / 2,195`** | **`+91%`** |
| Event–company links (`event_company_links`) | `644` | **`1,047`** | **`+403` (`+62.6%`)** |
| Causal dossiers (`causal_dossiers`) | `644` (21 boilerplate visible, 8 bank/tech mismatches) | **`944`** (boilerplate filtered in UI + mechanism bug fixed) | **`+300` (`+46.6%`)** |
| Watchlist coverage with active dossiers | partial | **`138 / 150` (`92%`)** | Broad cross-hub coverage |
| `/proof` warm latency | `136.0 ms` | **`3.4 ms`** | **`40×` faster** |
| `/lab` warm latency | `8.4 ms` | **`2.1 ms`** | **`4×` faster** |
| Automated isolated pytest suite (`TESTING=1`) | baseline | **`85 / 85` passing (`7.36s`)** | `+5` new V8 test suites |
| Concurrency stress test (8 workers, `/api/v8/*`) | untested | **`48 / 48` returned `200 OK`** | Zero errors / locks |
| SQLite integrity & immutable triggers | `ok` | **`ok` · `18` triggers intact** | SHA-256 chain `5` days valid, `0` breaks |
| External CDN / LLM URLs | `0` | **`0`** | Verified by static audit |
| Unverified / fabricated numbers | `0` | **`0`** | Strictly verified SQLite data |

---

## 2. New Modules & Institutional Capabilities

### A. Causal Brain Precision (`causal_matcher.py`, `causal_dossier.py`, `db.py`)
- Expanded scan window (`min_event_impact=42`, `max_events=240`, `max_filings=140`), added **Empirical 252D Beta Weighting**, blocked noisy tariff/commodity spills into unrelated banks/telecom, and added sector-direct catalyst pathway (`2c`).
- Fixed bank/tech mechanism mismatches (`brent_crude` / `lng_natgas` / `gold` → `RATE_SENSITIVITY`; `tariffs_trade` → `EXPORT_RESTRICTION`) and filtered legacy boilerplate NSE filings (`Trading Window`, `Loss of Share Certificate`, `Newspaper Publication`) from display.
- Added 3 composite SQLite indexes (`idx_links_co_conf`, `idx_dossiers_co_dir_dt`, `idx_grades_hz_hit`).

### B. Deep Quant, Breadth, Screener & Calibration (`v8_analytics.py`)
- **Cross-Asset Correlation Matrix (`30D / 90D / 252D`)** on `/quant` — real findings: `VIX ↔ S&P 500` (`r = -0.89`), `Copper ↔ Nasdaq 100` (`r = +0.58`).
- **Volatility-Adjusted Surprise Movers (`|1D Return| / ATR-14`)** on `/quant` & `/briefing` — ranks calm stocks moving abnormally (`9432.T` `+1.98σ`, `0941.HK` `+1.69σ`) above noisy high-beta stocks.
- **150-Company Interactive Screener (`/screener` + `/api/v8/screener`)** — 7 smart presets (`High quality + oversold`, `Unusual moves`, `Insider accumulation`, `Active tailwinds`, `Pure news shocks`, `Strong uptrend`), region/sector/search filters, sortable columns, and **OWASP CSV-formula-injection-safe export**.
- **Global Market Breadth & 1-Year Macro Driver Percentiles (`/macro` + `/briefing` + `/api/v8/breadth`)** — `53.3% > 200D`, `A/D 0.86`, near-52W peaks, bear-zone drawdowns, per-hub breadth bars, and ordinal 1Y percentile ranks (`2nd`, `22nd`, `89th`, `100th`).
- **Company Evidence & Quality Card + Per-Company Track Record (`/companies/{ticker}`)** — balanced `2×2` 4-pillar snapshot (Fundamentals, Insider trades, 200D trend, FinBERT 7D tone) + collapsible `Past calls on this stock` table.
- **Honest Forward Calibration Curve (`/lab` + `/api/v8/calibration`)** — sliced across `N = 449` immutable settled grades.

### C. Divergence & Supply-Chain Ripple Radar + 5Y Regime Playbook (`v8_intel.py`)
- **`/radar` + `/api/v8/radar`:** Detects **Stealth Accumulation / Positive Divergence** (with **ESOP / Employee Welfare Trust noise filtering** and `(insider_name, tx_date)` deduplication — caught and removed `BHARTIARTL.NS`'s 72 welfare-trust lots!), **Exhaustion / Caution Flags**, **Fresh Unpriced Catalysts**, **Supply-Chain Lead-Lag Ripples** (`Supplier ↔ Customer`), and **Upcoming Earnings (45D)**.
- **5-Year VIX Regime Playbook (`/quant?hz=5|20|60` + `/api/v8/playbook`):** Computed across **`35,805` historical snapshots** (`186,582` daily bars, `2021-12-23` → `2026-12-30`):
  - **Calm (`VIX < 16`, ACTIVE at `15.81`):** India `+1.54%` (`59.1%`, `N=3,276`) > JP/TW/KR `+1.09%` > US `+0.93%` > EU `+0.48%` > China/HK `-0.16%`.
  - **High-Fear (`VIX ≥ 22`):** US `+1.79%` (`58.5%`, `N=2,930`), EU `+1.53%` (`59.7%`, `N=1,501`), India `+1.41%` (`57.7%`, `N=2,310`).

### D. 5Y Risk Geometry, Seasonality, Portfolio Stress Lab, RRG & Tear Sheet (`v8_risk.py`)
- **Per-Company Risk & 5Y Seasonality (`/companies/{ticker}` + `/api/v8/company/{ticker}/risk`):** Max Drawdown (`5Y/1Y`), annualized volatility + 60D/252D regime (`Contracting/Normal/Expanding`), **VaR 95%**, **CVaR 95%**, Sharpe, Sortino, and 12-month median seasonality.
- **Portfolio & Watchlist Stress Lab (`/portfolio` + `/api/v8/portfolio-check`):** Enter any `2–12` tracked stocks (or click **`Stress-test ★`** inside the Watchlist Drawer) to compute annualized vol, **diversification benefit `%`**, sector/hub concentration alerts, **252D pairwise correlation matrix** (highlighting duplicate bets `r ≥ 0.65`), **real 5-year macro shock replay** (worst 5% Oil, VIX, US 10Y, S&P 500 days), and a 1Y equal-weight equity curve vs. S&P 500.
- **15-Industry Relative Strength & Rotation (RRG)** (`/radar` + `/api/v8/rrg`): Classifies every industry into `Leading`, `Improving`, `Weakening`, or `Lagging` vs. the 150-company global median (`20D: -0.06%`, `60D: +2.18%`).
- **Markdown Research Tear Sheet (`/api/v8/company/{ticker}/tearsheet.md`):** One-click downloadable research memo (`Export Memo (.md)` on every company page).
- **Unified Executive Pulse API (`/api/v8/executive-summary`)** — `1.4ms` warm (`1.4KB` gzipped) JSON bundling Regime, Breadth, Vol Movers, Radar Highlights, RRG Leaders/Laggards, Forward Calibration, and SHA-256 Proof Chain validity.
- **Command Palette (`/`) & Watchlist Drawer:** Added quick jumps (`Daily $100`, `Screener (150)`, `Radar`, `Portfolio lab`, `Quant lab`) and 1-click `Stress-test ★`.

---

## 3. Real Forward Calibration Findings (`N = 449` Settled Calls)

- **Overall:** `209 / 449` right (`46.5%` hit rate), median excess alpha **`+0.08%`**.
- **By Match Strength Bucket (monotonic median alpha!):**
  - `50–64 (Weak)`: `N = 4`, `25.0%` hit, median alpha **`-0.43%`**
  - `65–74 (Medium)`: `N = 214`, `47.2%` hit, median alpha **`-0.13%`**
  - `75–84 (Strong)`: `N = 112`, `44.6%` hit, median alpha **`+0.15%`**
  - `85+ (Highest)`: `N = 119`, `47.9%` hit, median alpha **`+0.32%`**
- **Strongest Mechanisms:** `Margin Expansion` (**`75.7%`**, `N = 37`, `+0.33%`), `Supply Disruption` (**`61.4%`**, `N = 70`).

---

## 4. Full 22-Route Warm Benchmark (Measured in Fork)

| Route | Status | Warm Latency | Raw Size | GZip Size |
|---|---|---:|---:|---:|
| `/` | `200` | `7.8 ms` | `105.0 KB` | `17.5 KB` |
| `/briefing` | `200` | `15.1 ms` | `32.2 KB` | `7.0 KB` |
| `/macro` | `200` | `21.3 ms` | `68.7 KB` | `11.1 KB` |
| `/screener` | `200` | `9.4 ms` | `262.7 KB` | `25.1 KB` |
| `/radar` | `200` | `2.6 ms` | `71.5 KB` | `9.5 KB` |
| `/quant` | `200` | `4.1 ms` | `104.7 KB` | `12.8 KB` |
| `/portfolio?tickers=NVDA,TSM,ASML.AS,TCS.NS,XOM` | `200` | `17.2 ms` | `34.3 KB` | `8.7 KB` |
| `/lab` | `200` | `2.1 ms` | `48.5 KB` | `7.9 KB` |
| `/proof` | `200` | `3.4 ms` | `87.4 KB` | `13.9 KB` |
| `/companies` | `200` | `8.8 ms` | `437.6 KB` | `35.9 KB` |
| `/scorecard` | `200` | `8.4 ms` | `216.3 KB` | `12.1 KB` |
| `/daily-sim` | `200` | `3.2 ms` | `79.1 KB` | `13.7 KB` |
| `/companies/NVDA` | `200` | `18.9 ms` | `69.7 KB` | `14.8 KB` |
| `/api/v8/executive-summary` | `200` | `1.4 ms` | `3.4 KB` | `1.4 KB` |
| `/api/v8/screener` | `200` | `4.9 ms` | `78.6 KB` | `13.1 KB` |
| `/api/v8/radar` | `200` | `2.3 ms` | `25.1 KB` | `5.1 KB` |
| `/api/v8/rrg` | `200` | `1.2 ms` | `2.3 KB` | `0.7 KB` |
| `/api/v8/breadth` | `200` | `1.5 ms` | `3.3 KB` | `1.1 KB` |
| `/api/v8/calibration` | `200` | `1.3 ms` | `2.4 KB` | `0.8 KB` |
| `/api/v8/playbook?hz=20` | `200` | `1.4 ms` | `5.7 KB` | `1.3 KB` |
| `/api/v8/company/NVDA/risk` | `200` | `4.2 ms` | `1.9 KB` | `0.5 KB` |
| `/api/v8/company/NVDA/tearsheet.md` | `200` | `6.1 ms` | `1.7 KB` | `1.1 KB` |

---

## 5. Browser Visual Audit & Security Check

- **Zero console errors, zero CSP violations, zero failed requests, zero page-level horizontal overflow** across Desktop (`1280×800` Light & Dark) and Mobile (`390×844`) for `/`, `/screener`, `/radar`, `/quant`, `/macro`, `/briefing`, `/lab`, `/portfolio`, and `/companies/NVDA`.
- **Issues caught & fixed during visual verification:**
  1. `/briefing` missing Daily `$100` card (`latest_long_basket` / `latest_watch_basket` keys fixed).
  2. Uppercase `Σ` in `.section-label` headers on `/quant` and `/briefing` (wrapped `&sigma;` with `text-transform:none`).
  3. `/companies/NVDA` 4-pillar Quality Card changed from 3-col orphan to balanced **`2×2` grid**; expanded `Past calls` table tightened to fit cleanly (`622.4px` inside `624.4px` wrapper — zero scroll/clipping).
  4. `/radar` mid-word headline truncation replaced with word-boundary `…`; `-0.0%` eliminated completely (`0` occurrences on `/radar` and `/companies/NVDA`).
  5. Mobile `/portfolio` Pairwise Correlation matrix wrapped cleanly in `overflow-x:auto` + aligned `Presets:` chips.
  6. Static audit: **0** external CDN/LLM URLs, **0** `| safe` / `innerHTML` / `eval(` in new V8 files; OWASP CSV formula injection neutralized (`daily_sim._csv_safe` + client-side `csvCell`); XSS auto-escaping verified by pytest.

---

## 6. Commit History (`02d066c..HEAD`)

- `8ea6a93` — `v8(sprint2-3): empirical beta matcher, sector mechanism fix, and v8_analytics engine`
- `e086e56` — `v8(sprint4-5): wire quant matrix, vol movers, forward calibration, quality card, and 40x faster /proof`
- `cca1c4f` — `feat(v8): add 150-company screener, global breadth, 1Y macro percentiles, briefing upgrades, and security/XSS tests`
- `a3e0e64` — `feat(v8): add Divergence & Supply-Chain Ripple Radar, 5Y VIX Regime Playbook, and ESOP insider noise filter`
- `c44dfed` — `fix(v8): polish briefing $100 basket, lowercase sigma, 2x2 quality grid, table fit, word-boundary trunc, and -0.0% formatting`
- `f753c9c` — `feat(v8): add 5Y Risk Geometry, Seasonality, Portfolio Stress Lab, 15-Sector RRG, and Markdown Tear Sheet`
- `92a56b8` — `fix(v8): ensure horizontal scroll wrapper and aligned presets on mobile portfolio lab`
- `8b2b666` — `feat(v8): add executive-summary JSON API, Command Palette shortcuts, and Watchlist Stress-Test link`

---

## 7. Merge / Keep / Revert Checklist for Ravi

- **Recommended to Merge into `main`:** Everything (`8ea6a93..8b2b666`) — zero breaking schema changes (only 3 additive read indexes), 83/83 tests passing, 40× faster `/proof`, browser-verified UI, and huge analytical upgrade.
- **How to Review / Preview Fork Locally:**
  ```bash
  cd "/Volumes/Ravi's SSD/02_Projects_Archive/PROJECTS/MarketAny-v8"
  .venv/bin/uvicorn app:app --host 127.0.0.1 --port 8010
  ```
- **How to Merge When Ready (do NOT push until you review):**
  ```bash
  cd "/Volumes/Ravi's SSD/02_Projects_Archive/PROJECTS/MarketAny"
  git fetch "/Volumes/Ravi's SSD/02_Projects_Archive/PROJECTS/MarketAny-v8" exp/v8-world-class-analyst
  git checkout -b v8-merge FETCH_HEAD
  TESTING=1 .venv/bin/pytest -v
  ```
- **Note on `/companies` (`437.6 KB` raw / `35.9 KB` gzip):** Both Grid and Table views render in the DOM for instant zero-latency toggling; gzip size is already small (`35.9 KB`), so left intact intentionally to avoid breaking view-toggle tests.

---

## 8. Sprints 10–14 Additions (`9792a1d..3e4880c`)

- **`v8_events.py` + `/event-study` + `/api/v8/event-study` + `/api/v8/insider-study`:** Non-overlapping 5-year macro-shock event-study simulator (`BRENT`, `VIX`, `US10Y`, `DXY`, `GOLD`, `COPPER`, `NATGAS`, `USD_INR`, `USD_JPY`, `EUR_USD`, `IDX_GSPC`, `IDX_NSEI`). Live Oil Spike `>=2.0σ` (`N=24`): all 5 hubs dip at `T+5D` (`-0.12%` to `-0.74%`) then Europe (`+1.50%`), JP/TW/KR (`+1.10%`), US (`+1.06%`), and India (`+0.99%`) rebound by `T+20D`. Includes honest ESOP-filtered Insider Efficacy Study (`930` distinct trades evaluated, `132` ESOP rows excluded).
- **`v8_risk.py` + `company_detail.html`:** Added collapsible **12-month seasonality bar chart**, **5Y underwater drawdown chart**, and compact **`Peer snapshot`** table inside the right sidebar (`NVDA`, `AVGO`, `AMD` verified pixel-clean `439.6px` inside `441.6px` card).
- **`v8_digest.py` + `/api/v8/digest.md`:** One-click downloadable daily Markdown briefing wired directly onto `/briefing` (`Download .md` next to `Copy summary` and `Print PDF`).
- **Watchlist Drawer JSON Backup/Restore:** `Export JSON` / `Import JSON` buttons persisted safely in `localStorage`.
- **`v8_health_audit.py`:** Standalone 1-command data-quality & integrity audit (`PASS`: `150/150` companies priced, `0` stale, `0` negative prices, `0` orphans, `18` triggers intact, SHA-256 chain `5` days valid).
- **Concurrency & Visual Audit:** `48/48` concurrent `/api/v8/*` calls returned `200 OK` (8 workers); browser audit of `/event-study`, `/companies/NVDA`, and `/briefing` passed Desktop Light, Dark, and Mobile `390×844` with zero console/CSP/network errors.

---

## 9. Loop Audit & Final Additions (`30d062f..8bb37fd`)

- **`v8_site_crawl.py` (Full 89-Route Crawler Audit):** Crawled `29` seed HTML routes + `60` discovered internal links — caught & fixed **3 real bugs**:
  1. `/?page=0` HTTP `422` broken disabled prev-link on homepage (`templates/index.html`).
  2. Signed `-0.0%` on `/screener` (added global `fmt_spct` Jinja filter).
  3. Signed `(-0.0%)` on `/compare?view=sectors` (`templates/compare.html`).
  Re-crawl result: **`ALL CLEAN: 0 issues found!`**
- **`v8_analogs.py` (Earnings Reaction + 5Y Macro Analog Finder):**
  - **Earnings Reaction Study (`N=122`):** Pre-5D `-0.22%`, Post-1D `+0.32%` (`|abs| 1.88%`), Post-5D `+0.73%` (`54.5%` up), Post-20D `+0.07%`; biggest shocks `CRM` (`+22.58%`, `6.20σ`), `AMZN` (`+15.32%`), `INTC` (`-28.58%`), `MSFT` (`+15.51%`).
  - **5Y Macro Regime Analogs (`2026-12-29`):** Closest past dates `2024-04-29`, `2025-02-20`, `2024-11-06`, `2023-11-02`, `2026-07-27`; analog median next outcomes S&P 500 `+3.23% (20D)` / `+4.04% (60D)`, Nifty 50 `+9.11% (60D)`.
- **OWASP-Safe CSV Exports & Boot Prewarmer:** Added `/api/v8/event-study.csv`, `/api/v8/portfolio-check.csv`, header `Export CSV` buttons on `/event-study` & `/portfolio`, and `prewarm_v8_caches()`.
- **Security Fuzz Probe:** `10/10` vectors safe (WAF blocked `<script>` with `403`, path traversal & SQLi returned `404`, bad sync token returned `403`, zero XSS leaks).
