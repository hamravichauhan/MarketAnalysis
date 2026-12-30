# Causal Lab V9 — Deep Quantitative Research Blueprint

> **Status:** Live pure-Python math prototype verified in [`v8_research_engine.py`](v8_research_engine.py) against the real 5-year SQLite database (`186,582` daily bars, `260` directed supply-chain edges, `449` immutable forward grades).  
> **Cost:** `$0/month` · Zero external LLM APIs · Zero paid data feeds · Strictly research, **NOT** financial advice.

---

## 1. Executive Summary: What Our Real Data Just Taught Us

Most retail AI market tools stop at *"sentiment + summary + moving average."* We researched **7 institutional quantitative techniques** used by systematic funds (Two Sigma, AQR, Bridgewater, López de Prado) and **prototyped them live** on Causal Lab's real SQLite database. The results immediately exposed **both our biggest hidden edge and our biggest hidden flaw**:

1. **Huge Verified Edge Found (`51` FDR-Certified Supply-Chain Highways):**  
   Testing `260` directed supply-chain edges with **Granger lead-lag regression + non-linear 3-state Transfer Entropy + Benjamini-Hochberg FDR** pruned `10` false discoveries and certified **`51` real causal links (`q < 0.10`)**:
   - **`AAPL → 6758.T (Sony)`**: `β = +0.4227`, **`t = +12.63`**, **`q = 0.0000`**, **`TE = 0.0505 bits`**
   - **`NVDA → 000660.KS (SK Hynix)`**: `β = +0.3061`, **`t = +9.93`**, **`q = 0.0000`**, **`TE = 0.0412 bits`**
   - **`NVDA → 2317.TW (Foxconn)`**: `β = +0.1669`, **`t = +9.46`**, **`q = 0.0000`**, **`TE = 0.0443 bits`**
   - **`AAPL → 2317.TW (Foxconn)`**: `β = +0.2798`, **`t = +8.04`**, **`q = 0.0000`**, **`TE = 0.0233 bits`**
   - **`MSFT → TCS.NS (TCS)`**: `β = +0.1745`, **`t = +7.47`**, **`q = 0.0000`**, **`TE = 0.0231 bits`**

2. **Huge Honest Flaw Caught (Overconfidence on Short Horizons):**  
   Evaluating our first `N = 449` immutable settled calls with **proper scoring rules**:
   - **`Brier Score = 0.2731`** vs. naive base-rate **`0.2488`** → **`Brier Skill Score = -0.0977`** (`OVERCONFIDENT_NEEDS_SHRINKAGE`).
   - **Spearman `Rank IC`:** `-0.0424` (match strength), `-0.0478` (confluence).
   - **Why:** Raw `50–100` match-strength scores were mapped too aggressively, and short-horizon (`1–5D`) results were polluted by pre-Dec-28 boilerplate NSE filings (`Regulatory Hit` at `23.3%` vs. `Margin Expansion` at **`75.7%`**).

---

## 2. The 7 Institutional Techniques Researched & Live-Benchmarked

| # | Technique | Institutional Source | Formula / Core Idea | Live Prototype Result (Real DB) |
|---|---|---|---|---|
| 1 | **Granger Lead-Lag + 3-State Transfer Entropy (TE)** | Schreiber (2000), econophysics supply-chain networks | OLS `y_t ~ y_{t-1} + x_{t-1}` + non-linear bits `TE(X_{t-1} → Y_t | Y_{t-1})` | **`51 / 260`** edges survive `q < 0.10`; `AAPL → Sony` `t = +12.63`, `TE = 0.0505b` |
| 2 | **Benjamini-Hochberg FDR (`q`-value)** | Harvey, Liu & Zhu (2016) *Factor Zoo*; BH (1995) | Controls False Discovery Rate when testing hundreds of factors/edges | Pruned **`10` false-positive edges** (`61` raw `p<0.05` → `51` FDR-verified) |
| 3 | **Spearman Rank IC & Fundamental Law** | Grinold & Kahn (*Active Portfolio Management*) | `IR = TC × IC × √Breadth`; rank correlation robust to fat tails | `Rank IC = -0.0424` (`N=449` early window) — exposes need for calibration |
| 4 | **Brier Score + Murphy Decomposition** | Brier (1950), strictly proper scoring rules | `BS = mean((p − y)²) = Calibration − Resolution + Uncertainty` | `BS = 0.2731` vs `0.2488` baseline (`BSS = -0.0977`) — flags overconfidence |
| 5 | **Triple-Barrier & Meta-Labeling** | López de Prado (*AFML*, 2018) | Path-dependent `+k·ATR / −k·ATR / time` barriers + secondary P(success) filter | Ready for V9A upgrade of `scorecard.py` & `daily_sim.py` |
| 6 | **Symmetric CUSUM Structural Break Filter** | López de Prado (*AFML*); Inclan-Tiao | Accumulates deviations `S+/S-` to catch regime shifts *before* 200D MA | **`23` macro breaks (60D)**: NatGas `DOWN 3.4σ`, USD/CNY `DOWN 4.02σ`, DXY `UP 3.46σ` |
| 7 | **Split Conformal Prediction + HRP** | Vovk/ACI conformal; López de Prado (2016) HRP | Volatility-scaled finite-sample `80%/90%` bands + matrix-inversion-free risk parity | `NVDA` 80% band `±4.02%`; HRP shifts `['NVDA','TSM','ASML.AS','TCS.NS','XOM']` to **`39.8% XOM, 32.3% TCS, 5.2% NVDA`** |

---

## 3. Novel Framework Invented for Causal Lab: **`CAH-SWC`**

Standard sentiment scores fail because they treat *every* headline as equally novel, equally unpriced, and equally persistent. **`CAH-SWC` (*Causal Attribution Half-Life & Surprise-Weighted Conviction*)** is designed specifically for **news → supply-chain → stock** intelligence:

$$\text{CAH-SWC}_{i,t} = \underbrace{N_{i,t}}_{\text{Novelty Gate}} \times \underbrace{S_{i,t}}_{\text{Residual Surprise}} \times \underbrace{\left(1 + \lambda \cdot \text{TE}^{\text{FDR}}_{A \to B}\right)}_{\text{Verified Edge Flow}} \times \underbrace{R_t}_{\text{CUSUM Regime Mult}} \times \underbrace{\hat{p}^{\text{Brier}}_{m}}_{\text{Calibrated Mechanism Prior}}$$

Where:
1. **Novelty Gate ($N_{i,t} \in [0, 1]$):** $1 - \max(\text{cosine\_sim}_{14d})$ — crushes recycled follow-up articles automatically.
2. **Residual Surprise ($S_{i,t}$):** $|\epsilon_{i,t}| / \sigma_{\epsilon}$ from our multi-factor model (isolates *pure company-specific shock* after removing local index, oil, 10Y yield, FX, and copper).
3. **FDR-Verified Edge Transfer Entropy ($\text{TE}^{\text{FDR}}_{A \to B}$):** Uses **0** for unverified edges (`q ≥ 0.10`), boosting ONLY edges like `AAPL → Sony` or `NVDA → SK Hynix` that statistically transmit real information.
4. **CUSUM Regime Multiplier ($R_t$):** Scales conviction and widens conformal prediction intervals immediately when CUSUM detects a macro break (`NatGas`, `DXY`, `VIX`).
5. **Brier-Calibrated Mechanism Prior ($\hat{p}^{\text{Brier}}_m$):** Bayesian-shrunk out-of-sample win probability per mechanism (`Margin Expansion` `75.7%` weighted higher than noisy mechanisms) updated strictly forward as `hypothesis_grades` grows — eliminating the `-0.0977` overconfidence we just caught!

---

## 4. Prioritized V9 Build Roadmap (100% `$0/mo`, Zero External APIs)

1. **V9A — Calibrate First (Biggest Immediate Gain):**
   - Replace naive linear strength→probability mapping with **Platt / Isotonic calibration** + **Brier Skill Score** tracking inside `/lab`.
   - Separate **short-horizon (`1–5D`)** vs. **medium-horizon (`20–60D`)** `Rank IC` so we discover *which* time horizon news actually works on.
   - Add **Triple-Barrier grading** alongside fixed `T+1/5/20/60D` grading in `scorecard.py` (append-only, zero mutation of historical `T=0` locks!).
2. **V9B — Wire Live `v8_research_engine.py` into UI:**
   - Replace hand-coded confidence weights on supply-chain ripples (`/radar`) with **`FDR q < 0.10` badges & Transfer Entropy (bits)**.
   - Add **HRP Suggested Weights** column right beside Equal-Weight inside **`/portfolio`**.
   - Replace heuristic `Daily $100 Sim` bands with **Split Conformal `80%` volatility-scaled intervals**.
   - Surface **CUSUM Macro Regime Breaks** as an early-warning strip on `/macro` and `/briefing`.
3. **V9C — Longer Horizon + Data Growth:**
   - Every week of continuous live collection strengthens `N` in our forward calibration curve (`449 → 2,000+`), shrinking estimation error as $\propto 1/\sqrt{N}$!
   - Add **Ledoit-Wolf constant-correlation shrinkage** ahead of HRP clustering so correlation matrices stay rock-solid across cross-timezone holiday gaps.
   - Add **Variable-Lag DTW / Cross-Timezone Transfer Entropy** (`t−1`, `t−2`, `t−3`) for slower macro commodities (`Brent`, `Copper`, `US10Y`) hitting downstream industries (`Airlines`, `Chemicals`, `Auto`).

---

## 5. How to Re-Run the Live Prototype Anytime

```bash
cd "/Volumes/Ravi's SSD/02_Projects_Archive/PROJECTS/MarketAny-v8"
.venv/bin/python v8_research_engine.py
```
