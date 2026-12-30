"""
Causal Lab V8 — Printable Daily Executive Research Digest (`v8_digest.py`).

Generates a crisp, Number-Locked 1-page Markdown briefing combining:
  - Active Market Regime & Global Breadth
  - Top 5 Volatility-Adjusted Surprise Movers
  - Stealth Accumulation / Positive Divergences & Exhaustion Flags
  - Supply-Chain Lead-Lag Ripples
  - 15-Industry Rotation Leaders & Laggards (RRG)
  - SHA-256 Daily Proof Chain integrity status
"""

from __future__ import annotations

from db import utc_now_iso
from connectors.macro_feeds import get_latest_market_regime
from proof_ledger import verify_proof_chain
import v8_analytics
import v8_intel
import v8_risk


def build_daily_digest_markdown(*, db_path: str = "") -> str:
    reg = get_latest_market_regime(db_path=db_path) or {}
    br = v8_analytics.build_global_market_breadth(db_path=db_path)
    vm = v8_analytics.build_volatility_adjusted_movers(limit=5, db_path=db_path)
    rd = v8_intel.build_divergence_and_ripple_radar(db_path=db_path)
    rrg = v8_risk.build_relative_strength_matrix(db_path=db_path)
    cal = v8_analytics.build_forward_calibration_report(db_path=db_path)
    proof = verify_proof_chain(db_path=db_path)

    lines = [
        f"# Causal Lab V8 — Daily Research Digest ({rd.get('as_of_date', utc_now_iso()[:10])})",
        "",
        "> Personal analytical research digest — strictly **NOT** financial advice.",
        f"> Generated deterministically from verified SQLite data · Proof Chain: **{'VALID' if proof.get('valid') else 'CHECK'}** ({proof.get('days_verified', 0)} days).",
        "",
        "## 1. Market Regime & Global Breadth",
        f"- **Regime:** {reg.get('risk_regime', 'UNKNOWN')} / {reg.get('vol_regime', 'UNKNOWN')} · **VIX:** {reg.get('vix_close', '—')} · **DXY:** {reg.get('dxy_close', '—')}",
        f"- **Global Breadth ({br.get('total_companies', 0)} stocks):** **{br.get('pct_above_200d', '—')}%** above 200D avg · **{br.get('advancers', 0)} up / {br.get('decliners', 0)} down** (A/D {br.get('ad_ratio', '—')})",
        f"- **Extremes:** {br.get('near_52w_high_count', 0)} near 52W peak · {br.get('bear_20pct_off_high_count', 0)} down ≥20% from peak",
        "",
        "## 2. Top Unusual Moves (σ vs. ATR-14)",
    ]
    for m in (vm.get("movers") or [])[:5]:
        lines.append(f"- **{m['ticker']}** ({m['hub']}): **{m['return_1d_pct']:+.2f}%** (`{m['surprise_sigma']:+.2f}σ`, ATR {m['atr_14_pct']:.2f}%)")

    lines += ["", "## 3. Divergence & Supply-Chain Radar"]
    if rd.get("positive_divergence"):
        lines.append("**Stealth Accumulation / Positive Divergence:**")
        for x in rd["positive_divergence"][:4]:
            lines.append(f"- **{x['ticker']}** ({x['hub']}): {', '.join(x['reasons'])}")
    if rd.get("exhaustion"):
        lines.append("**Exhaustion / Caution Flags:**")
        for x in rd["exhaustion"][:4]:
            lines.append(f"- **{x['ticker']}** ({x['hub']}): {', '.join(x['reasons'])}")
    if rd.get("supply_ripples"):
        lines.append("**Supply-Chain Lead-Lag Ripples:**")
        for rp in rd["supply_ripples"][:4]:
            lines.append(f"- **{rp['leader_ticker']}** (`{rp['leader_sigma']:+.2f}σ`) → {rp['relation']} **{rp['peer_ticker']}** (`{rp['peer_sigma']:+.2f}σ`, gap `{rp['divergence_gap']:.2f}σ`)")

    lines += ["", "## 4. Industry Rotation (vs. Global Median)"]
    if rrg.get("sectors"):
        leaders = ", ".join(f"**{s['sector']}** ({s['excess_20d_pct']:+.2f}%)" for s in rrg["sectors"][:3])
        laggards = ", ".join(f"**{s['sector']}** ({s['excess_20d_pct']:+.2f}%)" for s in rrg["sectors"][-3:])
        lines.append(f"- **Leading (20D excess):** {leaders}")
        lines.append(f"- **Lagging (20D excess):** {laggards}")

    ov = cal.get("overall") or {}
    lines += [
        "",
        "## 5. Immutable Forward Track Record",
        f"- **Settled Calls:** {ov.get('n', 0)} · **Hit Rate:** {ov.get('hit_rate_pct', '—')}% · **Median Alpha:** {ov.get('median_alpha_pct', '—')}%",
        "",
    ]
    return "\n".join(lines)
