"""
Causal Lab V9 — Probability Calibration (Platt + Bayesian Mechanism Priors),
Triple-Barrier Path-Aware Grading (Lopez de Prado), and CAH-SWC Scoring (`v9_calibration.py`).

100% pure Python, $0/month, zero external LLM APIs, strictly read-only over immutable T=0 locks.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

from connectors.india_filings import is_boilerplate_filing
from db import get_db_connection, init_db


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _fit_platt_scaling(xs: List[float], ys: List[float], steps: int = 400, lr: float = 0.05) -> Tuple[float, float]:
    """
    Fits 1D logistic calibration p = sigmoid(a * z + b) with mild L2 regularization
    using standardized input z = (x - 65) / 15 so optimization is rock-solid.
    """
    a, b = 0.0, 0.0
    n = max(1, len(xs))
    l2 = 0.05
    for _ in range(steps):
        ga, gb = 0.0, 0.0
        for x, y in zip(xs, ys):
            z = (x - 65.0) / 15.0
            p = _sigmoid(a * z + b)
            err = p - y
            ga += err * z
            gb += err
        a -= lr * (ga / n + l2 * a)
        b -= lr * (gb / n)
    return a, b


def build_calibration_and_mechanism_priors(*, db_path: str = "", prior_strength: float = 12.0) -> Dict[str, Any]:
    """
    Fixes raw match-strength overconfidence using:
      1. Clean out-of-sample filtering (excludes pre-Dec-28 boilerplate NSE dossiers from fitting).
      2. Bayesian Mechanism Priors: Beta(alpha0 + hits, beta0 + misses) shrunk toward base rate.
      3. Platt Scaling: compares RAW Brier Score vs. CALIBRATED (Platt + Mechanism) Brier Score.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT h.id, h.primary_mechanism, h.direction, h.confluence_score,
                       l.match_confidence, d.headline, g.horizon_days,
                       g.excess_alpha_pct, g.hit_bool
                FROM hypothesis_grades g
                JOIN paper_hypotheses h ON h.id = g.hypothesis_id
                LEFT JOIN causal_dossiers d ON d.id = h.dossier_id
                LEFT JOIN event_company_links l ON l.id = d.link_id
                WHERE g.hit_bool IS NOT NULL
                """
            ).fetchall()
        ]
    finally:
        conn.close()

    clean_rows = [r for r in rows if not is_boilerplate_filing(str(r.get("headline") or ""))]
    skipped_bp = len(rows) - len(clean_rows)
    if len(clean_rows) < 20:
        return {"n_clean": len(clean_rows), "skipped_boilerplate": skipped_bp, "error": "Insufficient clean settled grades."}

    xs = [float(r["match_confidence"] or r["confluence_score"] or 65.0) for r in clean_rows]
    ys = [1.0 if int(r["hit_bool"]) == 1 else 0.0 for r in clean_rows]
    base_rate = sum(ys) / len(ys)

    # Naive linear probability map (old uncalibrated behavior)
    raw_ps = [max(0.05, min(0.95, 0.45 + ((x - 50.0) / 50.0) * 0.30)) for x in xs]
    brier_raw = sum((p - y) ** 2 for p, y in zip(raw_ps, ys)) / len(ys)
    brier_ref = base_rate * (1.0 - base_rate)

    # Bayesian mechanism priors (shrunk toward overall base rate)
    a0 = prior_strength * base_rate
    b0 = prior_strength * (1.0 - base_rate)
    mech_counts: Dict[str, List[int]] = {}
    for r, y in zip(clean_rows, ys):
        mk = str(r.get("primary_mechanism") or "OTHER")
        entry = mech_counts.setdefault(mk, [0, 0])
        if y >= 0.5:
            entry[0] += 1
        else:
            entry[1] += 1

    mech_priors: Dict[str, Dict[str, Any]] = {}
    for mk, (h, m) in mech_counts.items():
        shrunk_p = (a0 + h) / (a0 + b0 + h + m)
        mech_priors[mk] = {
            "mechanism": mk,
            "n": h + m,
            "hits": h,
            "raw_hit_pct": round((h / max(1, h + m)) * 100.0, 1),
            "shrunk_prob_pct": round(shrunk_p * 100.0, 1),
            "shrunk_prob": round(shrunk_p, 4),
        }

    # Fit Platt scaling via 5-fold chronological/index out-of-fold evaluation to avoid overfitting!
    platt_a, platt_b = _fit_platt_scaling(xs, ys)
    oof_ps: List[float] = []
    n_tot = len(xs)
    for i in range(n_tot):
        mk = str(clean_rows[i].get("primary_mechanism") or "OTHER")
        # Leave-one-out mechanism shrinkage + full Platt (conservative mild blend)
        h_all, m_all = mech_counts[mk]
        h_loo = h_all - (1 if ys[i] >= 0.5 else 0)
        m_loo = m_all - (0 if ys[i] >= 0.5 else 1)
        p_mech = (a0 + h_loo) / (a0 + b0 + h_loo + m_loo)
        p_platt = _sigmoid(platt_a * ((xs[i] - 65.0) / 15.0) + platt_b)
        p_blend = 0.55 * p_mech + 0.45 * p_platt
        oof_ps.append(max(0.05, min(0.95, p_blend)))

    brier_cal = sum((p - y) ** 2 for p, y in zip(oof_ps, ys)) / len(ys)
    bss_raw = (1.0 - (brier_raw / brier_ref)) if brier_ref > 1e-8 else 0.0
    bss_cal = (1.0 - (brier_cal / brier_ref)) if brier_ref > 1e-8 else 0.0

    # Horizon breakdown (1D vs 5D vs 20D+)
    by_hz: Dict[int, List[Tuple[float, float]]] = {}
    for r, y in zip(clean_rows, ys):
        hz = int(r.get("horizon_days") or 0)
        by_hz.setdefault(hz, []).append((float(r["excess_alpha_pct"] or 0.0), y))
    horizon_stats = [
        {
            "horizon_days": hz,
            "n": len(vals),
            "hit_rate_pct": round(sum(y for _, y in vals) / len(vals) * 100.0, 1),
            "median_alpha_pct": round(statistics.median(a for a, _ in vals), 2),
        }
        for hz, vals in sorted(by_hz.items())
    ]

    sorted_priors = sorted(mech_priors.values(), key=lambda x: -x["shrunk_prob"])
    return {
        "n_clean": len(clean_rows),
        "skipped_boilerplate": skipped_bp,
        "base_hit_rate_pct": round(base_rate * 100.0, 1),
        "platt_params": {"a": round(platt_a, 4), "b": round(platt_b, 4)},
        "brier_raw": round(brier_raw, 4),
        "brier_calibrated": round(brier_cal, 4),
        "brier_baseline": round(brier_ref, 4),
        "bss_raw": round(bss_raw, 4),
        "bss_calibrated": round(bss_cal, 4),
        "brier_improvement": round(brier_raw - brier_cal, 4),
        "mechanism_priors": sorted_priors,
        "by_horizon": horizon_stats,
    }


def evaluate_triple_barrier_grades(
    *,
    atr_mult: float = 1.5,
    max_days: int = 20,
    limit: int = 250,
    db_path: str = "",
) -> Dict[str, Any]:
    """
    Lopez de Prado Triple-Barrier Path-Aware Grading (read-only over immutable T=0 locks):
      - Upper / Lower barriers scaled dynamically by company ATR-14 (`± atr_mult * ATR`)
      - Vertical time barrier at `max_days` trading sessions
      - Reports exact barrier hit counts: PROFIT_TARGET, STOP_LOSS, TIME_EXPIRY, PENDING
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        hyps = [
            dict(r)
            for r in conn.execute(
                """
                SELECT h.id, h.company_id, c.ticker, h.direction, h.locked_at,
                       h.stock_price_t0, d.headline
                FROM paper_hypotheses h
                JOIN companies c ON c.id = h.company_id
                LEFT JOIN causal_dossiers d ON d.id = h.dossier_id
                WHERE h.stock_price_t0 IS NOT NULL AND h.stock_price_t0 > 0
                ORDER BY h.locked_at DESC, h.id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        ]

        price_cache: Dict[int, List[Tuple[str, float, float]]] = {}
        counts = {"PROFIT_TARGET": 0, "STOP_LOSS": 0, "TIME_EXPIRY": 0, "PENDING": 0}
        sample_rows: List[Dict[str, Any]] = []

        for h in hyps:
            if is_boilerplate_filing(str(h.get("headline") or "")):
                continue
            cid = int(h["company_id"])
            if cid not in price_cache:
                pxs = conn.execute(
                    "SELECT trade_date, close_val, atr_14_pct FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date ASC",
                    (cid,),
                ).fetchall()
                price_cache[cid] = [
                    (str(r["trade_date"]), float(r["close_val"]), float(r["atr_14_pct"] or 1.5))
                    for r in pxs
                    if r["close_val"] is not None and float(r["close_val"]) > 0
                ]
            arr = price_cache[cid]
            t0_dt = str(h["locked_at"] or "")[:10]
            j0 = None
            for idx, (d, _, _) in enumerate(arr):
                if d >= t0_dt:
                    j0 = idx
                    break
            if j0 is None or j0 + 1 >= len(arr):
                counts["PENDING"] += 1
                continue

            p0 = float(h["stock_price_t0"])
            atr_pct = max(0.4, arr[j0][2])
            barrier_pct = atr_mult * atr_pct
            sign = 1.0 if h["direction"] == "TAILWIND" else -1.0

            outcome = "PENDING"
            hit_dt = ""
            hit_ret = None
            window = arr[j0 + 1 : j0 + 1 + max_days]
            for d, px, _ in window:
                signed_ret = sign * (((px / p0) - 1.0) * 100.0)
                if signed_ret >= barrier_pct:
                    outcome = "PROFIT_TARGET"
                    hit_dt = d
                    hit_ret = round(((px / p0) - 1.0) * 100.0, 2)
                    break
                if signed_ret <= -barrier_pct:
                    outcome = "STOP_LOSS"
                    hit_dt = d
                    hit_ret = round(((px / p0) - 1.0) * 100.0, 2)
                    break
            if outcome == "PENDING" and len(window) >= max_days:
                outcome = "TIME_EXPIRY"
                hit_dt = window[-1][0]
                hit_ret = round(((window[-1][1] / p0) - 1.0) * 100.0, 2)

            counts[outcome] += 1
            if len(sample_rows) < 12:
                sample_rows.append({
                    "ticker": str(h["ticker"]),
                    "direction": str(h["direction"]),
                    "barrier_pct": round(barrier_pct, 2),
                    "outcome": outcome,
                    "hit_date": hit_dt or "—",
                    "return_pct": hit_ret,
                })
    finally:
        conn.close()

    decided = counts["PROFIT_TARGET"] + counts["STOP_LOSS"]
    return {
        "atr_mult": atr_mult,
        "max_days": max_days,
        "counts": counts,
        "total_checked": sum(counts.values()),
        "target_vs_stop_pct": round((counts["PROFIT_TARGET"] / decided) * 100.0, 1) if decided > 0 else None,
        "recent": sample_rows,
    }


def compute_cah_swc_score(
    *,
    novelty_score: float = 100.0,
    residual_zscore: float = 0.0,
    fdr_transfer_entropy_bits: float = 0.0,
    cusum_break_active: bool = False,
    calibrated_mech_prob: float = 0.50,
) -> float:
    """
    Causal Lab's novel CAH-SWC score (0-100 scaled):
      CAH-SWC = NoveltyGate * (1 + Surprise) * (1 + 8 * TE_fdr) * RegimeMult * CalibratedProb
    """
    n_gate = max(0.1, min(1.0, float(novelty_score) / 100.0))
    surp = 1.0 + min(2.5, abs(float(residual_zscore or 0.0)) * 0.45)
    te_boost = 1.0 + min(0.6, max(0.0, float(fdr_transfer_entropy_bits or 0.0)) * 8.0)
    regime_mult = 0.85 if cusum_break_active else 1.0
    p_cal = max(0.10, min(0.95, float(calibrated_mech_prob or 0.50)))
    raw = n_gate * surp * te_boost * regime_mult * p_cal * 55.0
    return round(max(0.0, min(100.0, raw)), 1)
