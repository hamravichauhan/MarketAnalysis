"""
Causal Lab V8 Institutional Intelligence Engines (`v8_intel.py`).

100% deterministic, zero-LLM, strictly derived from verified SQLite data:
  1. Divergence & Supply-Chain Ripple Radar (`/radar`, `/api/v8/radar`)
     - Stealth Accumulation / Positive Divergence
     - Exhaustion / Caution Warnings
     - Fresh Unpriced Catalysts
     - Supply-Chain Lead-Lag Catch-Up Edges (`Supplier -> Customer`)
     - Upcoming Earnings Calendar
  2. 5-Year Regime-Conditioned Sector & Hub Playbook (`/api/v8/playbook`, `/quant`)
     - Splits all 5Y history by VIX regime: Calm (<16), Normal (16-22), High-Fear (>=22)
     - Computes empirical forward 20-day median return, % positive, and sample size N
       for every trading hub and industry.
"""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from connectors.india_filings import is_boilerplate_filing
from db import get_db_connection, init_db


def _clean_trunc(text: Any, max_len: int = 90) -> str:
    raw = " ".join(str(text or "").split()).strip()
    if len(raw) <= max_len:
        return raw
    cut = raw[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut if len(cut) >= max_len // 2 else raw[: max_len - 1]) + "…"


def _no_neg_zero(val: Optional[float], digits: int = 2) -> Optional[float]:
    if val is None:
        return None
    r = round(float(val), digits)
    return 0.0 if r == 0.0 else r


def _jlist(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    try:
        v = json.loads(str(raw or "[]"))
        return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []
    except Exception:
        return []


def build_divergence_and_ripple_radar(*, db_path: str = "", as_of_date: str = "") -> Dict[str, Any]:
    """
    Identifies high-signal market disagreements & supply-chain lead-lag setups
    across all active companies using verified prices, factor residuals, FinBERT tone,
    insider trades, non-boilerplate dossiers, and earnings calendar dates.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        cos = [
            dict(r)
            for r in conn.execute(
                """
                SELECT c.id, c.ticker, c.name, c.hub, c.sector,
                       e.upstream_suppliers_json, e.downstream_customers_json, e.direct_competitors_json,
                       p.trade_date, p.close_val, p.return_1d_pct, p.return_5d_pct,
                       p.atr_14_pct, p.dist_200d_pct, p.pct_from_52w_high,
                       f.latest_news_resid_1d_pct, f.resid_zscore, f.r_squared,
                       s.tone_7d, s.tone_delta, s.engine AS tone_engine
                FROM companies c
                LEFT JOIN company_exposures e ON e.company_id = c.id
                LEFT JOIN market_prices_daily p
                  ON p.company_id = c.id
                 AND p.trade_date = (SELECT MAX(trade_date) FROM market_prices_daily WHERE company_id = c.id)
                LEFT JOIN company_factor_models f ON f.company_id = c.id
                LEFT JOIN sentiment_momentum_daily s
                  ON s.entity_type = 'company' AND s.entity_key = UPPER(c.ticker)
                WHERE c.active = 1
                ORDER BY c.ticker ASC
                """
            ).fetchall()
        ]

        # Open-market insider counts (excluding ESOP/Employee Welfare Trusts; counting distinct filing names/dates)
        ins_map: Dict[int, Dict[str, Any]] = {}
        for ir in conn.execute(
            """
            SELECT company_id, tx_code, insider_name, insider_role, tx_date, is_cluster_signal
            FROM insider_transactions
            """
        ).fetchall():
            name_low = str(ir["insider_name"] or "").lower()
            if any(noise in name_low for noise in ("welfare trust", "esop trust", "employee trust", "employees trust")):
                continue
            cid_i = int(ir["company_id"])
            e = ins_map.setdefault(cid_i, {"P": 0, "S": 0, "p_distinct": set(), "s_distinct": set(), "cl": 0, "latest_p": ""})
            code = str(ir["tx_code"])
            d_key = (str(ir["insider_name"] or "").strip().lower(), str(ir["tx_date"] or ""))
            if code == "P":
                e["p_distinct"].add(d_key)
                e["P"] = len(e["p_distinct"])
                e["cl"] = max(e["cl"], int(ir["is_cluster_signal"] or 0))
                dt_s = str(ir["tx_date"] or "")
                if dt_s > e["latest_p"]:
                    e["latest_p"] = dt_s
            else:
                e["s_distinct"].add(d_key)
                e["S"] = len(e["s_distinct"])

        # Top non-boilerplate dossier per company
        dos_map: Dict[int, Dict[str, Any]] = {}
        for dr in conn.execute(
            """
            SELECT id, company_id, headline, direction, primary_mechanism,
                   priced_in_status, priced_in_5d_pct, confluence_score, created_at
            FROM causal_dossiers
            ORDER BY confluence_score DESC, id DESC
            """
        ).fetchall():
            cid = int(dr["company_id"])
            hl = str(dr["headline"] or "")
            if cid not in dos_map and not is_boilerplate_filing(hl):
                dos_map[cid] = dict(dr)

        # Latest trade date fallback for earnings window
        max_dt_row = conn.execute("SELECT MAX(trade_date) AS d FROM market_prices_daily").fetchone()
        ref_date = as_of_date or (str(max_dt_row["d"]) if max_dt_row and max_dt_row["d"] else datetime.now(timezone.utc).strftime("%Y-%m-%d"))
        try:
            ref_dt_obj = datetime.strptime(ref_date[:10], "%Y-%m-%d")
        except Exception:
            ref_dt_obj = datetime.now(timezone.utc)
        horizon_dt = (ref_dt_obj + timedelta(days=45)).strftime("%Y-%m-%d")
        start_dt = (ref_dt_obj - timedelta(days=2)).strftime("%Y-%m-%d")

        upcoming_earn = [
            dict(r)
            for r in conn.execute(
                """
                SELECT c.ticker, c.name, c.hub, c.sector, ec.earnings_date, ec.fiscal_quarter, ec.source_authority
                FROM earnings_calendar ec
                JOIN companies c ON c.id = ec.company_id
                WHERE ec.earnings_date >= ? AND ec.earnings_date <= ?
                ORDER BY ec.earnings_date ASC, c.ticker ASC
                LIMIT 20
                """,
                (start_dt, horizon_dt),
            ).fetchall()
        ]
    finally:
        conn.close()

    by_ticker: Dict[str, Dict[str, Any]] = {}
    positive_div: List[Dict[str, Any]] = []
    exhaustion: List[Dict[str, Any]] = []
    unpriced_catalysts: List[Dict[str, Any]] = []

    for co in cos:
        cid = int(co["id"])
        tk = str(co["ticker"])
        atr = float(co["atr_14_pct"]) if co.get("atr_14_pct") is not None else None
        r1 = float(co["return_1d_pct"]) if co.get("return_1d_pct") is not None else None
        r5 = float(co["return_5d_pct"]) if co.get("return_5d_pct") is not None else None
        d200 = float(co["dist_200d_pct"]) if co.get("dist_200d_pct") is not None else None
        nz = float(co["resid_zscore"]) if co.get("resid_zscore") is not None else None
        tone = float(co["tone_7d"]) if co.get("tone_7d") is not None else None
        sigma = (r1 / atr) if (r1 is not None and atr and atr > 0.1) else None
        ins = ins_map.get(cid, {"P": 0, "S": 0, "cl": 0, "latest_p": ""})
        dos = dos_map.get(cid)

        meta = {
            "ticker": tk,
            "name": str(co["name"]),
            "hub": str(co["hub"]),
            "sector": str(co["sector"]),
            "return_1d_pct": _no_neg_zero(r1, 2),
            "return_5d_pct": _no_neg_zero(r5, 2),
            "dist_200d_pct": _no_neg_zero(d200, 1),
            "sigma": _no_neg_zero(sigma, 2),
            "news_z": _no_neg_zero(nz, 2),
            "tone_7d": _no_neg_zero(tone, 2),
            "insider_buys": int(ins["P"]),
            "insider_sells": int(ins["S"]),
            "upstream": _jlist(co.get("upstream_suppliers_json")),
            "downstream": _jlist(co.get("downstream_customers_json")),
        }
        by_ticker[tk] = meta

        # 1. Stealth Accumulation / Positive Divergence
        # Case A: insiders buying while price pulled back OR headline is bearish
        # Case B: bearish tone / HEADWIND dossier yet pure price news residual surged >= +1.0σ
        reasons_pos: List[str] = []
        score_pos = 0.0
        if ins["P"] >= 1 and ((r5 is not None and r5 <= -1.5) or (d200 is not None and d200 <= -3.0) or (dos and dos["direction"] == "HEADWIND")):
            reasons_pos.append(f"{ins['P']} insider buy{'s' if ins['P'] != 1 else ''}" + (" (cluster)" if ins["cl"] else ""))
            score_pos += 40 + min(30, ins["P"] * 8) + (15 if ins["cl"] else 0)
        if nz is not None and nz >= 1.0 and ((tone is not None and tone <= -0.05) or (dos and dos["direction"] == "HEADWIND")):
            reasons_pos.append(f"Pure price +{nz:.1f}σ despite cautious news")
            score_pos += 35 + min(25, nz * 10)
        if ins["P"] >= 1 and r5 is not None and r5 <= -5.0:
            reasons_pos.append(f"Pullback {r5:+.1f}% (5D)")
            score_pos += 15
        if reasons_pos:
            positive_div.append({
                **meta,
                "score": round(score_pos, 1),
                "reasons": reasons_pos,
                "headline": _clean_trunc(dos["headline"], 90) if dos else "",
                "dossier_id": int(dos["id"]) if dos else None,
            })

        # 2. Exhaustion / Caution Warning
        reasons_ex: List[str] = []
        score_ex = 0.0
        if dos and dos["direction"] == "TAILWIND" and str(dos.get("priced_in_status")) == "ALREADY_PRICED_IN":
            reasons_ex.append("Tailwind already priced in")
            score_ex += 30
        if ins["S"] >= 3 and ins["P"] == 0 and (dos and dos["direction"] == "TAILWIND"):
            reasons_ex.append(f"{ins['S']} insider sells vs 0 buys")
            score_ex += 28 + min(25, ins["S"] * 3)
        if dos and dos["direction"] == "TAILWIND" and d200 is not None and d200 <= -10.0:
            reasons_ex.append(f"Below 200D trend ({d200:+.1f}%)")
            score_ex += 22
        if nz is not None and nz <= -1.0 and ((tone is not None and tone >= 0.08) or (dos and dos["direction"] == "TAILWIND")):
            reasons_ex.append(f"Price dropped {nz:.1f}σ despite upbeat news")
            score_ex += 35 + min(20, abs(nz) * 8)
        if reasons_ex:
            exhaustion.append({
                **meta,
                "score": round(score_ex, 1),
                "reasons": reasons_ex,
                "headline": _clean_trunc(dos["headline"], 90) if dos else "",
                "dossier_id": int(dos["id"]) if dos else None,
            })

        # 3. Fresh Unpriced Catalysts (FRESH + high confluence + subdued 5D price move)
        if dos and str(dos.get("priced_in_status")) == "FRESH" and int(dos.get("confluence_score") or 0) >= 50:
            p5 = r5 if r5 is not None else 0.0
            if abs(p5) <= 3.5:
                unpriced_catalysts.append({
                    **meta,
                    "direction": str(dos["direction"]),
                    "mechanism": str(dos["primary_mechanism"]),
                    "confluence_score": int(dos.get("confluence_score") or 0),
                    "headline": _clean_trunc(dos["headline"], 100),
                    "dossier_id": int(dos["id"]),
                })

    # 4. Supply-Chain Lead-Lag Ripples (Leader moved strongly, linked peer quiet)
    ripples: List[Dict[str, Any]] = []
    seen_pairs = set()
    for src_tk, src in by_ticker.items():
        s_sig = src.get("sigma")
        s_r5 = src.get("return_5d_pct")
        if (s_sig is None or abs(s_sig) < 1.1) and (s_r5 is None or abs(s_r5) < 4.5):
            continue
        leader_dir = "UP" if (s_sig is not None and abs(s_sig) >= 1.1 and s_sig > 0) or (s_sig is None and (s_r5 or 0) > 0) else "DOWN"
        if s_sig is not None and abs(s_sig) >= 1.1:
            leader_dir = "UP" if s_sig > 0 else "DOWN"
        elif s_r5 is not None:
            leader_dir = "UP" if s_r5 > 0 else "DOWN"

        for rel_label, peers in (("Customer", src["downstream"]), ("Supplier", src["upstream"])):
            for peer_tk in peers:
                if peer_tk not in by_ticker or peer_tk == src_tk:
                    continue
                pair_key = (src_tk, peer_tk)
                if pair_key in seen_pairs:
                    continue
                peer = by_ticker[peer_tk]
                p_sig = peer.get("sigma")
                if p_sig is not None and abs(p_sig) <= 0.75:
                    seen_pairs.add(pair_key)
                    gap = abs(s_sig - p_sig) if (s_sig is not None) else abs((s_r5 or 0.0) - (peer.get("return_5d_pct") or 0.0)) / 2.0
                    ripples.append({
                        "leader_ticker": src_tk,
                        "leader_name": src["name"],
                        "leader_hub": src["hub"],
                        "leader_1d_pct": src["return_1d_pct"],
                        "leader_5d_pct": src["return_5d_pct"],
                        "leader_sigma": s_sig,
                        "leader_dir": leader_dir,
                        "relation": rel_label,
                        "peer_ticker": peer_tk,
                        "peer_name": peer["name"],
                        "peer_hub": peer["hub"],
                        "peer_1d_pct": peer["return_1d_pct"],
                        "peer_5d_pct": peer["return_5d_pct"],
                        "peer_sigma": p_sig,
                        "divergence_gap": round(gap, 2),
                    })

    positive_div.sort(key=lambda x: -x["score"])
    exhaustion.sort(key=lambda x: -x["score"])
    unpriced_catalysts.sort(key=lambda x: (-x["confluence_score"], abs(x["return_5d_pct"] or 0.0)))
    ripples.sort(key=lambda x: -x["divergence_gap"])

    return {
        "as_of_date": ref_date,
        "counts": {
            "positive_divergence": len(positive_div),
            "exhaustion": len(exhaustion),
            "unpriced_catalysts": len(unpriced_catalysts),
            "supply_ripples": len(ripples),
            "upcoming_earnings": len(upcoming_earn),
        },
        "positive_divergence": positive_div[:12],
        "exhaustion": exhaustion[:12],
        "unpriced_catalysts": unpriced_catalysts[:12],
        "supply_ripples": ripples[:15],
        "upcoming_earnings": upcoming_earn,
    }


def build_regime_playbook(*, db_path: str = "", horizon_days: int = 20) -> Dict[str, Any]:
    """
    5-Year Empirical Regime Playbook:
    Maps every historical trading day into its actual VIX volatility regime:
      - CALM      (VIX < 16)
      - NORMAL    (16 <= VIX < 22)
      - HIGH_FEAR (VIX >= 22)
    Then computes actual forward `horizon_days` (default 20D ≈ 1M) median return,
    hit rate (% > 0), and sample size N across all active hubs and industries.
    """
    hz = 20 if horizon_days not in (5, 20, 60) else int(horizon_days)
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        vix_rows = conn.execute(
            "SELECT obs_date, value FROM macro_observations WHERE series_key = 'VIX' ORDER BY obs_date ASC"
        ).fetchall()
        vix_map = {str(r["obs_date"]): float(r["value"]) for r in vix_rows if r["value"] is not None}
        latest_vix = float(vix_rows[-1]["value"]) if vix_rows and vix_rows[-1]["value"] is not None else None
        latest_vix_date = str(vix_rows[-1]["obs_date"]) if vix_rows else ""

        def _reg(v: float) -> str:
            if v < 16.0:
                return "CALM"
            if v < 22.0:
                return "NORMAL"
            return "HIGH_FEAR"

        active_regime = _reg(latest_vix) if latest_vix is not None else "UNKNOWN"

        cos = [
            dict(r)
            for r in conn.execute("SELECT id, hub, sector FROM companies WHERE active = 1").fetchall()
        ]
        # Sample every 5th trading day per company to keep non-overlapping-ish speed ultra fast (<150ms for 186K bars)
        hub_rets: Dict[str, Dict[str, List[float]]] = {"CALM": {}, "NORMAL": {}, "HIGH_FEAR": {}}
        sec_rets: Dict[str, Dict[str, List[float]]] = {"CALM": {}, "NORMAL": {}, "HIGH_FEAR": {}}
        total_obs = 0

        for co in cos:
            cid = int(co["id"])
            hub = str(co["hub"])
            sec = str(co["sector"])
            pxs = conn.execute(
                "SELECT trade_date, close_val FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date ASC",
                (cid,),
            ).fetchall()
            n_px = len(pxs)
            if n_px <= hz + 5:
                continue
            for idx in range(0, n_px - hz, 5):
                dt0 = str(pxs[idx]["trade_date"])
                vx = vix_map.get(dt0)
                if vx is None:
                    continue
                c0 = float(pxs[idx]["close_val"])
                c1 = float(pxs[idx + hz]["close_val"])
                if c0 <= 0:
                    continue
                fwd = ((c1 / c0) - 1.0) * 100.0
                rg = _reg(vx)
                hub_rets[rg].setdefault(hub, []).append(fwd)
                sec_rets[rg].setdefault(sec, []).append(fwd)
                total_obs += 1
    finally:
        conn.close()

    def _summarize(bucket_map: Dict[str, List[float]]) -> List[Dict[str, Any]]:
        out = []
        for k, vals in bucket_map.items():
            if len(vals) < 15:
                continue
            pos = sum(1 for v in vals if v > 0.0)
            out.append({
                "label": k,
                "n": len(vals),
                "median_pct": round(statistics.median(vals), 2),
                "mean_pct": round(sum(vals) / len(vals), 2),
                "win_rate_pct": round((pos / len(vals)) * 100.0, 1),
            })
        out.sort(key=lambda x: -x["median_pct"])
        return out

    regimes = []
    meta = [
        ("CALM", "Calm Market (VIX < 16)"),
        ("NORMAL", "Normal Volatility (VIX 16–22)"),
        ("HIGH_FEAR", "High-Fear Market (VIX ≥ 22)"),
    ]
    for code, lbl in meta:
        regimes.append({
            "code": code,
            "label": lbl,
            "is_active": code == active_regime,
            "hubs": _summarize(hub_rets[code]),
            "sectors": _summarize(sec_rets[code]),
        })

    return {
        "horizon_days": hz,
        "latest_vix": round(latest_vix, 2) if latest_vix is not None else None,
        "latest_vix_date": latest_vix_date,
        "active_regime": active_regime,
        "total_samples": total_obs,
        "regimes": regimes,
    }
