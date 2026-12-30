"""
Causal Lab — Daily Dummy-$100 Multi-Company Prediction & Outcome Diary (`daily_sim.py`).

Every trading day, combines ALL verified real signals already stored in SQLite:
  - Non-boilerplate active `causal_dossiers` + immutable `paper_hypotheses`
  - Multi-layer `confluence_score` (Tier A news + Tier B filings + insider signals + price action)
  - Already-priced-in check (`priced_in_status` & 5D return)
  - Upcoming earnings-week warning (`earnings_calendar`)
  - `company_factor_models` (252D residual volatility & R^2)
  - `regime_bootstrap_stats` (calm vs. high-fear realistic 1-day swing range)
  - `sentiment_momentum_daily` (`ProsusAI/finbert` 7D neural tone)

Locks daily into immutable SHA-256-sealed SQLite tables:
  - `daily_dummy_picks`: #1 `LONG` pick (or honest `CASH`) + #1 `WATCH_OUT` (kept intact for backward compatibility)
  - `daily_dummy_basket`: Diversified Top 5 `LONG` ("Likely Up") + Top 5 `WATCH_OUT` ("Likely Pressure"),
    capped at max 2 per sector & preferring global hub diversity so one theme never floods all 5 slots.

Strict Guardrails:
  - Zero lookahead bias: locked before the target session's real close exists.
  - Immutable SQLite triggers forbid altering or deleting any locked prediction fields.
  - SHA-256 `entry_hash` seals every daily prediction.
  - Only verified real closes from `market_prices_daily` & `macro_observations` grade outcomes.
  - Strictly research / dummy-money paper simulation — NOT financial advice.
"""

import csv
import hashlib
import io
import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from connectors.india_filings import is_boilerplate_filing
from db import get_db_connection, init_db, utc_now_iso

DEFAULT_STAKE_USD = 100.0
MIN_QUALITY_SCORE = 52.0
MAX_BASKET_PER_SIDE = 5
MAX_PER_SECTOR = 2

_HUB_BENCH_LABELS = {
    "IDX_GSPC": "S&P 500",
    "IDX_NDX": "Nasdaq 100",
    "IDX_NSEI": "Nifty 50",
    "IDX_STOXX50E": "Euro STOXX 50",
    "IDX_FTSE": "FTSE 100",
    "IDX_N225": "Nikkei 225",
    "IDX_HSI": "Hang Seng",
}

_COUNTRY_CURRENCY = {
    "USA": "USD", "CAN": "CAD", "IND": "INR", "GBR": "GBP", "CHE": "CHF",
    "DEU": "EUR", "FRA": "EUR", "NLD": "EUR", "ESP": "EUR", "ITA": "EUR",
    "DNK": "DKK", "JPN": "JPY", "TWN": "TWD", "KOR": "KRW", "CHN": "HKD", "HKG": "HKD",
}

_MECH_PLAIN = {
    "INPUT_COST_SQUEEZE": "higher input costs weighing on margins",
    "INPUT_COST_RELIEF": "lower input costs supporting margins",
    "MARGIN_EXPANSION": "stronger profit margins",
    "MARGIN_PRESSURE": "tighter profit margins",
    "DEMAND_SURGE": "stronger demand boosting sales",
    "DEMAND_SLOWDOWN": "softer demand weighing on sales",
    "EXPORT_RESTRICTION": "export curbs or trade barriers",
    "FX_TAILWIND": "currency move supporting export earnings",
    "FX_HEADWIND": "currency move weighing on earnings",
    "REGULATORY_HIT": "regulatory or compliance pressure",
    "REGULATORY_TAILWIND": "supportive policy or regulatory news",
    "RATE_SENSITIVITY": "interest-rate move affecting valuation",
    "COMPETITOR_SUBSTITUTION": "competitor setback shifting demand",
    "SUPPLY_DISRUPTION": "supply-chain disruption",
    "CONTRACT_WIN": "new contract or order win",
    "INSIDER_SIGNAL": "executive open-market share trade",
    "EARNINGS_CATALYST": "earnings or guidance update",
    "CAPITAL_RETURN": "buyback or dividend news",
}


def _infer_currency(ticker: str, country_iso3: str = "") -> str:
    tk = str(ticker or "").upper()
    if tk.endswith((".NS", ".BO")):
        return "INR"
    if tk.endswith(".L"):
        return "GBP"
    if tk.endswith(".SW"):
        return "CHF"
    if tk.endswith(".T"):
        return "JPY"
    if tk.endswith(".TW"):
        return "TWD"
    if tk.endswith(".KS"):
        return "KRW"
    if tk.endswith(".HK"):
        return "HKD"
    if tk.endswith((".AS", ".PA", ".DE", ".MC", ".MI")):
        return "EUR"
    if tk.endswith(".CO"):
        return "DKK"
    return _COUNTRY_CURRENCY.get(str(country_iso3 or "").upper(), "USD")


def _next_weekday_str(date_str: str) -> str:
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
    except ValueError:
        dt = datetime.now(timezone.utc)
    nxt = dt + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt.strftime("%Y-%m-%d")


def _strength_label(score: float) -> str:
    if score >= 75.0:
        return "Strong"
    if score >= 60.0:
        return "Medium"
    return "Weak"


def _compute_entry_hash(
    pick_date: str,
    slot_type: str,
    target_date: str,
    ticker: str,
    direction: str,
    stake_usd: float,
    entry_date: str,
    entry_price: Optional[float],
    reason_summary: str,
    rank_num: int = 1,
) -> str:
    raw = json.dumps(
        {
            "pick_date": pick_date,
            "slot_type": slot_type,
            "rank_num": int(rank_num),
            "target_date": target_date,
            "ticker": ticker,
            "direction": direction,
            "stake_usd": round(float(stake_usd), 2),
            "entry_date": entry_date,
            "entry_price": round(float(entry_price), 4) if entry_price is not None else None,
            "reason_summary": reason_summary,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _plain_reason(row: Dict[str, Any]) -> str:
    headline = " ".join(str(row.get("headline") or "").split()).strip()
    if len(headline) > 118:
        headline = headline[:115].rstrip() + "..."
    mech = str(row.get("primary_mechanism") or "").upper()
    mech_txt = _MECH_PLAIN.get(mech, mech.replace("_", " ").lower() if mech else "")
    if headline and mech_txt:
        return f"{headline} — {mech_txt}."
    if headline:
        return f"{headline}."
    return f"Active signal driven by {mech_txt or 'company catalyst'}."


def _estimate_1d_band(
    conn,
    company_id: int,
    stake_usd: float,
    vix_now: float,
) -> Tuple[float, float, float, float]:
    """
    Returns (expected_lo_pct, expected_hi_pct, predicted_low_usd, predicted_high_usd)
    strictly from stored 5Y regime bootstrap stats, multi-factor residual std, or ATR-14.
    """
    reg_key = "CALM_VIX" if vix_now < 18.0 else "ELEVATED_VIX"
    bs = conn.execute(
        "SELECT p10_5d, p50_5d, p90_5d FROM regime_bootstrap_stats WHERE company_id = ? AND regime_key = ? LIMIT 1",
        (int(company_id), reg_key),
    ).fetchone()
    if bs and bs["p10_5d"] is not None and bs["p90_5d"] is not None:
        sq5 = math.sqrt(5.0)
        lo_pct = round(max(-12.0, min(-0.4, float(bs["p10_5d"]) / sq5)), 2)
        hi_pct = round(min(12.0, max(0.4, float(bs["p90_5d"]) / sq5)), 2)
        return (
            lo_pct,
            hi_pct,
            round(stake_usd * (1.0 + lo_pct / 100.0), 2),
            round(stake_usd * (1.0 + hi_pct / 100.0), 2),
        )

    fm = conn.execute(
        "SELECT resid_std_pct FROM company_factor_models WHERE company_id = ? LIMIT 1",
        (int(company_id),),
    ).fetchone()
    if fm and fm["resid_std_pct"] is not None and float(fm["resid_std_pct"]) > 0.1:
        band_pct = round(max(0.8, min(9.0, 1.28 * float(fm["resid_std_pct"]))), 2)
        return (
            -band_pct,
            band_pct,
            round(stake_usd * (1.0 - band_pct / 100.0), 2),
            round(stake_usd * (1.0 + band_pct / 100.0), 2),
        )

    pr = conn.execute(
        "SELECT atr_14_pct FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date DESC LIMIT 1",
        (int(company_id),),
    ).fetchone()
    atr = float(pr["atr_14_pct"]) if (pr and pr["atr_14_pct"]) else 2.0
    band_pct = round(max(0.8, min(8.0, atr * 0.9)), 2)
    return (
        -band_pct,
        band_pct,
        round(stake_usd * (1.0 - band_pct / 100.0), 2),
        round(stake_usd * (1.0 + band_pct / 100.0), 2),
    )


def _score_candidate(row: Dict[str, Any], desired_dir: str, earnings_soon: bool) -> Tuple[float, List[str]]:
    conf = float(row.get("match_confidence") or 50.0)
    confluence = float(row.get("confluence_score") or 0.0)
    order_bonus = 10.0 if str(row.get("order_type") or "") == "1ST_ORDER" else 3.0

    priced = str(row.get("priced_in_status") or "").upper()
    if priced == "FRESH":
        priced_pts = 10.0
    elif priced == "EXTENDED" or "OVER" in priced or "PRICED" in priced:
        priced_pts = -10.0
    else:
        priced_pts = 2.0

    tone = row.get("finbert_tone_7d")
    tone_pts = 0.0
    if tone is not None:
        tval = float(tone)
        aligned = tval if desired_dir == "TAILWIND" else -tval
        tone_pts = max(-6.0, min(8.0, aligned * 12.0))

    earn_pts = -6.0 if earnings_soon else 2.0
    raw = (conf * 0.45) + (min(100.0, confluence) * 0.32) + order_bonus + priced_pts + tone_pts + earn_pts
    score = round(max(0.0, min(98.0, raw)), 1)

    evidence: List[str] = []
    if str(row.get("order_type") or "") == "1ST_ORDER":
        evidence.append("Direct catalyst linked straight to this company")
    else:
        via = str(row.get("via_company_ticker") or "").strip()
        evidence.append(f"Ripple effect from peer ({via})" if via else "Macro channel exposure link")

    if confluence >= 45:
        evidence.append(f"Multiple signals agree (confluence {int(confluence)}/100)")
    elif confluence > 0:
        evidence.append(f"Signal confluence {int(confluence)}/100")

    if priced == "FRESH":
        evidence.append("Headline looks fresh — move not stretched yet")
    elif priced_pts < 0:
        evidence.append("Note: stock already moved sharply in last 5 days")

    if tone is not None:
        eng = "FinBERT" if str(row.get("tone_engine") or "") == "ProsusAI/finbert" else "News tone"
        evidence.append(f"{eng} 7D tone: {float(tone):+.2f}")

    if row.get("r_squared") is not None:
        evidence.append(f"252D model explains {float(row['r_squared']) * 100:.0f}% of daily swings")

    if earnings_soon:
        evidence.append("Heads-up: earnings date is nearby (higher swing risk)")

    return score, evidence


def _select_top_candidates(
    conn,
    desired_dir: str,
    pick_date: str,
    vix_now: float,
    *,
    limit: int = MAX_BASKET_PER_SIDE,
    max_per_sector: int = MAX_PER_SECTOR,
    exclude_company_ids: Optional[set] = None,
) -> List[Dict[str, Any]]:
    """
    Ranks all eligible non-boilerplate candidates and returns up to `limit` distinct companies
    diversified across sectors (`max_per_sector`) and global hubs.
    """
    cutoff_date = (datetime.strptime(pick_date, "%Y-%m-%d") - timedelta(days=10)).strftime("%Y-%m-%d")
    earn_end = (datetime.strptime(pick_date, "%Y-%m-%d") + timedelta(days=5)).strftime("%Y-%m-%d")

    rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT d.id AS dossier_id, d.company_id, d.headline, d.direction,
                   d.primary_mechanism, d.priced_in_status, d.confluence_score,
                   d.created_at AS dossier_created_at,
                   c.ticker, c.name AS company_name, c.hub, c.sector, c.country_iso3,
                   c.benchmark_series_key,
                   l.order_type, l.match_confidence, l.via_company_ticker,
                   h.id AS hypothesis_id,
                   f.r_squared, f.resid_std_pct,
                   s.tone_7d AS finbert_tone_7d, s.engine AS tone_engine
            FROM causal_dossiers d
            JOIN companies c ON c.id = d.company_id
            JOIN event_company_links l ON l.id = d.link_id
            LEFT JOIN paper_hypotheses h ON h.dossier_id = d.id
            LEFT JOIN company_factor_models f ON f.company_id = d.company_id
            LEFT JOIN sentiment_momentum_daily s
              ON s.entity_type = 'company' AND s.entity_key = UPPER(c.ticker)
            WHERE c.active = 1
              AND d.direction = ?
              AND substr(d.created_at, 1, 10) >= ?
            ORDER BY d.confluence_score DESC, l.match_confidence DESC, d.id DESC
            LIMIT 220
            """,
            (desired_dir, cutoff_date),
        ).fetchall()
    ]

    excluded = set(exclude_company_ids or ())
    best_per_company: Dict[int, Dict[str, Any]] = {}

    for row in rows:
        cid = int(row["company_id"])
        if cid in excluded:
            continue
        if is_boilerplate_filing(str(row.get("headline") or "")):
            continue

        pr = conn.execute(
            "SELECT trade_date, close_val FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date DESC LIMIT 1",
            (cid,),
        ).fetchone()
        if not pr or pr["close_val"] is None or float(pr["close_val"]) <= 0:
            continue

        er = conn.execute(
            "SELECT 1 FROM earnings_calendar WHERE company_id = ? AND earnings_date >= ? AND earnings_date <= ? LIMIT 1",
            (cid, pick_date, earn_end),
        ).fetchone()
        earn_soon = bool(er)

        score, evidence = _score_candidate(row, desired_dir, earn_soon)
        if score < MIN_QUALITY_SCORE:
            continue
        prev = best_per_company.get(cid)
        if prev and prev["score"] >= score:
            continue

        lo_pct, hi_pct, lo_usd, hi_usd = _estimate_1d_band(conn, cid, DEFAULT_STAKE_USD, vix_now)
        bkey = str(row.get("benchmark_series_key") or "IDX_GSPC")
        bp = conn.execute(
            "SELECT value FROM macro_observations WHERE series_key = ? ORDER BY obs_date DESC LIMIT 1",
            (bkey,),
        ).fetchone()
        bench_price = float(bp["value"]) if (bp and bp["value"] is not None) else None

        best_per_company[cid] = {
            **row,
            "currency": _infer_currency(str(row.get("ticker") or ""), str(row.get("country_iso3") or "")),
            "score": score,
            "strength": _strength_label(score),
            "earnings_warning": 1 if earn_soon else 0,
            "entry_date": str(pr["trade_date"]),
            "entry_price": round(float(pr["close_val"]), 4),
            "benchmark_series_key": bkey,
            "benchmark_entry_price": round(bench_price, 4) if bench_price is not None else None,
            "expected_lo_pct": lo_pct,
            "expected_hi_pct": hi_pct,
            "predicted_low_usd": lo_usd,
            "predicted_high_usd": hi_usd,
            "reason_summary": _plain_reason(row),
            "evidence": evidence,
        }

    # Sort highest conviction first, then apply sector diversity cap + gentle global hub preference
    ranked = sorted(best_per_company.values(), key=lambda x: (-x["score"], x["ticker"]))
    selected: List[Dict[str, Any]] = []
    sec_counts: Dict[str, int] = {}
    hub_counts: Dict[str, int] = {}

    # Pass 1: diversify sectors (<= max_per_sector) & prefer unseen hubs first when scores are close
    pool = list(ranked)
    while len(selected) < limit and pool:
        def _rank_key(item: Dict[str, Any]) -> Tuple[int, float]:
            sec = str(item.get("sector") or "")
            hub = str(item.get("hub") or "")
            over_sec = 1 if sec_counts.get(sec, 0) >= max_per_sector else 0
            # Soft +4 boost for an unrepresented global hub so basket spans continents naturally
            hub_bonus = 4.0 if hub_counts.get(hub, 0) == 0 else 0.0
            return (over_sec, -(float(item["score"]) + hub_bonus))

        pool.sort(key=_rank_key)
        pick = pool.pop(0)
        sec = str(pick.get("sector") or "")
        if sec_counts.get(sec, 0) >= max_per_sector and any(sec_counts.get(str(p.get("sector") or ""), 0) < max_per_sector for p in pool):
            continue
        selected.append(pick)
        sec_counts[sec] = sec_counts.get(sec, 0) + 1
        hub = str(pick.get("hub") or "")
        hub_counts[hub] = hub_counts.get(hub, 0) + 1

    # Pass 2: if still under limit (e.g. narrow news day), top up from remaining qualified candidates
    chosen_ids = {int(s["company_id"]) for s in selected}
    for item in ranked:
        if len(selected) >= limit:
            break
        if int(item["company_id"]) not in chosen_ids:
            selected.append(item)
            chosen_ids.add(int(item["company_id"]))

    return selected


def lock_daily_dummy_picks(
    *,
    pick_date: str = "",
    db_path: str = "",
    stake_usd: float = DEFAULT_STAKE_USD,
    max_per_side: int = MAX_BASKET_PER_SIDE,
) -> Dict[str, Any]:
    """
    Locks tomorrow's diversified Top 5 `LONG` + Top 5 `WATCH_OUT` basket into `daily_dummy_basket`
    AND locks #1 of each side into legacy `daily_dummy_picks` (backward compatible, strictly idempotent).
    """
    init_db(db_path)
    pdate = (pick_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")).strip()[:10]
    tdate = _next_weekday_str(pdate)
    now_iso = utc_now_iso()
    stake = round(float(stake_usd), 2)

    created_slots: List[str] = []
    skipped_slots: List[str] = []
    basket_created: List[str] = []

    conn = get_db_connection(db_path)
    try:
        reg = conn.execute(
            "SELECT vix_close FROM market_regimes ORDER BY regime_date DESC LIMIT 1"
        ).fetchone()
        vix_now = float(reg["vix_close"]) if (reg and reg["vix_close"] is not None) else 16.0

        used_cids = set()
        for slot_type, desired_dir in (("LONG", "TAILWIND"), ("WATCH_OUT", "HEADWIND")):
            cands = _select_top_candidates(
                conn,
                desired_dir=desired_dir,
                pick_date=pdate,
                vix_now=vix_now,
                limit=max_per_side,
                exclude_company_ids=used_cids,
            )

            # 1) Legacy single-pick table (keep existing immutable rows untouched!)
            legacy_exists = conn.execute(
                "SELECT 1 FROM daily_dummy_picks WHERE pick_date = ? AND slot_type = ? LIMIT 1",
                (pdate, slot_type),
            ).fetchone()
            if legacy_exists:
                skipped_slots.append(slot_type)
            elif not cands:
                if slot_type == "LONG":
                    reason = "No strong, non-stretched upward setup cleared our quality gate today — keeping $100 untouched in dummy cash."
                    ehash = _compute_entry_hash(pdate, slot_type, tdate, "CASH", "CASH", stake, pdate, None, reason)
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO daily_dummy_picks (
                            pick_date, slot_type, target_date, company_id, ticker, company_name,
                            hub, currency, direction, stake_usd, entry_date, entry_price,
                            benchmark_series_key, benchmark_entry_price, confidence_score,
                            confidence_label, reason_summary, evidence_json, status,
                            final_value_usd, profit_usd, verdict, entry_hash, created_at
                        ) VALUES (?, ?, ?, NULL, 'CASH', 'Dummy Cash (No Pick)', 'GLOBAL', 'USD',
                                  'CASH', ?, ?, NULL, 'IDX_GSPC', NULL, 0, 'Weak', ?, '[]',
                                  'CASH', ?, 0.0, 'CASH', ?, ?)
                        """,
                        (pdate, slot_type, tdate, stake, pdate, reason, stake, ehash, now_iso),
                    )
                    created_slots.append("LONG:CASH")
            else:
                top = cands[0]
                ehash = _compute_entry_hash(
                    pdate, slot_type, tdate, str(top["ticker"]), desired_dir,
                    stake, str(top["entry_date"]), top["entry_price"], str(top["reason_summary"]),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO daily_dummy_picks (
                        pick_date, slot_type, target_date, company_id, ticker, company_name,
                        hub, currency, direction, stake_usd, entry_date, entry_price,
                        benchmark_series_key, benchmark_entry_price, dossier_id, hypothesis_id,
                        confidence_score, confidence_label, confluence_score, priced_in_status,
                        earnings_warning, finbert_tone_7d, predicted_low_usd, predicted_high_usd,
                        reason_summary, evidence_json, status, verdict, entry_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 'PENDING', ?, ?)
                    """,
                    (
                        pdate, slot_type, tdate, int(top["company_id"]), str(top["ticker"]),
                        str(top["company_name"]), str(top["hub"]), str(top["currency"]),
                        desired_dir, stake, str(top["entry_date"]), top["entry_price"],
                        str(top["benchmark_series_key"]), top["benchmark_entry_price"],
                        top.get("dossier_id"), top.get("hypothesis_id"),
                        top["score"], top["strength"], int(top.get("confluence_score") or 0),
                        str(top.get("priced_in_status") or ""), int(top["earnings_warning"]),
                        top.get("finbert_tone_7d"), top["predicted_low_usd"], top["predicted_high_usd"],
                        str(top["reason_summary"]), json.dumps(top["evidence"]), ehash, now_iso,
                    ),
                )
                created_slots.append(f"{slot_type}:{top['ticker']}")

            # 2) Multi-company basket table (`daily_dummy_basket`) — idempotent per (pick_date, slot_type, rank_num)
            basket_exists = conn.execute(
                "SELECT 1 FROM daily_dummy_basket WHERE pick_date = ? AND slot_type = ? LIMIT 1",
                (pdate, slot_type),
            ).fetchone()
            if basket_exists:
                continue

            if not cands and slot_type == "LONG":
                reason = "No strong upward setup cleared our quality gate today — keeping dummy money in cash."
                ehash = _compute_entry_hash(pdate, slot_type, tdate, "CASH", "CASH", stake, pdate, None, reason, rank_num=1)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO daily_dummy_basket (
                        pick_date, slot_type, rank_num, target_date, company_id, ticker, company_name,
                        hub, sector, currency, direction, stake_usd, entry_date, entry_price,
                        benchmark_series_key, benchmark_entry_price, confidence_score,
                        confidence_label, reason_summary, evidence_json, status,
                        final_value_usd, profit_usd, verdict, entry_hash, created_at
                    ) VALUES (?, ?, 1, ?, NULL, 'CASH', 'Dummy Cash (No Pick)', 'GLOBAL', 'Cash', 'USD',
                              'CASH', ?, ?, NULL, 'IDX_GSPC', NULL, 0, 'Weak', ?, '[]',
                              'CASH', ?, 0.0, 'CASH', ?, ?)
                    """,
                    (pdate, slot_type, tdate, stake, pdate, reason, stake, ehash, now_iso),
                )
                basket_created.append("LONG#1:CASH")
            else:
                for rank_idx, cand in enumerate(cands, start=1):
                    used_cids.add(int(cand["company_id"]))
                    ehash = _compute_entry_hash(
                        pdate, slot_type, tdate, str(cand["ticker"]), desired_dir,
                        stake, str(cand["entry_date"]), cand["entry_price"],
                        str(cand["reason_summary"]), rank_num=rank_idx,
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO daily_dummy_basket (
                            pick_date, slot_type, rank_num, target_date, company_id, ticker, company_name,
                            hub, sector, currency, direction, stake_usd, entry_date, entry_price,
                            benchmark_series_key, benchmark_entry_price, dossier_id, hypothesis_id,
                            confidence_score, confidence_label, confluence_score, priced_in_status,
                            earnings_warning, finbert_tone_7d, expected_lo_pct, expected_hi_pct,
                            predicted_low_usd, predicted_high_usd, reason_summary, evidence_json,
                            status, verdict, entry_hash, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 'PENDING', ?, ?)
                        """,
                        (
                            pdate, slot_type, rank_idx, tdate, int(cand["company_id"]), str(cand["ticker"]),
                            str(cand["company_name"]), str(cand["hub"]), str(cand.get("sector") or ""),
                            str(cand["currency"]), desired_dir, stake, str(cand["entry_date"]),
                            cand["entry_price"], str(cand["benchmark_series_key"]), cand["benchmark_entry_price"],
                            cand.get("dossier_id"), cand.get("hypothesis_id"),
                            cand["score"], cand["strength"], int(cand.get("confluence_score") or 0),
                            str(cand.get("priced_in_status") or ""), int(cand["earnings_warning"]),
                            cand.get("finbert_tone_7d"), cand["expected_lo_pct"], cand["expected_hi_pct"],
                            cand["predicted_low_usd"], cand["predicted_high_usd"],
                            str(cand["reason_summary"]), json.dumps(cand["evidence"]), ehash, now_iso,
                        ),
                    )
                    basket_created.append(f"{slot_type}#{rank_idx}:{cand['ticker']}")

        conn.commit()
    finally:
        conn.close()

    return {
        "pick_date": pdate,
        "target_date": tdate,
        "created": created_slots,
        "skipped": skipped_slots,
        "basket_created": basket_created,
    }


def _grade_table(conn, table_name: str, now_iso: str) -> Tuple[int, int]:
    graded = 0
    still_pending = 0
    pending = [
        dict(r)
        for r in conn.execute(
            f"SELECT * FROM {table_name} WHERE status = 'PENDING' ORDER BY pick_date ASC, id ASC"
        ).fetchall()
    ]
    for row in pending:
        cid = row.get("company_id")
        entry_price = row.get("entry_price")
        if not cid or not entry_price or float(entry_price) <= 0:
            still_pending += 1
            continue

        nxt = conn.execute(
            """
            SELECT trade_date, close_val
            FROM market_prices_daily
            WHERE company_id = ? AND trade_date > ? AND trade_date >= ?
            ORDER BY trade_date ASC
            LIMIT 1
            """,
            (int(cid), str(row["entry_date"]), str(row["target_date"])),
        ).fetchone()
        if not nxt or nxt["close_val"] is None or float(nxt["close_val"]) <= 0:
            still_pending += 1
            continue

        exit_date = str(nxt["trade_date"])
        exit_price = float(nxt["close_val"])
        ret_pct = ((exit_price - float(entry_price)) / float(entry_price)) * 100.0

        b_exit_val = None
        b_ret_pct = None
        alpha_pct = None
        b_entry = row.get("benchmark_entry_price")
        b_row = conn.execute(
            "SELECT value FROM macro_observations WHERE series_key = ? AND obs_date <= ? ORDER BY obs_date DESC LIMIT 1",
            (str(row["benchmark_series_key"]), exit_date),
        ).fetchone()
        if b_row and b_row["value"] is not None:
            b_exit_val = float(b_row["value"])
            if b_entry and float(b_entry) > 0:
                b_ret_pct = ((b_exit_val - float(b_entry)) / float(b_entry)) * 100.0
                alpha_pct = ret_pct - b_ret_pct

        stake = float(row["stake_usd"])
        final_val = round(stake * (1.0 + ret_pct / 100.0), 2)
        profit_usd = round(final_val - stake, 2)

        if abs(ret_pct) < 0.05:
            verdict = "FLAT"
        elif str(row["direction"]) == "TAILWIND":
            verdict = "RIGHT" if ret_pct > 0 else "MISS"
        else:
            verdict = "RIGHT" if ret_pct < 0 else "MISS"

        b_lbl = _HUB_BENCH_LABELS.get(str(row["benchmark_series_key"]), "index")
        b_note = f" vs {b_ret_pct:+.2f}% {b_lbl}" if b_ret_pct is not None else ""
        if str(row["direction"]) == "TAILWIND":
            act_sum = f"{row['ticker']} moved {ret_pct:+.2f}% (${stake:.0f} → ${final_val:.2f}){b_note} on {exit_date}."
        else:
            act_sum = f"Watched-out {row['ticker']} moved {ret_pct:+.2f}%{b_note} on {exit_date}."

        conn.execute(
            f"""
            UPDATE {table_name}
            SET status = 'GRADED',
                exit_date = ?,
                exit_price = ?,
                benchmark_exit_price = ?,
                actual_return_pct = ?,
                benchmark_return_pct = ?,
                alpha_pct = ?,
                final_value_usd = ?,
                profit_usd = ?,
                verdict = ?,
                actual_summary = ?,
                graded_at = ?
            WHERE id = ?
            """,
            (
                exit_date, round(exit_price, 4),
                round(b_exit_val, 4) if b_exit_val is not None else None,
                round(ret_pct, 2),
                round(b_ret_pct, 2) if b_ret_pct is not None else None,
                round(alpha_pct, 2) if alpha_pct is not None else None,
                final_val, profit_usd, verdict, act_sum, now_iso, int(row["id"]),
            ),
        )
        graded += 1
    return graded, still_pending


def grade_pending_daily_picks(*, db_path: str = "") -> Dict[str, Any]:
    """Grades pending picks across both legacy `daily_dummy_picks` and multi-company `daily_dummy_basket`."""
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        g1, p1 = _grade_table(conn, "daily_dummy_picks", now_iso)
        g2, p2 = _grade_table(conn, "daily_dummy_basket", now_iso)
        conn.commit()
    finally:
        conn.close()
    return {"graded": g1, "still_pending": p1, "basket_graded": g2, "basket_pending": p2}


def run_daily_sim_cycle(*, pick_date: str = "", db_path: str = "") -> Dict[str, Any]:
    """Full daily step: grade past pending picks first, then lock tomorrow's diversified 10-company basket."""
    g_res = grade_pending_daily_picks(db_path=db_path)
    l_res = lock_daily_dummy_picks(pick_date=pick_date, db_path=db_path)
    return {"grading": g_res, "locking": l_res}


def build_daily_sim_view(*, db_path: str = "") -> Dict[str, Any]:
    """Builds the upgraded `/daily-sim` payload (Top 5 Up + Top 5 Watch Out + daily rollups + saved log)."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        basket_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_dummy_basket ORDER BY pick_date DESC, slot_type ASC, rank_num ASC, id DESC"
            ).fetchall()
        ]
        legacy_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_dummy_picks ORDER BY pick_date DESC, slot_type ASC, id DESC"
            ).fetchall()
        ]
    finally:
        conn.close()

    # Prefer `daily_dummy_basket` when populated, falling back seamlessly to `daily_dummy_picks`
    active_rows = basket_rows if basket_rows else [
        {**r, "rank_num": 1, "sector": ""} for r in legacy_rows
    ]
    for r in active_rows:
        try:
            r["evidence"] = json.loads(str(r.get("evidence_json") or "[]"))
        except Exception:
            r["evidence"] = []
        r["bench_label"] = _HUB_BENCH_LABELS.get(str(r.get("benchmark_series_key") or ""), "Index")

    latest_date = active_rows[0]["pick_date"] if active_rows else ""
    latest_long_basket = [r for r in active_rows if r["pick_date"] == latest_date and r["slot_type"] == "LONG"]
    latest_watch_basket = [r for r in active_rows if r["pick_date"] == latest_date and r["slot_type"] == "WATCH_OUT"]
    latest_long = latest_long_basket[0] if latest_long_basket else None
    latest_watch = latest_watch_basket[0] if latest_watch_basket else None

    # Signal-strength diverging bar chart across today's full basket (honest strength, never fake odds)
    chart_labels: List[str] = []
    chart_values: List[float] = []
    for r in latest_long_basket:
        if r["ticker"] == "CASH":
            continue
        chart_labels.append(str(r["ticker"]))
        chart_values.append(round(float(r.get("confidence_score") or 0.0), 1))
    for r in reversed(latest_watch_basket):
        chart_labels.append(str(r["ticker"]))
        chart_values.append(-round(float(r.get("confidence_score") or 0.0), 1))
    basket_chart = {
        "type": "hbar",
        "unit": "",
        "left": 108,
        "labels": chart_labels,
        "values": chart_values,
    }

    # Group LONG rows by pick_date for equal-weight basket grading & equity curve
    long_rows = [r for r in active_rows if r["slot_type"] == "LONG"]
    by_day: Dict[str, List[Dict[str, Any]]] = {}
    for r in long_rows:
        by_day.setdefault(str(r["pick_date"]), []).append(r)

    daily_rollups: List[Dict[str, Any]] = []
    graded_rollups: List[Dict[str, Any]] = []
    for pd, items in sorted(by_day.items(), reverse=True):
        graded_items = [x for x in items if x["status"] == "GRADED"]
        real_items = [x for x in items if x["ticker"] != "CASH"]
        if graded_items:
            avg_ret = round(sum(float(x.get("actual_return_pct") or 0.0) for x in graded_items) / len(graded_items), 2)
            b_vals = [float(x["benchmark_return_pct"]) for x in graded_items if x.get("benchmark_return_pct") is not None]
            avg_bench = round(sum(b_vals) / len(b_vals), 2) if b_vals else None
            hits_d = sum(1 for x in graded_items if x["verdict"] == "RIGHT")
            miss_d = sum(1 for x in graded_items if x["verdict"] == "MISS")
            best_p = max(graded_items, key=lambda x: float(x.get("actual_return_pct") or -999.0))
            worst_p = min(graded_items, key=lambda x: float(x.get("actual_return_pct") or 999.0))
            rollup = {
                "pick_date": pd,
                "target_date": items[0]["target_date"],
                "exit_date": graded_items[0].get("exit_date") or items[0]["target_date"],
                "n_picks": len(graded_items),
                "hits": hits_d,
                "misses": miss_d,
                "avg_return_pct": avg_ret,
                "avg_bench_pct": avg_bench,
                "final_100_usd": round(100.0 * (1.0 + avg_ret / 100.0), 2),
                "profit_100_usd": round(avg_ret, 2),
                "best_pick": best_p,
                "worst_pick": worst_p,
                "items": graded_items,
                "status": "GRADED",
            }
            graded_rollups.append(rollup)
            daily_rollups.append(rollup)
        else:
            daily_rollups.append({
                "pick_date": pd,
                "target_date": items[0]["target_date"],
                "n_picks": len(real_items),
                "status": "CASH" if not real_items else "PENDING",
                "items": items,
            })

    # Compounded equal-weight $100 basket growth curve
    cum_pick = 100.0
    cum_bench = 100.0
    chart_dates: List[str] = ["Start"]
    chart_pick_vals: List[float] = [100.0]
    chart_bench_vals: List[float] = [100.0]
    for rp in reversed(graded_rollups):
        cum_pick *= (1.0 + float(rp["avg_return_pct"]) / 100.0)
        if rp.get("avg_bench_pct") is not None:
            cum_bench *= (1.0 + float(rp["avg_bench_pct"]) / 100.0)
        chart_dates.append(str(rp["exit_date"]))
        chart_pick_vals.append(round(cum_pick, 2))
        chart_bench_vals.append(round(cum_bench, 2))

    graded_long_all = [r for r in long_rows if r["status"] == "GRADED"]
    hits = sum(1 for r in graded_long_all if r["verdict"] == "RIGHT")
    misses = sum(1 for r in graded_long_all if r["verdict"] == "MISS")
    flats = sum(1 for r in graded_long_all if r["verdict"] == "FLAT")
    decided = hits + misses
    hit_rate = round((hits / decided) * 100.0, 1) if decided > 0 else None

    # Hubs covered today across both baskets
    today_hubs = sorted({str(r["hub"]) for r in (latest_long_basket + latest_watch_basket) if r.get("ticker") != "CASH"})

    return {
        "latest_date": latest_date,
        "latest_long": latest_long,
        "latest_watch": latest_watch,
        "latest_long_basket": latest_long_basket,
        "latest_watch_basket": latest_watch_basket,
        "latest_result": graded_long_all[0] if graded_long_all else None,
        "latest_day_result": graded_rollups[0] if graded_rollups else None,
        "today_hubs": today_hubs,
        "basket_chart": basket_chart,
        "daily_rollups": daily_rollups[:30],
        "summary": {
            "total_days": len(by_day),
            "total_picks_today": len([r for r in latest_long_basket if r["ticker"] != "CASH"]) + len(latest_watch_basket),
            "long_count_today": len([r for r in latest_long_basket if r["ticker"] != "CASH"]),
            "watch_count_today": len(latest_watch_basket),
            "hubs_count_today": len(today_hubs),
            "pending_days": sum(1 for rp in daily_rollups if rp["status"] == "PENDING"),
            "cash_days": sum(1 for rp in daily_rollups if rp["status"] == "CASH"),
            "settled_days": len(graded_rollups),
            "settled_picks": len(graded_long_all),
            "hits": hits,
            "misses": misses,
            "flats": flats,
            "hit_rate_pct": hit_rate,
            "compounded_value_usd": round(cum_pick, 2),
            "compounded_profit_usd": round(cum_pick - 100.0, 2),
            "bench_value_usd": round(cum_bench, 2),
        },
        "chart": {
            "type": "multiline",
            "dates": chart_dates,
            "series": [
                {"name": "Daily Basket ($100 split)", "values": chart_pick_vals},
                {"name": "Benchmark Index ($100)", "values": chart_bench_vals},
            ],
        },
        "history": active_rows[:200],
    }


def export_daily_sim_csv(*, db_path: str = "") -> str:
    """Exports the complete immutable multi-company simulation log as CSV."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_dummy_basket ORDER BY pick_date DESC, slot_type ASC, rank_num ASC"
            ).fetchall()
        ]
        if not rows:
            rows = [
                {**dict(r), "rank_num": 1, "sector": ""}
                for r in conn.execute(
                    "SELECT * FROM daily_dummy_picks ORDER BY pick_date DESC, slot_type ASC"
                ).fetchall()
            ]
    finally:
        conn.close()

    buf = io.StringIO()
    cols = [
        "pick_date", "target_date", "slot_type", "rank_num", "ticker", "company_name",
        "hub", "sector", "direction", "stake_usd", "entry_date", "entry_price",
        "confidence_score", "confidence_label", "expected_lo_pct", "expected_hi_pct",
        "predicted_low_usd", "predicted_high_usd", "reason_summary", "status",
        "exit_date", "exit_price", "actual_return_pct", "benchmark_return_pct",
        "alpha_pct", "final_value_usd", "profit_usd", "verdict", "entry_hash",
    ]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})
    return buf.getvalue()
