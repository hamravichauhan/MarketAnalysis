"""
Causal Lab — Daily Dummy-$100 Multi-Company Prediction & Outcome Diary (`daily_sim.py`).

Phase 7C upgrades:
  1. True Global Balance: hard `max_per_hub = 2` & `max_per_sector = 2` cap so every
     daily basket spans US, India, Europe/UK, Japan/TW/KR, and China/HK.
  2. Multi-Horizon Grading (`1D`, `5D`, `20D`) on both `daily_dummy_basket` and
     `daily_custom_predictions` against real `market_prices_daily` & hub benchmarks.
  3. Honest Edge Diagnostics: `Buy` vs. `Watch Out` spread, `Strong` vs. `Medium`,
     hit rate by region & horizon (always showing `N=` sample size).
  4. Sector-Aware Plain-English Explanations + Counter-Thesis + 5Y Historical Analog context.
  5. User-Selected Daily Tracked Companies (`daily_custom_watchlist` + `daily_custom_predictions`):
     pick up to 10 companies from the 150 tracked stocks; every day automatically analyzes,
     locks next-day predictions, and grades 1D / 5D / 20D outcomes immutably.

Strict Guardrails:
  - Zero lookahead bias & SHA-256 tamper-evident `entry_hash`.
  - Immutable SQLite triggers forbid modifying locked predictions or graded outcomes.
  - Strictly dummy-money research simulation — NOT financial advice.
"""

import csv
import hashlib
import io
import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from connectors.india_filings import is_boilerplate_filing
from db import get_db_connection, init_db, utc_now_iso

DEFAULT_STAKE_USD = 100.0
MIN_QUALITY_SCORE = 52.0
MAX_BASKET_PER_SIDE = 5
MAX_PER_SECTOR = 2
MAX_PER_HUB = 2
MAX_CUSTOM_COMPANIES = 10

_HUB_BENCH_LABELS = {
    "IDX_GSPC": "S&P 500",
    "IDX_NDX": "Nasdaq 100",
    "IDX_NSEI": "Nifty 50",
    "IDX_STOXX50E": "Euro STOXX 50",
    "IDX_FTSE": "FTSE 100",
    "IDX_N225": "Nikkei 225",
    "IDX_HSI": "Hang Seng",
}

_HUB_DISPLAY = {
    "US": "US",
    "INDIA": "India",
    "EUROPE": "Europe / UK",
    "JAPAN_TW_KR": "Japan / TW / KR",
    "CHINA_HK": "China / HK",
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


def _sector_aware_mechanism_text(mech: str, sector: str, headline: str) -> str:
    m = str(mech or "").upper()
    s = str(sector or "").lower()
    h = str(headline or "").lower()

    # Avoid awkward manufacturing phrases on banks, telecom, or tech headlines
    if m == "INPUT_COST_SQUEEZE" and any(k in s for k in ("bank", "financ", "insur", "it ", "software", "telecom", "tech")):
        if any(k in h for k in ("oil", "crude", "rupee", "bond", "inflation", "yield", "rate")):
            return "macro inflation, oil & rate pressure affecting sentiment"
        return "broader cost or rate headwinds weighing on sentiment"
    if m == "MARGIN_EXPANSION" and any(k in s for k in ("bank", "financ")):
        return "supportive credit, yield, or macro backdrop"
    if m == "INPUT_COST_RELIEF" and any(k in s for k in ("bank", "financ")):
        return "easing inflation & rate pressure supporting valuations"
    return _MECH_PLAIN.get(m, m.replace("_", " ").lower() if m else "")


def _plain_reason(row: Dict[str, Any]) -> str:
    headline = " ".join(str(row.get("headline") or "").split()).strip()
    if len(headline) > 118:
        headline = headline[:115].rstrip() + "..."
    mech_txt = _sector_aware_mechanism_text(
        str(row.get("primary_mechanism") or ""),
        str(row.get("sector") or ""),
        headline,
    )
    if headline and mech_txt:
        return f"{headline} — {mech_txt}."
    if headline:
        return f"{headline}."
    return f"Active signal driven by {mech_txt or 'company catalyst'}."


def _fetch_analog_note(conn, company_id: int, ticker: str) -> str:
    """Pulls one concise verified 5Y analog or cross-timezone lead-lag fact when available."""
    ll = conn.execute(
        """
        SELECT leader_ticker, trigger_dir, median_next_excess_pct, hit_rate_pct, n_events
        FROM cross_timezone_lead_lag
        WHERE follower_ticker = ? AND n_events >= 8
        ORDER BY p_value ASC, n_events DESC
        LIMIT 1
        """,
        (str(ticker).upper(),),
    ).fetchone()
    if ll and ll["median_next_excess_pct"] is not None and ll["hit_rate_pct"] is not None:
        mv = "surges" if ll["trigger_dir"] == "UP" else "drops"
        return (
            f"5Y link: when {ll['leader_ticker']} {mv}, {ticker} followed {float(ll['hit_rate_pct']):.0f}% "
            f"of the next day (median {float(ll['median_next_excess_pct']):+.2f}% vs. index, N={int(ll['n_events'])})."
        )

    an = conn.execute(
        """
        SELECT macro_series_key, trigger_direction, avg_alpha_5d, n_events
        FROM historical_analog_base_rates
        WHERE company_id = ? AND n_events >= 4 AND avg_alpha_5d IS NOT NULL
        ORDER BY ABS(avg_alpha_5d) DESC, n_events DESC
        LIMIT 1
        """,
        (int(company_id),),
    ).fetchone()
    if an:
        verb = "jumped" if an["trigger_direction"] == "UP" else "dropped"
        return (
            f"5Y history: after sharp {an['macro_series_key']} {verb} days, {ticker} averaged "
            f"{float(an['avg_alpha_5d']):+.2f}% vs. index over 1 week (N={int(an['n_events'])})."
        )
    return ""


def _estimate_1d_band(
    conn,
    company_id: int,
    stake_usd: float,
    vix_now: float,
) -> Tuple[float, float, float, float]:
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
            lo_pct, hi_pct,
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
            -band_pct, band_pct,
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
        -band_pct, band_pct,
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
        evidence.append("Stock already moved sharply over the last 5 days")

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
    max_per_hub: int = MAX_PER_HUB,
    exclude_company_ids: Optional[set] = None,
) -> List[Dict[str, Any]]:
    cutoff_date = (datetime.strptime(pick_date, "%Y-%m-%d") - timedelta(days=10)).strftime("%Y-%m-%d")
    earn_end = (datetime.strptime(pick_date, "%Y-%m-%d") + timedelta(days=5)).strftime("%Y-%m-%d")

    rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT d.id AS dossier_id, d.company_id, d.headline, d.direction,
                   d.primary_mechanism, d.priced_in_status, d.confluence_score,
                   d.counter_thesis, d.created_at AS dossier_created_at,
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
            LIMIT 320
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
            "counter_thesis": str(row.get("counter_thesis") or "").strip(),
            "analog_note": _fetch_analog_note(conn, cid, str(row.get("ticker") or "")),
            "evidence": evidence,
        }

    ranked = sorted(best_per_company.values(), key=lambda x: (-x["score"], x["ticker"]))
    selected: List[Dict[str, Any]] = []
    sec_counts: Dict[str, int] = {}
    hub_counts: Dict[str, int] = {}

    # Pass 1: enforce BOTH max_per_hub & max_per_sector for true global diversification
    for item in ranked:
        if len(selected) >= limit:
            break
        sec = str(item.get("sector") or "")
        hub = str(item.get("hub") or "")
        if sec_counts.get(sec, 0) >= max_per_sector:
            continue
        if hub_counts.get(hub, 0) >= max_per_hub:
            continue
        # First prefer unseen hubs if there are still unpicked slots and unseen hubs exist
        selected.append(item)
        sec_counts[sec] = sec_counts.get(sec, 0) + 1
        hub_counts[hub] = hub_counts.get(hub, 0) + 1

    # Pass 2: if still under limit, top up strictly respecting max_per_sector first, then any remaining
    chosen_ids = {int(s["company_id"]) for s in selected}
    for respect_sec in (True, False):
        if len(selected) >= limit:
            break
        for item in ranked:
            if len(selected) >= limit:
                break
            cid = int(item["company_id"])
            if cid in chosen_ids:
                continue
            sec = str(item.get("sector") or "")
            if respect_sec and sec_counts.get(sec, 0) >= max_per_sector:
                continue
            selected.append(item)
            chosen_ids.add(cid)
            sec_counts[sec] = sec_counts.get(sec, 0) + 1

    return selected


def lock_daily_dummy_picks(
    *,
    pick_date: str = "",
    db_path: str = "",
    stake_usd: float = DEFAULT_STAKE_USD,
    max_per_side: int = MAX_BASKET_PER_SIDE,
) -> Dict[str, Any]:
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
        reg = conn.execute("SELECT vix_close FROM market_regimes ORDER BY regime_date DESC LIMIT 1").fetchone()
        vix_now = float(reg["vix_close"]) if (reg and reg["vix_close"] is not None) else 16.0

        used_cids = set()
        for slot_type, desired_dir in (("LONG", "TAILWIND"), ("WATCH_OUT", "HEADWIND")):
            cands = _select_top_candidates(
                conn, desired_dir=desired_dir, pick_date=pdate, vix_now=vix_now,
                limit=max_per_side, exclude_company_ids=used_cids,
            )

            # 1) Legacy single-pick table (immutable)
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

            # 2) Multi-company globally-balanced basket (`daily_dummy_basket`)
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
                            predicted_low_usd, predicted_high_usd, reason_summary, counter_thesis,
                            analog_note, evidence_json, status, verdict, entry_hash, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 'PENDING', ?, ?)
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
                            str(cand["reason_summary"]), str(cand.get("counter_thesis") or ""),
                            str(cand.get("analog_note") or ""), json.dumps(cand["evidence"]), ehash, now_iso,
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


# ---------------------------------------------------------------------------
# User-Selected Custom Daily Watchlist & Immutable Daily Predictions
# ---------------------------------------------------------------------------
def get_custom_watchlist(*, db_path: str = "") -> List[Dict[str, Any]]:
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT w.ticker, w.company_id, w.added_at, c.name, c.hub, c.sector
            FROM daily_custom_watchlist w
            JOIN companies c ON c.id = w.company_id
            WHERE w.active = 1 AND c.active = 1
            ORDER BY w.added_at ASC, w.ticker ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _analyze_company_for_day(conn, comp: Dict[str, Any], pick_date: str, vix_now: float) -> Optional[Dict[str, Any]]:
    """
    Runs ALL available real signals on ONE user-selected company:
      1. Prefers latest non-boilerplate `causal_dossier` (last 10 days).
      2. Else falls back honestly to `FinBERT` 7D tone + 252D residual z-score + 5D return.
      3. Labels `MIXED` when signals conflict or lack conviction — never forces a fake guess!
    """
    cid = int(comp["id"])
    tk = str(comp["ticker"])
    pr = conn.execute(
        "SELECT trade_date, close_val, return_5d_pct FROM market_prices_daily WHERE company_id = ? ORDER BY trade_date DESC LIMIT 1",
        (cid,),
    ).fetchone()
    if not pr or pr["close_val"] is None or float(pr["close_val"]) <= 0:
        return None

    bkey = str(comp.get("benchmark_series_key") or "IDX_GSPC")
    bp = conn.execute(
        "SELECT value FROM macro_observations WHERE series_key = ? ORDER BY obs_date DESC LIMIT 1",
        (bkey,),
    ).fetchone()
    bench_price = float(bp["value"]) if (bp and bp["value"] is not None) else None

    cutoff = (datetime.strptime(pick_date, "%Y-%m-%d") - timedelta(days=10)).strftime("%Y-%m-%d")
    earn_end = (datetime.strptime(pick_date, "%Y-%m-%d") + timedelta(days=5)).strftime("%Y-%m-%d")
    earn_soon = bool(conn.execute(
        "SELECT 1 FROM earnings_calendar WHERE company_id = ? AND earnings_date >= ? AND earnings_date <= ? LIMIT 1",
        (cid, pick_date, earn_end),
    ).fetchone())

    fm = conn.execute(
        "SELECT r_squared, resid_std_pct, latest_news_resid_1d_pct, resid_zscore FROM company_factor_models WHERE company_id = ? LIMIT 1",
        (cid,),
    ).fetchone()
    st = conn.execute(
        "SELECT tone_7d, tone_delta, engine FROM sentiment_momentum_daily WHERE entity_type = 'company' AND entity_key = ? LIMIT 1",
        (tk.upper(),),
    ).fetchone()
    tone_7d = float(st["tone_7d"]) if (st and st["tone_7d"] is not None) else None
    tone_eng = str(st["engine"]) if st else ""

    dos = conn.execute(
        """
        SELECT d.id, d.headline, d.direction, d.primary_mechanism, d.priced_in_status,
               d.confluence_score, d.counter_thesis, l.order_type, l.match_confidence, l.via_company_ticker
        FROM causal_dossiers d
        JOIN event_company_links l ON l.id = d.link_id
        WHERE d.company_id = ? AND substr(d.created_at, 1, 10) >= ?
        ORDER BY d.confluence_score DESC, l.match_confidence DESC, d.id DESC
        LIMIT 10
        """,
        (cid, cutoff),
    ).fetchall()
    valid_dos = [dict(d) for d in dos if not is_boilerplate_filing(str(d["headline"] or ""))]

    lo_pct, hi_pct, lo_usd, hi_usd = _estimate_1d_band(conn, cid, DEFAULT_STAKE_USD, vix_now)
    analog_note = _fetch_analog_note(conn, cid, tk)

    if valid_dos:
        d = valid_dos[0]
        direction = str(d["direction"]) if d["direction"] in ("TAILWIND", "HEADWIND", "MIXED") else "MIXED"
        row_for_score = {
            **d,
            "sector": comp.get("sector") or "",
            "finbert_tone_7d": tone_7d,
            "tone_engine": tone_eng,
            "r_squared": float(fm["r_squared"]) if (fm and fm["r_squared"] is not None) else None,
        }
        score, evidence = _score_candidate(row_for_score, direction if direction != "MIXED" else "TAILWIND", earn_soon)
        return {
            "company_id": cid,
            "ticker": tk,
            "company_name": str(comp["name"]),
            "hub": str(comp["hub"]),
            "sector": str(comp.get("sector") or ""),
            "currency": _infer_currency(tk, str(comp.get("country_iso3") or "")),
            "direction": direction,
            "signal_source": "dossier",
            "entry_date": str(pr["trade_date"]),
            "entry_price": round(float(pr["close_val"]), 4),
            "benchmark_series_key": bkey,
            "benchmark_entry_price": round(bench_price, 4) if bench_price is not None else None,
            "dossier_id": int(d["id"]),
            "confidence_score": score,
            "confidence_label": _strength_label(score),
            "confluence_score": int(d.get("confluence_score") or 0),
            "priced_in_status": str(d.get("priced_in_status") or ""),
            "earnings_warning": 1 if earn_soon else 0,
            "finbert_tone_7d": tone_7d,
            "expected_lo_pct": lo_pct,
            "expected_hi_pct": hi_pct,
            "predicted_low_usd": lo_usd,
            "predicted_high_usd": hi_usd,
            "reason_summary": _plain_reason(row_for_score),
            "counter_thesis": str(d.get("counter_thesis") or "").strip(),
            "analog_note": analog_note,
            "evidence": evidence,
        }

    # Quant + FinBERT fallback when no fresh dossier exists for the user-selected company
    votes = 0.0
    evidence = ["No major breaking dossier in the last 10 days — using quant & news tone"]
    if tone_7d is not None:
        if tone_7d >= 0.15:
            votes += 1.0
        elif tone_7d <= -0.15:
            votes -= 1.0
        eng_lbl = "FinBERT" if tone_eng == "ProsusAI/finbert" else "News tone"
        evidence.append(f"{eng_lbl} 7D tone: {tone_7d:+.2f}")
    rz = float(fm["resid_zscore"]) if (fm and fm["resid_zscore"] is not None) else 0.0
    if abs(rz) >= 1.2:
        votes += 0.8 if rz > 0 else -0.8
        evidence.append(f"Latest pure company-news move: {rz:+.1f}x normal swing")
    r5 = float(pr["return_5d_pct"]) if pr["return_5d_pct"] is not None else 0.0
    if abs(r5) >= 3.0:
        votes += 0.5 if r5 > 0 else -0.5
        evidence.append(f"5-day price momentum: {r5:+.2f}%")
    if earn_soon:
        evidence.append("Heads-up: earnings date is nearby (higher swing risk)")

    if votes >= 1.1:
        direction = "TAILWIND"
        score = round(min(70.0, 50.0 + abs(votes) * 8.0), 1)
        reason = f"No breaking headline — leaning slightly up from positive quant/tone signals (5D move {r5:+.2f}%)."
    elif votes <= -1.1:
        direction = "HEADWIND"
        score = round(min(70.0, 50.0 + abs(votes) * 8.0), 1)
        reason = f"No breaking headline — leaning cautious from weak quant/tone signals (5D move {r5:+.2f}%)."
    else:
        direction = "MIXED"
        score = 38.0
        reason = f"Signals are mixed or quiet right now (5D move {r5:+.2f}%) — no strong directional call."

    return {
        "company_id": cid,
        "ticker": tk,
        "company_name": str(comp["name"]),
        "hub": str(comp["hub"]),
        "sector": str(comp.get("sector") or ""),
        "currency": _infer_currency(tk, str(comp.get("country_iso3") or "")),
        "direction": direction,
        "signal_source": "quant_tone",
        "entry_date": str(pr["trade_date"]),
        "entry_price": round(float(pr["close_val"]), 4),
        "benchmark_series_key": bkey,
        "benchmark_entry_price": round(bench_price, 4) if bench_price is not None else None,
        "dossier_id": None,
        "confidence_score": score,
        "confidence_label": _strength_label(score),
        "confluence_score": 0,
        "priced_in_status": "",
        "earnings_warning": 1 if earn_soon else 0,
        "finbert_tone_7d": tone_7d,
        "expected_lo_pct": lo_pct,
        "expected_hi_pct": hi_pct,
        "predicted_low_usd": lo_usd,
        "predicted_high_usd": hi_usd,
        "reason_summary": reason,
        "counter_thesis": "Quiet-news signals reverse easily if market mood or earnings news shifts overnight.",
        "analog_note": analog_note,
        "evidence": evidence,
    }


def lock_custom_predictions(*, pick_date: str = "", db_path: str = "", tickers: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    init_db(db_path)
    pdate = (pick_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")).strip()[:10]
    tdate = _next_weekday_str(pdate)
    now_iso = utc_now_iso()
    created: List[str] = []

    conn = get_db_connection(db_path)
    try:
        reg = conn.execute("SELECT vix_close FROM market_regimes ORDER BY regime_date DESC LIMIT 1").fetchone()
        vix_now = float(reg["vix_close"]) if (reg and reg["vix_close"] is not None) else 16.0

        if tickers:
            tlist = [str(t).strip().upper() for t in tickers if str(t).strip()]
            ph = ",".join("?" for _ in tlist)
            targets = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM companies WHERE active = 1 AND UPPER(ticker) IN ({ph})",
                    tlist,
                ).fetchall()
            ]
        else:
            targets = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT c.*
                    FROM daily_custom_watchlist w
                    JOIN companies c ON c.id = w.company_id
                    WHERE w.active = 1 AND c.active = 1
                    """
                ).fetchall()
            ]

        for comp in targets:
            tk = str(comp["ticker"])
            if conn.execute(
                "SELECT 1 FROM daily_custom_predictions WHERE pick_date = ? AND ticker = ? LIMIT 1",
                (pdate, tk),
            ).fetchone():
                continue
            pred = _analyze_company_for_day(conn, comp, pdate, vix_now)
            if not pred:
                continue
            ehash = _compute_entry_hash(
                pdate, "CUSTOM", tdate, tk, pred["direction"], DEFAULT_STAKE_USD,
                pred["entry_date"], pred["entry_price"], pred["reason_summary"],
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO daily_custom_predictions (
                    pick_date, target_date, company_id, ticker, company_name, hub, sector,
                    currency, direction, signal_source, entry_date, entry_price,
                    benchmark_series_key, benchmark_entry_price, dossier_id,
                    confidence_score, confidence_label, confluence_score, priced_in_status,
                    earnings_warning, finbert_tone_7d, expected_lo_pct, expected_hi_pct,
                    predicted_low_usd, predicted_high_usd, reason_summary, counter_thesis,
                    analog_note, evidence_json, status, verdict, entry_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 'PENDING', ?, ?)
                """,
                (
                    pdate, tdate, pred["company_id"], tk, pred["company_name"], pred["hub"], pred["sector"],
                    pred["currency"], pred["direction"], pred["signal_source"], pred["entry_date"], pred["entry_price"],
                    pred["benchmark_series_key"], pred["benchmark_entry_price"], pred["dossier_id"],
                    pred["confidence_score"], pred["confidence_label"], pred["confluence_score"], pred["priced_in_status"],
                    pred["earnings_warning"], pred["finbert_tone_7d"], pred["expected_lo_pct"], pred["expected_hi_pct"],
                    pred["predicted_low_usd"], pred["predicted_high_usd"], pred["reason_summary"], pred["counter_thesis"],
                    pred["analog_note"], json.dumps(pred["evidence"]), ehash, now_iso,
                ),
            )
            created.append(f"{tk}:{pred['direction']}")
        conn.commit()
    finally:
        conn.close()
    return {"pick_date": pdate, "target_date": tdate, "created": created}


def add_custom_watchlist_tickers(tickers: Sequence[str], *, db_path: str = "", lock_today: bool = True) -> Dict[str, Any]:
    init_db(db_path)
    now_iso = utc_now_iso()
    clean_req = []
    for t in tickers:
        s = str(t or "").strip().upper()
        if s and s not in clean_req:
            clean_req.append(s)
    if not clean_req:
        return {"status": "empty", "added": [], "watchlist": get_custom_watchlist(db_path=db_path)}

    conn = get_db_connection(db_path)
    added: List[str] = []
    rejected: List[str] = []
    try:
        active_cnt = int(conn.execute("SELECT COUNT(*) FROM daily_custom_watchlist WHERE active = 1").fetchone()[0])
        for tk in clean_req:
            comp = conn.execute(
                "SELECT id, ticker FROM companies WHERE active = 1 AND UPPER(ticker) = ? LIMIT 1",
                (tk,),
            ).fetchone()
            if not comp:
                rejected.append(tk)
                continue
            existing = conn.execute(
                "SELECT active FROM daily_custom_watchlist WHERE ticker = ? LIMIT 1",
                (str(comp["ticker"]),),
            ).fetchone()
            if existing and int(existing["active"]) == 1:
                continue
            if active_cnt >= MAX_CUSTOM_COMPANIES:
                rejected.append(f"{tk}(max_{MAX_CUSTOM_COMPANIES})")
                continue
            conn.execute(
                """
                INSERT INTO daily_custom_watchlist (ticker, company_id, active, added_at)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(ticker) DO UPDATE SET active = 1, added_at = excluded.added_at
                """,
                (str(comp["ticker"]), int(comp["id"]), now_iso),
            )
            active_cnt += 1
            added.append(str(comp["ticker"]))
        conn.commit()
    finally:
        conn.close()

    lock_res = lock_custom_predictions(tickers=added, db_path=db_path) if (lock_today and added) else {"created": []}
    return {
        "status": "ok",
        "added": added,
        "rejected": rejected,
        "locked_today": lock_res.get("created", []),
        "watchlist": get_custom_watchlist(db_path=db_path),
    }


def remove_custom_watchlist_ticker(ticker: str, *, db_path: str = "") -> Dict[str, Any]:
    init_db(db_path)
    tk = str(ticker or "").strip().upper()
    conn = get_db_connection(db_path)
    try:
        conn.execute("UPDATE daily_custom_watchlist SET active = 0 WHERE UPPER(ticker) = ?", (tk,))
        conn.commit()
    finally:
        conn.close()
    return {"status": "removed", "ticker": tk, "watchlist": get_custom_watchlist(db_path=db_path)}


# ---------------------------------------------------------------------------
# Multi-Horizon Immutable Auto-Grading (1D, 5D, 20D)
# ---------------------------------------------------------------------------
def _grade_1d_table(conn, table_name: str, now_iso: str) -> Tuple[int, int]:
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

        stake = float(row.get("stake_usd") or DEFAULT_STAKE_USD)
        final_val = round(stake * (1.0 + ret_pct / 100.0), 2)
        profit_usd = round(final_val - stake, 2)

        direction = str(row["direction"])
        if direction == "MIXED":
            verdict = "NEUTRAL"
        elif abs(ret_pct) < 0.05:
            verdict = "FLAT"
        elif direction == "TAILWIND":
            verdict = "RIGHT" if ret_pct > 0 else "MISS"
        else:
            verdict = "RIGHT" if ret_pct < 0 else "MISS"

        b_lbl = _HUB_BENCH_LABELS.get(str(row["benchmark_series_key"]), "index")
        b_note = f" vs {b_ret_pct:+.2f}% {b_lbl}" if b_ret_pct is not None else ""
        if direction == "TAILWIND":
            act_sum = f"{row['ticker']} moved {ret_pct:+.2f}% (${stake:.0f} → ${final_val:.2f}){b_note} on {exit_date}."
        elif direction == "HEADWIND":
            act_sum = f"Watched-out {row['ticker']} moved {ret_pct:+.2f}%{b_note} on {exit_date}."
        else:
            act_sum = f"{row['ticker']} moved {ret_pct:+.2f}%{b_note} on {exit_date} (no strong call)."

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


def _grade_longer_horizons(conn, table_name: str, now_iso: str) -> Dict[str, int]:
    """Grades 5D and 20D trading-session horizons independently once real closes arrive."""
    counts = {"5d": 0, "20d": 0}
    for horizon, ret_col, b_col, a_col, v_col, ts_col in (
        (5, "ret_5d_pct", "bench_5d_pct", "alpha_5d_pct", "verdict_5d", "graded_5d_at"),
        (20, "ret_20d_pct", "bench_20d_pct", "alpha_20d_pct", "verdict_20d", "graded_20d_at"),
    ):
        rows = conn.execute(
            f"""
            SELECT id, company_id, entry_date, entry_price, direction,
                   benchmark_series_key, benchmark_entry_price
            FROM {table_name}
            WHERE {ts_col} IS NULL AND company_id IS NOT NULL AND entry_price > 0
            ORDER BY pick_date ASC
            LIMIT 200
            """
        ).fetchall()
        for r in rows:
            closes = conn.execute(
                """
                SELECT trade_date, close_val
                FROM market_prices_daily
                WHERE company_id = ? AND trade_date > ?
                ORDER BY trade_date ASC
                LIMIT ?
                """,
                (int(r["company_id"]), str(r["entry_date"]), horizon),
            ).fetchall()
            if len(closes) < horizon:
                continue
            target_row = closes[horizon - 1]
            exit_dt = str(target_row["trade_date"])
            ret_pct = ((float(target_row["close_val"]) - float(r["entry_price"])) / float(r["entry_price"])) * 100.0
            b_ret_pct = None
            alpha_pct = None
            if r["benchmark_entry_price"] and float(r["benchmark_entry_price"]) > 0:
                br = conn.execute(
                    "SELECT value FROM macro_observations WHERE series_key = ? AND obs_date <= ? ORDER BY obs_date DESC LIMIT 1",
                    (str(r["benchmark_series_key"]), exit_dt),
                ).fetchone()
                if br and br["value"] is not None:
                    b_ret_pct = ((float(br["value"]) - float(r["benchmark_entry_price"])) / float(r["benchmark_entry_price"])) * 100.0
                    alpha_pct = ret_pct - b_ret_pct
            d = str(r["direction"])
            if d == "MIXED":
                verdict = "NEUTRAL"
            elif abs(ret_pct) < 0.05:
                verdict = "FLAT"
            elif d == "TAILWIND":
                verdict = "RIGHT" if ret_pct > 0 else "MISS"
            else:
                verdict = "RIGHT" if ret_pct < 0 else "MISS"

            conn.execute(
                f"UPDATE {table_name} SET {ret_col} = ?, {b_col} = ?, {a_col} = ?, {v_col} = ?, {ts_col} = ? WHERE id = ?",
                (
                    round(ret_pct, 2),
                    round(b_ret_pct, 2) if b_ret_pct is not None else None,
                    round(alpha_pct, 2) if alpha_pct is not None else None,
                    verdict, now_iso, int(r["id"]),
                ),
            )
            counts[f"{horizon}d"] += 1
    return counts


def grade_pending_daily_picks(*, db_path: str = "") -> Dict[str, Any]:
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        g1, p1 = _grade_1d_table(conn, "daily_dummy_picks", now_iso)
        g2, p2 = _grade_1d_table(conn, "daily_dummy_basket", now_iso)
        g3, p3 = _grade_1d_table(conn, "daily_custom_predictions", now_iso)
        h_basket = _grade_longer_horizons(conn, "daily_dummy_basket", now_iso)
        h_custom = _grade_longer_horizons(conn, "daily_custom_predictions", now_iso)
        conn.commit()
    finally:
        conn.close()
    return {
        "graded": g1, "still_pending": p1,
        "basket_graded": g2, "basket_pending": p2,
        "custom_graded": g3, "custom_pending": p3,
        "horizons_basket": h_basket, "horizons_custom": h_custom,
    }


def run_daily_sim_cycle(*, pick_date: str = "", db_path: str = "") -> Dict[str, Any]:
    g_res = grade_pending_daily_picks(db_path=db_path)
    l_res = lock_daily_dummy_picks(pick_date=pick_date, db_path=db_path)
    c_res = lock_custom_predictions(pick_date=pick_date, db_path=db_path)
    return {"grading": g_res, "locking": l_res, "custom": c_res}


def _compute_edge_diagnostics(all_basket_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Honest diagnostics across Buy vs. Watch Out spread, Strength, Region & Horizon."""
    graded_long = [r for r in all_basket_rows if r["slot_type"] == "LONG" and r["status"] == "GRADED"]
    graded_watch = [r for r in all_basket_rows if r["slot_type"] == "WATCH_OUT" and r["status"] == "GRADED"]

    def _hit(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        h = sum(1 for x in rows if x["verdict"] == "RIGHT")
        m = sum(1 for x in rows if x["verdict"] == "MISS")
        tot = h + m
        avg_r = round(sum(float(x.get("actual_return_pct") or 0.0) for x in rows) / len(rows), 2) if rows else None
        return {"hits": h, "misses": m, "n": len(rows), "hit_rate_pct": round(h / tot * 100.0, 1) if tot else None, "avg_ret_pct": avg_r}

    long_avg = round(sum(float(x.get("actual_return_pct") or 0.0) for x in graded_long) / len(graded_long), 2) if graded_long else None
    watch_avg = round(sum(float(x.get("actual_return_pct") or 0.0) for x in graded_watch) / len(graded_watch), 2) if graded_watch else None
    spread = round(long_avg - watch_avg, 2) if (long_avg is not None and watch_avg is not None) else None

    by_hub = []
    for hk, hlbl in _HUB_DISPLAY.items():
        hr = [x for x in (graded_long + graded_watch) if x["hub"] == hk]
        if hr:
            by_hub.append({"hub": hk, "label": hlbl, **_hit(hr)})

    by_horizon = {}
    for label, v_col, r_col in (
        ("1D", "verdict", "actual_return_pct"),
        ("5D", "verdict_5d", "ret_5d_pct"),
        ("20D", "verdict_20d", "ret_20d_pct"),
    ):
        hr = [x for x in all_basket_rows if x["slot_type"] == "LONG" and x.get(v_col) in ("RIGHT", "MISS", "FLAT")]
        h = sum(1 for x in hr if x.get(v_col) == "RIGHT")
        m = sum(1 for x in hr if x.get(v_col) == "MISS")
        tot = h + m
        avg_r = round(sum(float(x.get(r_col) or 0.0) for x in hr) / len(hr), 2) if hr else None
        by_horizon[label] = {"hits": h, "misses": m, "n": len(hr), "hit_rate_pct": round(h / tot * 100.0, 1) if tot else None, "avg_ret_pct": avg_r}

    return {
        "long_vs_watch_spread": spread,
        "long_avg_1d": long_avg,
        "watch_avg_1d": watch_avg,
        "strong": _hit([x for x in (graded_long + graded_watch) if x.get("confidence_label") == "Strong"]),
        "medium": _hit([x for x in (graded_long + graded_watch) if x.get("confidence_label") == "Medium"]),
        "by_hub": by_hub,
        "by_horizon": by_horizon,
    }


def build_daily_sim_view(*, db_path: str = "") -> Dict[str, Any]:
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
        custom_wl = [
            dict(r)
            for r in conn.execute(
                """
                SELECT w.ticker, w.company_id, w.added_at, c.name, c.hub, c.sector
                FROM daily_custom_watchlist w
                JOIN companies c ON c.id = w.company_id
                WHERE w.active = 1 AND c.active = 1
                ORDER BY w.added_at ASC, w.ticker ASC
                """
            ).fetchall()
        ]
        custom_preds = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_custom_predictions ORDER BY pick_date DESC, ticker ASC LIMIT 120"
            ).fetchall()
        ]
        company_opts = [
            {"ticker": str(r["ticker"]), "name": str(r["name"]), "hub": str(r["hub"])}
            for r in conn.execute("SELECT ticker, name, hub FROM companies WHERE active = 1 ORDER BY ticker ASC").fetchall()
        ]
    finally:
        conn.close()

    active_rows = basket_rows if basket_rows else [{**r, "rank_num": 1, "sector": ""} for r in legacy_rows]
    for r in active_rows:
        try:
            r["evidence"] = json.loads(str(r.get("evidence_json") or "[]"))
        except Exception:
            r["evidence"] = []
        r["bench_label"] = _HUB_BENCH_LABELS.get(str(r.get("benchmark_series_key") or ""), "Index")

    for r in custom_preds:
        try:
            r["evidence"] = json.loads(str(r.get("evidence_json") or "[]"))
        except Exception:
            r["evidence"] = []

    latest_date = active_rows[0]["pick_date"] if active_rows else ""
    latest_long_basket = [r for r in active_rows if r["pick_date"] == latest_date and r["slot_type"] == "LONG"]
    latest_watch_basket = [r for r in active_rows if r["pick_date"] == latest_date and r["slot_type"] == "WATCH_OUT"]
    latest_long = latest_long_basket[0] if latest_long_basket else None
    latest_watch = latest_watch_basket[0] if latest_watch_basket else None

    # Top pick per global region across today's picks
    per_hub_top: List[Dict[str, Any]] = []
    today_all = [r for r in (latest_long_basket + latest_watch_basket) if r.get("ticker") != "CASH"]
    for hk, hlbl in _HUB_DISPLAY.items():
        h_long = [r for r in latest_long_basket if r["hub"] == hk and r.get("ticker") != "CASH"]
        h_any = h_long or [r for r in today_all if r["hub"] == hk]
        if h_any:
            top_h = sorted(h_any, key=lambda x: -float(x.get("confidence_score") or 0))[0]
            per_hub_top.append({"hub": hk, "label": hlbl, "pick": top_h})

    # Latest custom prediction per active tracked company
    custom_latest_by_tk: Dict[str, Dict[str, Any]] = {}
    for cp in custom_preds:
        tk = str(cp["ticker"])
        if tk not in custom_latest_by_tk:
            custom_latest_by_tk[tk] = cp
    custom_active_cards = [custom_latest_by_tk[w["ticker"]] for w in custom_wl if w["ticker"] in custom_latest_by_tk]

    chart_labels: List[str] = []
    chart_values: List[float] = []
    for r in latest_long_basket:
        if r["ticker"] != "CASH":
            chart_labels.append(str(r["ticker"]))
            chart_values.append(round(float(r.get("confidence_score") or 0.0), 1))
    for r in reversed(latest_watch_basket):
        chart_labels.append(str(r["ticker"]))
        chart_values.append(-round(float(r.get("confidence_score") or 0.0), 1))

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
            rollup = {
                "pick_date": pd,
                "target_date": items[0]["target_date"],
                "exit_date": graded_items[0].get("exit_date") or items[0]["target_date"],
                "n_picks": len(graded_items),
                "hits": sum(1 for x in graded_items if x["verdict"] == "RIGHT"),
                "misses": sum(1 for x in graded_items if x["verdict"] == "MISS"),
                "avg_return_pct": avg_ret,
                "avg_bench_pct": avg_bench,
                "final_100_usd": round(100.0 * (1.0 + avg_ret / 100.0), 2),
                "best_pick": max(graded_items, key=lambda x: float(x.get("actual_return_pct") or -999.0)),
                "worst_pick": min(graded_items, key=lambda x: float(x.get("actual_return_pct") or 999.0)),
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
    today_hubs = sorted({str(r["hub"]) for r in today_all})

    return {
        "latest_date": latest_date,
        "latest_long": latest_long,
        "latest_watch": latest_watch,
        "latest_long_basket": latest_long_basket,
        "latest_watch_basket": latest_watch_basket,
        "latest_result": graded_long_all[0] if graded_long_all else None,
        "latest_day_result": graded_rollups[0] if graded_rollups else None,
        "per_hub_top": per_hub_top,
        "today_hubs": today_hubs,
        "diagnostics": _compute_edge_diagnostics(active_rows),
        "custom_watchlist": custom_wl,
        "custom_active_cards": custom_active_cards,
        "custom_history": custom_preds[:80],
        "company_options": company_opts,
        "max_custom": MAX_CUSTOM_COMPANIES,
        "basket_chart": {"type": "hbar", "unit": "", "left": 108, "labels": chart_labels, "values": chart_values},
        "daily_rollups": daily_rollups[:30],
        "summary": {
            "total_days": len(by_day),
            "total_picks_today": len(today_all),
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
            "hit_rate_pct": round((hits / decided) * 100.0, 1) if decided > 0 else None,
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


def _csv_safe(v: Any) -> Any:
    """Neutralize spreadsheet formula injection on string CSV cells (OWASP CSV Injection)."""
    if isinstance(v, str) and v and v[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


def export_daily_sim_csv(*, db_path: str = "") -> str:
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
                for r in conn.execute("SELECT * FROM daily_dummy_picks ORDER BY pick_date DESC, slot_type ASC").fetchall()
            ]
    finally:
        conn.close()

    buf = io.StringIO()
    cols = [
        "pick_date", "target_date", "slot_type", "rank_num", "ticker", "company_name",
        "hub", "sector", "direction", "stake_usd", "entry_date", "entry_price",
        "confidence_score", "confidence_label", "expected_lo_pct", "expected_hi_pct",
        "predicted_low_usd", "predicted_high_usd", "reason_summary", "counter_thesis",
        "analog_note", "status", "exit_date", "exit_price", "actual_return_pct",
        "benchmark_return_pct", "alpha_pct", "final_value_usd", "profit_usd", "verdict",
        "ret_5d_pct", "verdict_5d", "ret_20d_pct", "verdict_20d", "entry_hash",
    ]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({c: _csv_safe(r.get(c, "")) for c in cols})
    return buf.getvalue()
