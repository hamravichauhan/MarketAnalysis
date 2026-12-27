"""
Causal Lab — Phase 2 (Tier B) Global 48-Company Daily OHLCV, Priced-In Engine,
ATR-14 Volatility Normalization & Earnings-Week Confounder Checker.

Uses live-verified Yahoo Finance v8 Chart JSON across all 5 global trading hubs.
"""

import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from connectors import fetch_json_cached
from db import get_db_connection, init_db, utc_now_iso


def compute_equity_metrics(
    bars: List[Dict[str, Any]],
    bench_5d_by_date: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """
    Enriches chronological OHLCV bars with:
    - return_1d_pct, return_5d_pct ("Already Priced-In?" baseline)
    - excess_5d_vs_bench_pct (stock 5d return minus hub benchmark 5d return)
    - atr_14_pct (14-day Average True Range as % of close)
    - vol_ratio_20d (today's volume / trailing 20d average volume)
    """
    pts = sorted(bars, key=lambda b: b["trade_date"])
    bench_map = bench_5d_by_date or {}
    true_ranges: List[float] = []
    volumes: List[Optional[float]] = []

    for i, b in enumerate(pts):
        close = float(b["close_val"])
        high = float(b["high_val"]) if b.get("high_val") is not None else close
        low = float(b["low_val"]) if b.get("low_val") is not None else close
        vol = float(b["volume"]) if b.get("volume") is not None else None
        volumes.append(vol)

        r1 = None
        r5 = None
        if i >= 1 and float(pts[i - 1]["close_val"]) > 0:
            prev_c = float(pts[i - 1]["close_val"])
            r1 = round(((close - prev_c) / prev_c) * 100.0, 4)
            tr = max(high - low, abs(high - prev_c), abs(low - prev_c))
        else:
            tr = max(0.0, high - low)
        true_ranges.append(tr)

        if i >= 5 and float(pts[i - 5]["close_val"]) > 0:
            c5 = float(pts[i - 5]["close_val"])
            r5 = round(((close - c5) / c5) * 100.0, 4)

        excess_5d = None
        if r5 is not None and b["trade_date"] in bench_map and bench_map[b["trade_date"]] is not None:
            excess_5d = round(r5 - float(bench_map[b["trade_date"]]), 4)

        atr_14_pct = None
        if i >= 13 and close > 0:
            atr_14 = sum(true_ranges[i - 13 : i + 1]) / 14.0
            atr_14_pct = round((atr_14 / close) * 100.0, 4)

        vol_ratio = None
        if vol is not None and vol > 0 and i >= 10:
            prev_vols = [v for v in volumes[max(0, i - 20) : i] if v is not None and v > 0]
            if len(prev_vols) >= 8:
                avg_v = sum(prev_vols) / len(prev_vols)
                if avg_v > 0:
                    vol_ratio = round(vol / avg_v, 3)

        b["return_1d_pct"] = r1
        b["return_5d_pct"] = r5
        b["excess_5d_vs_bench_pct"] = excess_5d
        b["atr_14_pct"] = atr_14_pct
        b["vol_ratio_20d"] = vol_ratio

        # 200-day SMA trend & 52-week high distance (Phase 4A 5-year depth)
        sma_200 = None
        dist_200d = None
        if i >= 199:
            sma_200 = round(sum(float(pts[k]["close_val"]) for k in range(i - 199, i + 1)) / 200.0, 4)
            if sma_200 > 0:
                dist_200d = round(((close - sma_200) / sma_200) * 100.0, 2)
        hi_win_start = max(0, i - 251)
        max_52w = max(float(pts[k].get("high_val") or pts[k]["close_val"]) for k in range(hi_win_start, i + 1))
        pct_from_hi = round(((close - max_52w) / max_52w) * 100.0, 2) if max_52w > 0 else None

        b["sma_200"] = sma_200
        b["dist_200d_pct"] = dist_200d
        b["pct_from_52w_high"] = pct_from_hi
    return pts


def parse_yahoo_equity_ohlcv(payload: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parses Yahoo v8 Chart JSON (with events=earn) into daily OHLCV bars + earnings dates."""
    if not isinstance(payload, dict):
        return [], []
    results = ((payload.get("chart") or {}).get("result")) or []
    if not results or not isinstance(results[0], dict):
        return [], []
    r0 = results[0]
    timestamps = r0.get("timestamp") or []
    quotes = ((r0.get("indicators") or {}).get("quote")) or []
    if not timestamps or not quotes or not isinstance(quotes[0], dict):
        return [], []
    q0 = quotes[0]
    opens = q0.get("open") or []
    highs = q0.get("high") or []
    lows = q0.get("low") or []
    closes = q0.get("close") or []
    vols = q0.get("volume") or []

    by_date: Dict[str, Dict[str, Any]] = {}
    for idx, ts in enumerate(timestamps):
        if ts is None or idx >= len(closes) or closes[idx] is None:
            continue
        try:
            tdate = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
            c_val = round(float(closes[idx]), 4)
        except Exception:
            continue
        if c_val <= 0:
            continue
        by_date[tdate] = {
            "trade_date": tdate,
            "open_val": round(float(opens[idx]), 4) if idx < len(opens) and opens[idx] is not None else None,
            "high_val": round(float(highs[idx]), 4) if idx < len(highs) and highs[idx] is not None else None,
            "low_val": round(float(lows[idx]), 4) if idx < len(lows) and lows[idx] is not None else None,
            "close_val": c_val,
            "volume": float(vols[idx]) if idx < len(vols) and vols[idx] is not None else None,
        }

    # Optional earnings timestamps if present in Yahoo events block
    earn_dates: List[str] = []
    ev_block = r0.get("events") or {}
    if isinstance(ev_block, dict):
        for ek in ("earnings", "earn"):
            eb = ev_block.get(ek)
            if isinstance(eb, dict):
                for _k, obj in eb.items():
                    if isinstance(obj, dict) and obj.get("date"):
                        try:
                            ed = datetime.fromtimestamp(int(obj["date"]), tz=timezone.utc).strftime("%Y-%m-%d")
                            earn_dates.append(ed)
                        except Exception:
                            pass

    return sorted(by_date.values(), key=lambda x: x["trade_date"]), sorted(set(earn_dates))


def classify_priced_in_status(
    return_5d_pct: Optional[float],
    excess_5d_pct: Optional[float],
    atr_14_pct: Optional[float],
    direction: str = "TAILWIND",
) -> str:
    """
    Deterministic "Already Priced-In?" classifier:
    Flags ALREADY_PRICED_IN when the stock already moved strongly (>3.5% or >1.8x ATR-14)
    in the thesis direction over the prior 5 trading days before the news arrived.
    """
    if return_5d_pct is None:
        return "UNKNOWN"
    ref_move = float(excess_5d_pct) if excess_5d_pct is not None else float(return_5d_pct)
    aligned_move = ref_move if direction == "TAILWIND" else (-ref_move if direction == "HEADWIND" else abs(ref_move))
    atr_thresh = max(3.5, float(atr_14_pct or 2.0) * 1.8)
    partial_thresh = max(1.8, float(atr_14_pct or 2.0) * 0.9)

    if aligned_move >= atr_thresh:
        return "ALREADY_PRICED_IN"
    if aligned_move >= partial_thresh:
        return "PARTIALLY_PRICED"
    return "FRESH"


def is_within_earnings_window(
    company_id: int,
    ref_date: str,
    *,
    window_days: int = 7,
    db_path: str = "",
) -> Tuple[bool, str]:
    """
    Checks if `ref_date` (YYYY-MM-DD) falls within +/- `window_days` calendar days (~5 trading days)
    of any known earnings filing/release date for `company_id`.
    """
    init_db(db_path)
    try:
        ref_dt = datetime.fromisoformat(str(ref_date)[:10])
    except ValueError:
        return False, ""

    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT earnings_date FROM earnings_calendar WHERE company_id = ?",
            (company_id,),
        ).fetchall()
        for r in rows:
            ed = str(r["earnings_date"])[:10]
            try:
                e_dt = datetime.fromisoformat(ed)
                if abs((ref_dt - e_dt).days) <= window_days:
                    return True, ed
            except ValueError:
                continue
    finally:
        conn.close()
    return False, ""


def ingest_all_company_prices(*, db_path: str = "", ttl_minutes: int = 60) -> Dict[str, Any]:
    """Fetches daily OHLCV for all 48 watchlist companies concurrently and computes Tier B market metrics."""
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        companies = [
            dict(r)
            for r in conn.execute(
                "SELECT id, ticker, benchmark_series_key FROM companies WHERE active = 1 ORDER BY ticker ASC"
            ).fetchall()
        ]
        bench_rows = conn.execute(
            "SELECT series_key, obs_date, change_5d_pct FROM macro_observations WHERE change_5d_pct IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()

    bench_lookup: Dict[str, Dict[str, float]] = {}
    for br in bench_rows:
        bench_lookup.setdefault(str(br["series_key"]), {})[str(br["obs_date"])] = float(br["change_5d_pct"])

    def _fetch_one(c: Dict[str, Any]):
        ticker = str(c["ticker"])
        enc = urllib.parse.quote(ticker, safe="")
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?range=5y&interval=1d&events=earn"
        payload = fetch_json_cached(
            f"yahoo_eq_5y_{ticker}",
            url,
            ttl_minutes=ttl_minutes,
            timeout=14,
            skip_cache=True,
            db_path=db_path,
        )
        bars, earn_dates = parse_yahoo_equity_ohlcv(payload)
        return c, bars, earn_dates

    fetched: List[Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]] = []
    errors: List[str] = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_fetch_one, c) for c in companies]
        for fut in as_completed(futs):
            try:
                c, bars, earn_dates = fut.result()
                if bars:
                    fetched.append((c, bars, earn_dates))
                else:
                    errors.append(f"{c['ticker']}:empty")
            except Exception as exc:
                errors.append(str(exc)[:100])

    bars_written = 0
    earnings_written = 0
    conn = get_db_connection(db_path)
    try:
        for c, bars, earn_dates in fetched:
            cid = int(c["id"])
            bkey = str(c["benchmark_series_key"])
            enriched = compute_equity_metrics(bars, bench_lookup.get(bkey))
            for b in enriched:
                conn.execute(
                    """
                    INSERT INTO market_prices_daily (
                        company_id, trade_date, open_val, high_val, low_val, close_val, volume,
                        return_1d_pct, return_5d_pct, excess_5d_vs_bench_pct, atr_14_pct,
                        vol_ratio_20d, sma_200, dist_200d_pct, pct_from_52w_high, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(company_id, trade_date) DO UPDATE SET
                        open_val = excluded.open_val,
                        high_val = excluded.high_val,
                        low_val = excluded.low_val,
                        close_val = excluded.close_val,
                        volume = excluded.volume,
                        return_1d_pct = excluded.return_1d_pct,
                        return_5d_pct = excluded.return_5d_pct,
                        excess_5d_vs_bench_pct = excluded.excess_5d_vs_bench_pct,
                        atr_14_pct = excluded.atr_14_pct,
                        vol_ratio_20d = excluded.vol_ratio_20d,
                        sma_200 = excluded.sma_200,
                        dist_200d_pct = excluded.dist_200d_pct,
                        pct_from_52w_high = excluded.pct_from_52w_high,
                        fetched_at = excluded.fetched_at
                    """,
                    (
                        cid, b["trade_date"], b["open_val"], b["high_val"], b["low_val"],
                        b["close_val"], b["volume"], b["return_1d_pct"], b["return_5d_pct"],
                        b["excess_5d_vs_bench_pct"], b["atr_14_pct"], b["vol_ratio_20d"],
                        b.get("sma_200"), b.get("dist_200d_pct"), b.get("pct_from_52w_high"), now_iso,
                    ),
                )
                bars_written += 1

            for ed in earn_dates:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO earnings_calendar (
                        company_id, earnings_date, fiscal_quarter, source_authority, confirmed, created_at
                    ) VALUES (?, ?, 'Yahoo Earn', 'YAHOO_V8', 1, ?)
                    """,
                    (cid, ed, now_iso),
                )
                if cur.rowcount > 0:
                    earnings_written += 1
        conn.commit()
    finally:
        conn.close()

    return {
        "companies_updated": len(fetched),
        "bars_written": bars_written,
        "earnings_written": earnings_written,
        "errors": errors,
    }


def get_company_price_history(company_id: int, *, limit: int = 65, db_path: str = "") -> List[Dict[str, Any]]:
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT trade_date, open_val, high_val, low_val, close_val, volume,
                   return_1d_pct, return_5d_pct, excess_5d_vs_bench_pct, atr_14_pct,
                   vol_ratio_20d, sma_200, dist_200d_pct, pct_from_52w_high
            FROM market_prices_daily
            WHERE company_id = ?
            ORDER BY trade_date DESC
            LIMIT ?
            """,
            (company_id, max(5, min(int(limit), 1300))),
        ).fetchall()
        return list(reversed([dict(r) for r in rows]))
    finally:
        conn.close()
