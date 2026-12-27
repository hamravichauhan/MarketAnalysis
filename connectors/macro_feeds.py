"""
Causal Lab — Free Zero-Key Daily Macro, FX & 5-Hub Benchmark Connectors + 20D Shock Detector.

All endpoints live-verified 200 OK:
1. Yahoo Finance v8 Chart JSON: BZ=F (Brent), GC=F (Gold), ^TNX (US 10Y),
   ^GSPC, ^NDX, ^NSEI, ^STOXX50E, ^FTSE, ^N225, ^HSI
2. Frankfurter ECB Daily FX v1: https://api.frankfurter.dev/v1/{start}..{end}?base=USD&symbols=INR,EUR,JPY,GBP,CNY,KRW
3. FRED Zero-Key CSV: https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}
"""

import csv
import io
import math
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import config as _cfg
from connectors import fetch_json_cached, fetch_text_cached
from db import get_db_connection, init_db, utc_now_iso


def _compute_return_and_zscore(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Given chronological [{obs_date, value, ...}], computes:
    - change_1d_pct, change_5d_pct, change_20d_pct
    - zscore_20d (standardized 1-day percentage change over trailing 20 trading days)
    """
    pts = sorted(points, key=lambda p: p["obs_date"])
    daily_rets: List[Optional[float]] = []

    for i, p in enumerate(pts):
        v = float(p["value"])
        c1 = None
        c5 = None
        c20 = None
        if i >= 1 and float(pts[i - 1]["value"]) != 0:
            c1 = round(((v - float(pts[i - 1]["value"])) / abs(float(pts[i - 1]["value"]))) * 100.0, 4)
        if i >= 5 and float(pts[i - 5]["value"]) != 0:
            c5 = round(((v - float(pts[i - 5]["value"])) / abs(float(pts[i - 5]["value"]))) * 100.0, 4)
        if i >= 20 and float(pts[i - 20]["value"]) != 0:
            c20 = round(((v - float(pts[i - 20]["value"])) / abs(float(pts[i - 20]["value"]))) * 100.0, 4)
        daily_rets.append(c1)

        z20 = None
        if c1 is not None and i >= 10:
            window = [r for r in daily_rets[max(0, i - 20):i] if r is not None]
            if len(window) >= 8:
                mean = sum(window) / len(window)
                var = sum((x - mean) ** 2 for x in window) / len(window)
                std = math.sqrt(var)
                if std > 1e-6:
                    z20 = round((c1 - mean) / std, 3)

        p["change_1d_pct"] = c1
        p["change_5d_pct"] = c5
        p["change_20d_pct"] = c20
        p["zscore_20d"] = z20
    return pts


def parse_yahoo_v8_chart(payload: Any) -> List[Dict[str, Any]]:
    """Parses Yahoo Finance v8 chart JSON into chronological daily observation dicts."""
    if not isinstance(payload, dict):
        return []
    results = ((payload.get("chart") or {}).get("result")) or []
    if not results or not isinstance(results[0], dict):
        return []
    r0 = results[0]
    timestamps = r0.get("timestamp") or []
    quotes_list = ((r0.get("indicators") or {}).get("quote")) or []
    if not timestamps or not quotes_list or not isinstance(quotes_list[0], dict):
        return []
    q0 = quotes_list[0]
    closes = q0.get("close") or []
    opens = q0.get("open") or []
    highs = q0.get("high") or []
    lows = q0.get("low") or []
    vols = q0.get("volume") or []

    by_date: Dict[str, Dict[str, Any]] = {}
    for idx, ts in enumerate(timestamps):
        if ts is None or idx >= len(closes) or closes[idx] is None:
            continue
        try:
            dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
            obs_date = dt.strftime("%Y-%m-%d")
            val = round(float(closes[idx]), 4)
        except Exception:
            continue
        by_date[obs_date] = {
            "obs_date": obs_date,
            "value": val,
            "open_val": round(float(opens[idx]), 4) if idx < len(opens) and opens[idx] is not None else None,
            "high_val": round(float(highs[idx]), 4) if idx < len(highs) and highs[idx] is not None else None,
            "low_val": round(float(lows[idx]), 4) if idx < len(lows) and lows[idx] is not None else None,
            "volume": float(vols[idx]) if idx < len(vols) and vols[idx] is not None else None,
        }
    return _compute_return_and_zscore(list(by_date.values()))


def parse_frankfurter_rates(payload: Any) -> Dict[str, List[Dict[str, Any]]]:
    """
    Parses Frankfurter v1 range JSON (base=USD) into series_key -> observations.
    Inverts EUR and GBP into market convention (EUR/USD, GBP/USD).
    """
    if not isinstance(payload, dict):
        return {}
    rates = payload.get("rates") or {}
    if not isinstance(rates, dict):
        return {}

    sym_map = {
        "INR": ("USD_INR", False),
        "EUR": ("EUR_USD", True),
        "JPY": ("USD_JPY", False),
        "GBP": ("USD_GBP", True),
        "CNY": ("USD_CNY", False),
        "KRW": ("USD_KRW", False),
    }
    buckets: Dict[str, List[Dict[str, Any]]] = {v[0]: [] for v in sym_map.values()}

    for day_str in sorted(rates.keys()):
        day_obj = rates[day_str]
        if not isinstance(day_obj, dict):
            continue
        for sym, (skey, invert) in sym_map.items():
            raw = day_obj.get(sym)
            if raw is None:
                continue
            try:
                fv = float(raw)
                if fv <= 0:
                    continue
                val = round((1.0 / fv) if invert else fv, 4)
            except (TypeError, ValueError):
                continue
            buckets[skey].append({
                "obs_date": str(day_str)[:10],
                "value": val,
                "open_val": None,
                "high_val": None,
                "low_val": None,
                "volume": None,
            })

    return {k: _compute_return_and_zscore(v) for k, v in buckets.items() if v}


def parse_fred_csv(csv_text: str, *, max_rows: int = 90) -> List[Dict[str, Any]]:
    """Parses FRED zero-key CSV (`observation_date,VALUE`) tail into observation dicts."""
    if not csv_text or "," not in csv_text:
        return []
    reader = csv.reader(io.StringIO(csv_text))
    header = next(reader, None)
    if not header or len(header) < 2:
        return []
    rows: List[Dict[str, Any]] = []
    for rec in reader:
        if len(rec) < 2:
            continue
        d_str = str(rec[0]).strip()
        v_str = str(rec[1]).strip()
        if not d_str or not v_str or v_str == ".":
            continue
        try:
            fv = round(float(v_str), 4)
        except ValueError:
            continue
        rows.append({
            "obs_date": d_str[:10],
            "value": fv,
            "open_val": None,
            "high_val": None,
            "low_val": None,
            "volume": None,
        })
    return _compute_return_and_zscore(rows[-max_rows:])


def _upsert_series_and_obs(
    conn,
    meta: Dict[str, str],
    source_url: str,
    observations: List[Dict[str, Any]],
    now_iso: str,
) -> int:
    conn.execute(
        """
        INSERT INTO macro_series (series_key, provider, symbol, label, category, hub, unit, source_url, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(series_key) DO UPDATE SET
            provider = excluded.provider,
            symbol = excluded.symbol,
            label = excluded.label,
            category = excluded.category,
            hub = excluded.hub,
            unit = excluded.unit,
            source_url = excluded.source_url,
            updated_at = excluded.updated_at
        """,
        (
            meta["series_key"], meta["provider"], meta["symbol"], meta["label"],
            meta["category"], meta["hub"], meta["unit"], source_url, now_iso,
        ),
    )
    count = 0
    for obs in observations:
        conn.execute(
            """
            INSERT INTO macro_observations (
                series_key, obs_date, value, open_val, high_val, low_val, volume,
                change_1d_pct, change_5d_pct, change_20d_pct, zscore_20d, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(series_key, obs_date) DO UPDATE SET
                value = excluded.value,
                open_val = excluded.open_val,
                high_val = excluded.high_val,
                low_val = excluded.low_val,
                volume = excluded.volume,
                change_1d_pct = excluded.change_1d_pct,
                change_5d_pct = excluded.change_5d_pct,
                change_20d_pct = excluded.change_20d_pct,
                zscore_20d = excluded.zscore_20d,
                fetched_at = excluded.fetched_at
            """,
            (
                meta["series_key"], obs["obs_date"], obs["value"], obs.get("open_val"),
                obs.get("high_val"), obs.get("low_val"), obs.get("volume"),
                obs.get("change_1d_pct"), obs.get("change_5d_pct"),
                obs.get("change_20d_pct"), obs.get("zscore_20d"), now_iso,
            ),
        )
        count += 1
    return count


def ingest_all_macro_series(*, db_path: str = "", ttl_minutes: int = 30) -> Dict[str, Any]:
    """Fetches & persists Yahoo v8 commodities/rates/benchmarks, Frankfurter ECB FX, and FRED CSV."""
    init_db(db_path)
    now_iso = utc_now_iso()
    by_key = {m["series_key"]: m for m in _cfg.MACRO_SERIES_REGISTRY}

    fetched_batches: List[Tuple[Dict[str, str], str, List[Dict[str, Any]]]] = []
    errors: List[str] = []

    # 1. Yahoo Finance v8 series (concurrent, 5-year historical depth)
    yahoo_items = [m for m in _cfg.MACRO_SERIES_REGISTRY if m["provider"] == "yahoo_v8"]

    def _fetch_yahoo(m: Dict[str, str]):
        enc_sym = urllib.parse.quote(m["symbol"], safe="")
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc_sym}?range=5y&interval=1d"
        data = fetch_json_cached(
            f"yahoo_5y_{m['series_key']}",
            url,
            ttl_minutes=ttl_minutes,
            timeout=14,
            skip_cache=True,
            db_path=db_path,
        )
        obs = parse_yahoo_v8_chart(data)
        return (m, url, obs)

    # 2. FRED CSV series (concurrent, ~5-year tail)
    fred_items = [m for m in _cfg.MACRO_SERIES_REGISTRY if m["provider"] == "fred_csv"]

    def _fetch_fred(m: Dict[str, str]):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={urllib.parse.quote(m['symbol'])}"
        txt = fetch_text_cached(f"fred_{m['series_key']}", url, ttl_minutes=max(ttl_minutes, 180), timeout=14, db_path=db_path)
        obs = parse_fred_csv(txt or "", max_rows=1300)
        return (m, url, obs)

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_yahoo, m) for m in yahoo_items] + [ex.submit(_fetch_fred, m) for m in fred_items]
        for f in as_completed(futs):
            try:
                m, url, obs = f.result()
                if obs:
                    fetched_batches.append((m, url, obs))
                else:
                    errors.append(f"{m['series_key']}:empty")
            except Exception as exc:
                errors.append(str(exc)[:120])

    # 3. Frankfurter ECB Daily FX range (5-year history, single request for all 6 pairs)
    end_d = datetime.now(timezone.utc).date()
    start_d = end_d - timedelta(days=1825)
    fx_url = f"https://api.frankfurter.dev/v1/{start_d.isoformat()}..{end_d.isoformat()}?base=USD&symbols=INR,EUR,JPY,GBP,CNY,KRW"
    fx_payload = fetch_json_cached(
        "frankfurter_v1_5y",
        fx_url,
        ttl_minutes=max(ttl_minutes, 180),
        timeout=14,
        skip_cache=True,
        db_path=db_path,
    )
    fx_parsed = parse_frankfurter_rates(fx_payload)
    for skey, obs in fx_parsed.items():
        if skey in by_key and obs:
            fetched_batches.append((by_key[skey], fx_url, obs))

    conn = get_db_connection(db_path)
    obs_written = 0
    series_ok = 0
    try:
        for meta, src_url, obs in fetched_batches:
            obs_written += _upsert_series_and_obs(conn, meta, src_url, obs, now_iso)
            series_ok += 1
        conn.commit()
    finally:
        conn.close()

    return {
        "series_updated": series_ok,
        "observations_written": obs_written,
        "errors": errors,
    }


def detect_macro_shocks(*, db_path: str = "", z_threshold: float = 2.0) -> List[Dict[str, Any]]:
    """
    Scans latest macro_observations for statistically significant moves (|zscore_20d| >= 2.0)
    and returns verified synthetic macro shock signals ready to feed into the event desk.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    shocks: List[Dict[str, Any]] = []
    try:
        rows = conn.execute(
            """
            SELECT s.series_key, s.label, s.category, s.hub, s.unit, s.source_url,
                   o.obs_date, o.value, o.change_1d_pct, o.change_5d_pct, o.zscore_20d
            FROM macro_series s
            JOIN macro_observations o ON o.series_key = s.series_key
            WHERE o.obs_date = (
                SELECT MAX(o2.obs_date) FROM macro_observations o2 WHERE o2.series_key = s.series_key
            )
            """
        ).fetchall()
        for r in rows:
            z = r["zscore_20d"]
            c1 = r["change_1d_pct"]
            if z is None or c1 is None or abs(float(z)) < float(z_threshold):
                continue
            direction = "UP" if float(c1) > 0 else "DOWN"
            verb = "surges" if direction == "UP" else "drops"
            skey = str(r["series_key"])
            ch = _cfg.MACRO_SHOCK_CHANNEL_MAP.get(skey, "")
            title = f"Macro Shock: {r['label']} {verb} {float(c1):+.2f}% to {float(r['value']):.2f} {r['unit']} ({float(z):+.1f}σ)"
            summary = (
                f"Verified daily move on {r['obs_date']}: {r['label']} closed at {float(r['value']):.2f} {r['unit']} "
                f"(1D: {float(c1):+.2f}%, 5D: {float(r['change_5d_pct'] or 0.0):+.2f}%, 20D Z-score: {float(z):+.2f}σ)."
            )
            shocks.append({
                "source_origin": "macro_shock",
                "source_name": "Causal Lab Macro Monitor",
                "source_tier": 1,
                "upstream_section": str(r["category"]),
                "url": f"{r['source_url']}#shock-{skey}-{r['obs_date']}",
                "external_url": str(r["source_url"]),
                "title": title,
                "summary": summary,
                "published_at": f"{r['obs_date']}T16:00:00+00:00",
                "forced_channel": ch,
                "forced_direction": direction,
                "forced_hub": str(r["hub"]),
            })
    finally:
        conn.close()
    return shocks


def get_latest_macro_snapshot(*, db_path: str = "") -> List[Dict[str, Any]]:
    """Returns the latest verified observation for every tracked macro series."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT s.series_key, s.provider, s.symbol, s.label, s.category, s.hub, s.unit, s.source_url,
                   o.obs_date, o.value, o.change_1d_pct, o.change_5d_pct, o.change_20d_pct, o.zscore_20d
            FROM macro_series s
            JOIN macro_observations o ON o.series_key = s.series_key
            WHERE o.obs_date = (
                SELECT MAX(o2.obs_date) FROM macro_observations o2 WHERE o2.series_key = s.series_key
            )
            ORDER BY
                CASE s.category
                    WHEN 'benchmark' THEN 1
                    WHEN 'commodity' THEN 2
                    WHEN 'rate' THEN 3
                    WHEN 'fx' THEN 4
                    ELSE 5
                END,
                s.series_key ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_macro_series_history(series_key: str, *, limit: int = 90, db_path: str = "") -> List[Dict[str, Any]]:
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT obs_date, value, change_1d_pct, change_5d_pct, zscore_20d
            FROM macro_observations
            WHERE series_key = ?
            ORDER BY obs_date DESC
            LIMIT ?
            """,
            (series_key, max(5, min(int(limit), 1500))),
        ).fetchall()
        return list(reversed([dict(r) for r in rows]))
    finally:
        conn.close()


def compute_daily_market_regime(*, db_path: str = "") -> Dict[str, Any]:
    """
    Phase 4A Scientific Upgrade #2: Computes active daily Market Regime from:
    - ^VIX (volatility regime: HIGH_VOL >= 22, LOW_VOL <= 14, else NORMAL_VOL)
    - DX-Y.NYB (US Dollar Index)
    - FRED_T10Y2Y (10Y-2Y yield spread)
    - 200-day SMA distances for S&P 500 (^GSPC) and Nifty 50 (^NSEI)
    Persists snapshot into `market_regimes` and returns the active regime dict.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        def _latest_val(sk: str) -> Tuple[Optional[float], str]:
            r = conn.execute(
                "SELECT obs_date, value FROM macro_observations WHERE series_key = ? ORDER BY obs_date DESC LIMIT 1",
                (sk,),
            ).fetchone()
            return (float(r["value"]), str(r["obs_date"])) if r else (None, "")

        def _dist_200d(sk: str) -> Optional[float]:
            rows = conn.execute(
                "SELECT value FROM macro_observations WHERE series_key = ? ORDER BY obs_date DESC LIMIT 200",
                (sk,),
            ).fetchall()
            if len(rows) < 50:
                return None
            vals = [float(r["value"]) for r in rows]
            sma = sum(vals) / len(vals)
            return round(((vals[0] - sma) / sma) * 100.0, 2) if sma > 0 else None

        vix_val, vix_d = _latest_val("VIX")
        dxy_val, dxy_d = _latest_val("DXY")
        t10y2y_val, _ = _latest_val("FRED_T10Y2Y")
        spx_dist = _dist_200d("IDX_GSPC")
        nifty_dist = _dist_200d("IDX_NSEI")
        regime_date = max([d for d in (vix_d, dxy_d, now_iso[:10]) if d])

        if vix_val is not None and vix_val >= 22.0:
            vol_regime = "HIGH_VOL"
        elif vix_val is not None and vix_val <= 14.0:
            vol_regime = "LOW_VOL"
        else:
            vol_regime = "NORMAL_VOL"

        if (vix_val is not None and vix_val >= 22.0) or (
            spx_dist is not None and spx_dist < -2.0 and (nifty_dist is None or nifty_dist < 0.0)
        ):
            risk_regime = "RISK_OFF"
        elif (vix_val is None or vix_val < 19.0) and (spx_dist is None or spx_dist >= 0.0):
            risk_regime = "RISK_ON"
        else:
            risk_regime = "NEUTRAL"

        regime_tag = f"{risk_regime}|{vol_regime}"
        conn.execute(
            """
            INSERT INTO market_regimes (
                regime_date, vix_close, dxy_close, t10y2y_spread,
                spx_vs_200d_pct, nifty_vs_200d_pct, risk_regime, vol_regime,
                regime_tag, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(regime_date) DO UPDATE SET
                vix_close = excluded.vix_close,
                dxy_close = excluded.dxy_close,
                t10y2y_spread = excluded.t10y2y_spread,
                spx_vs_200d_pct = excluded.spx_vs_200d_pct,
                nifty_vs_200d_pct = excluded.nifty_vs_200d_pct,
                risk_regime = excluded.risk_regime,
                vol_regime = excluded.vol_regime,
                regime_tag = excluded.regime_tag,
                updated_at = excluded.updated_at
            """,
            (
                regime_date, vix_val, dxy_val, t10y2y_val,
                spx_dist, nifty_dist, risk_regime, vol_regime,
                regime_tag, now_iso,
            ),
        )
        conn.commit()
        return {
            "regime_date": regime_date,
            "vix_close": vix_val,
            "dxy_close": dxy_val,
            "t10y2y_spread": t10y2y_val,
            "spx_vs_200d_pct": spx_dist,
            "nifty_vs_200d_pct": nifty_dist,
            "risk_regime": risk_regime,
            "vol_regime": vol_regime,
            "regime_tag": regime_tag,
        }
    finally:
        conn.close()


def get_latest_market_regime(*, db_path: str = "") -> Dict[str, Any]:
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        r = conn.execute("SELECT * FROM market_regimes ORDER BY regime_date DESC LIMIT 1").fetchone()
        return dict(r) if r else {"regime_tag": "UNKNOWN", "risk_regime": "UNKNOWN", "vol_regime": "UNKNOWN"}
    finally:
        conn.close()
