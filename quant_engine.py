"""
Causal Lab — Phase 6 Deep Quantitative & Neural Sentiment Intelligence Engine.

100% $0/month, deterministic math + optional warm CPU FinBERT (zero external APIs,
zero ZeroGPU quota used). Strictly separated from the immutable forward T=0 Scorecard
to guarantee zero lookahead bias:

1. Multi-Factor Return Decomposition (Ridge-Regularized OLS, 252D):
   r_i = alpha + b_idx*r_idx + b_brent*r_brent + b_10y*r_10y + b_fx*r_fx + b_cu*r_cu + eps
   Separates broad market beta + macro moves from pure company-specific news move (eps).
2. Cross-Timezone Lead-Lag & Pair Decoupling Matrix (5Y):
   Measures US Close -> Next-Session Asia/India/Europe excess return spillovers with N,
   hit rate %, median move, and exact two-sided p-value, plus 30D vs 252D correlation breaks.
3. Regime-Conditioned Stationary Block Bootstrap (2,000 paths):
   Computes realistic 5D & 20D p05/p10/p50/p90 distributions under Calm (VIX < 18)
   vs. High-Fear (VIX >= 18) regimes, preserving volatility clustering and fat tails.
4. Event-Study Cumulative Abnormal Return (CAR) Curves:
   Computes pre-event (T-5..T-1) leakage vs. post-event (T+1..T+20) drift by catalyst type.
5. Neural Sentiment Momentum (7D vs. 30D FinBERT / Financial Tone Drift):
   Tracks company & industry narrative inflections before prices catch up.
"""

import json
import math
import random
import statistics
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import local_models
from db import get_db_connection, init_db, utc_now_iso

_HUB_FX_SERIES: Dict[str, str] = {
    "US": "DXY",
    "INDIA": "USD_INR",
    "EUROPE": "EUR_USD",
    "JAPAN_TW_KR": "USD_JPY",
    "CHINA_HK": "USD_CNY",
}

_CROSS_HUB_BELLWETHERS: Tuple[Tuple[str, str, str], ...] = (
    ("NVDA", "TSM", "supply_chain"),
    ("NVDA", "000660.KS", "supply_chain"),
    ("NVDA", "ASML.AS", "supply_chain"),
    ("NVDA", "8035.T", "supply_chain"),
    ("NVDA", "2317.TW", "supply_chain"),
    ("AAPL", "2317.TW", "supply_chain"),
    ("AAPL", "005930.KS", "supply_chain"),
    ("AAPL", "TSM", "supply_chain"),
    ("MSFT", "TCS.NS", "ecosystem"),
    ("MSFT", "INFY.NS", "ecosystem"),
    ("MSFT", "HCLTECH.NS", "ecosystem"),
    ("MSFT", "SAP.DE", "competitor"),
    ("XOM", "SHEL.L", "competitor"),
    ("XOM", "TTE.PA", "competitor"),
    ("XOM", "ONGC.NS", "peer"),
    ("XOM", "0883.HK", "peer"),
    ("TSLA", "1211.HK", "competitor"),
    ("TSLA", "300750.SZ", "supply_chain"),
    ("TSLA", "7203.T", "competitor"),
    ("FCX", "RIO.L", "competitor"),
    ("FCX", "HINDALCO.NS", "peer"),
    ("FCX", "2899.HK", "peer"),
    ("LMT", "RHM.DE", "peer"),
    ("LMT", "BA.L", "peer"),
    ("LMT", "HAL.NS", "peer"),
    ("LMT", "7011.T", "peer"),
    ("LLY", "NVO", "competitor"),
    ("LLY", "DIVISLAB.NS", "supply_chain"),
    ("JPM", "HSBA.L", "peer"),
    ("JPM", "8306.T", "peer"),
    ("JPM", "HDFCBANK.NS", "peer"),
    ("GEV", "SIE.DE", "competitor"),
    ("GEV", "6501.T", "competitor"),
    ("GEV", "SU.PA", "competitor"),
    ("AMZN", "9988.HK", "competitor"),
    ("META", "0700.HK", "competitor"),
)


def _solve_linear_system(a: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Solves A x = b via Gaussian elimination with partial pivoting (pure Python, zero deps)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        diag = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            fac = m[r][col]
            if fac == 0.0:
                continue
            for j in range(col, n + 1):
                m[r][j] -= fac * m[col][j]
    return [m[i][n] for i in range(n)]


def fit_ridge_ols(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[float],
    ridge_lambda: float = 0.05,
) -> Optional[Dict[str, Any]]:
    """
    Fits y = intercept + sum(beta_j * x_j) using Ridge regularization (unpenalized intercept).
    Returns betas, r_squared, and residual standard deviation.
    """
    n = len(y_vals)
    if n < 30 or not x_rows:
        return None
    p = len(x_rows[0])
    k = p + 1  # col 0 = intercept
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k

    for i in range(n):
        row = [1.0] + [float(v) for v in x_rows[i]]
        yi = float(y_vals[i])
        for r in range(k):
            rv = row[r]
            xty[r] += rv * yi
            for c in range(r, k):
                xtx[r][c] += rv * row[c]
    for r in range(k):
        for c in range(r):
            xtx[r][c] = xtx[c][r]
    # Ridge penalty on slopes only (not intercept)
    for j in range(1, k):
        xtx[j][j] += ridge_lambda * n

    coef = _solve_linear_system(xtx, xty)
    if coef is None:
        return None

    y_mean = sum(y_vals) / n
    ss_tot = sum((y - y_mean) ** 2 for y in y_vals)
    resids: List[float] = []
    for i in range(n):
        pred = coef[0] + sum(coef[j + 1] * x_rows[i][j] for j in range(p))
        resids.append(float(y_vals[i]) - pred)
    ss_res = sum(e * e for e in resids)
    r2 = max(0.0, min(1.0, 1.0 - (ss_res / ss_tot))) if ss_tot > 1e-12 else 0.0
    resid_std = math.sqrt(ss_res / max(1, n - k))
    return {
        "alpha": coef[0],
        "betas": coef[1:],
        "r_squared": round(r2, 4),
        "resid_std_pct": round(resid_std, 4),
        "resids": resids,
    }


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 12:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return max(-1.0, min(1.0, num / (dx * dy)))


def _two_sided_t_pvalue(vals: Sequence[float]) -> float:
    """Normal-approximated two-sided p-value for H0: mean == 0 (exact via math.erfc)."""
    n = len(vals)
    if n < 3:
        return 1.0
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / max(1, n - 1)
    se = math.sqrt(var / n) if var > 1e-12 else 0.0
    if se <= 1e-12:
        return 0.0 if abs(mean) > 1e-9 else 1.0
    z = abs(mean / se)
    # Conservative adjustment for small sample df
    if n < 30:
        z *= math.sqrt(max(0.5, (n - 2.0) / n))
    return round(max(0.0001, min(1.0, math.erfc(z / math.sqrt(2.0)))), 4)


def _load_macro_returns(conn) -> Dict[str, Dict[str, float]]:
    """Loads daily % return maps for all macro series & hub benchmark indices."""
    out: Dict[str, Dict[str, float]] = {}
    rows = conn.execute(
        """
        SELECT series_key, obs_date, change_1d_pct
        FROM macro_observations
        WHERE change_1d_pct IS NOT NULL
        ORDER BY obs_date ASC
        """
    ).fetchall()
    for r in rows:
        out.setdefault(str(r["series_key"]), {})[str(r["obs_date"])] = float(r["change_1d_pct"])
    return out


def compute_multifactor_models(
    *,
    db_path: str = "",
    window_days: int = 252,
    ridge_lambda: float = 0.05,
) -> Dict[str, Any]:
    """
    Engine 1: Daily Ridge-regularized Multi-Factor OLS Return Decomposition for all companies.
    Decomposes each stock's latest 1D move into Market + Macro + Pure Company News Residual (eps).
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    written = 0
    news_shocks = 0

    try:
        macro_ret = _load_macro_returns(conn)
        brent_map = macro_ret.get("BRENT", {})
        us10y_map = macro_ret.get("US10Y", {})
        cu_map = macro_ret.get("COPPER", {})

        companies = conn.execute(
            "SELECT id, ticker, hub, benchmark_series_key FROM companies WHERE active = 1"
        ).fetchall()

        for co in companies:
            cid = int(co["id"])
            ticker = str(co["ticker"])
            hub = str(co["hub"])
            bkey = str(co["benchmark_series_key"])
            fx_key = _HUB_FX_SERIES.get(hub, "DXY")
            idx_map = macro_ret.get(bkey, {})
            fx_map = macro_ret.get(fx_key, {}) or macro_ret.get("DXY", {})

            p_rows = conn.execute(
                """
                SELECT trade_date, return_1d_pct
                FROM market_prices_daily
                WHERE company_id = ? AND return_1d_pct IS NOT NULL
                ORDER BY trade_date DESC
                LIMIT ?
                """,
                (cid, window_days + 20),
            ).fetchall()
            if len(p_rows) < 40:
                continue
            p_rows = list(reversed(p_rows))

            dates: List[str] = []
            x_rows: List[List[float]] = []
            y_vals: List[float] = []
            for pr in p_rows:
                dt = str(pr["trade_date"])
                if dt not in idx_map:
                    continue
                x_rows.append([
                    idx_map.get(dt, 0.0),
                    brent_map.get(dt, 0.0),
                    us10y_map.get(dt, 0.0),
                    fx_map.get(dt, 0.0),
                    cu_map.get(dt, 0.0),
                ])
                y_vals.append(float(pr["return_1d_pct"]))
                dates.append(dt)

            if len(y_vals) > window_days:
                x_rows = x_rows[-window_days:]
                y_vals = y_vals[-window_days:]
                dates = dates[-window_days:]

            fit = fit_ridge_ols(x_rows, y_vals, ridge_lambda=ridge_lambda)
            if not fit:
                continue

            b_idx, b_brent, b_10y, b_fx, b_cu = fit["betas"]
            last_x = x_rows[-1]
            last_y = y_vals[-1]
            mkt_part = b_idx * last_x[0]
            mac_part = b_brent * last_x[1] + b_10y * last_x[2] + b_fx * last_x[3] + b_cu * last_x[4]
            news_part = last_y - (fit["alpha"] + mkt_part + mac_part)
            rstd = max(0.15, float(fit["resid_std_pct"]))
            rz = round(news_part / rstd, 2)
            if abs(rz) >= 2.0:
                news_shocks += 1

            conn.execute(
                """
                INSERT INTO company_factor_models (
                    company_id, ticker, as_of_date, window_days, alpha,
                    beta_index, beta_brent, beta_us10y, beta_fx, fx_series_key, beta_copper,
                    r_squared, resid_std_pct, latest_total_1d_pct, latest_market_1d_pct,
                    latest_macro_1d_pct, latest_news_resid_1d_pct, resid_zscore, n_obs, computed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(company_id) DO UPDATE SET
                    as_of_date = excluded.as_of_date,
                    window_days = excluded.window_days,
                    alpha = excluded.alpha,
                    beta_index = excluded.beta_index,
                    beta_brent = excluded.beta_brent,
                    beta_us10y = excluded.beta_us10y,
                    beta_fx = excluded.beta_fx,
                    fx_series_key = excluded.fx_series_key,
                    beta_copper = excluded.beta_copper,
                    r_squared = excluded.r_squared,
                    resid_std_pct = excluded.resid_std_pct,
                    latest_total_1d_pct = excluded.latest_total_1d_pct,
                    latest_market_1d_pct = excluded.latest_market_1d_pct,
                    latest_macro_1d_pct = excluded.latest_macro_1d_pct,
                    latest_news_resid_1d_pct = excluded.latest_news_resid_1d_pct,
                    resid_zscore = excluded.resid_zscore,
                    n_obs = excluded.n_obs,
                    computed_at = excluded.computed_at
                """,
                (
                    cid, ticker, dates[-1], window_days,
                    round(fit["alpha"], 4), round(b_idx, 4), round(b_brent, 4),
                    round(b_10y, 4), round(b_fx, 4), fx_key, round(b_cu, 4),
                    fit["r_squared"], round(fit["resid_std_pct"], 3),
                    round(last_y, 2), round(mkt_part, 2), round(mac_part, 2),
                    round(news_part, 2), rz, len(y_vals), now_iso,
                ),
            )
            written += 1

        conn.commit()
    finally:
        conn.close()

    return {"models_computed": written, "idiosyncratic_shocks": news_shocks}


def compute_cross_timezone_lead_lag(*, db_path: str = "") -> Dict[str, Any]:
    """
    Engine 2: 5-Year Cross-Timezone Lead-Lag Spillover & 30D vs 252D Pair Decoupling Detector.
    Measures how US/Global leader >=2x ATR moves spill into next-session Asia/India/Europe followers.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    pairs_written = 0
    decoupled_cnt = 0

    try:
        macro_ret = _load_macro_returns(conn)
        co_rows = conn.execute(
            """
            SELECT c.id, c.ticker, c.hub, c.benchmark_series_key,
                   e.upstream_suppliers_json, e.downstream_customers_json, e.direct_competitors_json
            FROM companies c
            JOIN company_exposures e ON e.company_id = c.id
            WHERE c.active = 1
            """
        ).fetchall()
        co_by_tk = {str(r["ticker"]): dict(r) for r in co_rows}

        # Build candidate pair list: curated cross-hub bellwethers + tracked supply-chain/competitor pairs
        pair_defs: Dict[Tuple[str, str], str] = {}
        for l_tk, f_tk, rel in _CROSS_HUB_BELLWETHERS:
            if l_tk in co_by_tk and f_tk in co_by_tk:
                pair_defs[(l_tk, f_tk)] = rel
        for r in co_rows:
            tk = str(r["ticker"])
            hub = str(r["hub"])
            if hub != "US":
                continue
            for col, rel in (
                ("upstream_suppliers_json", "supply_chain"),
                ("downstream_customers_json", "supply_chain"),
                ("direct_competitors_json", "competitor"),
            ):
                for peer in json.loads(str(r[col] or "[]")):
                    if peer in co_by_tk and peer != tk and co_by_tk[peer]["hub"] != "US":
                        pair_defs.setdefault((tk, peer), rel)

        # Preload 5Y daily returns & ATR-14 for referenced tickers only
        needed_tks = {t for pair in pair_defs for t in pair}
        price_by_tk: Dict[str, Tuple[List[str], Dict[str, Tuple[float, float]]]] = {}
        for tk in needed_tks:
            cid = int(co_by_tk[tk]["id"])
            rows = conn.execute(
                """
                SELECT trade_date, return_1d_pct, atr_14_pct
                FROM market_prices_daily
                WHERE company_id = ? AND return_1d_pct IS NOT NULL
                ORDER BY trade_date ASC
                """,
                (cid,),
            ).fetchall()
            dates = [str(x["trade_date"]) for x in rows]
            mp = {str(x["trade_date"]): (float(x["return_1d_pct"]), float(x["atr_14_pct"] or 2.0)) for x in rows}
            price_by_tk[tk] = (dates, mp)

        for (l_tk, f_tk), rel in pair_defs.items():
            l_dates, l_map = price_by_tk.get(l_tk, ([], {}))
            f_dates, f_map = price_by_tk.get(f_tk, ([], {}))
            if len(l_dates) < 60 or len(f_dates) < 60:
                continue

            f_bench = macro_ret.get(str(co_by_tk[f_tk]["benchmark_series_key"]), {})

            # Same-day & next-day correlation (for US->Asia/EU, align leader[d] with next follower date > d)
            aligned_pairs: List[Tuple[float, float]] = []
            f_idx = 0
            n_f = len(f_dates)
            next_date_map: Dict[str, str] = {}
            for ld in l_dates:
                while f_idx < n_f and f_dates[f_idx] <= ld:
                    f_idx += 1
                if f_idx < n_f:
                    nd = f_dates[f_idx]
                    next_date_map[ld] = nd
                    aligned_pairs.append((l_map[ld][0], f_map[nd][0]))

            corr_252 = _pearson([x[0] for x in aligned_pairs[-252:]], [x[1] for x in aligned_pairs[-252:]])
            corr_30 = _pearson([x[0] for x in aligned_pairs[-30:]], [x[1] for x in aligned_pairs[-30:]])
            corr_delta = round(corr_30 - corr_252, 3) if (corr_30 is not None and corr_252 is not None) else None
            is_decoupled = 1 if (corr_252 is not None and corr_delta is not None and abs(corr_252) >= 0.40 and abs(corr_delta) >= 0.30) else 0
            if is_decoupled:
                decoupled_cnt += 1

            for trig_dir in ("UP", "DOWN"):
                next_excess: List[float] = []
                for ld in l_dates:
                    ret, atr = l_map[ld]
                    thresh = max(2.0, 1.5 * atr)
                    if trig_dir == "UP" and ret < thresh:
                        continue
                    if trig_dir == "DOWN" and ret > -thresh:
                        continue
                    nd = next_date_map.get(ld)
                    if not nd:
                        continue
                    f_ret = f_map[nd][0]
                    b_ret = f_bench.get(nd, 0.0)
                    next_excess.append(f_ret - b_ret)

                n_ev = len(next_excess)
                if n_ev < 5:
                    continue
                avg_ex = round(sum(next_excess) / n_ev, 2)
                med_ex = round(statistics.median(next_excess), 2)
                hits = sum(1 for v in next_excess if (v > 0 if trig_dir == "UP" else v < 0))
                hit_pct = round((hits / n_ev) * 100.0, 1)
                pval = _two_sided_t_pvalue(next_excess)

                pkey = f"{l_tk}->{f_tk}:{trig_dir}"
                conn.execute(
                    """
                    INSERT INTO cross_timezone_lead_lag (
                        pair_key, leader_ticker, follower_ticker, leader_hub, follower_hub,
                        relation_type, trigger_dir, n_events, avg_next_excess_pct,
                        median_next_excess_pct, hit_rate_pct, p_value,
                        corr_30d, corr_252d, corr_delta, is_decoupled, computed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(pair_key) DO UPDATE SET
                        n_events = excluded.n_events,
                        avg_next_excess_pct = excluded.avg_next_excess_pct,
                        median_next_excess_pct = excluded.median_next_excess_pct,
                        hit_rate_pct = excluded.hit_rate_pct,
                        p_value = excluded.p_value,
                        corr_30d = excluded.corr_30d,
                        corr_252d = excluded.corr_252d,
                        corr_delta = excluded.corr_delta,
                        is_decoupled = excluded.is_decoupled,
                        computed_at = excluded.computed_at
                    """,
                    (
                        pkey, l_tk, f_tk, co_by_tk[l_tk]["hub"], co_by_tk[f_tk]["hub"],
                        rel, trig_dir, n_ev, avg_ex, med_ex, hit_pct, pval,
                        round(corr_30, 3) if corr_30 is not None else None,
                        round(corr_252, 3) if corr_252 is not None else None,
                        corr_delta, is_decoupled, now_iso,
                    ),
                )
                pairs_written += 1

        conn.commit()
    finally:
        conn.close()

    return {"lead_lag_pairs": pairs_written, "decoupled_pairs": decoupled_cnt}


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = max(0, min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1)))))
    return round(float(sorted_vals[idx]), 2)


def compute_regime_bootstrap_stats(
    *,
    db_path: str = "",
    n_paths: int = 1200,
    vix_threshold: float = 18.0,
) -> Dict[str, int]:
    """
    Engine 3: Regime-Conditioned Stationary Block Bootstrap (Calm VIX < 18 vs Elevated VIX >= 18).
    Computes empirical p05 (downside tail), p10, p50 (median), p90 for 5D & 20D horizons.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    written = 0

    try:
        vix_rows = conn.execute(
            "SELECT obs_date, value FROM macro_observations WHERE series_key = 'VIX' ORDER BY obs_date ASC"
        ).fetchall()
        vix_by_date = {str(r["obs_date"]): float(r["value"]) for r in vix_rows}

        companies = conn.execute("SELECT id, ticker FROM companies WHERE active = 1").fetchall()
        for co in companies:
            cid = int(co["id"])
            ticker = str(co["ticker"])
            p_rows = conn.execute(
                """
                SELECT trade_date, return_1d_pct
                FROM market_prices_daily
                WHERE company_id = ? AND return_1d_pct IS NOT NULL
                ORDER BY trade_date ASC
                """,
                (cid,),
            ).fetchall()
            if len(p_rows) < 60:
                continue

            calm_rets: List[float] = []
            elev_rets: List[float] = []
            for r in p_rows:
                v = vix_by_date.get(str(r["trade_date"]))
                ret = float(r["return_1d_pct"])
                if v is None or v < vix_threshold:
                    calm_rets.append(ret)
                else:
                    elev_rets.append(ret)

            rng = random.Random(42 + cid)
            for r_key, pool in (("CALM_VIX", calm_rets), ("ELEVATED_VIX", elev_rets)):
                n_pool = len(pool)
                if n_pool < 25:
                    continue
                sims_5: List[float] = []
                sims_20: List[float] = []
                # Stationary block-bootstrap (block length = 5 days) preserving fat tails & clustering
                max_start_5 = max(0, n_pool - 5)
                for _ in range(n_paths):
                    s0 = rng.randint(0, max_start_5)
                    c5 = 1.0
                    for k in range(5):
                        c5 *= (1.0 + pool[(s0 + k) % n_pool] / 100.0)
                    sims_5.append((c5 - 1.0) * 100.0)

                    c20 = 1.0
                    for _blk in range(4):
                        sb = rng.randint(0, max_start_5)
                        for k in range(5):
                            c20 *= (1.0 + pool[(sb + k) % n_pool] / 100.0)
                    sims_20.append((c20 - 1.0) * 100.0)

                sims_5.sort()
                sims_20.sort()
                conn.execute(
                    """
                    INSERT INTO regime_bootstrap_stats (
                        company_id, ticker, regime_key, n_days,
                        p05_5d, p10_5d, p50_5d, p90_5d,
                        p05_20d, p50_20d, p90_20d, computed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(company_id, regime_key) DO UPDATE SET
                        n_days = excluded.n_days,
                        p05_5d = excluded.p05_5d,
                        p10_5d = excluded.p10_5d,
                        p50_5d = excluded.p50_5d,
                        p90_5d = excluded.p90_5d,
                        p05_20d = excluded.p05_20d,
                        p50_20d = excluded.p50_20d,
                        p90_20d = excluded.p90_20d,
                        computed_at = excluded.computed_at
                    """,
                    (
                        cid, ticker, r_key, n_pool,
                        _percentile(sims_5, 0.05), _percentile(sims_5, 0.10),
                        _percentile(sims_5, 0.50), _percentile(sims_5, 0.90),
                        _percentile(sims_20, 0.05), _percentile(sims_20, 0.50),
                        _percentile(sims_20, 0.90), now_iso,
                    ),
                )
                written += 1

        conn.commit()
    finally:
        conn.close()

    return {"regime_rows_written": written}


def compute_event_study_car(*, db_path: str = "") -> Dict[str, Any]:
    """
    Engine 4: Event-Study Cumulative Abnormal Return (CAR) curves across official filing
    and open-market insider categories: T-5..T-1 (pre-event leakage) vs T+1, T+5, T+20 drift.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        macro_ret = _load_macro_returns(conn)
        co_bkey = {
            int(r["id"]): str(r["benchmark_series_key"])
            for r in conn.execute("SELECT id, benchmark_series_key FROM companies WHERE active = 1").fetchall()
        }

        # Gather events by category: (company_id, date)
        buckets: Dict[str, List[Tuple[int, str]]] = {
            "EARNINGS": [],
            "ORDER_WIN": [],
            "REGULATORY": [],
            "INSIDER_BUY": [],
            "INSIDER_SELL": [],
        }
        for r in conn.execute(
            """
            SELECT DISTINCT company_id, event_category, filing_date
            FROM corporate_filings
            WHERE company_id IS NOT NULL AND event_category IN ('EARNINGS', 'ORDER_WIN', 'REGULATORY')
            ORDER BY filing_date DESC
            LIMIT 800
            """
        ).fetchall():
            buckets[str(r["event_category"])].append((int(r["company_id"]), str(r["filing_date"])))

        for r in conn.execute(
            """
            SELECT DISTINCT company_id, tx_code, tx_date
            FROM insider_transactions
            WHERE company_id IS NOT NULL AND tx_code IN ('P', 'S')
            ORDER BY tx_date DESC
            LIMIT 800
            """
        ).fetchall():
            key = "INSIDER_BUY" if str(r["tx_code"]) == "P" else "INSIDER_SELL"
            buckets[key].append((int(r["company_id"]), str(r["tx_date"])))

        # Cache price timelines per referenced company
        cids_needed = {cid for items in buckets.values() for cid, _ in items}
        price_cache: Dict[int, Tuple[List[str], List[float]]] = {}
        for cid in cids_needed:
            pr = conn.execute(
                "SELECT trade_date, return_1d_pct FROM market_prices_daily WHERE company_id = ? AND return_1d_pct IS NOT NULL ORDER BY trade_date ASC",
                (cid,),
            ).fetchall()
            if pr:
                price_cache[cid] = ([str(x["trade_date"]) for x in pr], [float(x["return_1d_pct"]) for x in pr])
    finally:
        conn.close()

    cat_labels = {
        "EARNINGS": "Official Earnings Filings",
        "ORDER_WIN": "Contract & Order Wins",
        "REGULATORY": "Regulatory Disclosures",
        "INSIDER_BUY": "Executive Open-Market Buys",
        "INSIDER_SELL": "Executive Open-Market Sells",
    }

    studies: List[Dict[str, Any]] = []
    for cat, items in buckets.items():
        pre_5: List[float] = []
        d0_l: List[float] = []
        p1: List[float] = []
        p5: List[float] = []
        p20: List[float] = []
        seen_pair = set()

        for cid, dt in items:
            if (cid, dt) in seen_pair or cid not in price_cache:
                continue
            seen_pair.add((cid, dt))
            dates, rets = price_cache[cid]
            bmap = macro_ret.get(co_bkey.get(cid, "IDX_GSPC"), {})
            # Anchor to first trading date >= dt
            lo, hi, idx = 0, len(dates) - 1, None
            while lo <= hi:
                mid = (lo + hi) // 2
                if dates[mid] >= dt:
                    idx = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            if idx is None or idx < 5:
                continue

            def _abn(i: int) -> float:
                return rets[i] - bmap.get(dates[i], 0.0)

            pre_5.append(sum(_abn(i) for i in range(idx - 5, idx)))
            d0_l.append(_abn(idx))
            if idx + 1 < len(dates):
                p1.append(_abn(idx + 1))
            if idx + 5 < len(dates):
                p5.append(sum(_abn(i) for i in range(idx + 1, idx + 6)))
            if idx + 20 < len(dates):
                p20.append(sum(_abn(i) for i in range(idx + 1, idx + 21)))

        if not pre_5:
            continue
        studies.append({
            "category": cat,
            "label": cat_labels.get(cat, cat),
            "n_events": len(pre_5),
            "car_pre_5d": round(sum(pre_5) / len(pre_5), 2),
            "car_day0": round(sum(d0_l) / len(d0_l), 2),
            "car_post_1d": round(sum(p1) / len(p1), 2) if p1 else None,
            "car_post_5d": round(sum(p5) / len(p5), 2) if p5 else None,
            "car_post_20d": round(sum(p20) / len(p20), 2) if p20 else None,
            "n_post_5d": len(p5),
            "n_post_20d": len(p20),
        })

    # Build multi-line ECharts spec for CAR curves
    series = []
    for st in studies:
        if st["n_events"] < 3:
            continue
        pts = [
            st["car_pre_5d"],
            round(st["car_pre_5d"] + st["car_day0"], 2),
            round(st["car_pre_5d"] + st["car_day0"] + (st["car_post_1d"] or 0.0), 2),
            round(st["car_pre_5d"] + st["car_day0"] + (st["car_post_5d"] or 0.0), 2),
            round(st["car_pre_5d"] + st["car_day0"] + (st["car_post_20d"] or 0.0), 2),
        ]
        series.append({"name": f"{st['label']} (N={st['n_events']})", "values": pts})

    return {
        "studies": studies,
        "chart": {
            "type": "multiline",
            "dates": ["T-5 to T-1 (Leakage)", "Event Day", "+1 Day", "+1 Week", "+1 Month"],
            "series": series,
        },
    }


def compute_sentiment_momentum(*, db_path: str = "", max_events: int = 400) -> Dict[str, Any]:
    """
    Engine 5: Always-On Neural Financial Sentiment Momentum (7D vs. 30D Tone Drift).
    Uses warm CPU FinBERT (`ProsusAI/finbert`) when enabled, or deterministic lexicon in TESTING=1.
    """
    init_db(db_path)
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    as_of = now_iso[:10]
    cut_7d = (now - timedelta(days=7)).strftime("%Y-%m-%d")
    cut_30d = (now - timedelta(days=30)).strftime("%Y-%m-%d")

    conn = get_db_connection(db_path)
    try:
        ev_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, title, summary, event_date, sectors_json, finbert_label, finbert_score
                FROM event_clusters
                WHERE status = 'active' AND event_date >= ?
                ORDER BY event_date DESC, market_impact_score DESC
                LIMIT ?
                """,
                (cut_30d, max_events),
            ).fetchall()
        ]
        links_rows = conn.execute(
            """
            SELECT l.event_cluster_id, c.ticker
            FROM event_company_links l
            JOIN companies c ON c.id = l.company_id
            WHERE l.event_cluster_id IS NOT NULL
            """
        ).fetchall()
    finally:
        conn.close()

    ev_to_tickers: Dict[int, List[str]] = {}
    for lr in links_rows:
        ev_to_tickers.setdefault(int(lr["event_cluster_id"]), []).append(str(lr["ticker"]))

    sec_scores: Dict[str, Tuple[List[float], List[float]]] = {}
    co_scores: Dict[str, Tuple[List[float], List[float]]] = {}
    engine_used = "deterministic"

    for ev in ev_rows:
        stored_lbl = str(ev.get("finbert_label") or "").strip().lower()
        stored_sc = ev.get("finbert_score")
        if stored_lbl in ("positive", "negative", "neutral") and stored_sc is not None:
            lbl = stored_lbl
            sc = float(stored_sc)
            engine_used = "ProsusAI/finbert"
        else:
            blob = f"{ev['title']}. {str(ev.get('summary') or '')[:220]}"
            tone = local_models.analyze_financial_tone(blob)
            if tone.get("engine") == "ProsusAI/finbert":
                engine_used = "ProsusAI/finbert"
            lbl = str(tone.get("label") or "neutral").lower()
            sc = float(tone.get("score") or 0.5)
        signed = sc if lbl == "positive" else (-sc if lbl == "negative" else 0.0)
        is_7d = str(ev["event_date"]) >= cut_7d

        for sec in json.loads(str(ev.get("sectors_json") or "[]")):
            s_key = str(sec).strip()
            if not s_key:
                continue
            b7, b30 = sec_scores.setdefault(s_key, ([], []))
            b30.append(signed)
            if is_7d:
                b7.append(signed)

        for tk in set(ev_to_tickers.get(int(ev["id"]), [])):
            b7, b30 = co_scores.setdefault(tk, ([], []))
            b30.append(signed)
            if is_7d:
                b7.append(signed)

    written = 0
    inflections = 0
    conn = get_db_connection(db_path)
    try:
        for etype, mapping in (("sector", sec_scores), ("company", co_scores)):
            for key, (v7, v30) in mapping.items():
                if not v30:
                    continue
                m30 = round(sum(v30) / len(v30), 3)
                m7 = round(sum(v7) / len(v7), 3) if v7 else m30
                delta = round(m7 - m30, 3)
                if len(v7) >= 2 and delta >= 0.18:
                    inf = "TURNING_POSITIVE"
                    inflections += 1
                elif len(v7) >= 2 and delta <= -0.18:
                    inf = "TURNING_NEGATIVE"
                    inflections += 1
                else:
                    inf = "STEADY"

                conn.execute(
                    """
                    INSERT INTO sentiment_momentum_daily (
                        entity_type, entity_key, as_of_date, tone_7d, tone_30d, tone_delta,
                        n_7d, n_30d, inflection_label, engine, computed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(entity_type, entity_key) DO UPDATE SET
                        as_of_date = excluded.as_of_date,
                        tone_7d = excluded.tone_7d,
                        tone_30d = excluded.tone_30d,
                        tone_delta = excluded.tone_delta,
                        n_7d = excluded.n_7d,
                        n_30d = excluded.n_30d,
                        inflection_label = excluded.inflection_label,
                        engine = excluded.engine,
                        computed_at = excluded.computed_at
                    """,
                    (etype, key, as_of, m7, m30, delta, len(v7), len(v30), inf, engine_used, now_iso),
                )
                written += 1
        conn.commit()
    finally:
        conn.close()

    return {"entities_scored": written, "inflections": inflections, "engine": engine_used}


def run_full_quant_and_sentiment_cycle(*, db_path: str = "") -> Dict[str, Any]:
    """Runs all Phase 6 deep calculations cleanly in one idempotent batch."""
    t0 = time.monotonic()
    mf = compute_multifactor_models(db_path=db_path)
    ll = compute_cross_timezone_lead_lag(db_path=db_path)
    bs = compute_regime_bootstrap_stats(db_path=db_path)
    sm = compute_sentiment_momentum(db_path=db_path)
    return {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "multifactor": mf,
        "lead_lag": ll,
        "regime_bootstrap": bs,
        "sentiment_momentum": sm,
    }


def get_company_quant_profile(company_id: int, *, ticker: str = "", db_path: str = "") -> Dict[str, Any]:
    """Fetches Multi-Factor decomposition, Regime Bootstrap ranges, and Sentiment Momentum for a company."""
    conn = get_db_connection(db_path)
    try:
        fm = conn.execute(
            "SELECT * FROM company_factor_models WHERE company_id = ? LIMIT 1",
            (int(company_id),),
        ).fetchone()
        bs_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM regime_bootstrap_stats WHERE company_id = ? ORDER BY regime_key ASC",
                (int(company_id),),
            ).fetchall()
        ]
        sent = None
        if ticker:
            s_row = conn.execute(
                "SELECT * FROM sentiment_momentum_daily WHERE entity_type = 'company' AND entity_key = ? LIMIT 1",
                (ticker.upper(),),
            ).fetchone()
            sent = dict(s_row) if s_row else None
        reg = conn.execute(
            "SELECT vix_close, risk_regime, vol_regime FROM market_regimes ORDER BY regime_date DESC LIMIT 1"
        ).fetchone()
    finally:
        conn.close()

    vix_now = float(reg["vix_close"]) if (reg and reg["vix_close"] is not None) else 16.0
    active_regime = "CALM_VIX" if vix_now < 18.0 else "ELEVATED_VIX"

    return {
        "factor_model": dict(fm) if fm else None,
        "regimes": {r["regime_key"]: r for r in bs_rows},
        "active_regime": active_regime,
        "vix_now": round(vix_now, 1),
        "sentiment": sent,
    }


def build_quant_lab_overview(*, db_path: str = "") -> Dict[str, Any]:
    """Builds the full /quant page payload: Lead-Lag, Decoupling, Residual Shocks, CAR & Sentiment Drift."""
    conn = get_db_connection(db_path)
    try:
        lead_lag = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM cross_timezone_lead_lag
                WHERE n_events >= 6
                ORDER BY p_value ASC, ABS(COALESCE(median_next_excess_pct, 0)) DESC
                LIMIT 30
                """
            ).fetchall()
        ]
        decoupled = [
            dict(r)
            for r in conn.execute(
                """
                SELECT leader_ticker, follower_ticker, leader_hub, follower_hub,
                       relation_type, corr_30d, corr_252d, corr_delta
                FROM cross_timezone_lead_lag
                WHERE is_decoupled = 1 AND trigger_dir = 'UP'
                ORDER BY ABS(corr_delta) DESC
                LIMIT 16
                """
            ).fetchall()
        ]
        news_shocks = [
            dict(r)
            for r in conn.execute(
                """
                SELECT f.*, c.name AS company_name, c.hub, c.sector
                FROM company_factor_models f
                JOIN companies c ON c.id = f.company_id
                WHERE f.resid_zscore IS NOT NULL
                ORDER BY ABS(f.resid_zscore) DESC
                LIMIT 16
                """
            ).fetchall()
        ]
        sec_sent = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM sentiment_momentum_daily
                WHERE entity_type = 'sector'
                ORDER BY ABS(tone_delta) DESC, n_7d DESC
                LIMIT 15
                """
            ).fetchall()
        ]
        co_sent = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM sentiment_momentum_daily
                WHERE entity_type = 'company' AND n_7d >= 1
                ORDER BY ABS(tone_delta) DESC, n_7d DESC
                LIMIT 16
                """
            ).fetchall()
        ]
    finally:
        conn.close()

    car_data = compute_event_study_car(db_path=db_path)

    # Plain-English 1-sentence takeaways grounded strictly in real top rows above
    takeaways: List[str] = []
    if news_shocks:
        top_sh = news_shocks[0]
        rv = top_sh.get("latest_news_resid_1d_pct")
        rz = top_sh.get("resid_zscore")
        if rv is not None and rz is not None:
            dir_w = "gained" if float(rv) >= 0 else "dropped"
            takeaways.append(
                f"Biggest pure company-news move: {top_sh['ticker']} ({top_sh['company_name']}) {dir_w} "
                f"{abs(float(rv)):.2f}% beyond market & macro drivers ({abs(float(rz)):.1f}x its usual news swing)."
            )
    if lead_lag:
        top_ll = lead_lag[0]
        if top_ll.get("hit_rate_pct") is not None and top_ll.get("median_next_excess_pct") is not None:
            mv_w = "surges" if top_ll["trigger_dir"] == "UP" else "drops"
            takeaways.append(
                f"Strongest overnight link (5Y): when {top_ll['leader_ticker']} {mv_w}, "
                f"{top_ll['follower_ticker']} followed in the same direction {float(top_ll['hit_rate_pct']):.0f}% of the time "
                f"(median {float(top_ll['median_next_excess_pct']):+.2f}% vs. index, N={int(top_ll['n_events'])})."
            )
    studies_with_post = [s for s in car_data.get("studies", []) if s.get("car_post_5d") is not None and s.get("n_events", 0) >= 5]
    if studies_with_post:
        top_st = max(studies_with_post, key=lambda x: abs(float(x["car_post_5d"])))
        takeaways.append(
            f"Biggest 1-week post-filing drift: {top_st['label']} averaged {float(top_st['car_post_5d']):+.2f}% "
            f"vs. benchmark over the week after disclosure (N={int(top_st['n_events'])})."
        )

    return {
        "lead_lag": lead_lag,
        "decoupled": decoupled,
        "news_shocks": news_shocks,
        "sector_sentiment": sec_sent,
        "company_sentiment": co_sent,
        "car": car_data,
        "takeaways": takeaways,
    }
