"""
Causal Lab — Phase 4A Scientific Upgrade #3a: Rolling 252-Day Empirical Macro Betas.

Computes pure-Python OLS daily return betas of every watchlist stock against core macro series
(Brent Crude, USD/INR, USD/JPY, US 10Y Yield, Copper, DXY) and compares empirical reality directly
against each company's Theoretical Exposure Card weight (ALIGNED / DIVERGENT / WEAK).
"""

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from db import get_db_connection, init_db, utc_now_iso

BETA_MACRO_MAP: List[Tuple[str, str]] = [
    ("BRENT", "brent_crude"),
    ("USD_INR", "usd_inr"),
    ("USD_JPY", "usd_jpy"),
    ("US10Y", "us_10y_yield"),
    ("COPPER", "copper_metals"),
    ("DXY", "us_dollar_dxy"),
]


def compute_ols_beta(xs: List[float], ys: List[float]) -> Optional[Tuple[float, float, float]]:
    """Returns (beta, corr_r, r_squared) for Y (stock return) regressed on X (macro return)."""
    n = min(len(xs), len(ys))
    if n < 25:
        return None
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    cov = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    var_x = sum((xs[i] - mx) ** 2 for i in range(n))
    var_y = sum((ys[i] - my) ** 2 for i in range(n))
    if var_x <= 1e-10 or var_y <= 1e-10:
        return None
    beta = cov / var_x
    r = cov / math.sqrt(var_x * var_y)
    return round(beta, 4), round(r, 4), round(r * r, 4)


def compute_all_empirical_betas(*, db_path: str = "", window_days: int = 252) -> Dict[str, int]:
    """Computes and persists rolling 252-day empirical macro betas for all active watchlist companies."""
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    computed = 0
    divergent_cnt = 0

    try:
        # Load trailing macro daily returns per tracked series
        macro_rets: Dict[str, Dict[str, float]] = {}
        for skey, _ch in BETA_MACRO_MAP:
            rows = conn.execute(
                """
                SELECT obs_date, change_1d_pct
                FROM macro_observations
                WHERE series_key = ? AND change_1d_pct IS NOT NULL
                ORDER BY obs_date DESC
                LIMIT ?
                """,
                (skey, window_days + 40),
            ).fetchall()
            macro_rets[skey] = {str(r["obs_date"]): float(r["change_1d_pct"]) for r in rows}

        companies = conn.execute(
            """
            SELECT c.id, c.ticker, e.macro_sensitivities_json
            FROM companies c
            JOIN company_exposures e ON e.company_id = c.id
            WHERE c.active = 1
            """
        ).fetchall()

        for comp in companies:
            cid = int(comp["id"])
            try:
                sens_map = json.loads(str(comp["macro_sensitivities_json"] or "{}"))
            except Exception:
                sens_map = {}

            st_rows = conn.execute(
                """
                SELECT trade_date, return_1d_pct
                FROM market_prices_daily
                WHERE company_id = ? AND return_1d_pct IS NOT NULL
                ORDER BY trade_date DESC
                LIMIT ?
                """,
                (cid, window_days),
            ).fetchall()
            if len(st_rows) < 25:
                continue
            as_of = str(st_rows[0]["trade_date"])

            for skey, ch_key in BETA_MACRO_MAP:
                m_map = macro_rets.get(skey) or {}
                xs: List[float] = []
                ys: List[float] = []
                for sr in st_rows:
                    td = str(sr["trade_date"])
                    if td in m_map:
                        xs.append(m_map[td])
                        ys.append(float(sr["return_1d_pct"]))

                ols = compute_ols_beta(xs, ys)
                if ols is None:
                    continue
                beta, corr_r, r_sq = ols
                theo_w = int(sens_map.get(ch_key) or 0)

                if abs(corr_r) < 0.10:
                    align = "WEAK"
                elif theo_w == 0:
                    align = "EMPIRICAL_ONLY"
                elif (theo_w > 0 and beta > 0) or (theo_w < 0 and beta < 0):
                    align = "ALIGNED"
                else:
                    align = "DIVERGENT"
                    divergent_cnt += 1

                conn.execute(
                    """
                    INSERT INTO company_macro_betas (
                        company_id, macro_series_key, as_of_date, window_days,
                        beta, corr_r, r_squared, n_obs, theoretical_weight,
                        alignment_status, computed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(company_id, macro_series_key) DO UPDATE SET
                        as_of_date = excluded.as_of_date,
                        window_days = excluded.window_days,
                        beta = excluded.beta,
                        corr_r = excluded.corr_r,
                        r_squared = excluded.r_squared,
                        n_obs = excluded.n_obs,
                        theoretical_weight = excluded.theoretical_weight,
                        alignment_status = excluded.alignment_status,
                        computed_at = excluded.computed_at
                    """,
                    (cid, skey, as_of, window_days, beta, corr_r, r_sq, len(xs), theo_w, align, now_iso),
                )
                computed += 1

        conn.commit()
    finally:
        conn.close()

    return {"betas_computed": computed, "divergent_count": divergent_cnt}
