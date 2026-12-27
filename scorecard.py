"""
Causal Lab — Phase 3 (Tier C) Immutable T=0 Paper Scorecard, Strict Forward Auto-Grader
& Post-Mortem Signal Lab Analytics (Zero Lookahead Bias).

Scientific Rules:
1. NEVER backtests LLM/model opinions on historical news.
2. Append-only T=0 lock: anchors `stock_price_t0` and `benchmark_price_t0` strictly to the
   FIRST trading-day close `>= locked_at[:10]`. If locked on a weekend/holiday, records
   `t0_status = 'PENDING_NEXT_CLOSE'` and settles permanently on the next market close.
3. Once `t0_status = 'LOCKED'`, a SQLite BEFORE UPDATE trigger enforces strict immutability.
4. Grades out-of-sample Excess Return vs Hub Benchmark (Alpha %) and Volatility-Adjusted Alpha
   at exact trading-day horizons: T+1d, T+5d, T+20d, T+60d.
5. Flags Earnings-Week Confounders (+/- 5 trading days) separately and flags Low-N (N < 20).
"""

import math
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

from connectors.macro_feeds import get_latest_market_regime
from connectors.market_prices import is_within_earnings_window
from db import get_db_connection, init_db, utc_now_iso

HORIZONS: Tuple[int, ...] = (1, 5, 20, 60)


def _find_t0_bar(conn, company_id: int, benchmark_key: str, lock_date: str) -> Optional[Dict[str, Any]]:
    """
    Strictly selects the FIRST available market close on or AFTER `lock_date` (zero lookahead).
    Never reaches backwards to a prior close!
    """
    st_row = conn.execute(
        """
        SELECT trade_date, close_val, atr_14_pct
        FROM market_prices_daily
        WHERE company_id = ? AND trade_date >= ?
        ORDER BY trade_date ASC
        LIMIT 1
        """,
        (company_id, lock_date),
    ).fetchone()
    if not st_row:
        return None

    t0_date = str(st_row["trade_date"])
    # Benchmark on same trading date (or most recent prior benchmark close if regional holiday differs)
    bm_row = conn.execute(
        """
        SELECT obs_date, value
        FROM macro_observations
        WHERE series_key = ? AND obs_date <= ?
        ORDER BY obs_date DESC
        LIMIT 1
        """,
        (benchmark_key, t0_date),
    ).fetchone()
    if not bm_row or float(bm_row["value"]) <= 0:
        return None

    return {
        "t0_trade_date": t0_date,
        "stock_price_t0": float(st_row["close_val"]),
        "benchmark_price_t0": float(bm_row["value"]),
        "atr_14_t0": float(st_row["atr_14_pct"]) if st_row["atr_14_pct"] is not None else None,
    }


def lock_hypotheses_from_dossiers(
    *,
    db_path: str = "",
    min_confidence: int = 62,
    max_lock: int = 80,
) -> Dict[str, int]:
    """
    Creates immutable append-only `paper_hypotheses` rows at T=0 for newly generated dossiers.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    lock_date = now_iso[:10]
    active_regime = str(get_latest_market_regime(db_path=db_path).get("regime_tag") or "UNKNOWN")
    conn = get_db_connection(db_path)
    locked_now = 0
    pending_t0 = 0

    try:
        rows = conn.execute(
            """
            SELECT d.*, l.order_type, l.source_origin, l.source_tier, l.match_confidence,
                   c.ticker, c.hub, c.benchmark_series_key,
                   COALESCE(e.market_impact_score, 70) AS impact_score
            FROM causal_dossiers d
            JOIN event_company_links l ON l.id = d.link_id
            JOIN companies c ON c.id = d.company_id
            LEFT JOIN event_clusters e ON e.id = d.event_cluster_id
            LEFT JOIN paper_hypotheses h ON h.dossier_id = d.id
            WHERE h.id IS NULL AND l.match_confidence >= ?
            ORDER BY l.match_confidence DESC, d.id DESC
            LIMIT ?
            """,
            (min_confidence, max_lock),
        ).fetchall()

        for r in rows:
            cid = int(r["company_id"])
            bkey = str(r["benchmark_series_key"])
            t0 = _find_t0_bar(conn, cid, bkey, lock_date)

            in_earn, _ed = is_within_earnings_window(cid, lock_date, db_path=db_path)
            priced_flag = 1 if str(r["priced_in_status"]) == "ALREADY_PRICED_IN" else 0

            if t0 is not None:
                t0_status = "LOCKED"
                t0_date = t0["t0_trade_date"]
                sp0 = t0["stock_price_t0"]
                bp0 = t0["benchmark_price_t0"]
                atr0 = t0["atr_14_t0"]
                locked_now += 1
            else:
                t0_status = "PENDING_NEXT_CLOSE"
                t0_date = ""
                sp0 = None
                bp0 = None
                atr0 = None
                pending_t0 += 1

            conn.execute(
                """
                INSERT OR IGNORE INTO paper_hypotheses (
                    dossier_id, company_id, ticker, hub, benchmark_series_key,
                    locked_at, t0_status, t0_trade_date, stock_price_t0, benchmark_price_t0,
                    atr_14_t0, direction, order_type, primary_mechanism, source_origin,
                    source_tier, market_impact_score, match_confidence,
                    priced_in_5d_pct, priced_in_flag, earnings_confounder_flag,
                    regime_tag, confluence_score, signal_latency_hours, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                """,
                (
                    int(r["id"]), cid, str(r["ticker"]), str(r["hub"]), bkey,
                    now_iso, t0_status, t0_date, sp0, bp0, atr0,
                    str(r["direction"]), str(r["order_type"]), str(r["primary_mechanism"]),
                    str(r["source_origin"]), int(r["source_tier"]), int(r["impact_score"]),
                    int(r["match_confidence"]), r["priced_in_5d_pct"], priced_flag,
                    1 if in_earn else 0, active_regime,
                    int(r["confluence_score"] or 0), r["signal_latency_hours"],
                ),
            )
        conn.commit()
    finally:
        conn.close()

    return {"locked_immediate": locked_now, "pending_next_close": pending_t0}


def settle_pending_t0_prices(*, db_path: str = "") -> int:
    """
    Settles any `PENDING_NEXT_CLOSE` hypothesis once the first trading-day close >= locked_at[:10]
    arrives in `market_prices_daily`. Once transitioned to `LOCKED`, immutability trigger activates.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    settled = 0
    try:
        rows = conn.execute(
            "SELECT id, company_id, benchmark_series_key, locked_at FROM paper_hypotheses WHERE t0_status = 'PENDING_NEXT_CLOSE'"
        ).fetchall()
        for r in rows:
            t0 = _find_t0_bar(conn, int(r["company_id"]), str(r["benchmark_series_key"]), str(r["locked_at"])[:10])
            if t0 is None:
                continue
            conn.execute(
                """
                UPDATE paper_hypotheses
                SET t0_status = 'LOCKED',
                    t0_trade_date = ?,
                    stock_price_t0 = ?,
                    benchmark_price_t0 = ?,
                    atr_14_t0 = ?
                WHERE id = ? AND t0_status = 'PENDING_NEXT_CLOSE'
                """,
                (t0["t0_trade_date"], t0["stock_price_t0"], t0["benchmark_price_t0"], t0["atr_14_t0"], int(r["id"])),
            )
            settled += 1
        conn.commit()
    finally:
        conn.close()
    return settled


def grade_open_hypotheses(*, db_path: str = "") -> Dict[str, int]:
    """
    Strictly forward out-of-sample auto-grader for T+1d, T+5d, T+20d, and T+60d trading days.
    Measures Excess Return vs Hub Benchmark (Alpha %) and flags earnings overlaps during window.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    grades_written = 0
    completed = 0

    try:
        open_hyps = conn.execute(
            """
            SELECT * FROM paper_hypotheses
            WHERE t0_status = 'LOCKED' AND status = 'OPEN'
              AND stock_price_t0 IS NOT NULL AND benchmark_price_t0 IS NOT NULL
            """
        ).fetchall()

        for h in open_hyps:
            hid = int(h["id"])
            cid = int(h["company_id"])
            t0_date = str(h["t0_trade_date"])
            sp0 = float(h["stock_price_t0"])
            bp0 = float(h["benchmark_price_t0"])
            atr0 = float(h["atr_14_t0"]) if h["atr_14_t0"] else None
            bkey = str(h["benchmark_series_key"])
            direction = str(h["direction"])
            if sp0 <= 0 or bp0 <= 0:
                continue

            existing_horizons = {
                int(r["horizon_days"])
                for r in conn.execute(
                    "SELECT horizon_days FROM hypothesis_grades WHERE hypothesis_id = ?",
                    (hid,),
                ).fetchall()
            }

            future_bars = conn.execute(
                """
                SELECT trade_date, close_val
                FROM market_prices_daily
                WHERE company_id = ? AND trade_date > ?
                ORDER BY trade_date ASC
                LIMIT 65
                """,
                (cid, t0_date),
            ).fetchall()

            earn_dates = [
                str(r["earnings_date"])[:10]
                for r in conn.execute(
                    "SELECT earnings_date FROM earnings_calendar WHERE company_id = ?",
                    (cid,),
                ).fetchall()
            ]

            for hz in HORIZONS:
                if hz in existing_horizons or len(future_bars) < hz:
                    continue
                target_bar = future_bars[hz - 1]
                tn_date = str(target_bar["trade_date"])
                sp_n = float(target_bar["close_val"])

                bm_row = conn.execute(
                    """
                    SELECT value FROM macro_observations
                    WHERE series_key = ? AND obs_date <= ?
                    ORDER BY obs_date DESC
                    LIMIT 1
                    """,
                    (bkey, tn_date),
                ).fetchone()
                if not bm_row or float(bm_row["value"]) <= 0:
                    continue
                bp_n = float(bm_row["value"])

                st_ret = round(((sp_n - sp0) / sp0) * 100.0, 4)
                bm_ret = round(((bp_n - bp0) / bp0) * 100.0, 4)
                alpha = round(st_ret - bm_ret, 4)
                vol_adj = round(alpha / atr0, 3) if (atr0 and atr0 > 0) else None

                if direction == "TAILWIND":
                    hit = 1 if alpha > 0 else 0
                elif direction == "HEADWIND":
                    hit = 1 if alpha < 0 else 0
                else:
                    hit = None

                earn_overlap = 1 if any(t0_date <= ed <= tn_date for ed in earn_dates) else 0

                conn.execute(
                    """
                    INSERT OR IGNORE INTO hypothesis_grades (
                        hypothesis_id, horizon_days, target_trade_date,
                        stock_price_tn, benchmark_price_tn, stock_return_pct,
                        benchmark_return_pct, excess_alpha_pct, vol_adj_alpha,
                        hit_bool, earnings_overlap, graded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        hid, hz, tn_date, sp_n, bp_n, st_ret, bm_ret,
                        alpha, vol_adj, hit, earn_overlap, now_iso,
                    ),
                )
                grades_written += 1
                existing_horizons.add(hz)

            if all(hz in existing_horizons for hz in HORIZONS):
                conn.execute("UPDATE paper_hypotheses SET status = 'GRADED_COMPLETE' WHERE id = ?", (hid,))
                completed += 1

        conn.commit()
    finally:
        conn.close()

    return {"grades_written": grades_written, "hypotheses_completed": completed}


def exact_binomial_two_sided_p(hits: int, n: int) -> Optional[float]:
    """Phase 4A Upgrade #6: Exact two-sided Binomial p-value against H0: p = 0.50 (pure Python)."""
    if n <= 0:
        return None
    k = min(hits, n - hits)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 4)


def _latency_bucket(hrs: Any) -> str:
    if hrs is None:
        return "UNKNOWN"
    v = float(hrs)
    if v < 2.0:
        return "<2h"
    if v < 12.0:
        return "2-12h"
    if v < 24.0:
        return "12-24h"
    return ">24h"


def _aggregate_bucket(rows: List[Dict[str, Any]], key_fn) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        k = str(key_fn(r))
        groups.setdefault(k, []).append(r)

    out: List[Dict[str, Any]] = []
    for k, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        directional = [it for it in items if it["hit_bool"] is not None]
        hits = sum(int(it["hit_bool"]) for it in directional)
        n_dir = len(directional)
        # Signed directional alpha (positive = thesis moved in predicted direction vs benchmark)
        signed_alphas = [
            float(it["excess_alpha_pct"]) if it["direction"] == "TAILWIND" else -float(it["excess_alpha_pct"])
            for it in directional
        ]
        wins = [a for a in signed_alphas if a > 0]
        losses = [abs(a) for a in signed_alphas if a < 0]
        avg_win = (sum(wins) / len(wins)) if wins else None
        avg_loss = (sum(losses) / len(losses)) if losses else None
        payoff_ratio = round(avg_win / avg_loss, 2) if (avg_win is not None and avg_loss and avg_loss > 1e-6) else None

        out.append({
            "label": k,
            "n_total": len(items),
            "n_directional": n_dir,
            "hit_rate_pct": round((hits / n_dir) * 100.0, 1) if n_dir > 0 else None,
            "mean_alpha_pct": round(sum(signed_alphas) / n_dir, 2) if n_dir > 0 else None,
            "median_alpha_pct": round(median(signed_alphas), 2) if n_dir > 0 else None,
            "payoff_ratio": payoff_ratio,
            "p_value": exact_binomial_two_sided_p(hits, n_dir),
            "low_sample": n_dir < 20,
        })
    return out


def compute_signal_lab_metrics(*, db_path: str = "", horizon: Optional[int] = None) -> Dict[str, Any]:
    """
    Computes Post-Mortem Signal Lab telemetry sliced by:
    - Source Origin, Mechanism, Market Hub, Order Type, Priced-In vs Fresh,
      Earnings Confounder vs Clean, Market Regime, Multi-Layer Confluence,
      Alpha Decay Latency (<2h / 2-12h / 12-24h / >24h), and Time Horizon.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        total_hyps = int(conn.execute("SELECT COUNT(*) FROM paper_hypotheses").fetchone()[0])
        locked_hyps = int(conn.execute("SELECT COUNT(*) FROM paper_hypotheses WHERE t0_status = 'LOCKED'").fetchone()[0])
        pending_hyps = total_hyps - locked_hyps

        params: List[Any] = []
        where_hz = ""
        if horizon in HORIZONS:
            where_hz = "WHERE g.horizon_days = ?"
            params.append(int(horizon))

        graded_rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT g.*, h.ticker, h.hub, h.direction, h.order_type, h.primary_mechanism,
                       h.source_origin, h.source_tier, h.priced_in_flag, h.earnings_confounder_flag,
                       h.regime_tag, h.confluence_score, h.signal_latency_hours
                FROM hypothesis_grades g
                JOIN paper_hypotheses h ON h.id = g.hypothesis_id
                {where_hz}
                ORDER BY g.graded_at DESC
                """,
                params,
            ).fetchall()
        ]
    finally:
        conn.close()

    return {
        "summary": {
            "total_hypotheses": total_hyps,
            "locked_t0": locked_hyps,
            "pending_next_close": pending_hyps,
            "total_grades": len(graded_rows),
        },
        "by_source": _aggregate_bucket(graded_rows, lambda r: r["source_origin"]),
        "by_mechanism": _aggregate_bucket(graded_rows, lambda r: r["primary_mechanism"]),
        "by_hub": _aggregate_bucket(graded_rows, lambda r: r["hub"]),
        "by_order": _aggregate_bucket(graded_rows, lambda r: r["order_type"]),
        "by_regime": _aggregate_bucket(graded_rows, lambda r: r.get("regime_tag") or "UNKNOWN"),
        "by_confluence": _aggregate_bucket(graded_rows, lambda r: "MULTI_CONFLUENCE (>=2 Layers)" if int(r.get("confluence_score") or 0) >= 50 else "SINGLE_SIGNAL"),
        "by_latency": _aggregate_bucket(graded_rows, lambda r: _latency_bucket(r.get("signal_latency_hours"))),
        "by_priced_in": _aggregate_bucket(graded_rows, lambda r: "ALREADY_PRICED_IN" if r["priced_in_flag"] else "FRESH_OR_PARTIAL"),
        "by_confounder": _aggregate_bucket(graded_rows, lambda r: "EARNINGS_CONFOUNDED" if (r["earnings_confounder_flag"] or r["earnings_overlap"]) else "CLEAN_NON_EARNINGS"),
        "by_horizon": _aggregate_bucket(graded_rows, lambda r: f"T+{r['horizon_days']}d"),
    }
