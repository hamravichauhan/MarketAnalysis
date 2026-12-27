"""
Causal Lab — Phase 4E Tamper-Evident Daily Real-Market Accuracy Proof Ledger.

Every single day, seals one append-only, cryptographically hash-chained record of:
  1. Real-market benchmark & macro closes (S&P 500, Nifty 50, Euro STOXX 50, Nikkei, Hang Seng, Brent, Gold, US10Y, VIX)
  2. Cumulative & daily out-of-sample accuracy across T+1d, T+5d, T+20d, and T+60d
  3. Median excess alpha vs hub benchmark, payoff ratio, and exact binomial p-value
  4. Per-hub, per-sector, and per-source real-market accuracy snapshots
  5. EOD pre-move catch rate vs unexplained moves
  6. Daily append-only `source_trust_history`
  7. Archival proof files on disk (`data/proof_ledger/YYYY-MM-DD.json`, `ledger.jsonl`, `daily_accuracy.csv`)

Immutability Guarantees:
  - SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers prevent any mutation of sealed daily proofs.
  - SHA-256 hash chain (`prev_chain_hash -> chain_hash`) detects any external tampering immediately.
  - Strictly analytical research proof — NOT financial advice.
"""

import csv
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import config as _cfg
from analytics_compare import build_sector_country_scoreboard
from connectors.macro_feeds import get_latest_macro_snapshot, get_latest_market_regime
from db import get_db_connection, init_db, utc_now_iso
from scorecard import compute_signal_lab_metrics

GENESIS_HASH = "GENESIS_CAUSAL_LAB_PROOF_V1"
PROOF_BENCHMARK_KEYS = (
    "IDX_GSPC", "IDX_NSEI", "IDX_STOXX50E", "IDX_N225", "IDX_HSI",
    "BRENT", "GOLD", "US10Y", "VIX", "DXY",
)


def _jload(raw: Any, default: Any) -> Any:
    if isinstance(raw, (list, dict)):
        return raw
    try:
        val = json.loads(str(raw or ""))
        return val if isinstance(val, type(default)) else default
    except Exception:
        return default


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _compute_payload_hash(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _compute_chain_hash(prev_hash: str, proof_date: str, payload_sha256: str) -> str:
    raw = f"{prev_hash}|{proof_date}|{payload_sha256}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _proof_payload_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Canonical payload dictionary hashed into `payload_sha256`."""
    return {
        "proof_date": str(row["proof_date"]),
        "regime_tag": str(row.get("regime_tag") or "UNKNOWN"),
        "vix_close": row.get("vix_close"),
        "benchmarks": _jload(row.get("benchmarks_json"), {}),
        "total_hypotheses": int(row.get("total_hypotheses") or 0),
        "locked_t0_count": int(row.get("locked_t0_count") or 0),
        "pending_t0_count": int(row.get("pending_t0_count") or 0),
        "new_hypotheses_today": int(row.get("new_hypotheses_today") or 0),
        "graded_1d_count": int(row.get("graded_1d_count") or 0),
        "hit_rate_1d_pct": row.get("hit_rate_1d_pct"),
        "median_alpha_1d_pct": row.get("median_alpha_1d_pct"),
        "graded_5d_count": int(row.get("graded_5d_count") or 0),
        "hit_rate_5d_pct": row.get("hit_rate_5d_pct"),
        "median_alpha_5d_pct": row.get("median_alpha_5d_pct"),
        "payoff_ratio_5d": row.get("payoff_ratio_5d"),
        "binomial_p_5d": row.get("binomial_p_5d"),
        "graded_20d_count": int(row.get("graded_20d_count") or 0),
        "hit_rate_20d_pct": row.get("hit_rate_20d_pct"),
        "median_alpha_20d_pct": row.get("median_alpha_20d_pct"),
        "graded_60d_count": int(row.get("graded_60d_count") or 0),
        "hit_rate_60d_pct": row.get("hit_rate_60d_pct"),
        "median_alpha_60d_pct": row.get("median_alpha_60d_pct"),
        "eod_total_moves": int(row.get("eod_total_moves") or 0),
        "eod_pre_move_caught": int(row.get("eod_pre_move_caught") or 0),
        "eod_pre_move_pct": row.get("eod_pre_move_pct"),
        "eod_unexplained_gaps": int(row.get("eod_unexplained_gaps") or 0),
        "top_source_name": str(row.get("top_source_name") or ""),
        "top_source_score": row.get("top_source_score"),
        "top_sector_name": str(row.get("top_sector_name") or ""),
        "top_sector_20d_pct": row.get("top_sector_20d_pct"),
        "hub_accuracy": _jload(row.get("hub_accuracy_json"), {}),
        "sector_accuracy": _jload(row.get("sector_accuracy_json"), {}),
        "source_accuracy": _jload(row.get("source_accuracy_json"), {}),
        "notable_grades": _jload(row.get("notable_grades_json"), []),
    }


def get_proof_archive_dir(db_path: str = "", archive_dir: str = "") -> str:
    if archive_dir:
        return archive_dir
    if _cfg.is_testing_mode():
        resolved_db = _cfg.get_db_path(db_path)
        return os.path.join(os.path.dirname(os.path.abspath(resolved_db)), "proof_ledger")
    return os.path.join(_cfg.DATA_DIR, "proof_ledger")


def _snapshot_source_trust_history(conn, as_of_date: str, now_iso: str) -> int:
    rows = conn.execute(
        """
        SELECT source_name, sector, trust_score, accuracy_pts, recall_pts,
               speed_pts, snr_pts, uptime_pts, n_forward_grades, n_pre_move_catches
        FROM source_trust_scores
        """
    ).fetchall()
    inserted = 0
    for r in rows:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO source_trust_history (
                as_of_date, source_name, sector, trust_score, accuracy_pts,
                recall_pts, speed_pts, snr_pts, uptime_pts,
                n_forward_grades, n_pre_move_catches, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                as_of_date, r["source_name"], r["sector"], float(r["trust_score"]),
                float(r["accuracy_pts"]), float(r["recall_pts"]), float(r["speed_pts"]),
                float(r["snr_pts"]), float(r["uptime_pts"]),
                int(r["n_forward_grades"] or 0), int(r["n_pre_move_catches"] or 0), now_iso,
            ),
        )
        if cur.rowcount > 0:
            inserted += 1
    return inserted


def _write_archive_files(db_path: str = "", archive_dir: str = "") -> Dict[str, str]:
    """Writes durable human- and machine-readable daily proof receipts, JSONL chain, and CSV."""
    out_dir = get_proof_archive_dir(db_path=db_path, archive_dir=archive_dir)
    os.makedirs(out_dir, exist_ok=True)

    conn = get_db_connection(db_path)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_accuracy_proof_ledger ORDER BY proof_date ASC, id ASC"
            ).fetchall()
        ]
    finally:
        conn.close()

    jsonl_path = os.path.join(out_dir, "ledger.jsonl")
    csv_path = os.path.join(out_dir, "daily_accuracy.csv")

    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for row in rows:
            receipt = {
                "proof_date": row["proof_date"],
                "created_at": row["created_at"],
                "payload_sha256": row["payload_sha256"],
                "prev_chain_hash": row["prev_chain_hash"],
                "chain_hash": row["chain_hash"],
                "payload": _proof_payload_from_row(row),
            }
            jf.write(json.dumps(receipt, sort_keys=True, ensure_ascii=True) + "\n")
            day_file = os.path.join(out_dir, f"{row['proof_date']}.json")
            if not os.path.exists(day_file):
                with open(day_file, "w", encoding="utf-8") as df:
                    json.dump(receipt, df, indent=2, sort_keys=True)

    csv_text = export_daily_proof_csv(db_path=db_path)
    with open(csv_path, "w", encoding="utf-8") as cf:
        cf.write(csv_text)

    return {"archive_dir": out_dir, "jsonl_path": jsonl_path, "csv_path": csv_path}


def record_daily_accuracy_proof(
    *,
    proof_date: str = "",
    db_path: str = "",
    archive_dir: str = "",
) -> Dict[str, Any]:
    """
    Seals today's immutable real-market accuracy proof record into SQLite and disk archive.
    Idempotent: if `proof_date` is already sealed, NEVER modifies it (immutability guarantee).
    """
    init_db(db_path)
    day_str = (proof_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")).strip()[:10]
    now_iso = utc_now_iso()

    conn = get_db_connection(db_path)
    try:
        existing = conn.execute(
            "SELECT id, proof_date, payload_sha256, chain_hash FROM daily_accuracy_proof_ledger WHERE proof_date = ? LIMIT 1",
            (day_str,),
        ).fetchone()
        if existing:
            trust_hist = _snapshot_source_trust_history(conn, day_str, now_iso)
            conn.commit()
            paths = _write_archive_files(db_path=db_path, archive_dir=archive_dir)
            return {
                "status": "already_sealed",
                "proof_date": day_str,
                "chain_hash": existing["chain_hash"],
                "payload_sha256": existing["payload_sha256"],
                "trust_history_inserted": trust_hist,
                **paths,
            }

        # Real-market benchmark & macro closes
        regime = get_latest_market_regime(db_path=db_path)
        macro_snap = get_latest_macro_snapshot(db_path=db_path)
        benchmarks: Dict[str, Any] = {}
        for m in macro_snap:
            sk = str(m["series_key"])
            if sk in PROOF_BENCHMARK_KEYS:
                benchmarks[sk] = {
                    "obs_date": m["obs_date"],
                    "value": round(float(m["value"]), 4),
                    "change_1d_pct": round(float(m["change_1d_pct"]), 2) if m.get("change_1d_pct") is not None else None,
                    "zscore_20d": round(float(m["zscore_20d"]), 2) if m.get("zscore_20d") is not None else None,
                }

        # Hypothesis counts
        total_hyps = int(conn.execute("SELECT COUNT(*) FROM paper_hypotheses").fetchone()[0])
        locked_t0 = int(conn.execute("SELECT COUNT(*) FROM paper_hypotheses WHERE t0_status = 'LOCKED'").fetchone()[0])
        pending_t0 = int(conn.execute("SELECT COUNT(*) FROM paper_hypotheses WHERE t0_status = 'PENDING_NEXT_CLOSE'").fetchone()[0])
        new_today = int(
            conn.execute("SELECT COUNT(*) FROM paper_hypotheses WHERE SUBSTR(locked_at, 1, 10) = ?", (day_str,)).fetchone()[0]
        )

        # Real-market forward accuracy per horizon via Signal Lab engine
        lab_all = compute_signal_lab_metrics(horizon=None, db_path=db_path)
        hz_map = {str(b["label"]): b for b in lab_all.get("by_horizon", [])}
        lab_5 = compute_signal_lab_metrics(horizon=5, db_path=db_path)

        ov1 = hz_map.get("T+1d", {})
        ov5 = hz_map.get("T+5d", {})
        ov20 = hz_map.get("T+20d", {})
        ov60 = hz_map.get("T+60d", {})

        # EOD backtracking stats
        eod_row = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN attribution_status = 'PRE_MOVE_CAUGHT' THEN 1 ELSE 0 END) AS pre_caught,
                   SUM(CASE WHEN attribution_status = 'UNEXPLAINED_GAP' THEN 1 ELSE 0 END) AS gaps
            FROM eod_move_attributions
            """
        ).fetchone()
        eod_total = int(eod_row["total"] or 0)
        eod_pre = int(eod_row["pre_caught"] or 0)
        eod_gaps = int(eod_row["gaps"] or 0)
        eod_pct = round((eod_pre / eod_total) * 100.0, 1) if eod_total > 0 else None

        # Top source & top sector of the day
        top_src_row = conn.execute(
            "SELECT source_name, trust_score FROM source_trust_scores ORDER BY trust_score DESC, source_name ASC LIMIT 1"
        ).fetchone()
        top_source_name = str(top_src_row["source_name"]) if top_src_row else ""
        top_source_score = round(float(top_src_row["trust_score"]), 1) if top_src_row else None

        sec_board = build_sector_country_scoreboard(db_path=db_path)
        top_sec = sec_board["sectors"][0] if sec_board["sectors"] else {}
        top_sector_name = str(top_sec.get("key") or "")
        top_sector_20d = top_sec.get("avg_return_20d_pct")

        hub_acc = {
            b["label"]: {
                "n": b["n_directional"],
                "hit_rate_pct": b["hit_rate_pct"],
                "median_alpha_pct": b["median_alpha_pct"],
            }
            for b in lab_5.get("by_hub", [])
        }
        src_acc = {
            b["label"]: {
                "n": b["n_directional"],
                "hit_rate_pct": b["hit_rate_pct"],
                "median_alpha_pct": b["median_alpha_pct"],
            }
            for b in lab_5.get("by_source", [])
        }
        sec_acc = {
            s["key"]: {
                "live_score": s["live_score"],
                "avg_5d": s["avg_return_5d_pct"],
                "avg_20d": s["avg_return_20d_pct"],
                "hit_rate_5d_pct": s["hit_rate_5d_pct"],
            }
            for s in sec_board["sectors"]
        }

        # Notable latest real-market graded outcomes (up to 10)
        notable_rows = conn.execute(
            """
            SELECT h.ticker, h.hub, h.direction, h.source_origin, h.t0_trade_date,
                   h.stock_price_t0, g.horizon_days, g.target_trade_date,
                   g.stock_price_tn, g.stock_return_pct, g.benchmark_return_pct,
                   g.excess_alpha_pct, g.hit_bool
            FROM hypothesis_grades g
            JOIN paper_hypotheses h ON h.id = g.hypothesis_id
            ORDER BY g.graded_at DESC, ABS(g.excess_alpha_pct) DESC
            LIMIT 10
            """
        ).fetchall()
        notable_grades = [dict(r) for r in notable_rows]

        # Previous chain hash for tamper-evident cryptographic linking
        prev_row = conn.execute(
            "SELECT chain_hash FROM daily_accuracy_proof_ledger ORDER BY proof_date DESC, id DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(prev_row["chain_hash"]) if prev_row else GENESIS_HASH

        row_dict = {
            "proof_date": day_str,
            "regime_tag": str(regime.get("regime_tag") or "UNKNOWN"),
            "vix_close": round(float(regime["vix_close"]), 2) if regime.get("vix_close") is not None else None,
            "benchmarks_json": _canonical_json(benchmarks),
            "total_hypotheses": total_hyps,
            "locked_t0_count": locked_t0,
            "pending_t0_count": pending_t0,
            "new_hypotheses_today": new_today,
            "graded_1d_count": int(ov1.get("n_directional") or 0),
            "hit_rate_1d_pct": ov1.get("hit_rate_pct"),
            "median_alpha_1d_pct": ov1.get("median_alpha_pct"),
            "graded_5d_count": int(ov5.get("n_directional") or 0),
            "hit_rate_5d_pct": ov5.get("hit_rate_pct"),
            "median_alpha_5d_pct": ov5.get("median_alpha_pct"),
            "payoff_ratio_5d": ov5.get("payoff_ratio"),
            "binomial_p_5d": ov5.get("p_value"),
            "graded_20d_count": int(ov20.get("n_directional") or 0),
            "hit_rate_20d_pct": ov20.get("hit_rate_pct"),
            "median_alpha_20d_pct": ov20.get("median_alpha_pct"),
            "graded_60d_count": int(ov60.get("n_directional") or 0),
            "hit_rate_60d_pct": ov60.get("hit_rate_pct"),
            "median_alpha_60d_pct": ov60.get("median_alpha_pct"),
            "eod_total_moves": eod_total,
            "eod_pre_move_caught": eod_pre,
            "eod_pre_move_pct": eod_pct,
            "eod_unexplained_gaps": eod_gaps,
            "top_source_name": top_source_name,
            "top_source_score": top_source_score,
            "top_sector_name": top_sector_name,
            "top_sector_20d_pct": top_sector_20d,
            "hub_accuracy_json": _canonical_json(hub_acc),
            "sector_accuracy_json": _canonical_json(sec_acc),
            "source_accuracy_json": _canonical_json(src_acc),
            "notable_grades_json": _canonical_json(notable_grades),
        }

        payload = _proof_payload_from_row(row_dict)
        payload_sha = _compute_payload_hash(payload)
        chain_hash = _compute_chain_hash(prev_hash, day_str, payload_sha)

        conn.execute(
            """
            INSERT INTO daily_accuracy_proof_ledger (
                proof_date, created_at, regime_tag, vix_close, benchmarks_json,
                total_hypotheses, locked_t0_count, pending_t0_count, new_hypotheses_today,
                graded_1d_count, hit_rate_1d_pct, median_alpha_1d_pct,
                graded_5d_count, hit_rate_5d_pct, median_alpha_5d_pct, payoff_ratio_5d, binomial_p_5d,
                graded_20d_count, hit_rate_20d_pct, median_alpha_20d_pct,
                graded_60d_count, hit_rate_60d_pct, median_alpha_60d_pct,
                eod_total_moves, eod_pre_move_caught, eod_pre_move_pct, eod_unexplained_gaps,
                top_source_name, top_source_score, top_sector_name, top_sector_20d_pct,
                hub_accuracy_json, sector_accuracy_json, source_accuracy_json, notable_grades_json,
                payload_sha256, prev_chain_hash, chain_hash
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?
            )
            """,
            (
                day_str, now_iso, row_dict["regime_tag"], row_dict["vix_close"], row_dict["benchmarks_json"],
                row_dict["total_hypotheses"], row_dict["locked_t0_count"], row_dict["pending_t0_count"], row_dict["new_hypotheses_today"],
                row_dict["graded_1d_count"], row_dict["hit_rate_1d_pct"], row_dict["median_alpha_1d_pct"],
                row_dict["graded_5d_count"], row_dict["hit_rate_5d_pct"], row_dict["median_alpha_5d_pct"],
                row_dict["payoff_ratio_5d"], row_dict["binomial_p_5d"],
                row_dict["graded_20d_count"], row_dict["hit_rate_20d_pct"], row_dict["median_alpha_20d_pct"],
                row_dict["graded_60d_count"], row_dict["hit_rate_60d_pct"], row_dict["median_alpha_60d_pct"],
                row_dict["eod_total_moves"], row_dict["eod_pre_move_caught"], row_dict["eod_pre_move_pct"], row_dict["eod_unexplained_gaps"],
                row_dict["top_source_name"], row_dict["top_source_score"], row_dict["top_sector_name"], row_dict["top_sector_20d_pct"],
                row_dict["hub_accuracy_json"], row_dict["sector_accuracy_json"], row_dict["source_accuracy_json"], row_dict["notable_grades_json"],
                payload_sha, prev_hash, chain_hash,
            ),
        )
        trust_hist = _snapshot_source_trust_history(conn, day_str, now_iso)
        conn.commit()
    finally:
        conn.close()

    paths = _write_archive_files(db_path=db_path, archive_dir=archive_dir)
    return {
        "status": "sealed",
        "proof_date": day_str,
        "payload_sha256": payload_sha,
        "prev_chain_hash": prev_hash,
        "chain_hash": chain_hash,
        "trust_history_inserted": trust_hist,
        **paths,
    }


def verify_proof_chain(*, db_path: str = "") -> Dict[str, Any]:
    """Recomputes every single daily proof's SHA-256 payload & chain hash from GENESIS to latest."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_accuracy_proof_ledger ORDER BY proof_date ASC, id ASC"
            ).fetchall()
        ]
    finally:
        conn.close()

    breaks: List[Dict[str, str]] = []
    expected_prev = GENESIS_HASH
    latest_hash = GENESIS_HASH

    for row in rows:
        day = str(row["proof_date"])
        payload = _proof_payload_from_row(row)
        calc_payload_sha = _compute_payload_hash(payload)
        if calc_payload_sha != row["payload_sha256"]:
            breaks.append({"proof_date": day, "reason": "payload_sha256_mismatch"})
        if row["prev_chain_hash"] != expected_prev:
            breaks.append({"proof_date": day, "reason": "prev_chain_hash_mismatch"})
        calc_chain = _compute_chain_hash(row["prev_chain_hash"], day, calc_payload_sha)
        if calc_chain != row["chain_hash"]:
            breaks.append({"proof_date": day, "reason": "chain_hash_mismatch"})
        expected_prev = str(row["chain_hash"])
        latest_hash = expected_prev

    return {
        "valid": len(breaks) == 0,
        "days_verified": len(rows),
        "first_date": rows[0]["proof_date"] if rows else None,
        "latest_date": rows[-1]["proof_date"] if rows else None,
        "latest_hash": latest_hash,
        "breaks": breaks,
    }


def export_daily_proof_csv(*, db_path: str = "") -> str:
    """Exports the complete day-by-day tamper-evident accuracy proof table as CSV."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_accuracy_proof_ledger ORDER BY proof_date ASC, id ASC"
            ).fetchall()
        ]
    finally:
        conn.close()

    buf = io.StringIO()
    cols = [
        "proof_date", "created_at", "regime_tag", "vix_close",
        "total_hypotheses", "locked_t0_count", "pending_t0_count", "new_hypotheses_today",
        "graded_1d_count", "hit_rate_1d_pct", "median_alpha_1d_pct",
        "graded_5d_count", "hit_rate_5d_pct", "median_alpha_5d_pct", "payoff_ratio_5d", "binomial_p_5d",
        "graded_20d_count", "hit_rate_20d_pct", "median_alpha_20d_pct",
        "graded_60d_count", "hit_rate_60d_pct", "median_alpha_60d_pct",
        "eod_total_moves", "eod_pre_move_caught", "eod_pre_move_pct", "eod_unexplained_gaps",
        "top_source_name", "top_source_score", "top_sector_name", "top_sector_20d_pct",
        "payload_sha256", "prev_chain_hash", "chain_hash",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k) for k in cols})
    return buf.getvalue()


def export_graded_predictions_csv(*, db_path: str = "") -> str:
    """Exports every locked T=0 prediction paired with its real-market outcome & excess alpha."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT h.id AS hypothesis_id, h.locked_at, h.t0_status, h.t0_trade_date,
                       h.ticker, h.hub, h.direction, h.order_type, h.primary_mechanism,
                       h.source_origin, h.confluence_score, h.regime_tag,
                       h.stock_price_t0, h.benchmark_series_key, h.benchmark_price_t0,
                       h.earnings_confounder_flag,
                       g.horizon_days, g.target_trade_date, g.stock_price_tn,
                       g.benchmark_price_tn, g.stock_return_pct, g.benchmark_return_pct,
                       g.excess_alpha_pct, g.hit_bool, g.graded_at
                FROM paper_hypotheses h
                LEFT JOIN hypothesis_grades g ON g.hypothesis_id = h.id
                ORDER BY h.locked_at DESC, h.id DESC, g.horizon_days ASC
                """
            ).fetchall()
        ]
    finally:
        conn.close()

    buf = io.StringIO()
    cols = [
        "hypothesis_id", "locked_at", "t0_status", "t0_trade_date",
        "ticker", "hub", "direction", "order_type", "primary_mechanism",
        "source_origin", "confluence_score", "regime_tag",
        "stock_price_t0", "benchmark_series_key", "benchmark_price_t0",
        "earnings_confounder_flag",
        "horizon_days", "target_trade_date", "stock_price_tn",
        "benchmark_price_tn", "stock_return_pct", "benchmark_return_pct",
        "excess_alpha_pct", "hit_bool", "graded_at",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k) for k in cols})
    return buf.getvalue()


def build_fun_100_tracker(*, stake: float = 100.0, db_path: str = "") -> Dict[str, Any]:
    """
    Just-for-fun "$100 What-If?" paper calculator built strictly from real SQLite prices.

    Returns two strictly separated views:
      1. `live`: Real forward `T=0` calls (locked before future prices existed).
         - For `TAILWIND` (Likely Boost): long `$100` in the stock.
         - For `HEADWIND` (Likely Pressure): inverse/avoidance score (profit if stock fell).
         Also tracks `$100` in the matching local market benchmark for comparison.
      2. `past_fun`: Clearly labeled historical price snapshot (1M = 20 trading days,
         1Y = 252 trading days) showing what `$100` in flagship stocks would be worth today
         versus the S&P 500. Strictly NOT a backtest of AI opinions.
    """
    base_stake = max(1.0, float(stake or 100.0))
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        # 1. Live Forward Calls ($100 each)
        hyps = conn.execute(
            """
            SELECT h.id, h.ticker, h.hub, h.direction, h.t0_status, h.t0_trade_date,
                   h.stock_price_t0, h.benchmark_series_key, h.benchmark_price_t0,
                   h.primary_mechanism, h.locked_at, c.name AS company_name
            FROM paper_hypotheses h
            JOIN companies c ON c.id = h.company_id
            WHERE h.direction IN ('TAILWIND', 'HEADWIND')
            ORDER BY h.locked_at DESC, h.id DESC
            LIMIT 80
            """
        ).fetchall()

        # Latest grades (prefer T+5d -> T+1d -> latest)
        g_rows = conn.execute(
            """
            SELECT hypothesis_id, horizon_days, target_trade_date, stock_price_tn,
                   stock_return_pct, benchmark_return_pct, excess_alpha_pct, hit_bool
            FROM hypothesis_grades
            ORDER BY horizon_days ASC
            """
        ).fetchall()
        best_grade: Dict[int, Dict[str, Any]] = {}
        for gr in g_rows:
            hid = int(gr["hypothesis_id"])
            if hid not in best_grade or int(gr["horizon_days"]) in (5, 20):
                best_grade[hid] = dict(gr)

        # Fallback latest close for any LOCKED hypothesis awaiting its first official grade
        latest_co_px: Dict[str, Tuple[str, float]] = {}
        for pr in conn.execute(
            """
            SELECT c.ticker, p.trade_date, p.close_val
            FROM market_prices_daily p
            JOIN companies c ON c.id = p.company_id
            WHERE p.close_val IS NOT NULL AND p.close_val > 0
            ORDER BY p.trade_date ASC
            """
        ).fetchall():
            latest_co_px[str(pr["ticker"])] = (str(pr["trade_date"]), float(pr["close_val"]))

        live_rows: List[Dict[str, Any]] = []
        total_invested = 0.0
        total_value = 0.0
        total_bench_value = 0.0
        pending_count = 0

        for h in hyps:
            hid = int(h["id"])
            tk = str(h["ticker"])
            direction = str(h["direction"])
            t0_px = float(h["stock_price_t0"]) if h["stock_price_t0"] else None
            gr = best_grade.get(hid)

            if gr:
                raw_ret = float(gr["stock_return_pct"])
                bench_ret = float(gr["benchmark_return_pct"])
                label_date = str(gr["target_trade_date"])
                horizon_label = f"{int(gr['horizon_days'])}d"
            elif h["t0_status"] == "LOCKED" and t0_px and t0_px > 0 and tk in latest_co_px:
                lt_date, lt_px = latest_co_px[tk]
                if lt_date <= str(h["t0_trade_date"] or ""):
                    pending_count += 1
                    continue
                raw_ret = ((lt_px / t0_px) - 1.0) * 100.0
                bench_ret = 0.0
                label_date = lt_date
                horizon_label = "live"
            else:
                pending_count += 1
                continue

            # For Tailwind (Boost): long $100. For Headwind (Pressure): inverse fun score (gain if stock dropped)
            signed_ret = raw_ret if direction == "TAILWIND" else -raw_ret
            end_val = base_stake * (1.0 + signed_ret / 100.0)
            bench_val = base_stake * (1.0 + bench_ret / 100.0)

            total_invested += base_stake
            total_value += end_val
            total_bench_value += bench_val

            live_rows.append({
                "ticker": tk,
                "company_name": str(h["company_name"]),
                "direction": direction,
                "horizon_label": horizon_label,
                "end_date": label_date,
                "raw_return_pct": round(raw_ret, 2),
                "call_return_pct": round(signed_ret, 2),
                "value_usd": round(end_val, 2),
                "profit_usd": round(end_val - base_stake, 2),
                "bench_value_usd": round(bench_val, 2),
            })

        live_summary = {
            "count": len(live_rows),
            "pending_count": pending_count,
            "invested_usd": round(total_invested, 2),
            "value_usd": round(total_value, 2),
            "profit_usd": round(total_value - total_invested, 2),
            "bench_value_usd": round(total_bench_value, 2),
            "beat_bench_usd": round(total_value - total_bench_value, 2),
            "rows": live_rows[:12],
        }

        # 2. Past Real-Price Fun Comparison ("What if $100 1 month / 1 year ago?")
        featured_tickers = ("NVDA", "TSM", "ASML.AS", "RELIANCE.NS", "XOM", "INDIGO.NS", "TCS.NS")
        past_1m: List[Dict[str, Any]] = []
        past_1y: List[Dict[str, Any]] = []

        # Benchmark S&P 500
        spx_rows = conn.execute(
            "SELECT obs_date, value FROM macro_observations WHERE series_key = 'IDX_GSPC' AND value > 0 ORDER BY obs_date DESC LIMIT 260"
        ).fetchall()
        spx_1m_val = None
        spx_1y_val = None
        if len(spx_rows) >= 21:
            spx_now = float(spx_rows[0]["value"])
            spx_1m = float(spx_rows[20]["value"])
            spx_1m_val = round(base_stake * (spx_now / spx_1m), 2)
        if len(spx_rows) >= 252:
            spx_now = float(spx_rows[0]["value"])
            spx_1y = float(spx_rows[251]["value"])
            spx_1y_val = round(base_stake * (spx_now / spx_1y), 2)

        def _stock_past_entry(tk: str, cname: str, days_back: int) -> Optional[Dict[str, Any]]:
            p_rows = conn.execute(
                """
                SELECT p.trade_date, p.close_val
                FROM market_prices_daily p
                JOIN companies c ON c.id = p.company_id
                WHERE c.ticker = ? AND p.close_val IS NOT NULL AND p.close_val > 0
                ORDER BY p.trade_date DESC
                LIMIT ?
                """,
                (tk, days_back + 1),
            ).fetchall()
            if len(p_rows) <= days_back:
                return None
            now_px = float(p_rows[0]["close_val"])
            old_px = float(p_rows[days_back]["close_val"])
            if old_px <= 0:
                return None
            ret_pct = ((now_px / old_px) - 1.0) * 100.0
            val_usd = base_stake * (now_px / old_px)
            return {
                "ticker": tk,
                "name": cname,
                "start_date": str(p_rows[days_back]["trade_date"]),
                "end_date": str(p_rows[0]["trade_date"]),
                "return_pct": round(ret_pct, 2),
                "value_usd": round(val_usd, 2),
                "profit_usd": round(val_usd - base_stake, 2),
            }

        co_rows = conn.execute(
            "SELECT ticker, name FROM companies WHERE active = 1"
        ).fetchall()
        name_map = {str(r["ticker"]): str(r["name"]) for r in co_rows}

        for tk in featured_tickers:
            if tk not in name_map:
                continue
            e1m = _stock_past_entry(tk, name_map[tk], 20)
            if e1m:
                past_1m.append(e1m)
            e1y = _stock_past_entry(tk, name_map[tk], 251)
            if e1y:
                past_1y.append(e1y)

        past_1m.sort(key=lambda x: x["value_usd"], reverse=True)
        past_1y.sort(key=lambda x: x["value_usd"], reverse=True)

        # Pick top & bottom performers overall across all tracked companies (1M) for fun highlight
        chart_1m_labels = [r["ticker"] for r in past_1m]
        chart_1m_profits = [r["profit_usd"] for r in past_1m]
        if spx_1m_val is not None:
            chart_1m_labels.append("S&P 500")
            chart_1m_profits.append(round(spx_1m_val - base_stake, 2))

        chart_1y_labels = [r["ticker"] for r in past_1y]
        chart_1y_profits = [r["profit_usd"] for r in past_1y]
        if spx_1y_val is not None:
            chart_1y_labels.append("S&P 500")
            chart_1y_profits.append(round(spx_1y_val - base_stake, 2))

        # 3. Multi-line $100 Race Curves (1M daily / 1Y weekly) for Play/Pause Replay
        def _build_race(days_back: int, step: int) -> Dict[str, Any]:
            race_tickers = [r["ticker"] for r in (past_1m if days_back <= 25 else past_1y)[:4]]
            if not race_tickers:
                return {"dates": [], "series": []}
            # Build S&P 500 date->close map
            spx_map = {str(r["obs_date"]): float(r["value"]) for r in spx_rows}
            stock_maps: Dict[str, Dict[str, float]] = {}
            for tk in race_tickers:
                pr = conn.execute(
                    """
                    SELECT p.trade_date, p.close_val
                    FROM market_prices_daily p
                    JOIN companies c ON c.id = p.company_id
                    WHERE c.ticker = ? AND p.close_val IS NOT NULL AND p.close_val > 0
                    ORDER BY p.trade_date DESC
                    LIMIT ?
                    """,
                    (tk, days_back + 10),
                ).fetchall()
                stock_maps[tk] = {str(r["trade_date"]): float(r["close_val"]) for r in pr}

            # Intersect on S&P 500 dates (or first stock dates if SPX empty)
            anchor_dates = sorted(spx_map.keys()) if spx_map else sorted(next(iter(stock_maps.values())).keys())
            window_dates = anchor_dates[-(days_back + 1):]
            if len(window_dates) < 2:
                return {"dates": [], "series": []}
            sampled = window_dates[::step]
            if sampled[-1] != window_dates[-1]:
                sampled.append(window_dates[-1])

            out_series: List[Dict[str, Any]] = []
            for tk in race_tickers:
                sm = stock_maps[tk]
                base_val = None
                vals: List[Optional[float]] = []
                last_seen: Optional[float] = None
                for dt in sampled:
                    v = sm.get(dt)
                    if v is None:
                        # Nearest earlier close on or before dt
                        earlier = [k for k in sm.keys() if k <= dt]
                        if earlier:
                            v = sm[max(earlier)]
                    if v is not None and v > 0:
                        if base_val is None:
                            base_val = v
                        last_seen = round(base_stake * (v / base_val), 2)
                        vals.append(last_seen)
                    else:
                        vals.append(last_seen)
                if base_val is not None:
                    out_series.append({"name": tk, "values": vals})

            if spx_map:
                s_base = spx_map.get(sampled[0])
                if s_base and s_base > 0:
                    s_vals = []
                    last_s: Optional[float] = None
                    for dt in sampled:
                        sv = spx_map.get(dt)
                        if sv and sv > 0:
                            last_s = round(base_stake * (sv / s_base), 2)
                        s_vals.append(last_s)
                    out_series.append({"name": "S&P 500", "values": s_vals})

            return {
                "type": "multiline",
                "unit": "$",
                "y_label": f"Value ({'$' if base_stake == 100 else ''})",
                "dates": sampled,
                "series": out_series,
            }

        race_1m = _build_race(20, 1)
        race_1y = _build_race(251, 5)

        fx_rates = {"USD_INR": 84.0, "EUR_USD": 1.08}
        for sk in ("USD_INR", "EUR_USD"):
            fxr = conn.execute(
                "SELECT value FROM macro_observations WHERE series_key = ? AND value > 0 ORDER BY obs_date DESC LIMIT 1",
                (sk,),
            ).fetchone()
            if fxr and fxr["value"]:
                fx_rates[sk] = round(float(fxr["value"]), 4)

        # Fun headline teaser for `/`
        teaser_best = past_1m[0] if past_1m else None
        teaser_worst = past_1m[-1] if len(past_1m) > 1 else None

        return {
            "stake": round(base_stake, 2),
            "fx_rates": fx_rates,
            "live": live_summary,
            "past_fun": {
                "1m": past_1m,
                "1y": past_1y,
                "spx_1m_value": spx_1m_val,
                "spx_1y_value": spx_1y_val,
                "teaser_best": teaser_best,
                "teaser_worst": teaser_worst,
                "race_1m": race_1m,
                "race_1y": race_1y,
                "chart_1m": {
                    "type": "bar",
                    "unit": "$",
                    "labels": chart_1m_labels,
                    "values": chart_1m_profits,
                },
                "chart_1y": {
                    "type": "bar",
                    "unit": "$",
                    "labels": chart_1y_labels,
                    "values": chart_1y_profits,
                },
            },
        }
    finally:
        conn.close()


def build_proof_dashboard_data(*, db_path: str = "") -> Dict[str, Any]:
    """Prepares full Daily Proof Ledger dashboard payload for `/proof` and `/api/v1/proof/chain`."""
    init_db(db_path)
    chain_check = verify_proof_chain(db_path=db_path)
    conn = get_db_connection(db_path)
    try:
        raw_days = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_accuracy_proof_ledger ORDER BY proof_date DESC, id DESC LIMIT 180"
            ).fetchall()
        ]
        days = []
        for r in raw_days:
            r["benchmarks"] = _jload(r.get("benchmarks_json"), {})
            r["hub_accuracy"] = _jload(r.get("hub_accuracy_json"), {})
            r["source_accuracy"] = _jload(r.get("source_accuracy_json"), {})
            r["notable_grades"] = _jload(r.get("notable_grades_json"), [])
            days.append(r)

        recent_grades = [
            dict(g)
            for g in conn.execute(
                """
                SELECT h.id AS hypothesis_id, h.ticker, h.hub, h.direction, h.primary_mechanism,
                       h.source_origin, h.t0_trade_date, h.stock_price_t0,
                       g.horizon_days, g.target_trade_date, g.stock_price_tn,
                       g.stock_return_pct, g.benchmark_return_pct, g.excess_alpha_pct,
                       g.hit_bool, g.graded_at
                FROM hypothesis_grades g
                JOIN paper_hypotheses h ON h.id = g.hypothesis_id
                ORDER BY g.graded_at DESC, g.horizon_days ASC
                LIMIT 60
                """
            ).fetchall()
        ]

        trust_hist_count = int(conn.execute("SELECT COUNT(*) FROM source_trust_history").fetchone()[0])
    finally:
        conn.close()

    asc_days = list(reversed(days))
    chart_spec = {
        "type": "multiline",
        "dates": [d["proof_date"] for d in asc_days],
        "y_label": "Accuracy % / Hypotheses",
        "series": [
            {"name": "T+5D Hit Rate %", "values": [d.get("hit_rate_5d_pct") for d in asc_days]},
            {"name": "T+1D Hit Rate %", "values": [d.get("hit_rate_1d_pct") for d in asc_days]},
            {"name": "EOD Pre-Move Catch %", "values": [d.get("eod_pre_move_pct") for d in asc_days]},
        ],
    }

    latest = days[0] if days else None
    bench_labels: List[str] = []
    bench_vals: List[float] = []
    if latest and isinstance(latest.get("benchmarks"), dict):
        for bkey, bmeta in latest["benchmarks"].items():
            if bmeta.get("change_1d_pct") is not None:
                bench_labels.append(bkey.replace("IDX_", ""))
                bench_vals.append(round(float(bmeta["change_1d_pct"]), 2))

    benchmarks_chart = {
        "type": "hbar",
        "unit": "%",
        "left": 86,
        "labels": bench_labels,
        "values": bench_vals,
    }
    eod_donut = {
        "type": "donut",
        "items": [
            {"name": "Pre-Move Caught", "value": int((latest or {}).get("eod_pre_move_caught") or 0), "tone": "pos"},
            {"name": "Unexplained Gaps", "value": int((latest or {}).get("eod_unexplained_gaps") or 0), "tone": "neg"},
            {
                "name": "Post-Move Only",
                "value": max(
                    0,
                    int((latest or {}).get("eod_total_moves") or 0)
                    - int((latest or {}).get("eod_pre_move_caught") or 0)
                    - int((latest or {}).get("eod_unexplained_gaps") or 0),
                ),
                "tone": "muted",
            },
        ],
    }

    from playground import build_weekly_review

    return {
        "chain": chain_check,
        "days": days,
        "latest": latest,
        "recent_grades": recent_grades,
        "trust_history_rows": trust_hist_count,
        "chart": chart_spec,
        "benchmarks_chart": benchmarks_chart,
        "eod_donut": eod_donut,
        "weekly_review": build_weekly_review(db_path=db_path),
        "fun_100": build_fun_100_tracker(stake=100.0, db_path=db_path),
    }
