"""
Causal Lab — Phase 4A Deep Tier B Connector: Official TWSE Monthly Revenue.

Live-verified 200 OK zero-key endpoint:
https://openapi.twse.com.tw/v1/opendata/t187ap05_L
Extracts official monthly revenue (in TWD thousands), MoM %, YoY %, and YTD YoY %
for Taiwan flagship semiconductor & AI server leaders: TSMC (2330 -> TSM) and Hon Hai (2317 -> 2317.TW).
"""

from typing import Any, Dict, List, Optional

from connectors import fetch_json_cached
from db import get_db_connection, init_db, utc_now_iso

TWSE_MONTHLY_REV_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap05_L"

TWSE_CODE_TO_TICKER: Dict[str, str] = {
    "2330": "TSM",
    "2317": "2317.TW",
}


def _to_float(raw: Any) -> Optional[float]:
    s = str(raw or "").replace(",", "").strip()
    if not s or s in ("-", "--", "N/A"):
        return None
    try:
        return round(float(s), 4)
    except ValueError:
        return None


def _roc_ym_to_iso(raw_ym: str) -> str:
    """Converts Taiwan ROC year-month like '11511' -> '2026-11'."""
    s = str(raw_ym or "").strip()
    if len(s) == 5 and s.isdigit():
        yr = int(s[:3]) + 1911
        mo = s[3:5]
        return f"{yr:04d}-{mo}"
    return s


def parse_twse_monthly_revenue(payload: Any) -> List[Dict[str, Any]]:
    """Filters TWSE OpenData monthly revenue JSON to our tracked Taiwan leaders."""
    if not isinstance(payload, list):
        return []
    out: List[Dict[str, Any]] = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        code = str(row.get("公司代號") or "").strip()
        if code not in TWSE_CODE_TO_TICKER:
            continue
        rev = _to_float(row.get("營業收入-當月營收"))
        if rev is None:
            continue
        out.append({
            "ticker": TWSE_CODE_TO_TICKER[code],
            "twse_code": code,
            "ym": _roc_ym_to_iso(str(row.get("資料年月") or "")),
            "revenue_twd_k": rev,
            "mom_pct": _to_float(row.get("營業收入-上月比較增減(%)")),
            "yoy_pct": _to_float(row.get("營業收入-去年同月增減(%)")),
            "ytd_yoy_pct": _to_float(row.get("累計營業收入-前期比較增減(%)")),
            "source_url": TWSE_MONTHLY_REV_URL,
        })
    return out


def ingest_taiwan_monthly_revenue(*, db_path: str = "", ttl_minutes: int = 360) -> Dict[str, int]:
    """Fetches and persists official TWSE monthly revenue for TSM and 2317.TW."""
    init_db(db_path)
    now_iso = utc_now_iso()
    payload = fetch_json_cached("twse_monthly_rev", TWSE_MONTHLY_REV_URL, ttl_minutes=ttl_minutes, timeout=12, db_path=db_path)
    parsed = parse_twse_monthly_revenue(payload)
    if not parsed:
        return {"rows_written": 0}

    conn = get_db_connection(db_path)
    written = 0
    try:
        for item in parsed:
            c_row = conn.execute(
                "SELECT id FROM companies WHERE ticker = ? LIMIT 1",
                (item["ticker"],),
            ).fetchone()
            if not c_row:
                continue
            conn.execute(
                """
                INSERT INTO taiwan_monthly_revenue (
                    company_id, ym, revenue_twd_k, mom_pct, yoy_pct, ytd_yoy_pct, source_url, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(company_id, ym) DO UPDATE SET
                    revenue_twd_k = excluded.revenue_twd_k,
                    mom_pct = excluded.mom_pct,
                    yoy_pct = excluded.yoy_pct,
                    ytd_yoy_pct = excluded.ytd_yoy_pct,
                    fetched_at = excluded.fetched_at
                """,
                (
                    int(c_row["id"]), item["ym"], item["revenue_twd_k"],
                    item["mom_pct"], item["yoy_pct"], item["ytd_yoy_pct"],
                    item["source_url"], now_iso,
                ),
            )
            written += 1
        conn.commit()
    finally:
        conn.close()
    return {"rows_written": written}
