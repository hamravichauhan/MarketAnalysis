"""
Causal Lab — Phase 2 (Tier B) India Official Corporate Filings & Global Central Bank Policy Connector.

Live-verified 200 OK sources:
1. NSE India Corporate Announcements API (session-cookie warmed):
   https://www.nseindia.com/api/corporate-announcements?index=equities
2. Official Regulatory & Central-Bank Releases already ingested in `raw_signals`
   (SEBI, RBI, Federal Reserve, ECB, Bank of England, Bank of Japan) promoted cleanly
   into `corporate_filings` as authoritative `POLICY` disclosures.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

from connectors import cache_get, cache_set, make_cache_key
from db import get_db_connection, init_db, safe_http_request, sanitize_http_url, utc_now_iso

_NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
}

_BOILERPLATE_FILING_RE = re.compile(
    r"\b("
    r"trading\s+window|"
    r"closure\s+of\s+trading|"
    r"loss\s+of\s+share\s+certificate|"
    r"duplicate\s+share\s+certificate|"
    r"newspaper\s+(?:publication|advertisement|clipping)|"
    r"intimation\s+of\s+(?:schedule\s+of\s+)?analyst|"
    r"analyst\s*/?\s*institutional\s+investor\s+meet|"
    r"investor\s+presentation\s+intimation|"
    r"compliance\s+certificate|"
    r"reconciliation\s+of\s+share\s+capital|"
    r"statement\s+of\s+investor\s+complaints|"
    r"regulation\s+74\s*\(?\s*5\s*\)?|"
    r"dematerialisation\s+of\s+shares|"
    r"book\s+closure|"
    r"postal\s+ballot\s+notice|"
    r"e-?voting\s+results|"
    r"audio\s+recording\s+of\s+earnings|"
    r"transcript\s+of\s+earnings\s+call|"
    r"change\s+in\s+(?:rta|registrar\s+and\s+transfer\s+agent)|"
    r"esop\s+allotment|"
    r"allotment\s+of\s+equity\s+shares\s+under\s+esop"
    r")\b",
    re.IGNORECASE,
)


def is_boilerplate_filing(title: str, summary: str = "") -> bool:
    """Returns True for routine administrative/compliance filings (e.g. Trading Window closure)."""
    blob = f"{title or ''} {summary or ''}"
    return bool(_BOILERPLATE_FILING_RE.search(blob))


_NSE_CATEGORY_RULES: Tuple[Tuple[str, re.Pattern], ...] = (
    ("EARNINGS", re.compile(r"\b(financial\s+results?|quarterly\s+results?|board\s+meeting|earnings|outcome\s+of\s+board\s+meeting)\b", re.IGNORECASE)),
    ("ORDER_WIN", re.compile(r"\b(order\s+win|award\s+of\s+order|bagging|contract\s+award|letter\s+of\s+award|new\s+order|mo[uU]\s+signed|deal\s+win)\b", re.IGNORECASE)),
    ("MA", re.compile(r"\b(acquisition|merger|demerger|joint\s+venture|scheme\s+of\s+arrangement|stake\s+sale|divestment)\b", re.IGNORECASE)),
    ("CAPEX", re.compile(r"\b(capacity\s+expansion|commissioning|capex|new\s+plant|facility|fund\s+raising|qip|ncd)\b", re.IGNORECASE)),
    ("REGULATORY", re.compile(r"\b(usfda|fda|penalty|tax\s+order|gst\s+demand|show\s+cause|inspection|litigation|rbi\s+order|sebi\s+(?:order|penalty|adjudication|ban|notice))\b", re.IGNORECASE)),
    ("EXEC_CHANGE", re.compile(r"\b(appointment|resignation|cessation|key\s+managerial|cfo|ceo|managing\s+director)\b", re.IGNORECASE)),
)


def classify_nse_announcement(desc: str, attch_text: str = "") -> str:
    if is_boilerplate_filing(desc, attch_text):
        return "GENERAL"
    blob = f"{desc or ''} {attch_text or ''}"
    for cat, rx in _NSE_CATEGORY_RULES:
        if rx.search(blob):
            return cat
    return "GENERAL"


def _parse_nse_date(raw_dt: str) -> Tuple[str, str]:
    """Parses NSE date strings like '26-Dec-2026 18:30:39' -> ('2026-12-26', ISO)."""
    s = str(raw_dt or "").strip()
    for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            return dt.strftime("%Y-%m-%d"), dt.isoformat()
        except ValueError:
            continue
    now = utc_now_iso()
    return now[:10], now


def parse_nse_announcements(
    payload: Any,
    symbol_to_company: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Filters NSE corporate announcements JSON to our India watchlist symbols."""
    if not isinstance(payload, list):
        return [], []
    filings: List[Dict[str, Any]] = []
    earnings_dates: List[Dict[str, Any]] = []

    for item in payload:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol") or "").strip().upper()
        if sym not in symbol_to_company:
            continue
        comp = symbol_to_company[sym]
        desc = " ".join(str(item.get("desc") or "").split()).strip()
        att_txt = " ".join(str(item.get("attchmntText") or "").split()).strip()
        fdate, filed_iso = _parse_nse_date(str(item.get("an_dt") or item.get("sort_date") or ""))

        att_file = sanitize_http_url(item.get("attchmntFile") or "")
        seq_id = str(item.get("seq_id") or f"{sym}-{fdate}-{abs(hash(desc)) % 100000}")
        source_url = att_file or f"https://www.nseindia.com/companies-listing/corporate-filings-announcements#{seq_id}"

        cat = classify_nse_announcement(desc, att_txt)
        title = f"{comp['ticker']} NSE Filing: {desc or 'Corporate Announcement'}"
        summary = att_txt[:1000] if att_txt else f"Official NSE India corporate disclosure for {comp['name']} on {fdate}."

        filings.append({
            "company_id": int(comp["id"]),
            "authority": "NSE",
            "filing_type": "NSE_ANN",
            "item_codes": [cat],
            "event_category": cat,
            "title": title[:300],
            "summary": summary,
            "filing_date": fdate,
            "filed_at": filed_iso,
            "source_url": source_url,
            "raw_meta": {"symbol": sym, "seq_id": seq_id, "sm_name": item.get("sm_name", "")},
        })
        if cat == "EARNINGS":
            earnings_dates.append({
                "company_id": int(comp["id"]),
                "earnings_date": fdate,
                "fiscal_quarter": "NSE Results/Board",
                "source_authority": "NSE",
            })

    return filings, earnings_dates


def fetch_nse_announcements_live(
    symbols: Optional[List[str]] = None,
    *,
    per_symbol_limit: int = 8,
    db_path: str = "",
    ttl_minutes: int = 60,
) -> Optional[List[Dict[str, Any]]]:
    """
    Fetches live official NSE corporate announcements.
    When `symbols` is provided (our 12 India watchlist tickers), queries per-symbol
    endpoints over one warmed session so blue-chip filings are never crowded out.
    """
    import time
    import urllib.parse

    targets = [s.strip().upper() for s in (symbols or []) if s.strip()]
    ckey = make_cache_key("nse_corp_ann_v2", {"symbols": targets})
    cached = cache_get(ckey, db_path=db_path)
    if isinstance(cached, list):
        return cached

    sess = requests.Session()
    collected: List[Dict[str, Any]] = []
    try:
        # Warm up NSE session cookies politely via SSRF-guarded request
        safe_http_request(
            sess.get,
            "https://www.nseindia.com/",
            headers=_NSE_HEADERS,
            timeout=8,
            max_bytes=2 * 1024 * 1024,
        )
        if targets:
            for sym in targets:
                enc = urllib.parse.quote(sym, safe="")
                u = f"https://www.nseindia.com/api/corporate-announcements?index=equities&symbol={enc}"
                try:
                    resp = safe_http_request(
                        sess.get,
                        u,
                        headers=_NSE_HEADERS,
                        timeout=10,
                        max_bytes=6 * 1024 * 1024,
                    )
                    if resp and int(getattr(resp, "status_code", 0)) == 200:
                        arr = resp.json()
                        if isinstance(arr, list):
                            collected.extend(arr[:per_symbol_limit])
                except Exception:
                    continue
                time.sleep(0.15)
        else:
            url = "https://www.nseindia.com/api/corporate-announcements?index=equities"
            resp = safe_http_request(
                sess.get,
                url,
                headers=_NSE_HEADERS,
                timeout=12,
                max_bytes=8 * 1024 * 1024,
            )
            if resp and int(getattr(resp, "status_code", 0)) == 200:
                data = resp.json()
                if isinstance(data, list):
                    collected.extend(data)

        if collected:
            cache_set(ckey, "nse_corp_ann_v2", collected, "https://www.nseindia.com/api/corporate-announcements", ttl_minutes=ttl_minutes, db_path=db_path)
            return collected
    except Exception:
        return None
    finally:
        sess.close()
    return None


def promote_central_bank_and_regulator_releases(*, db_path: str = "") -> int:
    """
    Promotes authoritative Tier-1 SEBI, RBI, Fed, ECB, BoE, and BoJ releases from `raw_signals`
    into `corporate_filings` (authority-tagged POLICY records) for unified Tier B visibility.
    """
    init_db(db_path)
    now_iso = utc_now_iso()
    auth_map = {
        "SEBI India": "SEBI",
        "Reserve Bank of India": "RBI",
        "Federal Reserve": "FED",
        "European Central Bank": "ECB",
        "Bank of England": "BOE",
        "Bank of Japan": "BOJ",
    }
    conn = get_db_connection(db_path)
    inserted = 0
    try:
        rows = conn.execute(
            """
            SELECT source_name, title, summary, published_at, url
            FROM raw_signals
            WHERE source_origin = 'rss_central_bank'
            ORDER BY published_at DESC
            LIMIT 120
            """
        ).fetchall()
        for r in rows:
            auth = auth_map.get(str(r["source_name"]), "")
            if not auth:
                continue
            fdate = str(r["published_at"] or now_iso)[:10]
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO corporate_filings (
                    company_id, authority, filing_type, item_codes_json, event_category,
                    title, summary, filing_date, filed_at, source_url, raw_meta_json, created_at
                ) VALUES (NULL, ?, 'POLICY', '[]', 'POLICY', ?, ?, ?, ?, ?, '{}', ?)
                """,
                (auth, str(r["title"]), str(r["summary"] or "")[:900], fdate, str(r["published_at"]), str(r["url"]), now_iso),
            )
            if cur.rowcount > 0:
                inserted += 1
        conn.commit()
    finally:
        conn.close()
    return inserted


def ingest_india_and_regulatory_filings(*, db_path: str = "") -> Dict[str, Any]:
    """Ingests live NSE corporate announcements for the 12 India watchlist tickers + SEBI/RBI/CB releases."""
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        india_rows = conn.execute(
            "SELECT id, ticker, name, nse_symbol FROM companies WHERE active = 1 AND nse_symbol != ''"
        ).fetchall()
    finally:
        conn.close()

    sym_map = {str(r["nse_symbol"]).upper(): dict(r) for r in india_rows}
    raw_ann = fetch_nse_announcements_live(symbols=sorted(sym_map.keys()), per_symbol_limit=8, db_path=db_path)
    nse_filings, earn_dates = parse_nse_announcements(raw_ann or [], sym_map)

    nse_inserted = 0
    earnings_inserted = 0
    conn = get_db_connection(db_path)
    try:
        for f in nse_filings:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO corporate_filings (
                    company_id, authority, filing_type, item_codes_json, event_category,
                    title, summary, filing_date, filed_at, source_url, raw_meta_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f["company_id"], f["authority"], f["filing_type"], json.dumps(f["item_codes"]),
                    f["event_category"], f["title"], f["summary"], f["filing_date"],
                    f["filed_at"], f["source_url"], json.dumps(f["raw_meta"]), now_iso,
                ),
            )
            if cur.rowcount > 0:
                nse_inserted += 1

        for ed in earn_dates:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO earnings_calendar (
                    company_id, earnings_date, fiscal_quarter, source_authority, confirmed, created_at
                ) VALUES (?, ?, ?, ?, 1, ?)
                """,
                (ed["company_id"], ed["earnings_date"], ed["fiscal_quarter"], ed["source_authority"], now_iso),
            )
            if cur.rowcount > 0:
                earnings_inserted += 1

        conn.commit()
    finally:
        conn.close()

    policy_inserted = promote_central_bank_and_regulator_releases(db_path=db_path)
    deep_res = ingest_india_deep_tier_b(db_path=db_path)
    return {
        "nse_total_fetched": len(raw_ann) if isinstance(raw_ann, list) else 0,
        "nse_watchlist_matched": len(nse_filings),
        "nse_inserted": nse_inserted,
        "earnings_inserted": earnings_inserted,
        "policy_releases_promoted": policy_inserted,
        "deep_tier_b": deep_res,
    }


# ---------------------------------------------------------------------------
# Phase 4A Deep India Tier B: PDF Order Extractor, NSE Event Calendar, PIT & Block Deals
# ---------------------------------------------------------------------------
_INR_CRORE_RE = re.compile(
    r"(?:rs\.?|inr|₹)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:crore|crores|cr\.?)\b",
    re.IGNORECASE,
)
_CLIENT_RE = re.compile(
    r"\b(?:from|awarded\s+by|received\s+from)\s+([A-Z][A-Za-z0-9 &.,-]{3,65})(?:\.|,|;|\s+for\b|\s+worth\b|\s+valued\b)",
)


def extract_nse_pdf_order_details(pdf_bytes: bytes) -> Dict[str, Any]:
    """Extracts verified ₹ Crore order value & client name from NSE PDF attachment using pypdf."""
    if not pdf_bytes:
        return {"value_inr_cr": None, "client": "", "excerpt": ""}
    try:
        import io
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages_txt = []
        for pg in reader.pages[:2]:
            txt = pg.extract_text() or ""
            if txt:
                pages_txt.append(txt)
        full = " ".join(" ".join(pages_txt).split())
    except Exception:
        return {"value_inr_cr": None, "client": "", "excerpt": ""}

    val_cr = None
    m_val = _INR_CRORE_RE.search(full)
    if m_val:
        try:
            val_cr = round(float(m_val.group(1).replace(",", "")), 2)
        except ValueError:
            val_cr = None

    client = ""
    m_cli = _CLIENT_RE.search(full)
    if m_cli:
        client = " ".join(m_cli.group(1).split()).strip(" ,.-")[:80]

    return {"value_inr_cr": val_cr, "client": client, "excerpt": full[:320]}


def parse_nse_event_calendar(payload: Any, symbol_to_company: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts upcoming India earnings / board meeting dates for pre-earnings confounder protection."""
    if not isinstance(payload, list):
        return []
    out: List[Dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol") or "").strip().upper()
        if sym not in symbol_to_company:
            continue
        purpose = f"{item.get('purpose', '')} {item.get('bm_desc', '')}".lower()
        if not any(k in purpose for k in ("result", "earning", "financial", "dividend", "quarter")):
            continue
        raw_d = str(item.get("date") or "").strip()
        fdate, _ = _parse_nse_date(raw_d)
        out.append({
            "company_id": int(symbol_to_company[sym]["id"]),
            "earnings_date": fdate,
            "fiscal_quarter": str(item.get("purpose") or "NSE Board Meeting")[:40],
            "source_authority": "NSE_EVENT_CAL",
        })
    return out


_ESOP_NOISE_TOKENS = (
    "welfare trust",
    "esop trust",
    "employee trust",
    "employees trust",
    "employee stock",
    "staff welfare",
)


def is_esop_trust_insider(name: str) -> bool:
    """Returns True for ESOP / Employee Welfare Trusts that are not executive conviction buys."""
    low = (name or "").strip().lower()
    return any(tok in low for tok in _ESOP_NOISE_TOKENS)


def parse_nse_pit_insiders(payload: Any, company_id: int) -> List[Dict[str, Any]]:
    """Parses India SEBI PIT open-market insider buys ('P') & sells ('S') cleanly."""
    rows = payload.get("data") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    if not isinstance(rows, list):
        return []
    out: List[Dict[str, Any]] = []
    for r in rows[:20]:
        if not isinstance(r, dict):
            continue
        mode = str(r.get("acqMode") or "").lower()
        ttype = str(r.get("tdpTransactionType") or "").lower()
        if "market" not in mode:
            continue
        code = "P" if "buy" in ttype else ("S" if "sell" in ttype else "")
        if not code:
            continue
        name = " ".join(str(r.get("acqName") or "").split()).strip() or "Promoter/Insider"
        if is_esop_trust_insider(name):
            continue
        role = " ".join(str(r.get("personCategory") or "Insider").split()).strip()[:60]
        tx_date, _ = _parse_nse_date(str(r.get("date") or r.get("acqfromDt") or ""))
        try:
            shares = float(str(r.get("secAcq") or "0").replace(",", ""))
            val_inr = float(str(r.get("secVal") or "0").replace(",", ""))
        except ValueError:
            continue
        if shares <= 0:
            continue
        price = round(val_inr / shares, 2) if val_inr > 0 else None
        out.append({
            "company_id": company_id,
            "insider_name": name[:100],
            "insider_role": role,
            "tx_date": tx_date,
            "tx_code": code,
            "shares": shares,
            "price_per_share": price,
            "total_value_usd": round(val_inr / 85.0, 2) if val_inr > 0 else None,
            "source_url": "https://www.nseindia.com/companies-listing/corporate-filings-insider-trading",
        })
    return out


def parse_nse_block_deals(payload: Any, symbol_to_company: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts institutional NSE block deals matching watchlist symbols."""
    rows = payload.get("data") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    if not isinstance(rows, list):
        return []
    now_d = utc_now_iso()[:10]
    out: List[Dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        sym = str(r.get("symbol") or "").strip().upper()
        if sym not in symbol_to_company:
            continue
        try:
            qty = float(str(r.get("totalTradedVolume") or r.get("quantity") or "0").replace(",", ""))
            px = float(str(r.get("lastPrice") or r.get("price") or "0").replace(",", ""))
        except ValueError:
            continue
        if qty <= 0:
            continue
        val_cr = round((qty * px) / 1e7, 2) if px > 0 else None
        out.append({
            "company_id": int(symbol_to_company[sym]["id"]),
            "deal_date": now_d,
            "client_name": str(r.get("series") or "NSE Institutional Block"),
            "deal_type": "BLOCK",
            "quantity": qty,
            "trade_price": px if px > 0 else None,
            "total_value_inr_cr": val_cr,
            "source_url": "https://www.nseindia.com/market-data/block-deal-watch",
        })
    return out


def ingest_india_deep_tier_b(*, db_path: str = "", max_pdfs: int = 24) -> Dict[str, int]:
    """Ingests NSE Event Calendar, SEBI PIT Insiders, Block Deals, and Order-Win PDF extractions."""
    import time
    import urllib.parse

    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        india_rows = conn.execute(
            "SELECT id, ticker, name, nse_symbol FROM companies WHERE active = 1 AND nse_symbol != ''"
        ).fetchall()
        pdf_targets = conn.execute(
            """
            SELECT f.id, f.source_url
            FROM corporate_filings f
            LEFT JOIN filing_enrichments e ON e.filing_id = f.id
            WHERE f.authority = 'NSE'
              AND f.event_category IN ('ORDER_WIN', 'CAPEX', 'MA')
              AND f.source_url LIKE '%.pdf'
              AND e.filing_id IS NULL
            ORDER BY f.filing_date DESC
            LIMIT ?
            """,
            (max_pdfs,),
        ).fetchall()
    finally:
        conn.close()

    sym_map = {str(r["nse_symbol"]).upper(): dict(r) for r in india_rows}
    cal_inserted = 0
    pit_inserted = 0
    block_inserted = 0
    pdfs_parsed = 0

    sess = requests.Session()
    try:
        safe_http_request(sess.get, "https://www.nseindia.com/", headers=_NSE_HEADERS, timeout=8, max_bytes=2 * 1024 * 1024)

        # 1. Upcoming NSE Event Calendar
        try:
            r_cal = safe_http_request(sess.get, "https://www.nseindia.com/api/event-calendar", headers=_NSE_HEADERS, timeout=10, max_bytes=4 * 1024 * 1024)
            cal_items = parse_nse_event_calendar(r_cal.json() if r_cal and r_cal.status_code == 200 else [], sym_map)
        except Exception:
            cal_items = []

        # 2. NSE Institutional Block Deals
        try:
            r_blk = safe_http_request(sess.get, "https://www.nseindia.com/api/block-deal", headers=_NSE_HEADERS, timeout=10, max_bytes=4 * 1024 * 1024)
            blk_items = parse_nse_block_deals(r_blk.json() if r_blk and r_blk.status_code == 200 else {}, sym_map)
        except Exception:
            blk_items = []

        # 3. NSE PIT Insiders for India watchlist
        pit_items: List[Dict[str, Any]] = []
        for sym, comp in sorted(sym_map.items()):
            try:
                enc = urllib.parse.quote(sym, safe="")
                r_pit = safe_http_request(
                    sess.get,
                    f"https://www.nseindia.com/api/corporates-pit?index=equities&symbol={enc}",
                    headers=_NSE_HEADERS,
                    timeout=8,
                    max_bytes=4 * 1024 * 1024,
                )
                if r_pit and r_pit.status_code == 200:
                    pit_items.extend(parse_nse_pit_insiders(r_pit.json(), int(comp["id"])))
            except Exception:
                continue
            time.sleep(0.12)

        # 4. Extract ₹ Cr & Client from NSE Order-Win PDFs in parallel (4 polite threads)
        pdf_results: List[Tuple[int, Dict[str, Any]]] = []
        cookies = sess.cookies.get_dict()

        def _fetch_pdf(pt: Dict[str, Any]) -> Optional[Tuple[int, Dict[str, Any]]]:
            try:
                r_pdf = safe_http_request(
                    requests.get,
                    str(pt["source_url"]),
                    headers=_NSE_HEADERS,
                    cookies=cookies,
                    timeout=10,
                    max_bytes=4 * 1024 * 1024,
                )
                if r_pdf and r_pdf.status_code == 200 and r_pdf.content:
                    info = extract_nse_pdf_order_details(r_pdf.content)
                    return (int(pt["id"]), info)
            except Exception:
                return None
            return None

        if pdf_targets:
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(_fetch_pdf, pt) for pt in pdf_targets]
                for fut in as_completed(futs):
                    item = fut.result()
                    if item is not None:
                        pdf_results.append(item)
    except Exception:
        cal_items, blk_items, pit_items, pdf_results = [], [], [], []
    finally:
        sess.close()

    conn = get_db_connection(db_path)
    try:
        for ed in cal_items:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO earnings_calendar (company_id, earnings_date, fiscal_quarter, source_authority, confirmed, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (ed["company_id"], ed["earnings_date"], ed["fiscal_quarter"], ed["source_authority"], now_iso),
            )
            if cur.rowcount > 0:
                cal_inserted += 1

        for tx in pit_items:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO insider_transactions (
                    company_id, filing_id, insider_name, insider_role, tx_date, tx_code,
                    shares, price_per_share, total_value_usd, is_cluster_signal, source_url, created_at
                ) VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    tx["company_id"], tx["insider_name"], tx["insider_role"], tx["tx_date"],
                    tx["tx_code"], tx["shares"], tx["price_per_share"], tx["total_value_usd"],
                    tx["source_url"], now_iso,
                ),
            )
            if cur.rowcount > 0:
                pit_inserted += 1

        for bd in blk_items:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO nse_block_deals (
                    company_id, deal_date, client_name, deal_type, quantity,
                    trade_price, total_value_inr_cr, source_url, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bd["company_id"], bd["deal_date"], bd["client_name"], bd["deal_type"],
                    bd["quantity"], bd["trade_price"], bd["total_value_inr_cr"], bd["source_url"], now_iso,
                ),
            )
            if cur.rowcount > 0:
                block_inserted += 1

        for fid, info in pdf_results:
            conn.execute(
                """
                INSERT OR REPLACE INTO filing_enrichments (
                    filing_id, extracted_value_inr_cr, extracted_client, exhibit_url,
                    risk_diff_summary, added_risk_terms_json, removed_risk_terms_json, extracted_at
                ) VALUES (?, ?, ?, '', ?, '[]', '[]', ?)
                """,
                (fid, info["value_inr_cr"], info["client"], info["excerpt"], now_iso),
            )
            pdfs_parsed += 1

        conn.commit()
    finally:
        conn.close()

    return {
        "upcoming_earnings_added": cal_inserted,
        "nse_pit_insiders_added": pit_inserted,
        "nse_block_deals_added": block_inserted,
        "nse_pdfs_parsed": pdfs_parsed,
    }
