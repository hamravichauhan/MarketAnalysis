"""
Causal Lab — Phase 2 (Tier B) US SEC EDGAR Official Filings, Form 4 Insiders & XBRL GAAP Connector.

Live-verified 200 OK endpoints (requires contact email in User-Agent):
1. https://data.sec.gov/submissions/CIK{cik10}.json -> 8-K, 10-K, 10-Q, 20-F, 6-K, Form 4 metadata
2. https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc_xml} -> Form 4 XML open-market P/S parser
3. https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json -> Official GAAP Revenue, Margins, Net Income, CapEx
"""

import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import config as _cfg
from connectors import fetch_json_cached, fetch_text_cached
from db import get_db_connection, init_db, utc_now_iso

_TARGET_FORMS = frozenset({"8-K", "10-K", "10-Q", "20-F", "6-K", "4"})

_8K_ITEM_CATEGORY_MAP: Dict[str, Tuple[str, str]] = {
    "2.02": ("EARNINGS", "Results of Operations & Financial Condition"),
    "1.01": ("ORDER_WIN", "Entry into Material Definitive Agreement"),
    "1.02": ("REGULATORY", "Termination of Material Definitive Agreement"),
    "2.01": ("MA", "Completion of Acquisition or Disposition of Assets"),
    "2.05": ("CAPEX", "Costs Associated with Exit or Disposal Activities"),
    "2.06": ("REGULATORY", "Material Impairments"),
    "3.01": ("REGULATORY", "Delisting or Transfer Notice"),
    "4.02": ("REGULATORY", "Non-Reliance on Previously Issued Financial Statements"),
    "5.02": ("EXEC_CHANGE", "Departure/Election of Directors or Principal Officers"),
    "7.01": ("GENERAL", "Regulation FD Disclosure"),
    "8.01": ("GENERAL", "Other Material Events"),
}

_XBRL_TAGS: Dict[str, Tuple[str, ...]] = {
    "revenue_usd": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "InterestAndDividendIncomeOperating",
    ),
    "gross_profit_usd": ("GrossProfit",),
    "operating_income_usd": ("OperatingIncomeLoss",),
    "net_income_usd": ("NetIncomeLoss", "ProfitLoss"),
    "capex_usd": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ),
}


def classify_8k_items(items: Sequence[str]) -> Tuple[str, str]:
    """Maps SEC 8-K item codes to canonical event_category + readable description."""
    priority = ("2.02", "2.01", "1.01", "5.02", "4.02", "2.06", "1.02", "2.05", "8.01", "7.01")
    clean = [str(x).strip() for x in items if str(x).strip()]
    for code in priority:
        if code in clean and code in _8K_ITEM_CATEGORY_MAP:
            return _8K_ITEM_CATEGORY_MAP[code]
    for code in clean:
        if code in _8K_ITEM_CATEGORY_MAP:
            return _8K_ITEM_CATEGORY_MAP[code]
    return ("GENERAL", "Current Report (Form 8-K)")


def parse_sec_submissions(
    payload: Any,
    *,
    ticker: str,
    cik: str,
    lookback_days: int = 180,
    max_filings: int = 25,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Parses SEC submissions JSON into:
    - filings: normalized corporate_filings dicts
    - form4_refs: list of Form 4 XML fetch targets (up to 6 most recent)
    - earnings_dates: list of confirmed earnings dates from 8-K Item 2.02 / 10-Q / 10-K
    """
    if not isinstance(payload, dict):
        return [], [], []
    recent = ((payload.get("filings") or {}).get("recent")) or {}
    forms = recent.get("form") or []
    dates = recent.get("filingDate") or []
    acc_nums = recent.get("accessionNumber") or []
    prim_docs = recent.get("primaryDocument") or []
    items_list = recent.get("items") or []
    descs = recent.get("primaryDocDescription") or []

    cik_int = str(int(re.sub(r"\D", "", str(cik)) or "0"))
    cutoff_str = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    filings: List[Dict[str, Any]] = []
    form4_refs: List[Dict[str, Any]] = []
    earnings_dates: List[Dict[str, Any]] = []

    n = min(len(forms), len(dates), len(acc_nums))
    for i in range(n):
        form = str(forms[i] or "").strip().upper()
        if form not in _TARGET_FORMS:
            continue
        fdate = str(dates[i] or "")[:10]
        if not fdate or fdate < cutoff_str:
            continue

        acc = str(acc_nums[i] or "").strip()
        acc_nodash = acc.replace("-", "")
        pdoc = str(prim_docs[i] if i < len(prim_docs) else "").strip()
        raw_items = items_list[i] if i < len(items_list) else []
        if isinstance(raw_items, str):
            item_codes = [x.strip() for x in raw_items.split(",") if x.strip()]
        elif isinstance(raw_items, list):
            item_codes = [str(x).strip() for x in raw_items if str(x).strip()]
        else:
            item_codes = []

        # Strip XSLT rendering directory prefix (e.g. "xslF345X05/form4.xml" -> "form4.xml")
        raw_doc_name = pdoc.split("/")[-1] if "/" in pdoc else pdoc
        doc_url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{raw_doc_name}"
            if raw_doc_name
            else f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/"
        )

        if form == "8-K":
            cat, desc_txt = classify_8k_items(item_codes)
            title = f"{ticker} Form 8-K: {desc_txt}" + (f" (Items {', '.join(item_codes)})" if item_codes else "")
            if "2.02" in item_codes:
                earnings_dates.append({"earnings_date": fdate, "fiscal_quarter": "8-K 2.02", "source_authority": "SEC_EDGAR"})
        elif form in ("10-K", "20-F"):
            cat = "EARNINGS"
            title = f"{ticker} Annual Report (Form {form}) filed {fdate}"
            earnings_dates.append({"earnings_date": fdate, "fiscal_quarter": form, "source_authority": "SEC_EDGAR"})
        elif form == "10-Q":
            cat = "EARNINGS"
            title = f"{ticker} Quarterly Report (Form 10-Q) filed {fdate}"
            earnings_dates.append({"earnings_date": fdate, "fiscal_quarter": "10-Q", "source_authority": "SEC_EDGAR"})
        elif form == "6-K":
            cat = "GENERAL"
            title = f"{ticker} Foreign Private Issuer Report (Form 6-K) — {fdate}"
        elif form == "4":
            cat = "GENERAL"
            title = f"{ticker} Insider Statement of Ownership (Form 4) — {fdate}"
            if raw_doc_name.lower().endswith(".xml") and len(form4_refs) < 12:
                # Keep the 3 most recent Form 4s, plus up to 9 spaced >=14d apart across 180d
                # so Event-Study CAR curves have real +1D/+1W/+1M historical insider trades.
                should_add = len(form4_refs) < 3
                if not should_add and form4_refs:
                    try:
                        prev_dt = datetime.strptime(form4_refs[-1]["filing_date"], "%Y-%m-%d")
                        cur_dt = datetime.strptime(fdate, "%Y-%m-%d")
                        if abs((prev_dt - cur_dt).days) >= 14:
                            should_add = True
                    except ValueError:
                        should_add = False
                if should_add:
                    form4_refs.append({
                        "xml_url": doc_url,
                        "filing_date": fdate,
                        "accession": acc,
                    })
        else:
            continue

        extra_desc = str(descs[i] if i < len(descs) else "").strip()
        summary = f"Official SEC EDGAR Form {form} filed on {fdate}." + (f" {extra_desc}" if extra_desc else "")
        filings.append({
            "authority": "SEC_EDGAR",
            "filing_type": "FORM4" if form == "4" else form,
            "item_codes": item_codes,
            "event_category": cat,
            "title": title,
            "summary": summary,
            "filing_date": fdate,
            "filed_at": f"{fdate}T16:30:00+00:00",
            "source_url": doc_url,
            "raw_meta": {"accession": acc, "cik": cik_int, "form": form},
        })
        if len(filings) >= max_filings and len(form4_refs) >= 10:
            break

    return filings, form4_refs, earnings_dates


def parse_form4_xml(xml_text: str, *, source_url: str = "") -> List[Dict[str, Any]]:
    """
    Parses SEC Form 4 XML and strictly extracts OPEN-MARKET purchases ('P') and sales ('S').
    Excludes RSU grants ('A'), option exercises ('M'), tax withholdings ('F'), and gifts ('G').
    """
    if not xml_text or "<ownershipDocument" not in xml_text:
        return []
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError:
        return []

    def _txt(el: Optional[ET.Element], path: str) -> str:
        if el is None:
            return ""
        node = el.find(path)
        return " ".join((node.text or "").split()).strip() if node is not None else ""

    insider_name = _txt(root, ".//reportingOwner/reportingOwnerId/rptOwnerName") or "Unknown Insider"
    role_title = _txt(root, ".//reportingOwner/reportingOwnerRelationship/officerTitle")
    if not role_title:
        is_dir = _txt(root, ".//reportingOwner/reportingOwnerRelationship/isDirector") in ("1", "true", "True")
        is_ten = _txt(root, ".//reportingOwner/reportingOwnerRelationship/isTenPercentOwner") in ("1", "true", "True")
        role_title = "Director" if is_dir else ("10% Owner" if is_ten else "Insider")

    txs: List[Dict[str, Any]] = []
    for node in root.findall(".//nonDerivativeTable/nonDerivativeTransaction"):
        code = _txt(node, ".//transactionCoding/transactionCode").upper()
        if code not in ("P", "S"):
            continue
        tx_date = _txt(node, ".//transactionDate/value")[:10]
        shares_s = _txt(node, ".//transactionAmounts/transactionShares/value")
        price_s = _txt(node, ".//transactionAmounts/transactionPricePerShare/value")
        if not tx_date or not shares_s:
            continue
        try:
            shares = round(float(shares_s), 4)
            price = round(float(price_s), 4) if price_s else None
        except ValueError:
            continue
        if shares <= 0:
            continue
        total_val = round(shares * price, 2) if price is not None else None
        txs.append({
            "insider_name": insider_name,
            "insider_role": role_title,
            "tx_date": tx_date,
            "tx_code": code,
            "shares": shares,
            "price_per_share": price,
            "total_value_usd": total_val,
            "source_url": source_url,
        })
    return txs


def parse_sec_xbrl_fundamentals(payload: Any, *, source_url: str = "") -> List[Dict[str, Any]]:
    """
    Extracts verified official GAAP Revenue, Gross Profit, Operating Income, Net Income,
    and CapEx from SEC EDGAR companyfacts XBRL JSON (latest annual & quarterly periods).
    """
    if not isinstance(payload, dict):
        return []
    us_gaap = ((payload.get("facts") or {}).get("us-gaap")) or {}
    ifr_gaap = ((payload.get("facts") or {}).get("ifrs-full")) or {}
    facts_root = us_gaap if us_gaap else ifr_gaap
    if not isinstance(facts_root, dict):
        return []

    by_period: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for field_name, tag_candidates in _XBRL_TAGS.items():
        # Merge across all candidate GAAP tags (companies occasionally switch tags between FYs)
        chosen_entries: List[Dict[str, Any]] = []
        for tag in tag_candidates:
            tag_obj = facts_root.get(tag)
            if not isinstance(tag_obj, dict):
                continue
            units = tag_obj.get("units") or {}
            usd_list = units.get("USD") or []
            if usd_list:
                chosen_entries.extend(usd_list)
        if not chosen_entries:
            continue
        # Sort by filed date ascending so newer/restated filings win per (end_date, fiscal_period)
        chosen_entries.sort(key=lambda e: str(e.get("filed") or ""))

        # Keep latest filing per (end_date, fiscal_period) for 10-K / 10-Q / 20-F
        for ent in chosen_entries:
            form = str(ent.get("form") or "").upper()
            if form not in ("10-K", "10-Q", "20-F"):
                continue
            fp = str(ent.get("fp") or "").upper()
            end_d = str(ent.get("end") or "")[:10]
            val = ent.get("val")
            if fp not in ("FY", "Q1", "Q2", "Q3", "Q4") or not end_d or val is None:
                continue
            # Prefer full-year (~330..380 days) for FY and single-quarter (~75..105 days) for Q1..Q4
            start_d = str(ent.get("start") or "")[:10]
            if start_d:
                try:
                    span = (datetime.fromisoformat(end_d) - datetime.fromisoformat(start_d)).days
                    if fp == "FY" and not (300 <= span <= 400):
                        continue
                    if fp.startswith("Q") and not (70 <= span <= 110):
                        continue
                except ValueError:
                    pass
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue

            pkey = (end_d, fp)
            rec = by_period.setdefault(
                pkey,
                {
                    "period_end": end_d,
                    "fiscal_period": fp,
                    "revenue_usd": None,
                    "gross_profit_usd": None,
                    "operating_income_usd": None,
                    "net_income_usd": None,
                    "capex_usd": None,
                    "source_authority": "SEC_EDGAR_XBRL",
                    "source_url": source_url,
                },
            )
            # Later filed values overwrite older restatements
            rec[field_name] = fval

    # Sort descending by period_end and keep top 6 most recent periods with revenue or net income
    out: List[Dict[str, Any]] = []
    for (_end_d, _fp), rec in sorted(by_period.items(), key=lambda kv: kv[0][0], reverse=True):
        if rec["revenue_usd"] is None and rec["net_income_usd"] is None:
            continue
        rev = rec["revenue_usd"]
        if rev and rev > 0:
            if rec["gross_profit_usd"] is not None:
                rec["gross_margin_pct"] = round((rec["gross_profit_usd"] / rev) * 100.0, 2)
            else:
                rec["gross_margin_pct"] = None
            if rec["operating_income_usd"] is not None:
                rec["op_margin_pct"] = round((rec["operating_income_usd"] / rev) * 100.0, 2)
            else:
                rec["op_margin_pct"] = None
        else:
            rec["gross_margin_pct"] = None
            rec["op_margin_pct"] = None
        out.append(rec)
        if len(out) >= 6:
            break
    return out


def flag_insider_clusters(conn, company_id: int, *, window_days: int = 14) -> int:
    """Marks `is_cluster_signal = 1` when >= 2 distinct insiders buy (or sell) within 14 days."""
    rows = conn.execute(
        """
        SELECT id, insider_name, tx_date, tx_code
        FROM insider_transactions
        WHERE company_id = ?
        ORDER BY tx_date ASC
        """,
        (company_id,),
    ).fetchall()
    flagged_ids = set()
    for i, r1 in enumerate(rows):
        try:
            d1 = datetime.fromisoformat(str(r1["tx_date"])[:10])
        except ValueError:
            continue
        peers = {str(r1["insider_name"]).lower()}
        peer_ids = [int(r1["id"])]
        for j, r2 in enumerate(rows):
            if i == j or r2["tx_code"] != r1["tx_code"]:
                continue
            try:
                d2 = datetime.fromisoformat(str(r2["tx_date"])[:10])
            except ValueError:
                continue
            if abs((d2 - d1).days) <= window_days:
                peers.add(str(r2["insider_name"]).lower())
                peer_ids.append(int(r2["id"]))
        if len(peers) >= 2:
            flagged_ids.update(peer_ids)

    if flagged_ids:
        placeholders = ",".join("?" for _ in flagged_ids)
        conn.execute(
            f"UPDATE insider_transactions SET is_cluster_signal = 1 WHERE id IN ({placeholders})",
            list(flagged_ids),
        )
    return len(flagged_ids)


def ingest_sec_edgar_for_watchlist(
    *,
    db_path: str = "",
    max_companies: int = 25,
    fetch_form4_xml: bool = True,
    fetch_xbrl: bool = True,
) -> Dict[str, Any]:
    """Ingests SEC EDGAR submissions, Form 4 open-market transactions, and XBRL GAAP facts."""
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        targets = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, ticker, sec_cik
                FROM companies
                WHERE active = 1 AND sec_cik != ''
                ORDER BY CASE hub WHEN 'US' THEN 1 ELSE 2 END, ticker ASC
                LIMIT ?
                """,
                (max_companies,),
            ).fetchall()
        ]
    finally:
        conn.close()

    filings_inserted = 0
    insiders_inserted = 0
    fundamentals_written = 0
    earnings_written = 0
    errors: List[str] = []

    for comp in targets:
        cid = int(comp["id"])
        ticker = str(comp["ticker"])
        cik10 = re.sub(r"\D", "", str(comp["sec_cik"])).zfill(10)
        if not cik10 or cik10 == "0000000000":
            continue

        sub_url = f"https://data.sec.gov/submissions/CIK{cik10}.json"
        sub_json = fetch_json_cached(f"sec_sub_{cik10}", sub_url, ttl_minutes=180, timeout=12, db_path=db_path)
        time.sleep(0.14)  # Stay politely below SEC 10 req/sec limit

        if not sub_json:
            errors.append(f"{ticker}:submissions_empty")
            continue

        filings, form4_refs, earn_dates = parse_sec_submissions(sub_json, ticker=ticker, cik=cik10)

        xbrl_rows: List[Dict[str, Any]] = []
        if fetch_xbrl:
            xbrl_url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"
            xbrl_json = fetch_json_cached(
                f"sec_xbrl_{cik10}",
                xbrl_url,
                ttl_minutes=1440,
                timeout=20,
                max_bytes=45 * 1024 * 1024,
                skip_cache=True,
                db_path=db_path,
            )
            time.sleep(0.14)
            if xbrl_json:
                xbrl_rows = parse_sec_xbrl_fundamentals(xbrl_json, source_url=xbrl_url)

        form4_txs: List[Dict[str, Any]] = []
        if fetch_form4_xml:
            for ref in form4_refs[:10]:
                xml_txt = fetch_text_cached(f"sec_f4_{ref['accession']}", ref["xml_url"], ttl_minutes=1440, timeout=10, db_path=db_path)
                time.sleep(0.11)
                if xml_txt:
                    form4_txs.extend(parse_form4_xml(xml_txt, source_url=ref["xml_url"]))

        conn = get_db_connection(db_path)
        try:
            url_to_fid: Dict[str, int] = {}
            for f in filings:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO corporate_filings (
                        company_id, authority, filing_type, item_codes_json, event_category,
                        title, summary, filing_date, filed_at, source_url, raw_meta_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid, f["authority"], f["filing_type"], json.dumps(f["item_codes"]),
                        f["event_category"], f["title"], f["summary"], f["filing_date"],
                        f["filed_at"], f["source_url"], json.dumps(f["raw_meta"]), now_iso,
                    ),
                )
                if cur.rowcount > 0:
                    filings_inserted += 1
                row_f = conn.execute(
                    "SELECT id FROM corporate_filings WHERE source_url = ? LIMIT 1",
                    (f["source_url"],),
                ).fetchone()
                if row_f:
                    url_to_fid[f["source_url"]] = int(row_f["id"])

            for tx in form4_txs:
                fid = url_to_fid.get(tx["source_url"])
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO insider_transactions (
                        company_id, filing_id, insider_name, insider_role, tx_date,
                        tx_code, shares, price_per_share, total_value_usd,
                        is_cluster_signal, source_url, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        cid, fid, tx["insider_name"], tx["insider_role"], tx["tx_date"],
                        tx["tx_code"], tx["shares"], tx["price_per_share"], tx["total_value_usd"],
                        tx["source_url"], now_iso,
                    ),
                )
                if cur.rowcount > 0:
                    insiders_inserted += 1
                # Upgrade parent filing category to INSIDER_BUY / INSIDER_SELL
                if fid is not None:
                    new_cat = "INSIDER_BUY" if tx["tx_code"] == "P" else "INSIDER_SELL"
                    conn.execute(
                        "UPDATE corporate_filings SET event_category = ? WHERE id = ?",
                        (new_cat, fid),
                    )

            if form4_txs:
                flag_insider_clusters(conn, cid)

            for xr in xbrl_rows:
                conn.execute(
                    """
                    INSERT INTO company_fundamentals (
                        company_id, period_end, fiscal_period, revenue_usd, gross_profit_usd,
                        operating_income_usd, net_income_usd, capex_usd, gross_margin_pct,
                        op_margin_pct, source_authority, source_url, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(company_id, period_end, fiscal_period) DO UPDATE SET
                        revenue_usd = excluded.revenue_usd,
                        gross_profit_usd = excluded.gross_profit_usd,
                        operating_income_usd = excluded.operating_income_usd,
                        net_income_usd = excluded.net_income_usd,
                        capex_usd = excluded.capex_usd,
                        gross_margin_pct = excluded.gross_margin_pct,
                        op_margin_pct = excluded.op_margin_pct,
                        fetched_at = excluded.fetched_at
                    """,
                    (
                        cid, xr["period_end"], xr["fiscal_period"], xr["revenue_usd"],
                        xr["gross_profit_usd"], xr["operating_income_usd"], xr["net_income_usd"],
                        xr["capex_usd"], xr["gross_margin_pct"], xr["op_margin_pct"],
                        xr["source_authority"], xr["source_url"], now_iso,
                    ),
                )
                fundamentals_written += 1

            for ed in earn_dates:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO earnings_calendar (
                        company_id, earnings_date, fiscal_quarter, source_authority, confirmed, created_at
                    ) VALUES (?, ?, ?, ?, 1, ?)
                    """,
                    (cid, ed["earnings_date"], ed["fiscal_quarter"], ed["source_authority"], now_iso),
                )
                if cur.rowcount > 0:
                    earnings_written += 1

            conn.commit()
        finally:
            conn.close()

    return {
        "companies_polled": len(targets),
        "filings_inserted": filings_inserted,
        "insiders_inserted": insiders_inserted,
        "fundamentals_written": fundamentals_written,
        "earnings_written": earnings_written,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Phase 4A Deep SEC Tier B: 10-K/10-Q Risk-Factor Term Diff & 8-K Exhibit 99.1
# ---------------------------------------------------------------------------
_RISK_TERM_LEXICON: Tuple[str, ...] = (
    "tariff", "tariffs", "export control", "export controls", "entity list", "sanctions",
    "taiwan", "china", "geopolitical", "supply chain", "semiconductor shortage", "cyberattack",
    "ransomware", "antitrust", "artificial intelligence", "ai regulation", "climate",
    "interest rate", "inflation", "foreign exchange", "currency", "litigation", "data center",
    "power grid", "red sea", "freight", "windfall tax", "fda", "patent cliff", "liquidity",
)


def compute_risk_factor_diff(older_text: str, newer_text: str) -> Dict[str, Any]:
    """
    Deterministic quarter-over-quarter / year-over-year risk-factor term diff between
    two consecutive SEC 10-K / 10-Q / 8-K Exhibit 99.1 texts (zero hallucination).
    """
    old_low = " ".join(str(older_text or "").lower().split())
    new_low = " ".join(str(newer_text or "").lower().split())

    old_counts = {t: old_low.count(t) for t in _RISK_TERM_LEXICON}
    new_counts = {t: new_low.count(t) for t in _RISK_TERM_LEXICON}

    added = [t for t in _RISK_TERM_LEXICON if new_counts[t] >= 2 and (old_counts[t] == 0 or new_counts[t] >= old_counts[t] * 2)]
    removed = [t for t in _RISK_TERM_LEXICON if old_counts[t] >= 2 and new_counts[t] == 0]

    parts = []
    if added:
        parts.append(f"Escalated/New risk emphasis: {', '.join(added[:6])}")
    if removed:
        parts.append(f"De-emphasized risks: {', '.join(removed[:5])}")
    summary = "; ".join(parts) if parts else "No material shift across tracked risk-factor lexicon."
    return {"added": added, "removed": removed, "summary": summary}


def enrich_sec_filing_risk_diffs(*, db_path: str = "", max_companies: int = 24) -> int:
    """Computes QoQ/YoY risk-factor textual diffs across consecutive 10-Q/10-K filings AND 8-K Exhibit 99.1 excerpts."""
    init_db(db_path)
    now_iso = utc_now_iso()
    conn = get_db_connection(db_path)
    try:
        co_ids = [
            int(r["company_id"])
            for r in conn.execute(
                """
                SELECT DISTINCT f.company_id
                FROM corporate_filings f
                LEFT JOIN filing_enrichments e ON e.filing_id = f.id
                WHERE f.authority = 'SEC_EDGAR' AND f.filing_type IN ('10-K', '10-Q')
                  AND e.filing_id IS NULL
                LIMIT ?
                """,
                (max_companies,),
            ).fetchall()
        ]
    finally:
        conn.close()

    enriched = 0
    for cid in co_ids:
        conn = get_db_connection(db_path)
        try:
            f_rows = conn.execute(
                """
                SELECT id, source_url, filing_date, filing_type
                FROM corporate_filings
                WHERE company_id = ? AND authority = 'SEC_EDGAR' AND filing_type IN ('10-K', '10-Q')
                ORDER BY filing_date DESC
                LIMIT 2
                """,
                (cid,),
            ).fetchall()
        finally:
            conn.close()
        if len(f_rows) < 2:
            continue
        newest, prev = dict(f_rows[0]), dict(f_rows[1])
        txt_new = fetch_text_cached(f"sec_doc_{newest['id']}", str(newest["source_url"]), ttl_minutes=2880, timeout=12, db_path=db_path)
        time.sleep(0.14)
        txt_old = fetch_text_cached(f"sec_doc_{prev['id']}", str(prev["source_url"]), ttl_minutes=2880, timeout=12, db_path=db_path)
        time.sleep(0.14)
        if not txt_new or not txt_old:
            continue
        diff = compute_risk_factor_diff(txt_old[:180000], txt_new[:180000])
        conn = get_db_connection(db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO filing_enrichments (
                    filing_id, extracted_value_inr_cr, extracted_client, exhibit_url,
                    risk_diff_summary, added_risk_terms_json, removed_risk_terms_json, extracted_at
                ) VALUES (?, NULL, '', ?, ?, ?, ?, ?)
                """,
                (
                    int(newest["id"]),
                    str(newest["source_url"]),
                    diff["summary"],
                    json.dumps(diff["added"]),
                    json.dumps(diff["removed"]),
                    now_iso,
                ),
            )
            conn.commit()
            enriched += 1
        finally:
            conn.close()

    # Also extract clean excerpts from recent un-enriched SEC 8-K filings (earnings/material press releases)
    conn = get_db_connection(db_path)
    try:
        eight_k_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT f.id, f.source_url, f.title
                FROM corporate_filings f
                LEFT JOIN filing_enrichments e ON e.filing_id = f.id
                WHERE f.authority = 'SEC_EDGAR' AND f.filing_type = '8-K'
                  AND f.event_category IN ('EARNINGS', 'ORDER_WIN', 'MA', 'REGULATORY')
                  AND e.filing_id IS NULL
                ORDER BY f.filing_date DESC
                LIMIT ?
                """,
                (max(6, max_companies // 2),),
            ).fetchall()
        ]
    finally:
        conn.close()

    for row8 in eight_k_rows:
        raw_html = fetch_text_cached(
            f"sec_8k_{row8['id']}",
            str(row8["source_url"]),
            ttl_minutes=2880,
            timeout=10,
            db_path=db_path,
        )
        time.sleep(0.14)
        if not raw_html:
            continue
        plain = " ".join(re.sub(r"<[^>]+>", " ", raw_html[:120000]).split()).strip()
        diff8 = compute_risk_factor_diff("", plain)
        excerpt = plain[:320]
        summary_8k = diff8["summary"] if diff8["added"] else excerpt
        conn = get_db_connection(db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO filing_enrichments (
                    filing_id, extracted_value_inr_cr, extracted_client, exhibit_url,
                    risk_diff_summary, added_risk_terms_json, removed_risk_terms_json, extracted_at
                ) VALUES (?, NULL, '', ?, ?, ?, '[]', ?)
                """,
                (
                    int(row8["id"]),
                    str(row8["source_url"]),
                    summary_8k[:380],
                    json.dumps(diff8["added"][:8]),
                    now_iso,
                ),
            )
            conn.commit()
            enriched += 1
        finally:
            conn.close()

    return enriched
