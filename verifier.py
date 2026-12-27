"""
Causal Lab — Strict Deterministic "Number & Quote Lock" Post-Verifier.

No synthesized text or future LLM dossier may ever invent a stock price, revenue figure,
percentage, basis-point move, or date not present in verified API/filing/signal data.
Every check is logged to `verification_audit`.
"""

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from db import get_db_connection, init_db, utc_now_iso

_SCALE_MAP: Dict[str, float] = {
    "t": 1e12,
    "tn": 1e12,
    "trillion": 1e12,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "k": 1e3,
    "thousand": 1e3,
    "cr": 1e7,
    "crore": 1e7,
    "lakh": 1e5,
}

# Structural horizon / filing / tier / Asian numeric ticker tokens that are NOT financial claims
_SAFE_STRUCTURAL_RE = re.compile(
    r"\b(?:"
    r"\d{4,6}\.(?:hk|sz|tw|ks|t)|"
    r"t\+\d+d?|t=0|1st[-_ ]order|2nd[-_ ]order|tier[- ]?[abc123]|"
    r"8-k|10-k|10-q|20-f|6-k|form\s+4|s&p\s*500|nifty\s*50|ftse\s*100|nikkei\s*225|"
    r"stoxx\s*50|nasdaq\s*100|us\s*10y|10y-2y|10-year|2-year|atr-14|"
    r"\d+[- ]?(?:trading\s+)?days?|\d+[- ]?months?|"
    r"q[1-4](?:\s*20\d{2})?|fy\s*20\d{2}|h-1b|g(?:7|20)|item\s+\d+\.\d+"
    r")\b",
    re.IGNORECASE,
)

_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")

_NUMERIC_TOKEN_RE = re.compile(
    r"(?:(?:US|EU|UK|HK|NT|IN)?[$€£¥₹]\s*)?"
    r"([+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)"
    r"(?:\s*(%|(?:bps|bp|percent|trillion|billion|million|thousand|crore|lakh|tn|bn|mn|cr|t|b|m|k|x)\b))?",
    re.IGNORECASE,
)


def _norm_ws(s: str) -> str:
    txt = str(s or "")
    txt = txt.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    return " ".join(txt.split()).strip()


def extract_iso_dates(text: str) -> List[str]:
    return sorted(set(_ISO_DATE_RE.findall(str(text or ""))))


def extract_numeric_tokens(text: str) -> List[Tuple[str, float, Optional[float]]]:
    """
    Extracts numeric claims as (raw_match, base_float, scaled_float_or_None).
    Ignores structural index/filing labels (S&P 500, 10-K, T+5d, US 10Y) and bare calendar years.
    """
    cleaned = _SAFE_STRUCTURAL_RE.sub(" ", str(text or ""))
    cleaned = _ISO_DATE_RE.sub(" ", cleaned)

    tokens: List[Tuple[str, float, Optional[float]]] = []
    for m in _NUMERIC_TOKEN_RE.finditer(cleaned):
        raw_full = m.group(0).strip()
        num_str = m.group(1).replace(",", "")
        suffix = (m.group(2) or "").lower()
        try:
            base_val = float(num_str)
        except ValueError:
            continue

        has_currency = any(ch in raw_full for ch in "$€£¥₹")
        if (
            not has_currency
            and not suffix
            and base_val.is_integer()
            and 1990 <= int(base_val) <= 2035
        ):
            continue

        scaled: Optional[float] = None
        if suffix in _SCALE_MAP:
            scaled = base_val * _SCALE_MAP[suffix]
        elif suffix in ("bps", "bp"):
            scaled = base_val / 100.0  # 25 bps == 0.25%
        tokens.append((raw_full, base_val, scaled))
    return tokens


def collect_ground_truth(
    facts: Sequence[Dict[str, Any]],
    signals: Sequence[Dict[str, Any]],
) -> Tuple[List[float], set]:
    """Collects all verified numeric values and ISO dates from official APIs, filings, and signals."""
    gt_nums: List[float] = []
    gt_dates: set = set()

    def _add_val(v: Any) -> None:
        if v is None or isinstance(v, bool):
            return
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return
        gt_nums.append(fv)
        gt_nums.append(abs(fv))
        for div in (1e12, 1e9, 1e6, 1e7, 1e3):
            if abs(fv) >= div:
                gt_nums.append(fv / div)
                gt_nums.append(abs(fv) / div)
        # Allow percentage <-> bps equivalence
        if abs(fv) <= 50.0:
            gt_nums.append(fv * 100.0)

    for f in facts:
        for key in (
            "raw_value", "value", "change_1d_pct", "change_5d_pct", "change_20d_pct",
            "zscore_20d", "close_val", "return_1d_pct", "return_5d_pct",
            "excess_5d_vs_bench_pct", "atr_14_pct", "vol_ratio_20d",
            "revenue_usd", "gross_profit_usd", "operating_income_usd", "net_income_usd",
            "capex_usd", "gross_margin_pct", "op_margin_pct",
        ):
            if key in f:
                _add_val(f.get(key))
        for d_key in ("obs_date", "trade_date", "period", "period_end", "filing_date", "event_date"):
            if f.get(d_key):
                gt_dates.update(extract_iso_dates(str(f.get(d_key))))
        if f.get("metric_value"):
            for _raw, bv, sv in extract_numeric_tokens(str(f.get("metric_value"))):
                _add_val(bv)
                if sv is not None:
                    _add_val(sv)

    for sig in signals:
        blob = f"{sig.get('title', '')} {sig.get('summary', '')}"
        gt_dates.update(extract_iso_dates(blob))
        for d_key in ("published_at", "event_date"):
            if sig.get(d_key):
                gt_dates.update(extract_iso_dates(str(sig.get(d_key))))
        for _raw, bv, sv in extract_numeric_tokens(blob):
            _add_val(bv)
            if sv is not None:
                _add_val(sv)

    return gt_nums, gt_dates


def number_matches_ground_truth(
    base_val: float,
    scaled_val: Optional[float],
    ground_truth: Sequence[float],
    *,
    rel_tol: float = 0.015,
    abs_tol: float = 0.05,
) -> bool:
    candidates = [base_val] + ([scaled_val] if scaled_val is not None else [])
    for cand in candidates:
        for gt in ground_truth:
            diff = abs(cand - gt)
            if diff <= abs_tol or (abs(gt) > 0 and diff / abs(gt) <= rel_tol):
                return True
    return False


def check_text_grounded(
    text: str,
    gt_numbers: Sequence[float],
    gt_dates: Optional[set] = None,
) -> Tuple[bool, List[str]]:
    """Checks both numeric claims AND explicit ISO dates against verified ground truth."""
    ungrounded: List[str] = []
    for raw_tok, bv, sv in extract_numeric_tokens(text):
        if not number_matches_ground_truth(bv, sv, gt_numbers):
            ungrounded.append(raw_tok)
    if gt_dates is not None:
        for dt in extract_iso_dates(text):
            if dt not in gt_dates:
                ungrounded.append(dt)
    return len(ungrounded) == 0, ungrounded


def verify_verbatim_quote(
    quote: str,
    signals: Sequence[Dict[str, Any]],
) -> Tuple[bool, str, str]:
    q = _norm_ws(quote).strip('"\'')
    if len(q) < 12:
        return False, "", "quote_too_short"
    if len(q) > 500:
        return False, "", "quote_too_long"
    q_low = q.lower()
    for sig in signals:
        hay = _norm_ws(f"{sig.get('title', '')} {sig.get('summary', '')}").lower()
        if q_low in hay:
            return True, str(sig.get("url") or ""), "matched_verbatim"
    return False, "", "quote_not_found_in_sources"


def _log_audit(
    conn,
    entity_type: str,
    entity_id: str,
    check_type: str,
    passed: bool,
    raw_excerpt: str,
    reason: str,
    now_iso: str,
) -> None:
    if conn is None:
        return
    conn.execute(
        """
        INSERT INTO verification_audit (entity_type, entity_id, check_type, passed, raw_excerpt, reason, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (entity_type, str(entity_id), check_type, 1 if passed else 0, raw_excerpt[:400], reason[:240], now_iso),
    )


def verify_claims_payload(
    claims: Sequence[str],
    facts: Sequence[Dict[str, Any]],
    signals: Sequence[Dict[str, Any]],
    *,
    entity_type: str = "event_cluster",
    entity_id: str = "",
    db_path: str = "",
) -> Tuple[List[str], str, Dict[str, int]]:
    """
    Runs strict Number + Date Lock over a list of prose claims.
    Strips any claim containing an unverified number or date and logs every decision.
    """
    gt_nums, gt_dates = collect_ground_truth(facts, signals)
    now_iso = utc_now_iso()
    conn = None
    if db_path:
        init_db(db_path)
        conn = get_db_connection(db_path)

    kept: List[str] = []
    stats = {"kept": 0, "stripped": 0}
    try:
        for claim in claims:
            txt = " ".join(str(claim or "").split()).strip()
            if not txt:
                continue
            ok, bad = check_text_grounded(txt, gt_nums, gt_dates)
            _log_audit(
                conn,
                entity_type,
                entity_id,
                "number_date_lock",
                ok,
                txt,
                "grounded" if ok else f"ungrounded:{','.join(bad[:6])}",
                now_iso,
            )
            if ok:
                kept.append(txt)
                stats["kept"] += 1
            else:
                stats["stripped"] += 1
        if conn is not None:
            conn.commit()
    finally:
        if conn is not None:
            conn.close()

    status = "verified" if stats["stripped"] == 0 else "stripped_partial"
    return kept, status, stats
