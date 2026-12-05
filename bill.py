"""Bill reading: the LLM reads the image, then plain code checks the answer."""
from __future__ import annotations

import datetime as dt
import re
from typing import List, Optional, Tuple

from .backends import Backend, BackendError, ask
from .imaging import ImagePayload
from .schemas import BillFields, Check

BILL_SYSTEM = (
    "You read utility bills (electricity, water, gas, telecom) from photos and screenshots and copy "
    "their data into a JSON record. You are a careful transcriber: you copy what is printed, you never "
    "guess, and you never calculate values that are not printed."
)

BILL_PROMPT = """Read this bill and fill in the record.

Rules
- Copy values exactly as printed. If a value is not on the bill, use null. If it is on the bill but you cannot read it, use null and add the field name to "illegible". Never guess a digit.
- Dates: write YYYY-MM-DD. Indian and most non-US bills print the day first (17-01-2020 is 17 January 2020); a month written as a word removes any doubt.
- Numbers: plain digits with a decimal point, no commas, no currency symbols.
- units_consumed is the billed units for this period (the figure the charges are based on). previous_reading and current_reading are the meter readings. multiplying_factor is the meter multiplier (MF), usually 1.
- total_amount_due is the amount the customer must pay by the due date. It is not the previous balance and not a single charge line.
- bill_type is one of: electricity, water, gas, telecom, other.
- evidence: for each of total_amount_due, units_consumed, due_date, consumer_number, previous_reading and current_reading that you filled in, copy a short exact snippet (at most 40 characters) of the printed text it came from, keyed by field name.
- The image may come with zoomed crops of its two halves. They show the same bill; use them to read small print."""

OCR_NOTE = (
    "\n\nA separate OCR program also read the bill. Its text is below. It often has spelling mistakes "
    "and wrong digits. The image is the source of truth; use the OCR text only as a second opinion "
    "when the print is hard to read.\n<ocr>\n{ocr}\n</ocr>"
)

REPAIR_NOTE = (
    "\n\nA first reading gave this record:\n{prev}\n\nThese automatic checks failed:\n{fails}\n"
    "Look at the image again. Re-read the fields involved, fix what you misread, and return the complete "
    "corrected record. If the bill really does print inconsistent values, keep what is printed."
)


def _iso(s: Optional[str]) -> Optional[dt.date]:
    if not s:
        return None
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        return None


def _number_variants(v: float) -> set:
    out = {f"{v:.2f}", f"{v:g}", f"{v:.1f}"}
    if float(v).is_integer():
        out.add(str(int(v)))
    return out


def _squash(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", s).lower()


def run_checks(bill: BillFields, ocr_text: Optional[str]) -> List[Check]:
    """Deterministic checks on the LLM's answer. 'fail' = internally inconsistent, 'unverified' = not seen in OCR."""
    checks: List[Check] = []

    # 1. units = (current - previous) x multiplying factor
    p, c, u = bill.previous_reading, bill.current_reading, bill.units_consumed
    if p is not None and c is not None and u is not None:
        mf = bill.multiplying_factor or 1.0
        expected = (c - p) * mf
        tol = max(0.5, 0.01 * abs(expected))
        if abs(expected - u) <= tol:
            checks.append(Check(name="reading_arithmetic", status="ok",
                                detail=f"({c:g} - {p:g}) x {mf:g} = {expected:g} matches {u:g} units"))
        else:
            hint = ""
            diff = c - p
            if diff > 0 and abs(u / diff - round(u / diff)) < 0.01 and round(u / diff) >= 2 and mf == 1.0:
                hint = f" (units are {round(u / diff)}x the reading difference: is there a multiplying factor?)"
            checks.append(Check(name="reading_arithmetic", status="fail",
                                detail=f"({c:g} - {p:g}) x {mf:g} = {expected:g} but units read {u:g}{hint}"))
    else:
        checks.append(Check(name="reading_arithmetic", status="skipped", detail="readings or units not all present"))

    # 2. dates parse and are in a sensible order
    parsed = {}
    for f in ("bill_date", "due_date", "period_from", "period_to"):
        val = getattr(bill, f)
        if val is None:
            continue
        d = _iso(val)
        if d is None:
            checks.append(Check(name=f"date_format:{f}", status="warn", detail=f"'{val}' is not YYYY-MM-DD"))
        else:
            parsed[f] = d
    if "period_from" in parsed and "period_to" in parsed and parsed["period_from"] >= parsed["period_to"]:
        checks.append(Check(name="period_order", status="fail",
                            detail=f"period starts {parsed['period_from']} but ends {parsed['period_to']}"))
    if "bill_date" in parsed and "due_date" in parsed and parsed["due_date"] < parsed["bill_date"]:
        checks.append(Check(name="due_after_bill", status="warn",
                            detail=f"due date {parsed['due_date']} is before bill date {parsed['bill_date']}"))
    if "period_to" in parsed and "bill_date" in parsed and parsed["bill_date"] < parsed["period_to"] - dt.timedelta(days=7):
        checks.append(Check(name="bill_after_period", status="warn",
                            detail="bill date is well before the end of the billing period"))

    # 3. cross-check key values against an independent OCR pass
    if not ocr_text or not ocr_text.strip():
        checks.append(Check(name="ocr_crosscheck", status="skipped", detail="no OCR text available"))
    else:
        tokens = {re.sub(",", "", t) for t in re.findall(r"\d[\d,]*(?:\.\d+)?", ocr_text)}
        squashed = _squash(ocr_text)
        for field in ("total_amount_due", "units_consumed", "previous_reading", "current_reading"):
            v = getattr(bill, field)
            if v is None:
                continue
            ok = bool(_number_variants(v) & tokens)
            checks.append(Check(name=f"ocr:{field}", status="ok" if ok else "unverified",
                                detail="" if ok else f"{v:g} not found in OCR text"))
        for field in ("consumer_number", "bill_number"):
            v = getattr(bill, field)
            if v is None:
                continue
            ok = len(_squash(v)) >= 4 and _squash(v) in squashed
            checks.append(Check(name=f"ocr:{field}", status="ok" if ok else "unverified",
                                detail="" if ok else f"'{v}' not found in OCR text"))
    return checks


def review_reasons(bill: BillFields, checks: List[Check]) -> List[str]:
    reasons = []
    for c in checks:
        if c.status == "fail":
            reasons.append(f"{c.name}: {c.detail}")
    unverified = [c for c in checks if c.status == "unverified" and c.name.startswith("ocr:")]
    if len(unverified) >= 2:
        reasons.append("several values could not be confirmed by OCR: " +
                       ", ".join(c.name.split(":")[1] for c in unverified))
    key = ["total_amount_due"] + (["units_consumed", "due_date"] if bill.bill_type == "electricity" else [])
    missing = [k for k in key if getattr(bill, k) is None]
    if missing:
        reasons.append("missing key fields: " + ", ".join(missing))
    if bill.illegible:
        reasons.append("illegible fields: " + ", ".join(bill.illegible))
    return reasons


def _fails(checks: List[Check]) -> int:
    return sum(c.status == "fail" for c in checks)


def extract_bill(images: List[ImagePayload], backend: Backend, ocr_text: Optional[str],
                 max_repairs: int = 1) -> Tuple[BillFields, List[Check], bool]:
    prompt = BILL_PROMPT
    if ocr_text and ocr_text.strip():
        prompt += OCR_NOTE.format(ocr=ocr_text.strip()[:6000])

    bill = ask(backend, system=BILL_SYSTEM, prompt=prompt, images=images,
               model_cls=BillFields, schema_name="bill_record")
    checks = run_checks(bill, ocr_text)
    repaired = False
    for _ in range(max_repairs):
        failed = [c for c in checks if c.status == "fail"]
        if not failed:
            break
        rp = prompt + REPAIR_NOTE.format(prev=bill.model_dump_json(exclude_none=True),
                                         fails="\n".join(f"- {c.name}: {c.detail}" for c in failed))
        try:
            bill2 = ask(backend, system=BILL_SYSTEM, prompt=rp, images=images,
                        model_cls=BillFields, schema_name="bill_record")
        except BackendError:
            break
        checks2 = run_checks(bill2, ocr_text)
        if _fails(checks2) <= _fails(checks):
            bill, checks, repaired = bill2, checks2, True
        else:
            break
    return bill, checks, repaired
