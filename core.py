"""Entry point: analyze_image() decides what the image is, then reads it."""
from __future__ import annotations

from typing import Any, Optional, Union

from .backends import Backend, ask, default_backend
from .bill import BILL_SYSTEM, extract_bill, review_reasons
from .lca import assess_waste, bill_footprint
from .imaging import bill_payloads, load_image, to_payload, try_ocr
from .schemas import RouteDecision, ScanResult
from .waste import identify_waste, waste_review_reasons

ROUTER_SYSTEM = "You look at an image and decide what kind of thing it shows."
ROUTER_PROMPT = """What does this image show?
- utility_bill: a printed or on-screen bill, statement or invoice from a utility (electricity, water, gas, telecom), photographed or screenshotted.
- waste: any physical object or group of objects whose material and recycling benefit can be assessed. That includes rubbish, recyclables and bins, and also ordinary objects that are new or in use (a bottle, a phone, a laptop, a pen, a bag).
- other: no physical object to assess: a person, an animal, scenery, a screenshot, or a document that is not a bill.
Give a one-sentence reason first. Always fill object_description with what the main object or scene is, even when the answer is "other". If it is a bill, also say which type (electricity, water, gas, telecom, other).
When in doubt between "waste" and "other" for a physical object, choose "waste"."""


def _summary(r: ScanResult, obj: str) -> str:
    """One plain sentence for every outcome, so a caller always has something to show."""
    if r.kind == "other":
        what = obj or r.route_reason or "unrecognised image"
        return f"Not waste and not a bill: {what}."
    if r.kind == "waste":
        items = r.waste.items if r.waste else []
        if not items:
            why = r.waste.image_problem if r.waste and r.waste.image_problem else "nothing that looks like waste"
            return f"No waste items found: {why}."
        def one(i):
            tag = i.category + (", still usable" if i.waste_state == "usable" else "")
            return f"{i.quantity} x {i.name} ({tag})" if i.quantity > 1 else f"{i.name} ({tag})"
        parts = [one(i) for i in items[:5]]
        more = f" and {len(items) - 5} more" if len(items) > 5 else ""
        return "Found " + ", ".join(parts) + more + "."
    b = r.bill
    if b is None:
        return "Looks like a bill, but no data could be read."
    bits = []
    if b.units_consumed is not None:
        bits.append(f"{b.units_consumed:g} {b.unit or 'units'}")
    if b.total_amount_due is not None:
        bits.append(f"total {b.total_amount_due:g}{(' ' + b.currency) if b.currency else ''}")
    if b.due_date:
        bits.append(f"due {b.due_date}")
    return f"{b.bill_type.capitalize()} bill" + (": " + ", ".join(bits) if bits else ": no key fields could be read") + "."


def analyze_image(image: Any, *, backend: Optional[Backend] = None, hint: Optional[str] = None,
                  use_ocr: bool = True, verify: Union[bool, str] = "auto",
                  grid_kg_co2_per_kwh: Optional[float] = None) -> ScanResult:
    """Identify what an image shows and extract the useful data.

    image    path, bytes, PIL image or NumPy array
    backend  an LLM backend (see make_backend). Default: chosen from environment variables.
    hint     "bill" or "waste" skips the first LLM call when you already know what the image is.
    use_ocr  also run Tesseract (if installed) to cross-check the LLM's bill numbers.
    verify   waste only: True = always take a second look, False = never, "auto" = when unsure.
    grid_kg_co2_per_kwh  bills only: override the default CEA grid factor (e.g. a state-specific value).

    Returns a ScanResult. Check `.needs_review` before trusting the numbers automatically.
    """
    backend = backend or default_backend()
    img = load_image(image)

    obj = ""
    if hint in ("bill", "waste"):
        kind, reason, route_conf = ("utility_bill" if hint == "bill" else "waste"), "kind given by caller", 1.0
    else:
        d = ask(backend, system=ROUTER_SYSTEM, prompt=ROUTER_PROMPT,
                images=[to_payload(img, 1024, label="Image")], model_cls=RouteDecision, schema_name="route")
        kind, reason, route_conf, obj = d.kind, d.reason, d.confidence, d.object_description

    result = ScanResult(kind=kind, route_reason=reason, model=getattr(backend, "model", ""))
    if route_conf < 0.5:
        result.needs_review = True
        result.review_reasons.append(f"unsure what the image shows ({reason})")

    if kind == "utility_bill":
        ocr_text = try_ocr(img) if use_ocr else None
        bill, checks, repaired = extract_bill(bill_payloads(img), backend, ocr_text)
        result.bill, result.checks, result.repaired = bill, checks, repaired
        result.review_reasons += review_reasons(bill, checks)
        if bill:
            result.footprint, result.footprint_reason = bill_footprint(bill, grid_kg_co2_per_kwh)
        else:
            result.footprint_reason = "no bill data was read"
    elif kind == "waste":
        report, reviewed = identify_waste([to_payload(img, 1568, label="Photo")], backend, verify=verify)
        result.waste, result.reviewed = report, reviewed
        result.review_reasons += waste_review_reasons(report)
        result.impact = assess_waste(report)

    result.needs_review = result.needs_review or bool(result.review_reasons)
    result.summary = _summary(result, obj)
    if result.footprint:
        result.summary += f" About {result.footprint.kg_co2:.0f} kg CO2 from the grid at {result.footprint.grid_kg_co2_per_kwh:g} kg/kWh (CEA)."
    if result.impact and result.impact.total_co2e_saved_kg > 0:
        im = result.impact
        e = f" and {im.total_energy_saved_kwh:.2f} kWh" if im.total_energy_saved_kwh else ""
        result.summary += f" Recycling instead of making new could save about {im.total_co2e_saved_kg:.2f} kg CO2e{e}."
    return result
