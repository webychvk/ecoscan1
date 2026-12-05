"""Waste identification: the LLM lists every item with its evidence; a second look re-checks doubtful ones."""
from __future__ import annotations

from typing import Dict, List, Tuple, Union

from .backends import Backend, BackendError, ask
from .imaging import ImagePayload
from .schemas import WASTE_CATEGORIES, WasteReading, WasteReport

WASTE_SYSTEM = (
    "You are a waste-sorting expert for a campus recycling programme. You look at photos of waste and of "
    "ordinary objects and identify each by its material, the way a trained sorter would, and you say how sure you are."
)

WASTE_PROMPT = """List every distinct object in this photo, most prominent first (at most 10). Identical items go in one entry with a quantity.

The object does not have to be waste already. A new bottle, a working phone or a laptop must still be listed and assessed: what is it made of, and where should it go when it is eventually thrown away. Say in waste_state whether it looks discarded (thrown away, broken, empty, dirty, used up), usable (new or in working use) or unclear. waste_state must never change the category or disposal answers.

For each item, first write what you SEE that shows the material (label text, recycling symbol or resin code, colour, transparency, shine, texture, shape), then decide.

Categories (classify by the item's main material, not by what it was used for):
- plastic: bottles, bags, wrappers, snack packets (multilayer film), cups, containers, foam. Name the resin if visible (PET #1, HDPE #2, PVC #3, LDPE #4, PP #5, PS #6).
- paper: newspaper, magazines, office paper, clean paper cups, tissue. Drink cartons (Tetra Pak style) are paper.
- cardboard: corrugated boxes, thick cartons. A grease-soaked pizza box is cardboard with condition food-soiled.
- glass: bottles, jars, broken glass.
- metal: cans, foil, tins, scrap, utensils, bottle caps.
- organic: food scraps, leftovers, peels, spoiled food, tea leaves, eggshells.
- garden: leaves, grass, branches, flowers.
- e_waste: phones, chargers, cables, circuit boards, earphones, keyboards, appliances, LED bulbs.
- battery: any battery or power bank.
- hazardous_chemical: paint, solvents, pesticides, cleaners, lab chemicals, aerosol cans, oil, CFL tubes, anything with a hazard label.
- textile: clothes, cloth, shoes, bags made of fabric.
- medical: syringes, masks, gloves, bandages, medicines, sanitary items.
- mixed_other: multi-material or unidentifiable items that fit nowhere above (ceramics, diapers, dust).

Rules
- A bottle with a metal cap is glass or plastic by its body. A battery inside a toy is still e_waste for the toy; list a loose battery as battery.
- Use "disposal" for the right stream: recycle, compost, e_waste_drop_off, hazardous_collection, medical_collection, general_waste, reuse_donate.
- estimated_mass_g is a rough typical weight of ONE item in grams (a 500 ml PET bottle is about 25 g). It is an estimate, say so by keeping it round.
- confidence: 0.9 or more only when the material is clearly visible. Use 0.5 to 0.7 when you are inferring from shape alone. Do not use 1.0.
- Return an empty list only when the photo has no physical object to assess (a person, scenery, a blank wall); explain in image_problem. If the photo is blurry, dark or the object is cut off, say so in image_problem.
- Do not invent items you cannot see."""

REVIEW_NOTE = """

A first pass produced this list:
{prev}

Look at the photo again with fresh eyes, as a second sorter. For every item, check that the evidence really supports the material. Correct wrong categories, add items that were missed, merge duplicates, and lower the confidence where the material is genuinely unclear. Return the complete corrected list."""


def _summarise(reading: WasteReading) -> WasteReport:
    by_cat: Dict[str, Dict[str, float]] = {}
    for it in reading.items:
        d = by_cat.setdefault(it.category, {"items": 0.0, "estimated_mass_g": 0.0})
        d["items"] += it.quantity
        if it.estimated_mass_g:
            d["estimated_mass_g"] += it.estimated_mass_g * it.quantity
    primary = reading.items[0].category if reading.items else None
    return WasteReport(**reading.model_dump(), primary_category=primary, by_category=by_cat)


def waste_review_reasons(report: WasteReport) -> List[str]:
    reasons = []
    if not report.items:
        reasons.append("no waste items found" + (f": {report.image_problem}" if report.image_problem else ""))
    elif report.image_problem:
        reasons.append(f"image problem: {report.image_problem}")
    low = [i.name for i in report.items if i.confidence < 0.6]
    if low:
        reasons.append("low confidence: " + ", ".join(low))
    return reasons


def identify_waste(images: List[ImagePayload], backend: Backend,
                   verify: Union[bool, str] = "auto") -> Tuple[WasteReport, bool]:
    """verify: True = always take a second look, False = never, 'auto' = only if any item is below 0.75."""
    reading = ask(backend, system=WASTE_SYSTEM, prompt=WASTE_PROMPT, images=images,
                  model_cls=WasteReading, schema_name="waste_report")
    reviewed = False
    doubtful = any(i.confidence < 0.75 for i in reading.items)
    if reading.items and (verify is True or (verify == "auto" and doubtful)):
        try:
            second = ask(backend, system=WASTE_SYSTEM,
                         prompt=WASTE_PROMPT + REVIEW_NOTE.format(prev=reading.model_dump_json(exclude_none=True)),
                         images=images, model_cls=WasteReading, schema_name="waste_report")
            if second.items:
                reading, reviewed = second, True
        except BackendError:
            pass
    return _summarise(reading), reviewed
