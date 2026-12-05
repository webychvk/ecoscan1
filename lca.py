"""Life-cycle impact of recycling: energy and CO2e saved versus making the material from virgin inputs.

Factors come from ecoscan/data/lca_factors.json (EPA WARM, with source and exhibit for every row).
  CO2e saved   = -(WARM net GHG emissions for recycling), per short ton -> kg
  Energy saved = (virgin manufacturing energy - recycled manufacturing energy), per short ton -> kWh
Both include the transport rows WARM lists. Energy is "total primary energy" as WARM defines it.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from datetime import date

from .schemas import BillFields, BillFootprint, ImpactItem, ImpactReport, WasteReport

KG_PER_SHORT_TON = 907.185
KWH_PER_MMBTU = 293.071
_DATA = Path(__file__).parent / "data" / "lca_factors.json"


@lru_cache(maxsize=1)
def load_factors(path: Optional[str] = None) -> Dict[str, Any]:
    return json.loads(Path(path or _DATA).read_text(encoding="utf-8"))


def grid_factor(factors: Optional[dict] = None) -> float:
    """kg CO2 per kWh of Indian grid electricity (CEA). Not used in the recycling maths; for bills."""
    return (factors or load_factors())["grid"]["default"]["kg_co2_per_kwh"]


def material_key(category: str, name: str = "", detail: Optional[str] = None) -> Optional[str]:
    """Map an item to a WARM material. None when WARM has no recycling factor for it."""
    t = f"{detail or ''} {name}".lower()
    has = lambda *w: any(x in t for x in w)
    if category == "metal":
        if has("alumin"):
            return "aluminum_cans"
        if has("steel", "tin", "iron"):
            return "steel_cans"
        return "mixed_metals"
    if category == "glass":
        return "glass"
    if category == "plastic":
        if has("hdpe", "high-density", "high density"):
            return "hdpe"
        if has("ldpe", "low-density", "low density", "plastic bag", "cling"):
            return "ldpe"
        if re.search(r"\bpet(e)?\b", t) or "terephthalate" in t:
            return "pet"
        if re.search(r"\bpp\b", t) or "polypropylene" in t:
            return "pp"
        if re.search(r"\bpvc\b", t) or "vinyl" in t:
            return "pvc"
        if re.search(r"\bps\b", t) or has("polystyrene", "styrofoam"):
            return None  # no factor from any source used here
        return "mixed_plastics"
    if category == "battery":
        if has("alkaline"):
            return "alkaline_battery"
        if has("lithium", "li-ion", "li ion", "lipo"):
            return "li_ion_battery"
        if has("nicd", "ni-cd", "cadmium"):
            return "nicd_battery"
        if has("nimh", "ni-mh", "nickel-metal", "nickel metal", "nickel metal"):
            return "nimh_battery"
        return None
    if category == "cardboard":
        return "corrugated_containers"
    if category == "paper":
        if has("newspaper", "newsprint"):
            return "newspaper"
        if has("office", "printer", "a4", "copy paper", "notebook", "letter"):
            return "office_paper"
        return "mixed_paper"
    if category == "e_waste":
        if has("desktop", "cpu", "tower"):
            return "desktop_cpu"
        if has("crt"):
            return "crt_display"
        if has("monitor", "display", "screen", "television", " tv"):
            return "flat_panel_display"
        if has("laptop", "notebook", "tablet", "phone", "smartwatch"):
            return "portable_electronics"
        if has("printer", "scanner", "copier"):
            return "hard_copy_devices"
        if has("keyboard", "mouse", "speaker", "webcam", "router", "charger"):
            return "electronic_peripherals"
        return "mixed_electronics"
    if category == "organic":
        return "food_waste_composting"
    if category == "garden":
        return "yard_trimmings_composting"
    if category == "textile" and has("carpet", "rug"):
        return "carpet"
    if has("tyre", "tire"):
        return "tires"
    return None


def _per_kg(m: dict):
    """(kg CO2e saved per kg, kWh saved per kg or None, MMBtu saved per short ton or None, source ids)."""
    if "direct" in m:
        dr = m["direct"]
        if "virgin_mtco2e_per_short_ton" in dr:
            co2 = dr["virgin_mtco2e_per_short_ton"] * 1000.0 / KG_PER_SHORT_TON - dr["recycling_kg_co2e_per_kg"]
            srcs = {dr["source"], dr["virgin_source"]}
        else:
            co2, srcs = dr["co2e_saved_kg_per_kg"], {dr["source"]}
        mj = dr.get("energy_saved_mj_per_kg")
        kwh = None if mj is None else mj / 3.6
        return co2, kwh, (None if kwh is None else kwh * KG_PER_SHORT_TON / KWH_PER_MMBTU), srcs
    e = _energy_saving_mmbtu(m["energy"])
    srcs = {m["ghg"]["source"]} | ({m["energy"]["source"]} if m["energy"] else set())
    return (-m["ghg"]["net"] * 1000.0 / KG_PER_SHORT_TON, None if e is None else e * KWH_PER_MMBTU / KG_PER_SHORT_TON, e, srcs)


def _energy_saving_mmbtu(e: Optional[dict]) -> Optional[float]:
    if not e:
        return None
    v, r = sum(e["virgin"].values()), sum(e["recycled"].values())
    return v - r


# Benefit tiers on WARM's net GHG saving per kg of material. These cut-offs are this library's own
# choice (not an EPA figure): high >= 2, moderate >= 0.5, else low kg CO2e saved per kg recycled.
HIGH_CO2E_PER_KG = 2.0
MODERATE_CO2E_PER_KG = 0.5


def _tier(co2_per_kg: float) -> str:
    return "high" if co2_per_kg >= HIGH_CO2E_PER_KG else "moderate" if co2_per_kg >= MODERATE_CO2E_PER_KG else "low"


def assess_item(item, factors: Optional[dict] = None) -> ImpactItem:
    f = factors or load_factors()
    key = material_key(item.category, item.name, item.material_detail)
    if key is None or key not in f["materials"]:
        na = f["not_available"]
        why = {"plastic": na.get("ldpe"), "textile": na.get("textile"), "battery": na.get("battery")}.get(
            item.category, "no EPA WARM recycling factor for this category")
        return ImpactItem(name=item.name, status="no_factor",
                          note=why or "", verdict="No recycling factor available, so no estimate.")
    m = f["materials"][key]
    co2_kg, e_kg, e, _ = _per_kg(m)                                  # per kg recycled; e = MMBtu per short ton
    tier = _tier(co2_kg)
    note = ""
    if key == "aluminum_cans" and not any(w in item.name.lower() for w in ("can", "tin")):
        note = "WARM's aluminum factor is for cans; applied to other aluminium as an approximation. "
    if e is None:
        note += "no energy factor available for this material. "
    verdict = f"{tier.capitalize()} benefit: recycling saves about {co2_kg:.2f} kg CO2e per kg"
    if e_kg is not None:
        verdict += f" and {e_kg:.2f} kWh per kg"
    verdict += "."
    comp = m.get("pathway") == "composting"
    verdict += " Assumes it is actually " + ("composted rather than landfilled." if comp else "clean, sorted and collected for recycling.")
    if comp:
        note = ("Composting, not recycling: WARM Exhibit 4-1 net GHG for composting; not a recycled-vs-virgin manufacturing saving, and no energy figure. " + note).strip()
    if key == "portable_electronics" and not any(w in item.name.lower() for w in ("laptop", "notebook")):
        note += " WARM's portable-device factor is described for laptop-type devices; applied to similar devices as an approximation."
    if m.get("direct", {}).get("note"):
        note += " " + m["direct"]["note"]
    out = dict(name=item.name, pathway=m.get("pathway", "recycling"), material_key=key, material_label=m["label"],
               co2e_per_kg=round(co2_kg, 4), energy_per_kg_kwh=None if e_kg is None else round(e_kg, 4),
               worth_recycling=tier, verdict=verdict, note=note.strip())
    if not item.estimated_mass_g:
        return ImpactItem(status="no_mass", **out)
    mass = item.estimated_mass_g * item.quantity / 1000.0
    tons = mass / KG_PER_SHORT_TON
    return ImpactItem(
        status="computed", mass_kg=round(mass, 4), co2e_saved_kg=round(co2_kg * mass, 4),
        energy_saved_mmbtu=None if e is None else round(e * tons, 6),
        energy_saved_kwh=None if e is None else round(e * tons * KWH_PER_MMBTU, 4), **out)


def assess_waste(report: WasteReport, factors: Optional[dict] = None) -> ImpactReport:
    f = factors or load_factors()
    items = [assess_item(i, f) for i in report.items]
    used = {i.material_key for i in items if i.status == "computed"}
    srcs = set()
    for k in used:
        m = f["materials"][k]
        srcs |= _per_kg(m)[3]
    out = ImpactReport(
        items=items,
        total_co2e_saved_kg=round(sum(i.co2e_saved_kg or 0 for i in items), 4),
        total_energy_saved_kwh=round(sum(i.energy_saved_kwh or 0 for i in items), 4),
        total_energy_saved_mmbtu=round(sum(i.energy_saved_mmbtu or 0 for i in items), 6),
        sources=[f"{f['sources'][s]['name']}" + (f" <{f['sources'][s]['url']}>" if f['sources'][s]['url'] else "") for s in sorted(srcs)],
        caveats=[
            "Savings assume the item really is collected and recycled; they are per-mass averages, not measurements.",
            f"Benefit tiers (high >= {HIGH_CO2E_PER_KG}, moderate >= {MODERATE_CO2E_PER_KG} kg CO2e per kg) are this library's own cut-offs, not an EPA standard.",
            "Item masses are the model's rough estimates from a photo, so totals are only as good as those.",
            "Factors are US averages from EPA WARM; Indian recycling and grid mixes differ. Energy factors for plastics and paper come from WARM v13, GHG from v16. Rows from the project owner's table are marked as such and not independently verified.",
            "IPCC is not used: it gives national inventory methods, not recycled-versus-virgin factors per material.",
        ],
    )
    if any(i.status == "computed" and i.energy_saved_kwh is None for i in items):
        out.caveats.append("Some items have a CO2e figure but no energy figure because WARM publishes none for that material.")
    return out


def bill_footprint(bill: BillFields, grid_kg_co2_per_kwh: Optional[float] = None,
                   factors: Optional[dict] = None):
    """Returns (BillFootprint or None, reason). The reason says why there is no footprint."""
    f = factors or load_factors()
    if bill.bill_type != "electricity":
        return None, f"bill type is '{bill.bill_type}', not electricity (no grid factor applies)"
    kwh, notes = bill.units_consumed, []
    if kwh is None and bill.current_reading is not None and bill.previous_reading is not None:
        kwh = (bill.current_reading - bill.previous_reading) * (bill.multiplying_factor or 1.0)
        notes.append("Units were not read directly; computed as (current - previous reading) x multiplying factor.")
    if kwh is None:
        return None, "no units consumed could be read from the bill"
    if kwh < 0:
        return None, f"units consumed is negative ({kwh:g})"
    unit = re.sub(r"[^a-z]", "", (bill.unit or "").lower())
    if unit in ("", "unit", "units", "kwh", "kwhr", "kwhrs", "unitskwh", "kwhunits"):
        if unit not in ("kwh", "kwhr", "kwhrs"):
            notes.append("Bill unit was not given as kWh; Indian electricity 'units' were taken to mean kWh.")
    elif "kvah" in unit:
        notes.append("Bill is in kVAh (apparent energy), not kWh; treated as kWh, so this slightly overstates emissions.")
    elif "kwh" in unit or "unit" in unit:
        pass
    else:
        return None, f"unit '{bill.unit}' is not an energy unit this can convert"
    g = f["grid"]["default"]
    factor = g["kg_co2_per_kwh"] if grid_kg_co2_per_kwh is None else grid_kg_co2_per_kwh
    src = f["sources"][g["source"]]
    notes = ([ "Custom grid factor supplied by the caller."] if grid_kg_co2_per_kwh is not None else []) + notes + [
        "CEA's factor is a generation-side all-India weighted average (includes renewables), so it understates "
        "emissions from transmission and distribution losses and does not reflect your state's own mix.",
        g["note"],
    ]
    days = per_day = None
    try:
        if bill.period_from and bill.period_to:
            days = (date.fromisoformat(bill.period_to) - date.fromisoformat(bill.period_from)).days
            if days > 0:
                per_day = round(kwh * factor / days, 4)
            else:
                days = None
    except ValueError:
        days = None
    return BillFootprint(kwh=kwh, kg_co2=round(kwh * factor, 4), grid_kg_co2_per_kwh=factor,
                         source=f"{src['name']} <{src['url']}>", period_days=days, kg_co2_per_day=per_day, notes=notes), ""


def assess_bill(bill: BillFields, grid_kg_co2_per_kwh: Optional[float] = None,
                factors: Optional[dict] = None) -> Optional[BillFootprint]:
    """Carbon footprint of the electricity on a bill: kWh x CEA grid emission factor (None if not possible)."""
    return bill_footprint(bill, grid_kg_co2_per_kwh, factors)[0]
