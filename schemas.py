"""Data models: what the LLM must return, and what the library hands back."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

WASTE_CATEGORIES = [
    "plastic", "paper", "cardboard", "glass", "metal", "organic", "garden",
    "e_waste", "battery", "hazardous_chemical", "textile", "medical", "mixed_other",
]
DISPOSAL_STREAMS = [
    "recycle", "compost", "e_waste_drop_off", "hazardous_collection",
    "medical_collection", "general_waste", "reuse_donate",
]

_CATEGORY_ALIASES = {
    "ewaste": "e_waste", "electronic": "e_waste", "electronics": "e_waste", "electronic_waste": "e_waste",
    "food": "organic", "food_waste": "organic", "organic_waste": "organic", "biodegradable": "organic",
    "biological": "organic", "wet": "organic", "kitchen_waste": "organic",
    "chemical": "hazardous_chemical", "hazardous": "hazardous_chemical", "chemicals": "hazardous_chemical",
    "chemical_waste": "hazardous_chemical", "hazardous_waste": "hazardous_chemical", "toxic": "hazardous_chemical",
    "trash": "mixed_other", "other": "mixed_other", "mixed": "mixed_other", "general": "mixed_other",
    "unknown": "mixed_other", "residual": "mixed_other", "non_recyclable": "mixed_other",
    "clothes": "textile", "clothing": "textile", "fabric": "textile", "textiles": "textile", "shoes": "textile",
    "batteries": "battery", "biomedical": "medical", "medical_waste": "medical",
    "garden_waste": "garden", "yard": "garden", "yard_waste": "garden",
    "aluminium": "metal", "aluminum": "metal", "steel": "metal", "tin": "metal",
    "plastics": "plastic", "papers": "paper", "glasses": "glass",
}
_DISPOSAL_ALIASES = {
    "recycling": "recycle", "recyclable": "recycle", "recycle_bin": "recycle",
    "composting": "compost", "e_waste": "e_waste_drop_off", "ewaste": "e_waste_drop_off",
    "e_waste_collection": "e_waste_drop_off", "hazardous": "hazardous_collection",
    "medical": "medical_collection", "general": "general_waste", "landfill": "general_waste",
    "trash": "general_waste", "residual": "general_waste", "reuse": "reuse_donate", "donate": "reuse_donate",
}


def norm_token(s: Any) -> str:
    return re.sub(r"[\s\-/]+", "_", str(s).strip().lower())


def parse_number(v: Any) -> Optional[float]:
    """'Rs. 2,837.58' -> 2837.58; '379 kWh' -> 379.0; junk -> None."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"-?(?:\d+\.?\d*|\.\d+)", v.replace(",", ""))
        if not m:
            return None
        try:
            return float(m.group())
        except ValueError:
            return None
    return None


def _clamp01(v: Any) -> float:
    x = parse_number(v)
    if x is None:
        return 0.0
    if x > 1.0:
        x = x / 100.0
    return max(0.0, min(1.0, x))


def _text(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = str(v).strip()
    return s or None


# ---------------------------------------------------------------- routing
class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")
    reason: str = Field(description="One sentence saying what the image shows.")
    object_description: str = Field(default="", description="What the main object or scene is, in a few words, "
                                    "even when it is not waste or a bill (e.g. 'a laptop on a desk')")
    kind: Literal["utility_bill", "waste", "other"]
    bill_type: Optional[str] = Field(default=None, description="electricity, water, gas, telecom or other (only for bills)")
    confidence: float = Field(description="0 to 1")

    @field_validator("confidence", mode="before")
    @classmethod
    def _c(cls, v):
        return _clamp01(v)


# ---------------------------------------------------------------- bills
class BillFields(BaseModel):
    model_config = ConfigDict(extra="ignore")

    bill_type: str = Field(default="other", description="electricity, water, gas, telecom or other")
    provider: Optional[str] = Field(default=None, description="Utility company or board that issued the bill")
    consumer_number: Optional[str] = Field(default=None, description="Consumer / account / service connection number")
    bill_number: Optional[str] = None
    meter_number: Optional[str] = None
    bill_date: Optional[str] = Field(default=None, description="YYYY-MM-DD")
    due_date: Optional[str] = Field(default=None, description="YYYY-MM-DD, last date to pay without penalty")
    period_from: Optional[str] = Field(default=None, description="YYYY-MM-DD, start of billing period or previous reading date")
    period_to: Optional[str] = Field(default=None, description="YYYY-MM-DD, end of billing period or current reading date")
    previous_reading: Optional[float] = None
    current_reading: Optional[float] = None
    multiplying_factor: Optional[float] = Field(default=None, description="Meter multiplier (MF), usually 1")
    units_consumed: Optional[float] = Field(default=None, description="Billed units for this period")
    unit: Optional[str] = Field(default=None, description="kWh, kL, m3, ...")
    sanctioned_load_kw: Optional[float] = None
    tariff_category: Optional[str] = None
    energy_charges: Optional[float] = None
    fixed_charges: Optional[float] = None
    taxes_and_duties: Optional[float] = None
    arrears: Optional[float] = None
    total_amount_due: Optional[float] = Field(default=None, description="Amount payable by the due date")
    currency: Optional[str] = Field(default=None, description="INR, USD, ...")
    evidence: Dict[str, str] = Field(default_factory=dict,
                                     description="field name -> short exact snippet of printed text it was read from")
    illegible: List[str] = Field(default_factory=list,
                                 description="names of fields that are on the bill but cannot be read")

    @field_validator("previous_reading", "current_reading", "multiplying_factor", "units_consumed",
                     "sanctioned_load_kw", "energy_charges", "fixed_charges", "taxes_and_duties",
                     "arrears", "total_amount_due", mode="before")
    @classmethod
    def _numbers(cls, v):
        return parse_number(v)

    @field_validator("provider", "consumer_number", "bill_number", "meter_number", "bill_date", "due_date",
                     "period_from", "period_to", "unit", "tariff_category", "currency", mode="before")
    @classmethod
    def _texts(cls, v):
        return _text(v)

    @field_validator("bill_type", mode="before")
    @classmethod
    def _bt(cls, v):
        s = norm_token(v) if v else "other"
        return s if s in ("electricity", "water", "gas", "telecom", "other") else "other"

    @field_validator("evidence", mode="before")
    @classmethod
    def _ev(cls, v):
        if not isinstance(v, dict):
            return {}
        return {str(k): str(x) for k, x in v.items() if x is not None}

    @field_validator("illegible", mode="before")
    @classmethod
    def _il(cls, v):
        return [str(x) for x in v] if isinstance(v, list) else []


# ---------------------------------------------------------------- waste
class WasteItem(BaseModel):
    """Field order matters: the model writes the evidence BEFORE it commits to a category."""
    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="What the item is, e.g. 'crushed PET water bottle'")
    evidence: str = Field(default="", description="What you can see that tells the material: label, recycling code, colour, texture, shape")
    material_detail: Optional[str] = Field(default=None, description="e.g. PET, HDPE, aluminium, tempered glass, lithium-ion")
    category: str = Field(description="One of: " + ", ".join(WASTE_CATEGORIES))
    disposal: str = Field(default="general_waste",
                          description="Where it should go at the END of its life, even if it is still usable now. One of: " + ", ".join(DISPOSAL_STREAMS))
    condition: Optional[str] = Field(default=None, description="e.g. clean, food-soiled, crushed, broken, leaking")
    waste_state: str = Field(default="unclear", description="discarded = looks thrown away, broken, empty or used up; usable = looks new or in working use; unclear")
    quantity: int = Field(default=1, description="How many identical items")
    estimated_mass_g: Optional[float] = Field(default=None, description="Rough typical mass of ONE item in grams")
    confidence: float = Field(default=0.5, description="0 to 1")

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v):
        t = norm_token(v) if v else "mixed_other"
        t = _CATEGORY_ALIASES.get(t, t)
        return t if t in WASTE_CATEGORIES else "mixed_other"

    @field_validator("disposal", mode="before")
    @classmethod
    def _disp(cls, v):
        t = norm_token(v) if v else "general_waste"
        t = _DISPOSAL_ALIASES.get(t, t)
        return t if t in DISPOSAL_STREAMS else "general_waste"

    @field_validator("waste_state", mode="before")
    @classmethod
    def _state(cls, v):
        t = norm_token(v) if v else "unclear"
        t = {"used": "usable", "in_use": "usable", "new": "usable", "working": "usable", "reusable": "usable",
             "waste": "discarded", "thrown_away": "discarded", "broken": "discarded", "used_up": "discarded",
             "empty": "discarded"}.get(t, t)
        return t if t in ("discarded", "usable", "unclear") else "unclear"

    @field_validator("quantity", mode="before")
    @classmethod
    def _q(cls, v):
        n = parse_number(v)
        return max(1, int(n)) if n else 1

    @field_validator("estimated_mass_g", mode="before")
    @classmethod
    def _m(cls, v):
        return parse_number(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _c(cls, v):
        return _clamp01(v)

    @field_validator("evidence", "name", mode="before")
    @classmethod
    def _s(cls, v):
        return "" if v is None else str(v)


class WasteReading(BaseModel):
    """What the LLM returns for a waste photo."""
    model_config = ConfigDict(extra="ignore")
    scene_summary: str = Field(default="", description="One sentence describing the scene")
    image_problem: Optional[str] = Field(default=None, description="Blur, darkness, item cut off, etc. null if fine")
    items: List[WasteItem] = Field(default_factory=list, description="Every distinct physical object, most prominent first (max 10), whether or not it is waste yet")


class WasteReport(WasteReading):
    """WasteReading plus numbers computed by the library."""
    primary_category: Optional[str] = None
    by_category: Dict[str, Dict[str, float]] = Field(default_factory=dict)


# ---------------------------------------------------------------- result
class Check(BaseModel):
    name: str
    status: Literal["ok", "warn", "fail", "unverified", "skipped"]
    detail: str = ""


class ImpactItem(BaseModel):
    name: str
    status: Literal["computed", "no_factor", "no_mass"]
    pathway: str = "recycling"    # or "composting"
    material_key: Optional[str] = None
    material_label: Optional[str] = None
    co2e_per_kg: Optional[float] = None          # intrinsic to the material, available even without a mass
    energy_per_kg_kwh: Optional[float] = None
    worth_recycling: str = ""     # high / moderate / low benefit (see lca.py thresholds), "" if no factor
    verdict: str = ""
    mass_kg: Optional[float] = None
    co2e_saved_kg: Optional[float] = None
    energy_saved_kwh: Optional[float] = None
    energy_saved_mmbtu: Optional[float] = None
    note: str = ""


class ImpactReport(BaseModel):
    """Benefit of recycling vs making the same material from virgin inputs (EPA WARM factors)."""
    items: List[ImpactItem] = Field(default_factory=list)
    total_co2e_saved_kg: float = 0.0
    total_energy_saved_kwh: float = 0.0
    total_energy_saved_mmbtu: float = 0.0
    note_totals: str = "Totals count every item with a factor and a mass, (what recycling would save, whether or not local collection accepts the item)."
    sources: List[str] = Field(default_factory=list)
    caveats: List[str] = Field(default_factory=list)


class BillFootprint(BaseModel):
    """CO2 from the electricity on a bill, using the CEA all-India grid emission factor."""
    kwh: float
    kg_co2: float
    grid_kg_co2_per_kwh: float
    source: str
    period_days: Optional[int] = None
    kg_co2_per_day: Optional[float] = None
    notes: List[str] = Field(default_factory=list)


class ScanResult(BaseModel):
    kind: Literal["utility_bill", "waste", "other"]
    footprint: Optional[BillFootprint] = None
    footprint_reason: str = ""    # why footprint is empty, for bills
    impact: Optional[ImpactReport] = None
    summary: str = ""          # always filled: one plain sentence, safe to print or show to a user
    route_reason: str = ""
    bill: Optional[BillFields] = None
    waste: Optional[WasteReport] = None
    checks: List[Check] = Field(default_factory=list)
    needs_review: bool = False
    review_reasons: List[str] = Field(default_factory=list)
    repaired: bool = False
    reviewed: bool = False
    model: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)
