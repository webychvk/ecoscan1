"""Tests use scripted model answers and fake SDK clients, so they need no network and no API key."""
import json
from types import SimpleNamespace

import pytest
from PIL import Image

import ecoscan
from ecoscan import ScriptedBackend, analyze_image, make_backend
from ecoscan.backends import (AnthropicBackend, BackendError, OpenAICompatBackend, inline_refs,
                              parse_json_loose)
from ecoscan.evaluate import evaluate_bills, evaluate_waste
from ecoscan.imaging import bill_payloads
from ecoscan.schemas import BillFields, WasteItem, WasteReading

# Values taken from the real bill photographed earlier in this project
OCR_REAL = """Account No : 1321865000
Bill No : 132189891047
17-DEC.19 12021 17-JAN-20 12400 379
Total Billed Units 379
Current Payable Amount 2837.58
"""

GOOD_BILL = {
    "bill_type": "electricity", "consumer_number": "1321865000", "bill_number": "132189891047",
    "bill_date": "2020-01-17", "due_date": "2020-01-27", "period_from": "2019-12-17", "period_to": "2020-01-17",
    "previous_reading": 12021, "current_reading": 12400, "multiplying_factor": 1, "units_consumed": 379,
    "unit": "kWh", "total_amount_due": "Rs. 2,837.58", "currency": "INR",
}
ROUTE_BILL = {"reason": "A printed electricity bill", "kind": "utility_bill", "bill_type": "electricity", "confidence": 0.97}
ROUTE_WASTE = {"reason": "A pile of rubbish", "kind": "waste", "confidence": 0.95}


def img(w=800, h=600):
    return Image.new("RGB", (w, h), "white")


@pytest.fixture(autouse=True)
def no_real_ocr(monkeypatch):
    monkeypatch.setattr("ecoscan.core.try_ocr", lambda i: OCR_REAL)


# ------------------------------------------------------------------ helpers
def test_inline_refs_removes_refs():
    s = inline_refs(WasteReading.model_json_schema())
    assert "$ref" not in json.dumps(s) and "$defs" not in s
    assert s["properties"]["items"]["items"]["properties"]["category"]


def test_parse_json_loose():
    assert parse_json_loose('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_loose('Sure! {"a": {"b": "}"}} hope that helps') == {"a": {"b": "}"}}
    with pytest.raises(BackendError):
        parse_json_loose("no json here")


def test_waste_item_normalises_sloppy_llm_output():
    it = WasteItem(name="x", category="Food waste", disposal="Landfill", 
                   confidence=85, quantity="3", estimated_mass_g="25 g")
    assert (it.category, it.disposal, it.confidence, it.quantity, it.estimated_mass_g) == \
           ("organic", "general_waste", 0.85, 3, 25.0)
    assert WasteItem(name="x", category="E-waste").category == "e_waste"
    assert WasteItem(name="x", category="something odd").category == "mixed_other"
    

def test_bill_fields_parse_numbers_and_ids():
    b = BillFields(**{**GOOD_BILL, "consumer_number": 1321865000, "units_consumed": "379 kWh"})
    assert b.total_amount_due == 2837.58 and b.units_consumed == 379.0 and b.consumer_number == "1321865000"


# ------------------------------------------------------------------ bills
def test_good_bill_passes_all_checks():
    be = ScriptedBackend({"route": ROUTE_BILL, "bill_record": GOOD_BILL})
    r = analyze_image(img(), backend=be)
    assert r.kind == "utility_bill" and not r.needs_review and not r.repaired
    assert r.bill.units_consumed == 379 and r.bill.total_amount_due == 2837.58
    status = {c.name: c.status for c in r.checks}
    assert status["reading_arithmetic"] == "ok" and status["ocr:total_amount_due"] == "ok"
    assert status["ocr:consumer_number"] == "ok"


def test_arithmetic_failure_triggers_one_repair_call():
    wrong = {**GOOD_BILL, "units_consumed": 3790}
    be = ScriptedBackend({"route": ROUTE_BILL, "bill_record": [wrong, GOOD_BILL]})
    r = analyze_image(img(), backend=be)
    assert r.repaired and r.bill.units_consumed == 379 and not r.needs_review
    assert [c["schema_name"] for c in be.calls] == ["route", "bill_record", "bill_record"]
    assert "reading_arithmetic" in be.calls[2]["prompt"]


def test_unrepaired_failure_is_flagged_for_review():
    wrong = {**GOOD_BILL, "units_consumed": 3790}
    be = ScriptedBackend({"route": ROUTE_BILL, "bill_record": wrong})
    r = analyze_image(img(), backend=be)
    assert r.needs_review and any("reading_arithmetic" in x for x in r.review_reasons)


def test_values_missing_from_ocr_are_flagged():
    made_up = {**GOOD_BILL, "total_amount_due": 9999.0, "units_consumed": 8888, "current_reading": 20909}
    made_up["previous_reading"] = 12021
    be = ScriptedBackend({"route": ROUTE_BILL, "bill_record": made_up})
    r = analyze_image(img(), backend=be, hint="bill")
    assert r.needs_review
    assert any("could not be confirmed by OCR" in x for x in r.review_reasons)


def test_missing_due_date_and_illegible_fields_are_flagged():
    bill = {**GOOD_BILL, "due_date": None, "illegible": ["due_date"]}
    r = analyze_image(img(), backend=ScriptedBackend({"bill_record": bill}), hint="bill")
    assert r.needs_review
    assert any("missing key fields" in x for x in r.review_reasons)


def test_multiplying_factor_hint():
    bill = {**GOOD_BILL, "units_consumed": 758, "multiplying_factor": None}
    be = ScriptedBackend({"bill_record": bill})
    r = analyze_image(img(), backend=be, hint="bill")
    fail = next(c for c in r.checks if c.name == "reading_arithmetic")
    assert fail.status == "fail" and "multiplying factor" in fail.detail


def test_no_ocr_is_not_an_error(monkeypatch):
    monkeypatch.setattr("ecoscan.core.try_ocr", lambda i: None)
    r = analyze_image(img(), backend=ScriptedBackend({"bill_record": GOOD_BILL}), hint="bill")
    assert not r.needs_review
    assert next(c for c in r.checks if c.name == "ocr_crosscheck").status == "skipped"


def test_dense_bills_get_zoomed_halves():
    assert len(bill_payloads(img(800, 600))) == 1
    big = bill_payloads(img(3000, 4000))
    assert len(big) == 3 and big[1].label.startswith("First half")
    assert all(max(Image.open(__import__("io").BytesIO(p.data)).size) <= 1568 for p in big)
    be = ScriptedBackend({"bill_record": GOOD_BILL})
    analyze_image(img(3000, 4000), backend=be, hint="bill")
    assert be.calls[0]["n_images"] == 3


# ------------------------------------------------------------------ waste
BOTTLE = {"name": "PET bottle", "evidence": "clear, ridged, #1 mark", "material_detail": "PET",
          "category": "plastic", "disposal": "recycle", "quantity": 2,
          "estimated_mass_g": 25, "confidence": 0.95}
PEEL = {"name": "banana peel", "evidence": "yellow, soft", "category": "food", "disposal": "compost",
        "quantity": 1, "estimated_mass_g": 40, "confidence": 0.9}


def test_waste_flow_aggregates_by_category():
    be = ScriptedBackend({"route": ROUTE_WASTE, "waste_report": {"scene_summary": "a bin", "items": [BOTTLE, PEEL]}})
    r = analyze_image(img(), backend=be)
    assert r.kind == "waste" and r.waste.primary_category == "plastic"
    assert r.waste.by_category["plastic"] == {"items": 2.0, "estimated_mass_g": 50.0}
    assert r.waste.by_category["organic"]["items"] == 1.0
    assert not r.needs_review and not r.reviewed
    assert [c["schema_name"] for c in be.calls] == ["route", "waste_report"]


def test_doubtful_item_gets_second_look_that_can_correct_it():
    first = {"items": [{**BOTTLE, "category": "glass", "confidence": 0.55}]}
    second = {"items": [{**BOTTLE, "confidence": 0.9}]}
    be = ScriptedBackend({"waste_report": [first, second]})
    r = analyze_image(img(), backend=be, hint="waste")
    assert r.reviewed and r.waste.primary_category == "plastic"
    assert "first pass" in be.calls[1]["prompt"]


def test_verify_false_never_reviews_and_low_confidence_is_flagged():
    be = ScriptedBackend({"waste_report": {"items": [{**BOTTLE, "confidence": 0.4}]}})
    r = analyze_image(img(), backend=be, hint="waste", verify=False)
    assert len(be.calls) == 1 and r.needs_review and any("low confidence" in x for x in r.review_reasons)


def test_empty_photo_needs_review():
    be = ScriptedBackend({"waste_report": {"items": [], "image_problem": "photo is almost black"}})
    r = analyze_image(img(), backend=be, hint="waste")
    assert r.needs_review and "no waste items" in r.review_reasons[0]


def test_other_images_are_reported_as_other():
    be = ScriptedBackend({"route": {"reason": "A selfie", "kind": "other", "confidence": 0.9}})
    r = analyze_image(img(), backend=be)
    assert r.kind == "other" and r.bill is None and r.waste is None and not r.needs_review


def test_unsure_router_is_flagged():
    be = ScriptedBackend({"route": {**ROUTE_WASTE, "confidence": 0.3}, "waste_report": {"items": [BOTTLE]}})
    assert analyze_image(img(), backend=be).needs_review


def test_invalid_model_answer_is_retried_once():
    be = ScriptedBackend({"route": [{"kind": "banana"}, ROUTE_WASTE], "waste_report": {"items": [BOTTLE]}})
    assert analyze_image(img(), backend=be).kind == "waste"
    assert "rejected" in be.calls[1]["prompt"]


# ------------------------------------------------------------------ real backends with fake SDK clients
def test_anthropic_backend_request_shape():
    seen = {}

    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="hi"),
                                        SimpleNamespace(type="tool_use", input={"kind": "other", "reason": "r", "confidence": 0.9})])

    be = AnthropicBackend("claude-sonnet-5-5", client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    assert analyze_image(img(), backend=be).kind == "other"
    assert seen["tool_choice"] == {"type": "tool", "name": "route"}
    assert seen["tools"][0]["input_schema"]["type"] == "object" and "$ref" not in json.dumps(seen["tools"])
    blocks = seen["messages"][0]["content"]
    assert any(b["type"] == "image" and b["source"]["media_type"] == "image/jpeg" for b in blocks)
    assert seen["model"] == "claude-sonnet-5-5"


def test_openai_compatible_backend_request_shape_and_fenced_reply():
    seen = {}

    def create(**kw):
        seen.update(kw)
        msg = SimpleNamespace(content='Here you go:\n```json\n{"kind": "other", "reason": "r", "confidence": 0.9}\n```')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    be = OpenAICompatBackend("some-vision-model", client=client)
    assert analyze_image(img(), backend=be).kind == "other"
    assert seen["response_format"] == {"type": "json_object"}
    parts = seen["messages"][1]["content"]
    assert next(p for p in parts if p["type"] == "image_url")["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "JSON schema" in parts[-1]["text"]


def test_make_backend_needs_model_except_anthropic():
    with pytest.raises(BackendError):
        make_backend("ollama")
    assert make_backend("anthropic", client=SimpleNamespace()).model == "claude-sonnet-5-5"


def test_default_backend_without_any_key(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "ECOSCAN_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(BackendError, match="No LLM configured"):
        analyze_image(img())


# ------------------------------------------------------------------ evaluation harness
def test_evaluate_waste(tmp_path):
    for label in ("glass", "plastic", "trash"):
        (tmp_path / label).mkdir()
        img().save(tmp_path / label / "a.jpg")
    row = lambda cat: {"items": [{**BOTTLE, "category": cat, "confidence": 0.9}]}
    be = ScriptedBackend({"waste_report": [row("plastic"), row("plastic"), row("trash")]})  # glass wrong
    out = evaluate_waste(str(tmp_path), be, out_csv=str(tmp_path / "out.csv"))
    assert out["n"] == 3 and out["accuracy"] == pytest.approx(0.667, abs=0.001)
    assert out["per_class"]["glass"]["recall"] == 0.0 and out["confusion"]["mixed_other"] == {"mixed_other": 1}
    assert (tmp_path / "out.csv").exists()


def test_evaluate_bills(tmp_path):
    img().save(tmp_path / "a.jpg")
    (tmp_path / "a.json").write_text(json.dumps({"total_amount_due": 2837.58, "units_consumed": 380, "consumer_number": "1321865000"}))
    out = evaluate_bills(str(tmp_path), ScriptedBackend({"bill_record": GOOD_BILL}))
    assert out["per_field"] == {"total_amount_due": 1.0, "units_consumed": 0.0, "consumer_number": 1.0}
    assert out["rows"][0]["wrong"] == ["units_consumed"]


# ------------------------------------------------------------------ summary: every outcome has something to show
def test_summary_for_non_waste_object():
    be = ScriptedBackend({"route": {"reason": "A laptop", "object_description": "a laptop on a desk",
                                    "kind": "other", "confidence": 0.9}})
    r = analyze_image(img(), backend=be)
    assert r.summary == "Not waste and not a bill: a laptop on a desk."
    assert r.to_dict()["summary"] == r.summary
    assert "object_description" in be.calls[0]["prompt"]


def test_summary_when_router_gives_no_description():
    r = analyze_image(img(), backend=ScriptedBackend({"route": {"reason": "A selfie", "kind": "other", "confidence": 0.9}}))
    assert r.summary == "Not waste and not a bill: A selfie."


def test_summary_for_empty_waste_result():
    be = ScriptedBackend({"waste_report": {"items": [], "image_problem": "photo is almost black"}})
    r = analyze_image(img(), backend=be, hint="waste")
    assert r.summary == "No waste items found: photo is almost black."
    be = ScriptedBackend({"waste_report": {"items": []}})
    assert analyze_image(img(), backend=be, hint="waste").summary.startswith("No waste items found")


def test_summary_for_waste_and_bill():
    be = ScriptedBackend({"waste_report": {"items": [BOTTLE, PEEL]}})
    assert analyze_image(img(), backend=be, hint="waste").summary == \
        "Found 2 x PET bottle (plastic), banana peel (organic). Recycling instead of making new could save about 0.06 kg CO2e and 0.24 kWh."
    r = analyze_image(img(), backend=ScriptedBackend({"bill_record": GOOD_BILL}), hint="bill")
    assert r.summary == "Electricity bill: 379 kWh, total 2837.58 INR, due 2020-01-27. About 269 kg CO2 from the grid at 0.71 kg/kWh (CEA)."
    empty = analyze_image(img(), backend=ScriptedBackend({"bill_record": {"bill_type": "gas"}}), hint="bill")
    assert empty.summary == "Gas bill: no key fields could be read." and empty.needs_review


# ------------------------------------------------------------------ objects that are not waste yet still get a material assessment
LAPTOP = {"name": "laptop", "evidence": "keyboard, aluminium lid, screen", "material_detail": "aluminium and plastic",
          "category": "e_waste", "disposal": "e_waste_drop_off", "waste_state": "In use",
          "estimated_mass_g": 1800, "confidence": 0.93}


def test_working_object_still_gets_material_recyclability_and_mass():
    be = ScriptedBackend({"route": ROUTE_WASTE, "waste_report": {"items": [LAPTOP]}})
    r = analyze_image(img(), backend=be)
    it = r.waste.items[0]
    assert it.waste_state == "usable" and it.category == "e_waste"
    assert it.disposal == "e_waste_drop_off" and it.estimated_mass_g == 1800
    assert r.waste.by_category["e_waste"]["estimated_mass_g"] == 1800
    assert r.summary == "Found laptop (e_waste, still usable). Recycling instead of making new could save about 2.10 kg CO2e."
    assert not r.needs_review


def test_prompts_tell_the_model_to_assess_objects_that_are_not_waste():
    be = ScriptedBackend({"route": ROUTE_WASTE, "waste_report": {"items": [LAPTOP]}})
    analyze_image(img(), backend=be)
    assert "does not have to be waste already" in be.calls[1]["prompt"]
    assert "ordinary objects that are new or in use" in be.calls[0]["prompt"]
    assert "waste_state" in json.dumps(be.calls[1]["schema"])


def test_waste_state_normalisation():
    assert WasteItem(name="x", category="metal", waste_state="Brand new").waste_state == "unclear"
    assert WasteItem(name="x", category="metal", waste_state="working").waste_state == "usable"
    assert WasteItem(name="x", category="metal", waste_state="thrown away").waste_state == "discarded"
    assert WasteItem(name="x", category="metal").waste_state == "unclear"


# ---------------------------------------------------------------- LCA
def test_lca_aluminum_can_numbers():
    from ecoscan.lca import assess_item
    from ecoscan.schemas import WasteItem
    it = WasteItem(name="aluminium can", category="metal", material_detail="aluminium", estimated_mass_g=15, quantity=100)
    r = assess_item(it)
    assert r.status == "computed" and r.material_key == "aluminum_cans"
    tons = 1.5 / 907.185
    assert abs(r.co2e_saved_kg - 9.13 * tons * 1000) < 1e-3
    assert abs(r.energy_saved_mmbtu - ((184.74 + 0.91) - (36.24 + 0.44)) * tons) < 1e-4
    assert abs(r.energy_saved_kwh - r.energy_saved_mmbtu * 293.071) < 1e-2


def test_lca_statuses():
    from ecoscan.lca import assess_item
    from ecoscan.schemas import WasteItem
    assert assess_item(WasteItem(name="jeans", category="textile", estimated_mass_g=500)).status == "no_factor"
    assert assess_item(WasteItem(name="mystery battery", category="battery", estimated_mass_g=20)).status == "no_factor"
    assert assess_item(WasteItem(name="foam tray", category="plastic", material_detail="polystyrene", estimated_mass_g=5)).status == "no_factor"
    assert assess_item(WasteItem(name="bottle", category="plastic", material_detail="PET")).status == "no_mass"
    c = assess_item(WasteItem(name="crumpled paper", category="paper", estimated_mass_g=10))
    assert c.status == "computed" and c.co2e_saved_kg > 0 and c.worth_recycling == "high" and "clean, sorted" in c.verdict
    nm = assess_item(WasteItem(name="paper", category="paper"))
    assert nm.status == "no_mass" and nm.co2e_per_kg and nm.worth_recycling
    r = assess_item(WasteItem(name="old laptop", category="e_waste", estimated_mass_g=2000))
    assert r.status == "computed" and r.energy_saved_kwh is None and r.co2e_saved_kg > 0


def test_lca_new_factors():
    from ecoscan.lca import assess_item
    from ecoscan.schemas import WasteItem
    f = assess_item(WasteItem(name="banana peel", category="organic", estimated_mass_g=100))
    assert f.pathway == "composting" and f.material_key == "food_waste_composting" and f.energy_saved_kwh is None
    assert abs(f.co2e_per_kg - 0.15 * 1000 / 907.185) < 1e-3
    assert assess_item(WasteItem(name="car tyre", category="mixed_other", estimated_mass_g=9000)).material_key == "tires"
    assert assess_item(WasteItem(name="old printer", category="e_waste", estimated_mass_g=5000)).material_key == "hard_copy_devices"
    assert assess_item(WasteItem(name="carpet offcut", category="textile", estimated_mass_g=1000)).material_key == "carpet"


def test_lca_user_table_factors():
    from ecoscan.lca import assess_item
    from ecoscan.schemas import WasteItem
    ld = assess_item(WasteItem(name="carrier bag", category="plastic", material_detail="LDPE", estimated_mass_g=1000))
    assert abs(ld.co2e_saved_kg - (1.80 * 1000 / 907.185 - 0.44)) < 1e-3 and ld.energy_saved_kwh is None
    pp = assess_item(WasteItem(name="tub", category="plastic", material_detail="PP", estimated_mass_g=1000))
    assert pp.material_key == "pp" and abs(pp.energy_saved_kwh - 51.74 / 3.6) < 1e-2
    assert abs(pp.energy_saved_mmbtu * 293.071 - pp.energy_saved_kwh) < 1e-2
    assert assess_item(WasteItem(name="Li-ion cell", category="battery", estimated_mass_g=46)).co2e_saved_kg == 0.4802
    assert assess_item(WasteItem(name="AA alkaline", category="battery", estimated_mass_g=1000)).co2e_per_kg == 2.32
    assert assess_item(WasteItem(name="pipe", category="plastic", material_detail="PVC", estimated_mass_g=1000)).co2e_per_kg == 1.9
    assert assess_item(WasteItem(name="carpet tile", category="plastic", material_detail="PETE", estimated_mass_g=1)).material_key == "pet"


def test_bill_footprint():
    from ecoscan.lca import assess_bill
    from ecoscan.schemas import BillFields
    b = BillFields(bill_type="electricity", units_consumed=379, unit="kWh", period_from="2019-12-01", period_to="2019-12-31")
    fp = assess_bill(b)
    assert abs(fp.kg_co2 - 379 * 0.710) < 1e-3 and fp.period_days == 30 and abs(fp.kg_co2_per_day - 379 * 0.710 / 30) < 1e-3
    assert assess_bill(b, 0.5).kg_co2 == 189.5
    assert assess_bill(BillFields(bill_type="water", units_consumed=12, unit="kL")) is None
    assert assess_bill(BillFields(bill_type="electricity", unit="kWh")) is None
    from ecoscan.lca import bill_footprint
    assert "no units" in bill_footprint(BillFields(bill_type="electricity"))[1]
    fp2 = assess_bill(BillFields(bill_type="electricity", previous_reading=100, current_reading=200, multiplying_factor=2, unit="kVAh"))
    assert fp2.kwh == 200 and any("kVAh" in n for n in fp2.notes)
    assert assess_bill(BillFields(bill_type="electricity", units_consumed=5, unit="KWH.")).kwh == 5
    assert assess_bill(BillFields(bill_type="electricity", units_consumed=100, unit="MJ")) is None
    assert any("units" in n for n in assess_bill(BillFields(bill_type="electricity", units_consumed=10, unit="units")).notes)
