# EcoScan

Identify waste items from a photo, or read a utility bill, using a vision LLM. The LLM's answer is then
checked by ordinary code, and anything doubtful is flagged for a human.

```python
from ecoscan import analyze_image, make_backend

backend = make_backend("anthropic")            # or "gemini", "openai", "ollama" (see below)
r = analyze_image("photo.jpg", backend=backend)

if r.kind == "waste":
    for item in r.waste.items:
        print(item.name, item.category, item.disposal, item.confidence)
    print(r.waste.by_category)                 # items and estimated grams per category
elif r.kind == "utility_bill":
    print(r.bill.units_consumed, r.bill.total_amount_due, r.bill.due_date)

if r.needs_review:                             # check this before trusting numbers automatically
    print(r.review_reasons)
```

Every result has a `kind` (`"waste"`, `"utility_bill"` or `"other"`) and a `summary`: one plain sentence
that is never empty, such as `Not waste and not a bill: a laptop on a desk.` or `No waste items found: photo is
almost black.` If your program shows output to a user, show `r.summary`; do not print only `r.waste` or `r.bill`,
because those are empty for the other outcomes.

`r.to_dict()` gives plain JSON. `analyze_image(path, hint="bill")` or `hint="waste"` skips the first LLM call
when you already know what the image is. If the router calls something "other" that you want sorted as waste anyway, use `hint="waste"`.

## Setup

```bash
pip install -r requirements.txt
```

Pick one LLM:

| Provider | Set up | Notes |
|---|---|---|
| Anthropic (Claude) | `export ANTHROPIC_API_KEY=...` | Default model `claude-sonnet-5-5`. Pass `make_backend("anthropic", "claude-haiku-4-5-20251001")` for a cheaper one. |
| Google Gemini | `export GEMINI_API_KEY=...` and `make_backend("gemini", "<model>")` | Google AI Studio has a free tier; check its current limits and vision-capable model names. |
| Ollama (local, free) | install Ollama, `ollama pull <vision model>`, then `make_backend("ollama", "<model>")` | Nothing leaves your computer. Smaller local models are noticeably less accurate. |
| OpenAI or any OpenAI-compatible server | `make_backend("openai", "<model>")` or `make_backend("openai-compatible", "<model>", base_url=...)` | |

Model names change often, so only the Anthropic default is built in; for the others you must name the model.

Optional: install the Tesseract program so bill numbers get an independent OCR cross-check. Without it the
library still works; that check is skipped.

## How accuracy is improved

**Waste**
- The model lists every item separately, and for each one writes down what it sees (label, resin code, colour,
  texture) before choosing a category. Evidence first, decision second.
- The prompt defines each category with edge cases (drink cartons, greasy pizza boxes, LED vs CFL bulbs,
  loose batteries).
- If any item has confidence below 0.75, a second pass reviews the list and corrects it.
- Output includes disposal stream, recyclability, condition and an estimated mass per item, so the impact
  calculation no longer depends on the user typing a weight.
- Any physical object is assessed, not only things already thrown away: a working laptop still gets its material,
  end-of-life `disposal` and a mass estimate. Each item has `waste_state` (`discarded`, `usable` or
  `unclear`) so your program can decide whether to count it. Only images with no physical object (a person,
  scenery, a non-bill document) come back as `kind == "other"`.
- Dirty, dark or empty photos set `needs_review` instead of returning a confident wrong label.

**Bills**
- The LLM reads the image directly, so there is no garbled-OCR-text stage. Large bills are also sent as two
  zoomed halves so small print stays readable.
- Code then checks the answer: (current reading - previous reading) x multiplying factor must equal the units,
  dates must be in a sensible order, and the key numbers must appear in a separate Tesseract OCR pass.
- If a check fails, the model is shown which one and re-reads the bill once.
- Values the model cannot read come back as `null` and are listed in `illegible`, never guessed.

## Measure it

Accuracy claims should come from your own photos.

```bash
# folders named by true label: data/plastic/*.jpg, data/glass/*.jpg, ...
python -m ecoscan eval-waste data/ --provider anthropic --csv results.csv
# bills with answer files: bills/a.jpg + bills/a.json
python -m ecoscan eval-bills bills/ --provider anthropic
```

The waste report gives overall accuracy, per-class recall, a confusion table, how many images were flagged
for review, and the accuracy on the ones that were not flagged.

## Command line

```bash
python -m ecoscan scan photo.jpg bill.png
```

## Tests

```bash
python -m pytest
```

The tests use scripted model answers and fake SDK clients, so they need no key or network.

## Limits

- The pipeline logic, the request formats for both SDKs and the OCR cross-check are tested. The library has
  not been run against a live model or real waste photos yet; run `eval-waste` on a labelled set to get real numbers.
- Mass figures are rough typical values, not measurements.
- Photos are sent to the LLM provider. Bills contain names, addresses and account numbers; use Ollama if that
  is a concern, and do not upload other people's bills without permission.

## Life-cycle impact (energy and CO2 saved by recycling)

`analyze_image(...).impact` (also `ecoscan.assess_waste(report)`) estimates, for each item, what recycling saves compared with making the same material from virgin inputs:

- **CO2e saved (kg)** = minus EPA WARM's net GHG factor for recycling (MTCO2E per short ton), times the item's mass.
- **Energy saved (kWh, MMBtu)** = WARM virgin-manufacture energy minus recycled-manufacture energy (incl. transport rows), times mass.

Every factor, its source document, exhibit and version is in `ecoscan/data/lca_factors.json`; edit that file to update versions or add materials.
Items with no WARM factor (food, textiles, LDPE film, batteries...) come back with `status="no_factor"` and are never guessed. Factors also cover portable electronics, peripherals, printers, CRTs, carpet, tyres and composting of food/yard waste (composting is a different pathway and is labelled `pathway="composting"`). Rows from the project owner's table (LDPE, PP, PVC, alkaline / Li-ion / NiCd / NiMH batteries) are marked `user_table` in the factor file: their original source is unknown and they are not independently verified. LDPE is virgin production (WARM v13 Exh. 8, 1.80 MTCO2E/short ton) minus the supplied 0.44 kg CO2e/kg recycling emissions. PVC uses the midpoint of the supplied 1.8-2.0 range. Still without a factor: clothing/textiles, polystyrene, and unrecognised battery types. Every item with a factor gets figures (what recycling would save) plus a `worth_recycling` tier (high >= 2, moderate >= 0.5, else low kg CO2e saved per kg; these cut-offs are this library's own choice). Per-kg values are returned even when no mass estimate exists.

Limits, stated plainly:
- Mass comes from the model's guess from a photo; totals are only as good as that.
- WARM is US-average data. GHG is from WARM v16; energy for plastics and paper is from v13 (the newer energy tables could not be read). Mixed categories and e-waste have CO2e only.
- IPCC is not used: it publishes national inventory methods, not per-material recycled-vs-virgin factors.
- The CEA India grid factor (`grid_factor()`, 0.710 kg CO2/kWh, FY2024-25) is stored for bill-related use and is not part of the recycling maths. Verify it against the latest CEA release.

## Bill carbon footprint

For electricity bills, `analyze_image(...).footprint` (or `ecoscan.assess_bill(bill)`) gives `kg_co2 = units (kWh) x grid factor`, using the CEA all-India grid emission factor, 0.710 kg CO2/kWh (CEA CO2 Baseline Database v21.0, FY 2024-25, incl. renewables). It also returns kg CO2 per day when the billing period is readable. Pass `grid_kg_co2_per_kwh=` to use another value, such as a state-specific one. Water, gas and telecom bills get no footprint.

Caveats: the factor is a generation-side national average (no transmission/distribution losses, no state mix), and CEA has published newer versions than the one the value was read from, so check it before quoting. The `kg_co2` figure is only as good as the OCR/LLM reading of the units, so honour `needs_review`.
