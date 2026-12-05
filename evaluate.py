"""Measure accuracy on your own labelled images, so claims about accuracy come from numbers.

Waste:  a folder of sub-folders, one per true label (TrashNet / Kaggle style):
            data/plastic/img1.jpg   data/glass/img7.jpg ...
Bills:  images with a JSON file of the true values next to each:
            bills/a.jpg   bills/a.json   ({"total_amount_due": 2837.58, "units_consumed": 379, ...})
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

from .backends import Backend
from .core import analyze_image
from .schemas import norm_token

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Folder names from common datasets -> our categories. Anything already matching a category needs no entry.
DEFAULT_LABEL_MAP = {
    "trash": "mixed_other", "food": "organic", "food_waste": "organic", "biological": "organic",
    "e-waste": "e_waste", "ewaste": "e_waste", "batteries": "battery", "chemical": "hazardous_chemical",
    "clothes": "textile", "shoes": "textile", "brown_glass": "glass", "green_glass": "glass",
    "white_glass": "glass", "clothing": "textile",
}


def _labelled_images(folder: Path, per_class: Optional[int]) -> Iterator[Tuple[str, Path]]:
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = [p for p in sorted(sub.iterdir()) if p.suffix.lower() in IMG_EXT]
        for p in (files[:per_class] if per_class else files):
            yield sub.name, p


def evaluate_waste(folder: str, backend: Backend, label_map: Optional[Dict[str, str]] = None,
                   per_class: Optional[int] = None, verify: Any = "auto", out_csv: Optional[str] = None) -> Dict[str, Any]:
    lm = {**DEFAULT_LABEL_MAP, **{norm_token(k): v for k, v in (label_map or {}).items()}}
    rows, confusion = [], defaultdict(Counter)
    for label, path in _labelled_images(Path(folder), per_class):
        truth = lm.get(norm_token(label), norm_token(label))
        try:
            res = analyze_image(path, backend=backend, hint="waste", verify=verify)
            pred = res.waste.primary_category if res.waste and res.waste.items else "none"
            flagged = res.needs_review
        except Exception as e:  # keep going; count as a miss
            pred, flagged = f"error:{type(e).__name__}", True
        confusion[truth][pred] += 1
        rows.append({"file": str(path), "truth": truth, "pred": pred, "flagged": flagged})
    n = len(rows)
    correct = sum(r["truth"] == r["pred"] for r in rows)
    unflagged = [r for r in rows if not r["flagged"]]
    per_cls = {t: {"n": sum(c.values()), "recall": round(c[t] / sum(c.values()), 3)} for t, c in confusion.items()}
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file", "truth", "pred", "flagged"])
            w.writeheader()
            w.writerows(rows)
    return {
        "n": n,
        "accuracy": round(correct / n, 3) if n else None,
        "flagged_for_review": round(1 - len(unflagged) / n, 3) if n else None,
        "accuracy_when_not_flagged": round(sum(r["truth"] == r["pred"] for r in unflagged) / len(unflagged), 3) if unflagged else None,
        "per_class": per_cls,
        "confusion": {t: dict(c) for t, c in confusion.items()},
    }


def _same(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        try:
            return abs(float(a) - float(b)) <= 0.01  # exact: one unit off is a wrong bill
        except (TypeError, ValueError):
            return False
    return re.sub(r"[^a-z0-9]", "", str(a).lower()) == re.sub(r"[^a-z0-9]", "", str(b).lower())


def evaluate_bills(folder: str, backend: Backend, use_ocr: bool = True) -> Dict[str, Any]:
    hits, totals, rows = Counter(), Counter(), []
    for img in sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT):
        truth_file = img.with_suffix(".json")
        if not truth_file.exists():
            continue
        truth = json.loads(truth_file.read_text())
        try:
            res = analyze_image(img, backend=backend, hint="bill", use_ocr=use_ocr)
            pred = res.bill.model_dump() if res.bill else {}
        except Exception as e:
            pred, res = {}, None
            rows.append({"file": str(img), "error": str(e)})
        for field, want in truth.items():
            totals[field] += 1
            hits[field] += _same(pred.get(field), want)
        rows.append({"file": str(img), "flagged": bool(res and res.needs_review),
                     "wrong": [f for f, w in truth.items() if not _same(pred.get(f), w)]})
    n_fields = sum(totals.values())
    return {
        "bills": sum(1 for r in rows if "wrong" in r),
        "field_accuracy": round(sum(hits.values()) / n_fields, 3) if n_fields else None,
        "per_field": {f: round(hits[f] / totals[f], 3) for f in totals},
        "rows": rows,
    }
