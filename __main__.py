"""Command line:  python -m ecoscan scan photo.jpg
                python -m ecoscan eval-waste data/ --provider anthropic
"""
import argparse
import json
import sys

from . import analyze_image, make_backend, default_backend
from .backends import BackendError


def _backend(a):
    return make_backend(a.provider, a.model) if a.provider else default_backend()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ecoscan")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--provider", help="anthropic | openai | gemini | ollama (default: from environment)")
        p.add_argument("--model", help="model name (required except for anthropic)")

    s = sub.add_parser("scan", help="analyze one or more images")
    s.add_argument("images", nargs="+")
    s.add_argument("--hint", choices=["bill", "waste"])
    s.add_argument("--no-ocr", action="store_true")
    common(s)

    w = sub.add_parser("eval-waste", help="accuracy on a folder of labelled waste photos")
    w.add_argument("folder")
    w.add_argument("--per-class", type=int)
    w.add_argument("--csv")
    common(w)

    b = sub.add_parser("eval-bills", help="accuracy on bills with .json answer files")
    b.add_argument("folder")
    common(b)

    a = ap.parse_args(argv)
    try:
        backend = _backend(a)
        if a.cmd == "scan":
            out = {p: analyze_image(p, backend=backend, hint=a.hint, use_ocr=not a.no_ocr).to_dict() for p in a.images}
        elif a.cmd == "eval-waste":
            from .evaluate import evaluate_waste
            out = evaluate_waste(a.folder, backend, per_class=a.per_class, out_csv=a.csv)
        else:
            from .evaluate import evaluate_bills
            out = evaluate_bills(a.folder, backend)
    except BackendError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
