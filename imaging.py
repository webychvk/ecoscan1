"""Image loading, resizing for LLM APIs, zoomed crops for dense bills, optional OCR."""
from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass
from typing import Any, List, Optional


@dataclass
class ImagePayload:
    data: bytes
    media_type: str = "image/jpeg"
    label: str = ""

    def b64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    def data_uri(self) -> str:
        return f"data:{self.media_type};base64,{self.b64()}"


def load_image(src: Any):
    """Accept a path, bytes, PIL image or NumPy array; return an upright RGB PIL image."""
    from PIL import Image, ImageOps

    if isinstance(src, (bytes, bytearray)):
        img = Image.open(io.BytesIO(bytes(src)))
    elif isinstance(src, (str, os.PathLike)):
        img = Image.open(src)
    elif isinstance(src, Image.Image):
        img = src
    else:
        img = Image.fromarray(src)
    return ImageOps.exif_transpose(img).convert("RGB")


def to_payload(img, max_edge: int = 1568, quality: int = 90, label: str = "") -> ImagePayload:
    """JPEG-encode, shrinking so the long edge is at most max_edge (what the LLM APIs resize to anyway)."""
    from PIL import Image

    im = img.copy()
    im.thumbnail((max_edge, max_edge), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return ImagePayload(buf.getvalue(), "image/jpeg", label)


def bill_payloads(img, max_edge: int = 1568) -> List[ImagePayload]:
    """The whole bill, plus two zoomed halves when it is big enough that small print would be lost.

    An LLM sees at most ~1568 px on the long edge. A full-page bill photo shrunk to that
    loses the fine print, so each half is sent at full detail as well.
    """
    out = [to_payload(img, max_edge, label="Full bill")]
    w, h = img.size
    if max(w, h) > 1700:
        tall = h >= w
        long_edge = h if tall else w
        half = int(long_edge * 0.56)  # ~12% overlap so no line is cut in two
        if tall:
            boxes = [(0, 0, w, half), (0, long_edge - half, w, long_edge)]
        else:
            boxes = [(0, 0, half, h), (long_edge - half, 0, long_edge, h)]
        for box, name in zip(boxes, ("First half, zoomed", "Second half, zoomed")):
            out.append(to_payload(img.crop(box), max_edge, label=name))
    return out


def try_ocr(img) -> Optional[str]:
    """Plain Tesseract text, used only as an independent cross-check. None if unavailable."""
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
    except Exception:
        return None
    from PIL import Image, ImageOps

    g = ImageOps.autocontrast(ImageOps.grayscale(img))
    long_edge = max(g.size)
    if long_edge < 2400:
        k = 2400 / long_edge
        g = g.resize((int(g.width * k), int(g.height * k)), Image.LANCZOS)
    try:
        return pytesseract.image_to_string(g, config="--oem 3 --psm 6")
    except Exception:
        return None
