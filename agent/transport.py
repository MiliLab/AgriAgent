from __future__ import annotations

import base64
import hashlib
import io
import mimetypes
from pathlib import Path
from typing import Any

from PIL import Image


def image_url_content(image_path: Path, max_side: int = 0) -> dict[str, Any]:
    mime = mimetypes.guess_type(str(image_path))[0] or "image/jpeg"
    raw = image_path.read_bytes()
    if max_side > 0:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as image:
                image = image.convert("RGB")
                image.thumbnail((max_side, max_side))
                encoded = io.BytesIO()
                image.save(encoded, format="JPEG", quality=88, optimize=True)
                raw = encoded.getvalue()
                mime = "image/jpeg"
        except Exception as exc:
            raise RuntimeError(
                f"failed to resize teacher image {image_path}: {exc}"
            ) from exc
    payload = base64.b64encode(raw).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{payload}"}}


TRANSPORT_IMAGE_VERSION = "agrinet.e35-transport-image/v1-rgb-jpeg-q88"


def transport_image(
    path: Path, *, max_side: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an API image content item and auditable public metadata.

    The bytes are generated in memory only.  The original source image remains
    the sample identity and the later Hermes image binding.
    """
    if max_side <= 0:
        return image_url_content(path), {"version": "original", "max_side": 0}
    raw = path.read_bytes()
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image = image.convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            encoded = io.BytesIO()
            image.save(encoded, format="JPEG", quality=88, optimize=True)
            payload = encoded.getvalue()
            size = list(image.size)
    except Exception as exc:
        raise ValueError(
            f"unable to create deterministic E3.5 transport image: {path}"
        ) from exc
    # Reuse the existing OpenAI-compatible data-URL encoder only after writing
    # no temporary output; its resize path would decode the JPEG again.
    import base64

    item = {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")
        },
    }
    return item, {
        "version": TRANSPORT_IMAGE_VERSION,
        "max_side": max_side,
        "size": size,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
