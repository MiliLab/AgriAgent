"""Paired visual comparison. No evaluation truth is loaded by this worker."""

import base64
import io
import json
import random
import re
import time
from pathlib import Path

import requests
from PIL import Image, ImageOps

from .files import sha256 as sha

prompt = """Identify which candidate better matches the agricultural condition in the query photo. You are comparing two hypotheses. The reference photos illustrate their respective candidate labels. First identify one visible distinguishing feature in the query and compare the same feature in both references. Use only visible evidence. If the feature is obscured, the view is insufficient, or neither hypothesis is supported, choose UNCLEAR. Return two short lines. The first begins EVIDENCE: and gives your comparison. The final line must be CHOICE: A, CHOICE: B or CHOICE: UNCLEAR."""


def image_part(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((896, 896), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        },
    }


def text_part(label):
    return {"type": "text", "text": label}


def code(meta):
    return (
        meta.get("canonical_class_code")
        or meta.get("retrieval_identity", "").removeprefix("canonical:")
        or meta.get("code")
    )


def first_visual(row):
    for tool in row.get("tool_trace", []):
        fn = tool["call"]["function"]
        if fn["name"] != "agrinet_rag_search":
            continue
        args = (
            json.loads(fn["arguments"])
            if isinstance(fn["arguments"], str)
            else fn["arguments"]
        )
        if args.get("retrieval_type") in {"visual", "image", "image-to-class"}:
            return tool["response"].get("evidence", [])
    return []


def reference(row, candidate, entries, public_entries, image_root):
    seen = []
    extra = []
    for ref in row.get("reference_records", []):
        entry = entries.get(ref["artifact_id"], {})
        if code(entry) == candidate:
            seen.append((ref["path"], ref["sha256"], True))
    entry = public_entries.get(candidate, {})
    for p in entry.get("local_reference_images", []):
        extra.append((p, None, False))
    for p, expected, shown in seen + extra:
        path = (image_root / Path(p).name).resolve()
        if not path.is_relative_to(image_root) or not path.is_file():
            continue
        digest = sha(path)
        if expected and digest != expected:
            raise ValueError("Public reference content changed")
        if digest != row["image_sha256"]:
            return dict(
                code=candidate,
                name=entry.get("english_name") or candidate,
                path=str(path),
                sha256=digest,
                shown=shown,
            )


def prepare(row, card, entries, public_entries, image_root):
    evidence = first_visual(row)
    v = [code(r["metadata"]) for r in evidence[:3]]
    classifier = card["response"]["top3"][0]["code"]
    h = row["image_sha256"]
    conflict = bool(v and v[0] and classifier != v[0])
    item = dict(
        image_sha256=h,
        id=row["id"],
        image_path=row["image_path"],
        classifier=classifier,
        visual=v,
        conflict=conflict,
    )
    if not conflict:
        return item
    refs = [
        reference(row, k, entries, public_entries, image_root)
        for k in (classifier, v[0])
    ]
    if not all(refs) or refs[0]["sha256"] == refs[1]["sha256"]:
        return dict(item, skip="missing independent reference")
    random.Random(int(h, 16) ^ 42).shuffle(refs)
    return dict(item, options=refs, strict=all(ref["shown"] for ref in refs))


def request(api, model, query, refs):
    content = [text_part(prompt), text_part("Query photo"), query]
    for letter, (r, photo) in zip("AB", refs):
        content.extend(
            [text_part(f"Candidate {letter}: {r['name']}. Reference photo:"), photo]
        )
    payload = dict(
        model=model,
        messages=[dict(role="user", content=content)],
        temperature=0,
        max_tokens=320,
        seed=42,
    )
    for attempt in range(3):
        try:
            res = requests.post(api + "/chat/completions", json=payload, timeout=150)
            res.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    choice = res.json()["choices"][0]
    return parse_vote(choice, [r["code"] for r, _ in refs])


def parse_vote(choice, order):
    raw = choice["message"].get("content") or ""
    final = raw.rsplit("</think>", 1)[-1].strip()
    match = re.fullmatch(
        r"\s*EVIDENCE:\s*(.+?)\s+CHOICE:\s*(A|B|UNCLEAR)[.\s]*", final, re.I | re.S
    )
    letter = (
        match.group(2).upper() if match and choice["finish_reason"] == "stop" else None
    )
    pick = order["AB".index(letter)] if letter in ("A", "B") else None
    return dict(
        order=order,
        raw=raw,
        finish_reason=choice["finish_reason"],
        parsed=letter,
        code=pick,
    )


def review(job, api, model):
    if not job.get("options"):
        return job
    query = image_part(job["image_path"])
    refs = [(ref, image_part(ref["path"])) for ref in job["options"]]
    votes = [
        request(api, model, query, order) for order in [refs, list(reversed(refs))]
    ]
    agreed = votes[0]["code"] if votes[0]["code"] == votes[1]["code"] else None
    return dict(job, votes=votes, agreed=agreed)
