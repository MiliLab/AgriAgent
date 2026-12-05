import hashlib
from pathlib import Path

from .transport import transport_image

SAMPLER_GUIDANCE = """Before calling any tool, describe visible host/organ, lesions or insect morphology and what cannot be assessed. Do not diagnose yet. After tools, explicitly explain any revised observation. Use name search for ONE canonical class name only, semantic for a specific unresolved distinction, and visual for similar examples. Each extra search must resolve a new evidence gap. Briefly screen the deduplicated union, then compare the genuinely closest alternatives using visible support, conflicts and unknowns. Compare all four options when supplied. Rank is not a visible trait. Absence and not-visible are different. Reference images are visible ONLY when attached with a REF identifier; paths are not images. Cite supplied artifact IDs or REF IDs when relying on evidence. Reference examples do not prove species identity. Retrieved text can be generic or incomplete: do not invent diagnostic distinctions. If decisive distinctions remain unobservable, use INSUFFICIENT_EVIDENCE."""


def reference_attachments(response, image_root, seen, query_sha, query_path=None):
    """One image per hit, <=6 distinct images overall; retain exact attachments."""
    root = Path(image_root).resolve()
    parts = []
    records = []
    import numpy as np
    from PIL import Image
    from scipy.fft import dctn

    def phash(im):
        values = dctn(
            np.asarray(im.convert("L").resize((32, 32)), dtype=float), norm="ortho"
        )[:8, :8]
        return values > np.median(values.flatten()[1:])

    query_hash = phash(Image.open(query_path)) if query_path else None
    for hit in response.get("evidence", []):
        metadata = hit["metadata"]
        paths = metadata.get("local_reference_images") or []
        preferred = metadata.get("matched_image")
        if preferred:
            paths = [preferred] + list(paths)
        for original in paths:
            path = root / Path(original).name
            if not path.is_file():
                continue
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha == query_sha:
                continue
            if query_hash is not None:
                with Image.open(path) as im:
                    if np.count_nonzero(query_hash != phash(im)) <= 6:
                        continue
            if sha in seen:
                parts.append(
                    {
                        "type": "text",
                        "text": f"{hit['artifact_id']}: reference already supplied as {seen[sha]}",
                    }
                )
                break
            if len(seen) >= 6:
                break
            ref = "REF" + str(len(seen) + 1)
            seen[sha] = ref
            image, _ = transport_image(path, max_side=512)
            parts.extend(
                [
                    {
                        "type": "text",
                        "text": f"{ref} | {hit['artifact_id']} | {metadata['english_name']}",
                    },
                    image,
                ]
            )
            records.append(
                {
                    "reference_id": ref,
                    "artifact_id": hit["artifact_id"],
                    "path": str(path),
                    "sha256": sha,
                }
            )
            break
    return ({"role": "user", "content": parts} if parts else None), records


def diagnostic_evidence(response):
    """Extract source sentences, never manufacture class distinctions."""
    import copy
    import re

    result = copy.deepcopy(response)
    for item in result.get("evidence", []):
        meta = item["metadata"]
        original = meta.get("public_description", "")
        sentences = re.split(r"(?<=[.!?。]) +", original.replace(chr(10), " "))
        terms = re.compile(
            r"lesion|symptom|spot|wilt|wing|antenna|foreleg|hindleg|larva|adult|leaf|leaves|fruit|host|stem|病斑|症状|叶|成虫|幼虫",
            re.I,
        )
        selected = [
            s.strip() for s in sentences if terms.search(s) and len(s.strip()) >= 20
        ][:8]
        meta["diagnostic_evidence"] = {
            "artifact_id": item["artifact_id"],
            "extractive_quotes": selected,
            "limitations": "Source excerpts; not an independently validated differential diagnosis. Missing traits remain unknown.",
        }
        # Keep original description: exact evidence and context remain available.
    return result


def verified_repair(evidence):
    metadata = evidence.get("metadata") or {}
    return (
        evidence.get("artifact_id") == "Disease_pest_dataset_seg_wiki::N04056"
        and metadata.get("identity_version") == "source-scoped-wiki/v1"
        and metadata.get("source_code") == "N04056"
        and metadata.get("canonical_class_code") == "N04063"
        and metadata.get("code") == "N04063"
        and metadata.get("english_name") == "grape black rot"
        and hashlib.sha256(
            str(metadata.get("public_description", "")).encode()
        ).hexdigest()
        == "470defa046dcc1bc42834190a86e1ffe1d805f0d082a5d7cf6a79b73a0026911"
    )


QUARANTINED_ARTIFACTS = {
    "Disease_pest_dataset_seg_wiki::N04056": "Canonical fig-rust label conflicts with grape-black-rot source text and image lineage",
}


def partition_evidence(response):
    retained, excluded = [], []
    for evidence in response.get("evidence", []):
        artifact = evidence.get("artifact_id")
        if artifact in QUARANTINED_ARTIFACTS and not verified_repair(evidence):
            excluded.append(
                {"artifact_id": artifact, "reason": QUARANTINED_ARTIFACTS[artifact]}
            )
        else:
            retained.append(evidence)
    return {**response, "evidence": retained}, excluded
