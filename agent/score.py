"""Score canonical class codes, with exact one-to-one matching by image SHA-256."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .files import config, indexed, rows


def score(predictions, truth):
    names = config("class_names.json")
    known = {item["canonical_class_code"] for item in config("classifier_labels.json")}
    if not truth or predictions.keys() != truth.keys():
        raise ValueError(
            "Truth and predictions must cover exactly the same image hashes"
        )
    counts, hits = Counter(), Counter()
    step1 = changed = fixed = broken = 0
    for digest, item in truth.items():
        code = item["true_code"]
        if code not in names:
            raise ValueError(f"Unknown truth code: {code}")
        pred = predictions[digest]
        initial, final = pred["step1_code"], pred["final_code"]
        first_ok, final_ok = initial == code, final == code
        step1 += first_ok
        changed += initial != final
        fixed += final_ok and not first_ok
        broken += first_ok and not final_ok
        domain = {"N04": "disease", "N05": "pest"}[code[:3]]
        group = "known" if code in known else "unknown"
        for key in (code, "overall", domain, group, domain + "_" + group):
            counts[key] += 1
            hits[key] += final_ok
    n = len(truth)
    observed = [key for key in names if counts[key]]
    groups = {
        key: {
            "correct": hits[key],
            "total": counts[key],
            "accuracy_pct": round(100 * hits[key] / counts[key], 2),
        }
        for key in counts
        if key not in names
    }
    return {
        "step1": {
            "correct": step1,
            "total": n,
            "accuracy_pct": round(100 * step1 / n, 2),
        },
        "step2": groups,
        "macro_accuracy_pct": round(
            100 * sum(hits[c] / counts[c] for c in observed) / len(observed), 2
        ),
        "classes": len(observed),
        "changed": changed,
        "corrected": fixed,
        "made_incorrect": broken,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--truth", required=True, type=Path)
    args = parser.parse_args()
    metrics = score(
        indexed(rows(args.predictions), "image_sha256"),
        indexed(rows(args.truth), "image_sha256"),
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
