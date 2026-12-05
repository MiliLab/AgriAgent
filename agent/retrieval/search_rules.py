"""Prepare retrieval queries, collapse duplicate classes, and select image crops."""

import copy
import re

POLICY = "v9_canonical_safe_query_adaptive_windows_v2"
CROP_WEIGHT = 0.35
COMPARE_PREFIX = "Compare public agricultural candidate classes and their host, organ, and symptom distinctions:"


def canonical_key(row, registered):
    code = row.get("canonical_class_code") or row.get("code")
    return (
        "canonical:" + code if code in registered else "source:" + str(row["entry_id"])
    )


def deduplicate(rows, registered, limit):
    groups = {}
    for original in rows:
        groups.setdefault(canonical_key(original, registered), []).append(original)
    result = []
    for key, items in groups.items():
        selected = min(items, key=lambda r: (-float(r["score"]), r["entry_id"]))
        row = copy.deepcopy(selected)
        row["retrieval_identity"] = key
        row["merged_source_entries"] = sorted(
            {
                entry
                for x in items
                for entry in [x["entry_id"], *x.get("merged_source_entries", [])]
            }
        )
        result.append(row)
    return sorted(result, key=lambda r: (-float(r["score"]), r["entry_id"]))[:limit]


def compact_query(observation, query, tokenizer, budget=62):
    if query.startswith(COMPARE_PREFIX):
        return query, {"source": "explicit_name_comparison", "lexical_lookup": True}
    valid = (
        observation.strip()
        and "<tool_call" not in observation
        and "<answer>" not in observation
    )
    source = "first_visual_observation" if valid else "model_query"
    text = observation.strip() if valid else query.strip()
    visual_budget = min(budget, 44) if valid else budget
    text = re.sub(
        r"^(?:The image (?:shows|displays|features)|Find visually similar examples (?:for|of))\s+",
        "",
        text,
        flags=re.I,
    )
    clauses = []
    for clause in re.split(r"(?<=[.!?;])\s+", text):
        clause = " ".join(clause.split())
        if clause and clause.casefold() not in {x.casefold() for x in clauses}:
            clauses.append(clause)
    selected = []
    for clause in clauses:
        candidate = " ".join(selected + [clause])
        if len(tokenizer(candidate, truncation=False)["input_ids"]) <= visual_budget:
            selected.append(clause)
        elif not selected:
            words = []
            for word in clause.split():
                if (
                    len(
                        tokenizer(" ".join(words + [word]), truncation=False)[
                            "input_ids"
                        ]
                    )
                    > visual_budget
                ):
                    break
                words.append(word)
            selected.append(" ".join(words))
    result = " ".join(selected).strip()
    if valid:
        # Keep a bounded question-specific suffix, so follow-up semantic calls
        # do not all collapse to the same observation-only query.
        focus = []
        for word in query.split():
            candidate = result + " Comparison focus: " + " ".join(focus + [word])
            if len(tokenizer(candidate, truncation=False)["input_ids"]) > budget:
                break
            focus.append(word)
        if focus:
            result += " Comparison focus: " + " ".join(focus)
    if not result:
        raise ValueError("empty_visual_query")
    count = len(tokenizer(result, truncation=False)["input_ids"])
    assert count <= budget
    return result, {
        "source": source,
        "effective_tokens": count,
        "original_query_tokens": len(tokenizer(query, truncation=False)["input_ids"]),
        "budget": budget,
    }


def safe_query(observation, query, tokenizer, budget=62):
    # Observation-first replacement reduced development recall. Preserve
    # specific model comparisons whenever they fit the actual encoder window.
    if query.startswith(COMPARE_PREFIX):
        return query, {"source": "explicit_name_comparison", "lexical_lookup": True}
    count = len(tokenizer(query, truncation=False)["input_ids"])
    if count <= budget:
        return query, {
            "source": "original_short_query",
            "effective_tokens": count,
            "original_query_tokens": count,
            "budget": budget,
        }
    result, meta = compact_query("", query, tokenizer, budget)
    meta["source"] = "bounded_original_query"
    return result, meta


def small_subject(context):
    pattern = r"\b(?:tiny|small|minute|very small)\s+(?:[a-z-]+\s+){0,3}(?:insects?|aphids?|beetles?|bugs?|mites?|arthropods?)\b"
    for clause in re.split(r"[.!?;]", context.lower()):
        match = re.search(pattern, clause)
        if match:
            prefix = clause[max(0, match.start() - 35) : match.start()]
            if not re.search(
                r"\b(?:no|not|without|absence of|cannot see|cannot resolve)\b", prefix
            ):
                return True
    return False


def crop_boxes(width, height):
    w = max(1, round(width * 0.6))
    h = max(1, round(height * 0.6))
    placements = [
        ("top_left", 0, 0),
        ("top_right", width - w, 0),
        ("bottom_left", 0, height - h),
        ("bottom_right", width - w, height - h),
        ("center", (width - w) // 2, (height - h) // 2),
    ]
    result = [("full", (0, 0, width, height))]
    seen = {result[0][1]}
    for name, x, y in placements:
        box = (x, y, x + w, y + h)
        if box not in seen:
            result.append((name, box))
            seen.add(box)
    return result


def prepare_request(args, observation, tokenizer):
    result = copy.deepcopy(args)
    meta = {"policy": POLICY, "mode": args["retrieval_type"]}
    if args["retrieval_type"] == "semantic":
        result["query"], details = safe_query(observation, args["query"], tokenizer)
        meta.update(details)
    elif args["retrieval_type"] == "visual" and observation:
        result["query"] = args["query"] + "\nVisual observation: " + observation
        meta["observation_added_for_small_subject_gate"] = True
    return result, meta
