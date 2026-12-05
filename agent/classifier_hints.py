import copy

GUIDANCE = (
    "The classifier Top3 and scores are unchanged. The linked Unknown names below are "
    "comparison candidates from a public reference graph, not classifier predictions or "
    "diagnostic evidence. Compare them with visible morphology; when relevant, look up a "
    "candidate by its exact name using the existing 1-3 RAG-search budget. Do not select a "
    "candidate merely because it is linked. No additional searches are authorized."
)


def enrich_card(card, neighbors, unknown, registry):
    result = copy.deepcopy(card)
    hints = []
    for candidate in card["top3"]:
        code = candidate["code"]
        options = [
            {"code": u, "name": registry[u]["canonical_english_name"]}
            for u in neighbors.get(code, [])
            if u in unknown
        ]
        assert len(options) <= 3
        hints.append(
            {"known_code": code, "known_name": candidate["name"], "candidates": options}
        )
    result["unknown_comparisons_by_known"] = hints
    result["comparison_guidance"] = GUIDANCE
    return result
