"""Apply the Test1019 two-step decision rule."""

from .normalization import extract_final_answer, normalize_surface, normalize_text


def decide(trace, review, aliases):
    answer, _ = extract_final_answer(trace.get("prediction") or "")
    initial = aliases.get(normalize_surface(normalize_text(answer)))
    final = initial
    candidates = [item["code"] for item in review.get("options", [])]
    votes = review.get("votes", [])
    if (
        len(candidates) == 2
        and len(votes) == 2
        and initial in candidates
        and not trace.get("error")
        and not trace.get("protocol_error")
    ):
        first, second = votes
        if (
            first.get("code") in candidates
            and first["code"] == second.get("code")
            and first.get("finish_reason") == second.get("finish_reason") == "stop"
        ):
            final = first["code"]
    return {"step1_code": initial, "final_code": final}
