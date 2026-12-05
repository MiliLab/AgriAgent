"""Fuse visual and text rankings with weighted reciprocal rank fusion."""

import copy
import math

POLICY = "v14_expanded_formal20_image_text_rrf_v1"
POOL = 20
TEXT_WEIGHT = 0.3
RRF_CONSTANT = 20


def rerank(candidates, text_scores, limit=3):
    pool = copy.deepcopy(candidates[:POOL])
    valid = {
        r["entry_id"]: float(text_scores[r["entry_id"]])
        for r in pool
        if r["entry_id"] in text_scores
        and math.isfinite(float(text_scores[r["entry_id"]]))
    }
    # A partial/missing text bank cannot be compared fairly; keep visual order.
    enabled = (
        len(valid) == len(pool)
        and bool(valid)
        and max(valid.values()) - min(valid.values()) > 1e-8
    )
    order = (
        sorted(
            pool,
            key=lambda r: (
                -valid[r["entry_id"]],
                next(i for i, x in enumerate(pool) if x["entry_id"] == r["entry_id"]),
            ),
        )
        if enabled
        else pool
    )
    text_rank = {r["entry_id"]: i + 1 for i, r in enumerate(order)}
    for i, row in enumerate(pool):
        rank = i + 1
        tr = text_rank[row["entry_id"]]
        score = (
            (1 - TEXT_WEIGHT) / (RRF_CONSTANT + rank)
            + TEXT_WEIGHT / (RRF_CONSTANT + tr)
            if enabled
            else 1 / (RRF_CONSTANT + rank)
        )
        row["rerank"] = {
            "policy": POLICY,
            "pool_size": len(pool),
            "visual_rank": rank,
            "text_rank": tr if enabled else None,
            "image_image_score": row["score"],
            "image_text_score": valid.get(row["entry_id"]),
            "text_weight": TEXT_WEIGHT if enabled else 0.0,
            "rrf_constant": RRF_CONSTANT,
            "enabled": enabled,
        }
        row["score"] = score
        row["retrieval_policy"] = POLICY
    return sorted(pool, key=lambda r: (-r["score"], r["rerank"]["visual_rank"]))[:limit]
