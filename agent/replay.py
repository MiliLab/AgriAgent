"""Check the packaged decision rule against the original archived Test1019 run."""

import argparse
import csv
import json
from pathlib import Path

from .decision import decide
from .files import config, indexed, rows
from .review import code, first_visual, parse_vote, prepare
from .score import score


def replay(run, image_root=None):
    test = run / "test"
    aliases = config("answer_aliases.json")
    entries = config("knowledge_scope.json")
    public_entries = {
        r["canonical_class_code"]: r
        for r in entries.values()
        if r["source_dataset"] == "agri_disease_pest_wiki"
    }
    with (run / "evaluation/paired.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        paired = indexed(csv.DictReader(stream), "image_sha256")
    traces = indexed(
        (
            r
            for path in sorted((test / "baseline").glob("shard*/predictions.jsonl"))
            for r in rows(path)
        ),
        "image_sha256",
    )
    cards = indexed(rows(test / "cards.jsonl"), "image_sha256")
    reviews = indexed(rows(test / "review/responses.jsonl"), "image_sha256")
    if len(paired) != 1019 or any(
        table.keys() != paired.keys() for table in (cards, traces, reviews)
    ):
        raise ValueError("Incomplete or mismatched historical run")
    predictions, truths = {}, {}
    conflicts = 0
    for digest, row in paired.items():
        trace, review = traces[digest], reviews[digest]
        visual = [code(r["metadata"]) for r in first_visual(trace)[:3]]
        first = cards[digest]["response"]["top3"][0]["code"]
        conflict = bool(visual and visual[0] and first != visual[0])
        if (
            review["visual"] != visual
            or review["classifier"] != first
            or conflict != review["conflict"]
        ):
            raise ValueError(f"Conflict gate mismatch for {digest}")
        conflicts += conflict
        if image_root is not None:
            job = prepare(
                trace, cards[digest], entries, public_entries, image_root.resolve()
            )

            def options(item):
                return [
                    (r["code"], r["name"], r["sha256"], r["shown"])
                    for r in item.get("options", [])
                ]

            if options(job) != options(review) or job.get("skip") != review.get("skip"):
                raise ValueError(f"Reference selection mismatch for {digest}")
        votes = []
        order = [r["code"] for r in review.get("options", [])]
        archived = review.get("votes", [])
        if (order and len(archived) != 2) or (not order and archived):
            raise ValueError(f"Unexpected review count for {digest}")
        for raw, expected_order in zip(archived, [order, order[::-1]]):
            parsed = parse_vote(
                {
                    "message": {"content": raw["raw"]},
                    "finish_reason": raw["finish_reason"],
                },
                expected_order,
            )
            if parsed != raw:
                raise ValueError(f"Review order or vote mismatch for {digest}")
            votes.append(parsed)
        result = decide(trace, {**review, "votes": votes}, aliases)
        for field, source in (
            ("step1_code", "restricted_agent"),
            ("final_code", "restricted_review"),
        ):
            if (result[field] or "") != row[source]:
                raise ValueError(f"Different {field} for {digest}")
        predictions[digest] = result
        truths[digest] = {"true_code": row["truth"]}
    return {"conflicts": conflicts, **score(predictions, truths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-run", required=True, type=Path)
    parser.add_argument(
        "--image-root",
        type=Path,
        help="Also verify both reference hashes and display order",
    )
    args = parser.parse_args()
    print(json.dumps(replay(args.archive_run, args.image_root), indent=2))


if __name__ == "__main__":
    main()
