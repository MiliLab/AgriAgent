"""Run observation, classifier/RAG dialogue and two-order conflict review."""

import argparse
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .classifier import QUESTION
from .contract import rag_request
from .decision import decide
from .dialogue import FINALIZE, evaluate
from .evidence import diagnostic_evidence, partition_evidence
from .files import config, indexed, rows, sha256, write_row
from .retrieval.search_rules import prepare_request
from .review import prepare, review


def generation_payload(model, messages):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 16384,
        "chat_template_kwargs": {"enable_thinking": False},
        "stop": ["</tool_call>"],
        "include_stop_str_in_output": True,
    }
    if any(
        FINALIZE in str(m.get("content", "")) for m in messages if m["role"] == "user"
    ):
        payload.pop("stop")
        payload["structured_outputs"] = {
            "regex": r"<think>[^<>]+</think>\s*<answer>[^<>]+</answer>"
        }
    return payload


def process(
    row, card, tokenizer, tokenizer_lock, args, entries, public_entries, aliases, api
):
    path = Path(row["image_path"])
    if (
        sha256(path) != row["image_sha256"]
        or card["image_sha256"] != row["image_sha256"]
    ):
        raise ValueError(f"Image/classifier hash mismatch: {row['id']}")
    row = {**row, "image_path": str(path.resolve()), "question": QUESTION}
    observation = ""
    turns = 0
    api = api.rstrip("/")
    with requests.Session() as session:
        session.trust_env = False

        def generate(messages):
            nonlocal observation, turns
            response = session.post(
                api + "/chat/completions",
                json=generation_payload(args.model, messages),
                timeout=600,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"].get("content") or ""
            if (
                turns == 0
                and len(content.strip()) >= 40
                and "<tool_call" not in content
                and "<answer>" not in content
            ):
                observation = content
            turns += 1
            return content

        def retrieve(arguments):
            with tokenizer_lock:
                effective, _ = prepare_request(arguments, observation, tokenizer)
            payload = rag_request(effective, row["image_path"])
            response = session.post(args.rag_url, json=payload, timeout=180)
            response.raise_for_status()
            value = response.json()
            if (
                not isinstance(value.get("evidence"), list)
                or len(value["evidence"]) > 3
            ):
                raise ValueError("Invalid retrieval response")
            retained, excluded = partition_evidence(value)
            if excluded:
                raise ValueError("Retrieved evidence failed its source check")
            return diagnostic_evidence(retained)

        try:
            result = evaluate(
                row,
                generate=generate,
                classifier=lambda: card["response"],
                retrieve=retrieve,
                image_root=args.image_root,
            )
        except Exception as exc:
            result = {
                "prediction": "",
                "protocol_error": None,
                "error": f"runtime:{type(exc).__name__}:{exc}",
            }
        if result.get("protocol_error"):
            result["error"] = "model_protocol:" + result["protocol_error"]
        trace = {**row, **result}
        job = prepare(trace, card, entries, public_entries, args.image_root)
        try:
            reviewed = review(job, api, args.model)
        except (
            requests.RequestException,
            KeyError,
            IndexError,
            ValueError,
            OSError,
        ) as exc:
            reviewed = {**job, "error": f"{type(exc).__name__}: {exc}"}
        prediction = {
            "id": row["id"],
            "image_sha256": row["image_sha256"],
            **decide(trace, reviewed, aliases),
        }
        return trace, reviewed, prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cards", type=Path, required=True)
    parser.add_argument("--siglip", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--api-base",
        action="append",
        help="Repeat for multiple identical model replicas",
    )
    parser.add_argument("--rag-url", default="http://127.0.0.1:18081/search")
    parser.add_argument("--model", default="agri-epoch6")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    from transformers import AutoProcessor

    args.image_root = args.image_root.resolve(strict=True)
    public = indexed(rows(args.manifest), "id")
    cards = indexed(rows(args.cards), "id")
    if not public or public.keys() != cards.keys():
        raise ValueError("Expected one classifier card for every query")
    for item in public.values():
        item["image_path"] = str(
            (args.manifest.resolve().parent / item["image_path"]).resolve(strict=True)
        )
    entries = config("knowledge_scope.json")
    public_entries = {
        r["canonical_class_code"]: r
        for r in entries.values()
        if r["source_dataset"] == "agri_disease_pest_wiki"
    }
    aliases = config("answer_aliases.json")
    tokenizer = AutoProcessor.from_pretrained(
        args.siglip, local_files_only=True
    ).tokenizer
    lock = threading.Lock()

    endpoints = args.api_base or ["http://127.0.0.1:18082/v1"]

    def one(indexed_item):
        i, item = indexed_item
        return process(
            item,
            cards[item["id"]],
            tokenizer,
            lock,
            args,
            entries,
            public_entries,
            aliases,
            endpoints[i % len(endpoints)],
        )

    args.out.mkdir(parents=True, exist_ok=False)
    with (
        (args.out / "step1.jsonl").open("x", encoding="utf-8") as first,
        (args.out / "reviews.jsonl").open("x", encoding="utf-8") as second,
        (args.out / "predictions.jsonl").open("x", encoding="utf-8") as final,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        for trace, reviewed, prediction in pool.map(one, enumerate(public.values())):
            write_row(first, trace)
            write_row(second, reviewed)
            write_row(final, prediction)


if __name__ == "__main__":
    main()
