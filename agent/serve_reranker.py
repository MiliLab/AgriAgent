"""Serve Qwen visual reranking and forward text-only requests to AgriKB."""

import argparse
from pathlib import Path
from threading import Lock

from .files import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--kb-url", default="http://127.0.0.1:18080")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18081)
    args = parser.parse_args()
    import requests
    import torch
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    from .retrieval.reranker import PairReranker, public_evidence

    class SearchBody(BaseModel):
        image_path: str | None = None
        top_k: int = 3
        retrieval_type: str = "visual"
        text: str = ""

    torch.set_num_threads(4)
    # The cache belongs to exactly one pinned model and reference snapshot.
    ranker = PairReranker(args.model.resolve(), args.cache)
    base = args.kb_url.rstrip("/")
    lock = Lock()
    app = FastAPI()

    @app.get("/health")
    def health():
        response = requests.get(base + "/health", timeout=30)
        response.raise_for_status()
        return response.json()

    @app.post("/search")
    def search(body: SearchBody):
        payload = body.model_dump()
        if payload["top_k"] != 3:
            raise HTTPException(422, "The Agent requests three results")
        visual = body.retrieval_type in {"image", "visual", "image-to-class"}
        if visual:
            if not body.image_path:
                raise HTTPException(422, "Missing query image")
            payload["top_k"] = 20
        with lock:
            response = requests.post(base + "/search", json=payload, timeout=180)
            response.raise_for_status()
            evidence = response.json()["evidence"]
            if visual:
                ranked = ranker.rerank(
                    sha256(body.image_path), body.image_path, evidence
                )
                evidence = public_evidence(ranked, 3)
        return {"evidence": evidence}

    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
