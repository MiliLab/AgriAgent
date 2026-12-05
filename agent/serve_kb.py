"""Serve the 211-class AgriKB snapshot over local HTTP."""

import argparse
import shutil
import tempfile
import threading
from pathlib import Path

from .files import config, sha256


def create_backend(kb, model, cache, database):
    from .retrieval.knowledge_base import AgriKBBackend

    class ScopedBackend(AgriKBBackend):
        def search(self, request):
            if request.retrieval_type not in {
                "visual",
                "image",
                "image-to-class",
                "name",
                "semantic",
            }:
                raise ValueError("Unsupported retrieval mode")
            with self.search_lock:
                hits = super().search(request)
            if any(hit["entry_id"] not in self.rows for hit in hits):
                raise ValueError("Result outside the 211-class knowledge bank")
            return hits

        def health(self):
            return {
                **super().health(),
                "classes": len(self.registered),
                "entries": len(self.rows),
                "references": len(self.images),
            }

    scope = config("knowledge_scope.json")
    names = config("class_names.json")
    backend = ScopedBackend(kb, cache, model, database)
    backend.search_lock = threading.Lock()
    backend.registered = set(names)
    selected = [i for i, key in enumerate(backend.class_keys) if key in scope]
    backend.class_keys = [backend.class_keys[i] for i in selected]
    backend.text_bank = backend.text_bank[selected]
    backend.rows = {
        key: dict(
            backend.rows[key],
            similar_english_classes=scope[key]["similar_english_classes"],
            similar_chinese_classes=scope[key]["similar_chinese_classes"],
        )
        for key in backend.class_keys
    }
    selected = [i for i, item in enumerate(backend.images) if item["entry_id"] in scope]
    backend.images = [backend.images[i] for i in selected]
    backend.image_bank = backend.image_bank[selected]
    backend.graph = scope
    if (
        set(scope) != set(backend.rows)
        or len(scope) != 244
        or len(backend.images) != 525
        or {r["canonical_class_code"] for r in backend.rows.values()} != set(names)
        or len(names) != 211
    ):
        raise ValueError("Wrong v16 knowledge snapshot")
    for item in backend.images:
        path = kb / "images" / Path(item["local_reference_image"]).name
        if not path.is_file():
            raise FileNotFoundError(path)
    return backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", required=True, type=Path)
    parser.add_argument("--siglip", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    import torch
    import uvicorn

    from .retrieval.cache import prepare_milvus_cache
    from .retrieval.results import RetrievalService
    from .retrieval.service import create_app

    kb = args.kb.resolve()
    if (
        sha256(kb / "index.db")
        != "9da16ce44e5c3dfb36d56dd4931e4358787a689da6a3ce6e2bc85c19ca85b9b4"
    ):
        raise ValueError("Expected the original v16 index.db snapshot")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    prepare_milvus_cache()
    args.cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.cache) as temp:
        database = Path(temp) / "index.db"
        shutil.copyfile(kb / "index.db", database)
        backend = create_backend(kb, args.siglip, args.cache / "query", database)
        try:
            uvicorn.run(
                create_app(lambda: RetrievalService(backend)),
                host="127.0.0.1",
                port=args.port,
            )
        finally:
            backend.client.close()


if __name__ == "__main__":
    main()
