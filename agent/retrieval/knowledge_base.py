"""Search the AgriKB reference snapshot with image and text embeddings."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .milvus import MilvusSiglipBackend
from .rank_fusion import POLICY as FUSION_POLICY
from .rank_fusion import POOL, rerank
from .search_rules import (
    CROP_WEIGHT,
    canonical_key,
    compact_query,
    crop_boxes,
    deduplicate,
    safe_query,
    small_subject,
)
from .search_rules import (
    POLICY as SEARCH_POLICY,
)


class AgriKBBackend(MilvusSiglipBackend):
    def __init__(self, inputs, cache, model_path, db_path):
        self.inputs = Path(inputs)
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.manifest = json.loads((self.inputs / "manifest.json").read_text())
        for name, key in [
            ("index.db", "database_sha256"),
            ("catalog.json", "catalog_sha256"),
            ("neighbors.jsonl", "neighbors_sha256"),
        ]:
            assert (
                hashlib.sha256((self.inputs / name).read_bytes()).hexdigest()
                == self.manifest[key]
            ), name
        graph = [
            json.loads(s)
            for s in (self.inputs / "neighbors.jsonl").read_text().splitlines()
        ]
        self.graph = {r["entry_id"]: r for r in graph}
        assert len(self.graph) == self.manifest["reference_entries"]
        self.registered = {
            r["canonical_code"]
            for r in map(
                json.loads,
                (self.inputs / "canonical_label_registry.jsonl")
                .read_text()
                .splitlines(),
            )
        }
        super().__init__(
            db_path,
            model_path,
            device="cpu",
            class_collection="wiki_field_extension_v1_classes",
            image_collection="wiki_field_extension_v1_images",
        )
        stored = self.client.query(
            collection_name=self.class_collection,
            filter="",
            output_fields=["*"],
            limit=1000,
        )
        self.class_keys = sorted(r["entry_id"] for r in stored)
        lookup = {r["entry_id"]: r for r in stored}
        self.text_bank = np.asarray(
            [lookup[k]["text_vector"] for k in self.class_keys], dtype=np.float32
        )
        self.rows = {
            k: self._plain_row(
                {f: lookup[k][f] for f in self._class_output_fields if f in lookup[k]}
            )
            for k in self.class_keys
        }
        self.images = sorted(
            self.client.query(
                collection_name=self.image_collection,
                filter="",
                output_fields=["*"],
                limit=2000,
            ),
            key=lambda r: r["image_id"],
        )
        self.image_bank = np.asarray(
            [r["image_vector"] for r in self.images], dtype=np.float32
        )
        assert (
            len(self.rows) == self.manifest["reference_entries"]
            and len(self.images) == self.manifest["reference_images_count"]
        )
        model = self.model_path
        self.encoder_binding = {
            f: hashlib.sha256((model / f).read_bytes()).hexdigest()
            for f in ["config.json", "preprocessor_config.json"]
        }
        self.encoder_binding["backend_code"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
        self.encoder_binding["rules_code"] = hashlib.sha256(
            Path(__file__).with_name("search_rules.py").read_bytes()
        ).hexdigest()

    def _plain_row(self, row):
        result = super()._plain_row(row)
        g = self.graph.get(result.get("entry_id"))
        if g:
            for f in ["similar_english_classes", "similar_chinese_classes"]:
                result[f] = list(g[f])
        if result.get("local_reference_images"):
            result["local_reference_images"] = [
                str(self.inputs / "images" / Path(p).name)
                for p in result["local_reference_images"]
            ]
        return result

    def health(self):
        result = super().health()
        result.update(
            retrieval_policy=FUSION_POLICY,
            rerank_pool=POOL,
            database_sha256=self.manifest["database_sha256"],
            neighbors_sha256=self.manifest["neighbors_sha256"],
            neighbor_classes=len(self.graph),
            reference_version="v16",
        )
        return result

    def _name_hits(self, query, top_k):
        if not hasattr(self, "rows"):
            return super()._name_hits(query, top_k)
        normalized = self._normalize_name(query)
        if not normalized:
            raise ValueError("query_text is required for name retrieval")
        grouped = {}
        for row in self.rows.values():
            names = [
                row.get("english_name"),
                row.get("chinese_name"),
                *(row.get("alias_en") or []),
                *(row.get("alias_cn") or []),
            ]
            if any(self._normalize_name(str(x or "")) == normalized for x in names):
                grouped.setdefault(canonical_key(row, self.registered), []).append(row)
        hits = [
            dict(min(items, key=self._name_hit_priority), score=1.0)
            for items in grouped.values()
        ]
        return deduplicate(hits, self.registered, top_k)

    def _text_hits(self, text, limit):
        effective, meta = safe_query("", text, self.processor.tokenizer)
        if meta.get("lexical_lookup"):
            effective, meta = compact_query(
                "", text.split(":", 1)[-1], self.processor.tokenizer
            )
        vector = np.asarray(self._encode_text(effective), dtype=np.float32)
        scores = self.text_bank @ vector
        rows = [
            dict(
                self.rows[k],
                score=float(s),
                semantic_query=effective,
                semantic_query_tokens=meta["effective_tokens"],
                retrieval_policy=SEARCH_POLICY,
            )
            for k, s in zip(self.class_keys, scores)
        ]
        return deduplicate(rows, self.registered, limit)

    def query_vectors(self, path, use_crops):
        path = Path(path)
        image_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as handle:
            image = handle.convert("RGB")
            boxes = (
                crop_boxes(*image.size)
                if use_crops
                else [("full", (0, 0, *image.size))]
            )
            binding = {
                "query_sha256": image_sha,
                "boxes": boxes,
                "encoder": self.encoder_binding,
                "policy": SEARCH_POLICY,
            }
            key = hashlib.sha256(
                json.dumps(binding, sort_keys=True).encode()
            ).hexdigest()
            destination = self.cache / (key + ".npz")
            if destination.exists():
                with np.load(destination, allow_pickle=False) as loaded:
                    features = loaded["features"]
            else:
                batches = []
                for offset in range(0, len(boxes), 2):
                    views = [image.crop(box) for _, box in boxes[offset : offset + 2]]
                    inputs = self.processor(
                        text=[""] * len(views),
                        images=views,
                        padding="max_length",
                        return_tensors="pt",
                    ).to(self.device)
                    with torch.inference_mode():
                        output = self.model(**inputs)
                        vectors = torch.nn.functional.normalize(
                            output.image_embeds, dim=-1
                        )
                    batches.append(vectors.float().cpu().numpy())
                features = np.concatenate(batches)
                with tempfile.NamedTemporaryFile(
                    dir=self.cache, suffix=".npz", delete=False
                ) as tmp:
                    np.savez(tmp, features=features)
                    temporary = tmp.name
                os.replace(temporary, destination)
        assert (
            features.shape == (len(boxes), self.image_bank.shape[1])
            and np.isfinite(features).all()
        )
        assert np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4)
        return features, boxes, image_sha

    def source_hits(
        self, scores, *, full=None, cropped=None, boxes=None, image_sha=None
    ):
        best = {}
        for i, score in enumerate(scores):
            entry = self.images[i]["entry_id"]
            if entry not in best or float(score) > best[entry][0]:
                best[entry] = (float(score), i)
        result = []
        for key, (score, i) in best.items():
            row = dict(
                self.rows[key],
                score=score,
                matched_image=str(
                    self.inputs
                    / "images"
                    / Path(self.images[i]["local_reference_image"]).name
                ),
                retrieval_policy=SEARCH_POLICY,
            )
            if full is not None:
                row["component_scores"] = {
                    "full_image": float(full[i]),
                    "max_local_view": float(cropped[i])
                    if cropped is not None
                    else float(full[i]),
                    "local_weight": CROP_WEIGHT if boxes and len(boxes) > 1 else 0.0,
                }
                row["query_views"] = [
                    {"name": name, "box": list(box)} for name, box in boxes
                ]
                row["query_image_sha256"] = image_sha
            result.append(row)
        return sorted(result, key=lambda r: (-r["score"], r["entry_id"]))

    def _visual_hits(self, path, context, limit):
        features, boxes, image_sha = self.query_vectors(path, small_subject(context))
        similarities = features @ self.image_bank.T
        full = similarities[0]
        local = similarities[1:].max(axis=0) if len(boxes) > 1 else full
        fused = (
            (1 - CROP_WEIGHT) * full + CROP_WEIGHT * local if len(boxes) > 1 else full
        )
        sources = self.source_hits(
            fused, full=full, cropped=local, boxes=boxes, image_sha=image_sha
        )
        candidates = deduplicate(sources, self.registered, 1000)
        formal = [
            row
            for row in candidates
            if row["retrieval_identity"].startswith("canonical:")
        ][:POOL]
        scores = features[0] @ self.text_bank.T
        text_scores = {key: float(score) for key, score in zip(self.class_keys, scores)}
        return rerank(formal, text_scores, limit)

    def search(self, request):
        if request.retrieval_type in {"visual", "image", "image-to-class"}:
            return self._visual_hits(
                request.query_image, request.query_text, request.top_k
            )
        return deduplicate(super().search(request), self.registered, request.top_k)
