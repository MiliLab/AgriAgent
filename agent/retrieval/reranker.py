"""Score AgriKB candidates with the paired Qwen model and return its top three."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..vendor.qwen3_vl_reranker import Qwen3VLReranker
from .gpu import fast_patch, image


def public_evidence(ranked, top_k):
    result = copy.deepcopy(ranked[:top_k])
    for row in result:
        row["metadata"] = {
            k: v for k, v in row["metadata"].items() if not k.startswith("ablation_")
        }
    return result


class PairReranker:
    def __init__(self, model_path, cache):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.reranker = Qwen3VLReranker(
            str(model_path),
            max_length=4096,
            max_pixels=448 * 448,
            min_pixels=4096,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        fast_patch(self.reranker.model)
        self.instruction = (
            "Retrieve reference images and descriptions of the same agricultural disease or pest as the query image. "
            "Match visible diagnostic lesions, symptoms, or insect morphology; matching only the crop, background, or color is insufficient."
        )

    def rerank(self, h, path, pool):
        pending = []
        cached = {}
        for i, row in enumerate(pool):
            metadata = row["metadata"]
            reference = metadata.get("matched_image")
            if not reference:
                images = metadata.get("local_reference_images") or []
                if not images:
                    raise ValueError(
                        "Retrieved candidate has no public reference image"
                    )
                reference = images[0]
            if not Path(reference).is_file():
                raise FileNotFoundError(reference)
            description = metadata.get("description") or {}
            description = (
                " ".join(str(v) for v in description.values())
                if isinstance(description, dict)
                else str(description)
            )
            text = (
                str(metadata.get("english_name", ""))
                + ". "
                + str(metadata.get("embedding_summary") or description)[:420]
            )
            binding = dict(
                query_sha256=h,
                reference_path=reference,
                text=text,
                instruction=self.instruction,
            )
            key = hashlib.sha256(
                json.dumps(binding, sort_keys=True).encode()
            ).hexdigest()
            dest = self.cache / (key + ".json")
            if dest.exists():
                cached[i] = json.loads(dest.read_text())["score"]
            else:
                pending.append((i, reference, text, dest, binding))
        size = 4
        for offset in range(0, len(pending), size):
            batch = pending[offset : offset + size]
            pairs = [
                self.reranker.format_mm_instruction(
                    None,
                    image(path),
                    None,
                    text,
                    image(ref),
                    None,
                    instruction=self.instruction,
                )
                for _, ref, text, _, _ in batch
            ]
            inputs = self.reranker.tokenize(pairs).to(self.reranker.model.device)
            with torch.inference_mode():
                scores = self.reranker.compute_scores(inputs)
            if len(scores) != len(batch) or not np.isfinite(scores).all():
                raise ValueError("Invalid reranker scores")
            for (i, ref, text, dest, binding), value in zip(batch, scores):
                cached[i] = float(value)
                temporary = dest.with_suffix(".tmp")
                temporary.write_text(json.dumps(dict(**binding, score=float(value))))
                temporary.replace(dest)
        ranked = []
        for i, row in enumerate(pool):
            result = copy.deepcopy(row)
            result["metadata"]["ablation_pre_rerank_score"] = result["score"]
            result["metadata"]["ablation_reranker"] = "Qwen3-VL-Reranker-2B"
            result["metadata"]["ablation_qwen_relevance_score"] = cached[i]
            result["score"] = cached[i]
            ranked.append(result)
        ranked = sorted(
            ranked, key=lambda r: (-r["score"], r["metadata"]["retrieval_identity"])
        )
        # Preserve the original tool's rank-score scale for the unchanged Agent.
        # The Qwen yes/no relevance is retained in the trace, never called a diagnosis probability.
        for rank, row in enumerate(ranked, 1):
            row["score"] = 1 / (20 + rank)
        return ranked
