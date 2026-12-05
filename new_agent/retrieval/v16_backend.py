"""Task-local Top20 formal-class retrieval with fixed cross-modal reranking."""

from .v11_backend import V11Backend
from .v9_rules import small_subject, deduplicate, CROP_WEIGHT
from .v14_rules import rerank, POLICY, POOL


class V16Backend(V11Backend):
    def health(self):
        result = super().health()
        result.update(
            reference_version="v16", retrieval_policy=POLICY, rerank_pool=POOL
        )
        return result

    def rank_views(self, features, boxes, image_sha, limit=20):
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
        return {
            "v11": candidates[:limit],
            "formal_visual": formal[:limit],
            "reranked": rerank(formal, text_scores, limit),
            "crop_triggered": len(boxes) > 1,
            "views": len(boxes),
        }

    def visual_arms(self, path, context, limit=20):
        features, boxes, image_sha = self.query_vectors(path, small_subject(context))
        return self.rank_views(features, boxes, image_sha, limit)

    def search(self, request):
        if request.retrieval_type in {"visual", "image", "image-to-class"}:
            return self.visual_arms(
                request.query_image, request.query_text, request.top_k
            )["reranked"]
        return super().search(request)
