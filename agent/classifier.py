"""Prepare query images and ViT-L/16 classifier cards for the first Agent turn."""

import argparse
from pathlib import Path

from .classifier_hints import enrich_card
from .files import config, sha256, write_rows

QUESTION = "Identify the agricultural disease or pest shown in this image."


def prepare(images, checkpoint, out, device):
    import timm
    import torch
    from PIL import Image
    from torchvision import transforms

    images = images.resolve()
    formats = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    paths = (
        [images]
        if images.is_file()
        else sorted(
            p for p in images.rglob("*") if p.is_file() and p.suffix.lower() in formats
        )
    )
    if not paths:
        raise ValueError(f"No query images in {images}")
    labels = config("classifier_labels.json")
    names = config("class_names.json")
    known = {item["canonical_class_code"] for item in labels}
    unknown = set(names) - known
    registry = {k: {"canonical_english_name": v} for k, v in names.items()}
    neighbors = config("classifier_neighbors.json")
    torch.set_num_threads(8)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = timm.create_model(
        payload["arch"], pretrained=False, num_classes=len(labels)
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    del payload
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    public, cards, seen = [], [], set()
    with torch.inference_mode():
        for path in paths:
            digest = sha256(path)
            if digest in seen:
                raise ValueError(f"Duplicate image content: {path}")
            seen.add(digest)
            image_id = "image-" + digest[:24]
            with Image.open(path) as image:
                batch = transform(image.convert("RGB")).unsqueeze(0).to(device)
            scores, indices = model(batch).softmax(-1)[0].cpu().topk(3)
            response = enrich_card(
                {
                    "top3": [
                        {
                            "code": labels[int(i)]["canonical_class_code"],
                            "name": labels[int(i)]["english_name"],
                            "score": float(v),
                        }
                        for i, v in zip(indices, scores)
                    ]
                },
                neighbors,
                unknown,
                registry,
            )
            response["unknown_comparisons_by_known"] = [
                group
                for group in response["unknown_comparisons_by_known"]
                if group["candidates"]
            ]
            sample = {"id": image_id, "image_sha256": digest}
            public.append(
                {
                    **sample,
                    "image_path": str(path),
                    "question": QUESTION,
                    "language": "en",
                }
            )
            cards.append({**sample, "response": response})
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "public.jsonl", public)
    write_rows(out / "classifier_cards.jsonl", cards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    prepare(args.images, args.checkpoint, args.out, args.device)


if __name__ == "__main__":
    main()
