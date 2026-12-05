import types

import torch
from PIL import Image, ImageOps


def fast_patch(model):
    visual = getattr(model, "visual", None) or getattr(
        getattr(model, "model", None), "visual", None
    )
    if visual is None:
        return
    patch = visual.patch_embed

    def forward(self, x):
        return torch.nn.functional.linear(
            x.reshape(-1, self.proj.weight[0].numel()).to(self.proj.weight.dtype),
            self.proj.weight.flatten(1),
            self.proj.bias,
        )

    patch.forward = types.MethodType(forward, patch)


def image(path, side=448):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((side, side), Image.Resampling.LANCZOS)
        return im.copy()
