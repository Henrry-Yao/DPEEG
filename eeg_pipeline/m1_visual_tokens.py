"""Frozen local OpenCLIP ViT-L/14 visual tokens for M1.3.

Construction requires an explicit local checkpoint path. The module never
downloads weights or stores a full token cache. Preprocessing comes from the
same OpenCLIP model configuration.
"""
from pathlib import Path
import torch


class FrozenViTL14Tokens:
    def __init__(self, checkpoint, device="cpu"):
        import open_clip

        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"local ViT-L/14 checkpoint required: {checkpoint}")
        self.device = torch.device(device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained=str(checkpoint))
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        visual = self.model.visual
        if visual.conv1.kernel_size != (14, 14) or visual.conv1.out_channels != 1024:
            raise ValueError("unexpected ViT-L/14 visual architecture")

    @torch.no_grad()
    def __call__(self, images):
        """Preprocessed CLIP pixels [B,3,224,224] -> all 257 visual tokens."""
        if images.ndim != 4 or images.shape[1:] != (3, 224, 224):
            raise ValueError("ViT-L/14 requires preprocessed [B,3,224,224] pixels")
        visual = self.model.visual
        x = visual.conv1(images.to(self.device))
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = visual.class_embedding.to(x.dtype).reshape(1, 1, -1).expand(len(x), -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = visual.ln_pre(visual.patch_dropout(x + visual.positional_embedding.to(x.dtype)))
        x = visual.transformer(x)
        x = visual.ln_post(x)
        if x.shape[1:] != (257, 1024) or visual.proj is None:
            raise ValueError("unexpected ViT-L/14 token shape")
        # Apply the visual model's learned 1024 -> 768 CLIP projection to every
        # token. This makes the token representation explicit and reproducible.
        projected = x @ visual.proj
        if projected.shape[1:] != (257, 768):
            raise ValueError("unexpected projected token shape")
        return projected.float()
