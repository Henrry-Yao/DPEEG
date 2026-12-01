"""M1.5 inference composition. No target EEG argument exists on this path."""
from pathlib import Path
import torch
from PIL import Image
from models.m1_residual_diffusion import ddim_sample


class M1ImageToEEG:
    def __init__(self, visual_encoder, mapper, vae, diffusion=None,
                 schedule=None, residual_mean=None, residual_std=None,
                 clip_x0=3.):
        self.visual_encoder = visual_encoder
        self.mapper = mapper.eval()
        self.vae = vae.eval()
        self.diffusion = diffusion.eval() if diffusion is not None else None
        self.schedule = schedule
        self.residual_mean = residual_mean
        self.residual_std = residual_std
        self.clip_x0 = clip_x0
        for module in (self.vae, self.diffusion):
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
        if (diffusion is None) != (schedule is None):
            raise ValueError("diffusion and schedule must both be present")
        if diffusion is not None and (residual_mean is None or residual_std is None):
            raise ValueError("trained residual normalization is required")

    @torch.no_grad()
    def generate_from_tokens(self, visual_tokens, seed=0, sample_steps=50):
        """Visual tokens -> full EEG [B,1,63,250]. No ground-truth EEG input."""
        device = next(self.mapper.parameters()).device
        tokens = torch.as_tensor(visual_tokens, dtype=torch.float32, device=device)
        image_mu = self.mapper(tokens)
        if self.diffusion is None:
            latent = image_mu
        else:
            generator = torch.Generator(device=device).manual_seed(int(seed))
            residual = ddim_sample(self.diffusion, self.schedule.to(device), tokens,
                                   image_mu, sample_steps, generator,
                                   clip_x0=self.clip_x0)
            mean = torch.as_tensor(self.residual_mean, device=device).float()
            std = torch.as_tensor(self.residual_std, device=device).float()
            if mean.shape != (1, 4, 16, 63) or std.shape != mean.shape or (std <= 0).any():
                raise ValueError("invalid Train-only residual normalization")
            latent = image_mu + residual * std + mean
        output = self.vae.decode(latent)
        if output.shape != (len(tokens), 1, 63, 250) or not torch.isfinite(output).all():
            raise ValueError("invalid generated EEG")
        return output

    @torch.no_grad()
    def visual_tokens_from_paths(self, image_paths, image_root):
        """Extract frozen tokens once for repeated draws of the same images."""
        if self.visual_encoder is None:
            raise ValueError("frozen visual encoder is required for raw images")
        root = Path(image_root).resolve()
        tensors = []
        for item in image_paths:
            path = (root / item).resolve()
            path.relative_to(root)
            with Image.open(path) as file:
                tensors.append(self.visual_encoder.preprocess(file.convert("RGB")))
        pixels = torch.stack(tensors)
        return self.visual_encoder(pixels)

    @torch.no_grad()
    def generate_from_paths(self, image_paths, image_root, seed=0, sample_steps=50):
        """Existing image files -> EEG; path traversal is rejected."""
        tokens = self.visual_tokens_from_paths(image_paths, image_root)
        return self.generate_from_tokens(tokens, seed, sample_steps)
