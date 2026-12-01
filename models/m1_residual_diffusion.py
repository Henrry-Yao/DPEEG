"""M1.4 conditional residual diffusion candidate for [B,4,16,63] latents.

Only the network and mathematically matched DDPM/DDIM utilities are provided.
No training result or usable generator is implied by shape tests.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def timestep_embedding(timesteps, width):
    half = width // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(
        half, device=timesteps.device, dtype=torch.float32) / max(half - 1, 1))
    angles = timesteps.float()[:, None] * frequencies[None]
    embedding = torch.cat((angles.cos(), angles.sin()), dim=1)
    return F.pad(embedding, (0, width - embedding.shape[1]))


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.conv = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.condition = nn.Linear(width, width * 2)
        self.out = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x, condition):
        scale, shift = self.condition(condition).chunk(2, dim=-1)
        h = self.norm(x) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return x + self.out(F.silu(self.conv(F.silu(h))))


class ConditionalResidualDenoiser(nn.Module):
    def __init__(self, visual_dim=768, width=64):
        super().__init__()
        self.input = nn.Conv2d(8, width, 3, padding=1)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.visual = nn.Linear(visual_dim, width)
        self.blocks = nn.ModuleList([ResidualBlock(width, d) for d in (1, 2, 4, 8)])
        self.output = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(),
                                    nn.Conv2d(width, 4, 3, padding=1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, noisy_residual, step, visual_tokens, image_mu):
        if noisy_residual.shape != image_mu.shape or noisy_residual.shape[1:] != (4, 16, 63):
            raise ValueError("residual and image mu must be [B,4,16,63]")
        if visual_tokens.shape not in ((len(noisy_residual), 257, 768),
                                       (len(noisy_residual), 768)):
            raise ValueError("visual condition must be [B,257,768] or pooled [B,768]")
        if step.shape != (len(noisy_residual),):
            raise ValueError("diffusion step must be [B]")
        condition = self.time(timestep_embedding(step, self.input.out_channels))
        pooled = visual_tokens.mean(dim=1) if visual_tokens.ndim == 3 else visual_tokens
        condition = condition + self.visual(pooled)
        hidden = self.input(torch.cat((noisy_residual, image_mu), dim=1))
        for block in self.blocks:
            hidden = block(hidden, condition)
        return self.output(hidden)


class DiffusionSchedule(nn.Module):
    def __init__(self, steps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        if steps < 2 or not (0 < beta_start < beta_end < 1):
            raise ValueError("invalid diffusion schedule")
        beta = torch.linspace(beta_start, beta_end, steps)
        alpha_bar = torch.cumprod(1 - beta, dim=0)
        self.register_buffer("alpha_bar", alpha_bar)
        self.steps = steps

    def noisy(self, clean, step, noise=None):
        if clean.shape[1:] != (4, 16, 63) or step.shape != (len(clean),):
            raise ValueError("invalid residual or step shape")
        if noise is None:
            noise = torch.randn_like(clean)
        a = self.alpha_bar[step].reshape(-1, 1, 1, 1)
        return a.sqrt() * clean + (1 - a).sqrt() * noise, noise


@torch.no_grad()
def ddim_sample(model, schedule, visual_tokens, image_mu, sample_steps=50,
                generator=None, clip_x0=None):
    """Image condition + random noise -> standardized residual; eta=0 DDIM."""
    if image_mu.shape[1:] != (4, 16, 63):
        raise ValueError("image mu must be [B,4,16,63]")
    if not 2 <= sample_steps <= schedule.steps:
        raise ValueError("invalid sample_steps")
    if clip_x0 is not None and clip_x0 <= 0:
        raise ValueError("clip_x0 must be positive")
    indices = torch.linspace(schedule.steps - 1, 0, sample_steps,
                             device=image_mu.device).long()
    x = torch.randn(image_mu.shape, device=image_mu.device, generator=generator)
    for i, step in enumerate(indices):
        t = torch.full((len(x),), int(step), device=x.device, dtype=torch.long)
        a = schedule.alpha_bar[step]
        eps = model(x, t, visual_tokens, image_mu)
        clean = (x - (1 - a).sqrt() * eps) / a.sqrt()
        if clip_x0 is not None:
            clean = clean.clamp(-clip_x0, clip_x0)
        if i + 1 == len(indices):
            x = clean
        else:
            previous = schedule.alpha_bar[indices[i + 1]]
            x = previous.sqrt() * clean + (1 - previous).sqrt() * eps
        if not torch.isfinite(x).all():
            raise FloatingPointError("nonfinite DDIM trajectory")
    return x
