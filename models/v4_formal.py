"""DPEEG V4.0 waveform autoencoder and image-conditioned latent generator."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class LinearTemporalAE(nn.Module):
    """E08 Linear-Z1 architecture: [B,63,250] <-> [B,64,63]."""
    def __init__(self, channels=63, latent_dim=64):
        super().__init__()
        self.encode = nn.Conv1d(channels, latent_dim, 1)
        self.decode = nn.Conv1d(latent_dim, channels, 1)

    def encoder(self, eeg):
        if eeg.ndim != 3 or eeg.shape[1:] != (63, 250):
            raise ValueError("EEG must have shape [B,63,250]")
        return self.encode(F.avg_pool1d(eeg, 4, stride=4, ceil_mode=True))

    def decoder(self, latent, length=250):
        if latent.ndim != 3 or latent.shape[1:] != (64, 63) or length != 250:
            raise ValueError("latent must have shape [B,64,63] with length 250")
        return self.decode(F.interpolate(latent, size=length, mode="linear", align_corners=False))

    def forward(self, eeg):
        latent = self.encoder(eeg)
        return self.decoder(latent), latent


class ConditionedBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.conv = nn.Conv1d(width, width, 5, padding=2)
        self.film = nn.Linear(width, width * 2)

    def forward(self, x, condition):
        scale, bias = self.film(condition).chunk(2, dim=1)
        h = self.norm(x) * (1 + scale[:, :, None]) + bias[:, :, None]
        return x + self.conv(F.silu(h))


class ImageLatentDenoiser(nn.Module):
    """Predict clean normalized latent x0. Image and mean latent enter separately."""
    def __init__(self, latent_dim=64, vision_dim=1024, width=128):
        super().__init__()
        self.vision = nn.Sequential(nn.Linear(vision_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.subject = nn.Embedding(1, width)
        self.input = nn.Conv1d(latent_dim * 2, width, 5, padding=2)
        self.blocks = nn.ModuleList([ConditionedBlock(width) for _ in range(4)])
        self.output = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, latent_dim, 3, padding=1))

    def forward(self, noisy, t, vision, mean_latent, subject_id=None, use_condition=True):
        if noisy.shape[1:] != (64, 63) or mean_latent.shape != noisy.shape:
            raise ValueError("latent and conditional mean must be [B,64,63]")
        if vision.shape != (len(noisy), 1024):
            raise ValueError("vision must be [B,1024]")
        if subject_id is None:
            subject_id = torch.zeros(len(noisy), device=noisy.device, dtype=torch.long)
        if not use_condition:
            vision = torch.zeros_like(vision)
            mean_latent = torch.zeros_like(mean_latent)
        condition = self.vision(vision * 32.) + self.time(t[:, None]) + self.subject(subject_id)
        h = self.input(torch.cat((noisy, mean_latent), dim=1))
        for block in self.blocks:
            h = block(h, condition)
        return self.output(h)


def cosine_alpha_bars(steps, device, min_terminal=1e-3):
    """Training grid and sampler use identical cumulative alpha values."""
    grid = torch.arange(steps + 1, device=device, dtype=torch.float32) / steps
    bars = torch.cos((grid + .008) / 1.008 * math.pi / 2).square()
    return (bars[1:] / bars[0]).clamp(min=min_terminal, max=.9999)


def diffuse(clean, t, alpha_bars, noise):
    a = alpha_bars[t, None, None]
    return a.sqrt() * clean + (1 - a).sqrt() * noise


@torch.no_grad()
def sample_ddim(model, vision, mean_latent, alpha_bars, *, seed, sample_steps=32,
                clip_x0=None, use_condition=True, trace=False):
    """Image/subject/noise-only deterministic DDIM (eta=0); no target EEG input."""
    if len(vision) != len(mean_latent):
        raise ValueError("batch mismatch")
    device = vision.device
    generator = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.randn(mean_latent.shape, device=device, generator=generator)
    indices = torch.linspace(0, len(alpha_bars) - 1, sample_steps, device=device).round().long().unique()
    records = []
    for j in range(len(indices) - 1, -1, -1):
        index = int(indices[j])
        a = alpha_bars[index]
        previous = alpha_bars[int(indices[j - 1])] if j else torch.ones_like(a)
        t = torch.full((len(x),), index / max(len(alpha_bars) - 1, 1), device=device)
        raw = model(x, t, vision, mean_latent, use_condition=use_condition)
        used = raw if clip_x0 is None else raw.clamp(-clip_x0, clip_x0)
        eps = (x - a.sqrt() * used) / (1 - a).sqrt()
        if trace:
            records.append({"step": index, "alpha_bar": float(a),
                            "x0_abs_q99_before": float(torch.quantile(raw.abs().flatten(), .99)),
                            "x0_abs_q99_after": float(torch.quantile(used.abs().flatten(), .99)),
                            "x0_mean": float(raw.mean()), "x0_std": float(raw.std()),
                            "predicted_noise_mean": float(eps.mean()),
                            "predicted_noise_std": float(eps.std()),
                            "state_abs_q99": float(torch.quantile(x.abs().flatten(), .99))})
        x = previous.sqrt() * used + (1 - previous).sqrt() * eps
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite DDIM sample")
    return x, records
