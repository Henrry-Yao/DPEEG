"""E07 lightweight design skeleton; no trained weights."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class EEGEncoder(nn.Module):
    """[B,C,T] to [B,D,ceil(T/4)], temporal receptive field 27 samples."""
    def __init__(self, channels, latent_dim=32, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 15, padding=7, groups=channels),
            nn.Conv1d(channels, width, 1), nn.GELU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(width, latent_dim, 5, stride=2, padding=2))

    def forward(self, eeg):
        if eeg.ndim != 3:
            raise ValueError("expected [B,C,T]")
        return self.net(eeg)


class EEGDecoder(nn.Module):
    """[B,D,T'] to [B,C,T], with explicit output length."""
    def __init__(self, channels, latent_dim=32, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(latent_dim, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, channels, 1))

    def forward(self, latent, target_length):
        return self.net(F.interpolate(latent, size=target_length, mode="linear", align_corners=False))


class SpatiotemporalAE(nn.Module):
    def __init__(self, channels, latent_dim=32, width=64):
        super().__init__()
        self.encoder = EEGEncoder(channels, latent_dim, width)
        self.decoder = EEGDecoder(channels, latent_dim, width)

    def forward(self, eeg):
        z = self.encoder(eeg)
        return self.decoder(z, eeg.shape[-1]), z


class SemanticHead(nn.Module):
    def __init__(self, latent_dim=32, vision_dim=1024):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(latent_dim, vision_dim), nn.LayerNorm(vision_dim))

    def forward(self, z):
        return F.normalize(self.proj(z.mean(-1)), dim=-1)


class ConditionalDenoiser(nn.Module):
    """Noise predictor for [B,D,T']; subject 0 is a placeholder."""
    def __init__(self, channels=32, vision_dim=1024, width=64, subjects=1):
        super().__init__()
        self.subject = nn.Embedding(subjects, width)
        self.condition = nn.Linear(vision_dim, width)
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Conv1d(channels, width, 5, padding=2)
        self.blocks = nn.ModuleList([nn.Conv1d(width, width, 5, padding=2) for _ in range(2)])
        self.output = nn.Conv1d(width, channels, 3, padding=1)

    def forward(self, noisy, t, vision, subject_id, cond_mask=None):
        if subject_id is None:
            subject_id = torch.zeros(noisy.shape[0], device=noisy.device, dtype=torch.long)
        cond = self.condition(vision)
        if cond_mask is not None:
            cond = cond * cond_mask.reshape(-1, 1)
        bias = (cond + self.subject(subject_id) + self.time(t.reshape(-1, 1)))[:, :, None]
        h = F.silu(self.input(noisy) + bias)
        for block in self.blocks:
            h = h + F.silu(block(h) + bias)
        return self.output(h)


def cosine_alpha_bars(steps, device):
    x = torch.arange(steps + 1, device=device) / steps
    a = torch.cos((x + 0.008) / 1.008 * math.pi / 2).square()
    return (a[1:] / a[0]).clamp(1e-5, 0.9999)


def diffusion_loss(model, z, vision, subject_id, steps=1000, drop_prob=0.1):
    a = cosine_alpha_bars(steps, z.device)
    t = torch.randint(0, steps, (z.shape[0],), device=z.device)
    noise = torch.randn_like(z)
    noisy = a[t, None, None].sqrt() * z + (1 - a[t, None, None]).sqrt() * noise
    keep = (torch.rand(z.shape[0], device=z.device) >= drop_prob).to(z.dtype)
    return F.mse_loss(model(noisy, t.float() / (steps - 1), vision, subject_id, keep), noise)


@torch.no_grad()
def sample_latent(model, vision, subject_id, latent_shape, steps=1000, guidance=1.0, generator=None):
    """DDPM reference sampler; inference has no target EEG input."""
    a = cosine_alpha_bars(steps, vision.device)
    prev = torch.cat((torch.ones_like(a[:1]), a[:-1]))
    step_a = a / prev
    z = torch.randn(latent_shape, device=vision.device, generator=generator)
    for i in range(steps - 1, -1, -1):
        t = torch.full((z.shape[0],), i / (steps - 1), device=z.device)
        eps_u = model(z, t, vision, subject_id, torch.zeros(z.shape[0], device=z.device))
        eps_c = model(z, t, vision, subject_id)
        eps = eps_u + guidance * (eps_c - eps_u)
        mean = (z - (1 - step_a[i]) / (1 - a[i]).sqrt() * eps) / step_a[i].sqrt()
        if i:
            variance = (1 - prev[i]) / (1 - a[i]) * (1 - step_a[i])
            z = mean + variance.sqrt() * torch.randn(z.shape, device=z.device, generator=generator)
        else:
            z = mean
    return z


class FeatureDecoder(nn.Module):
    """B1 decoder for a generated 1024-d V3.3 feature."""
    def __init__(self, channels, length, feature_dim=1024, latent_dim=32, width=64):
        super().__init__()
        self.length = length
        self.latent_length = (length + 3) // 4
        self.project = nn.Linear(feature_dim, latent_dim * self.latent_length)
        self.decoder = EEGDecoder(channels, latent_dim, width)

    def forward(self, feature):
        z = self.project(feature).reshape(feature.shape[0], -1, self.latent_length)
        return self.decoder(z, self.length)


class DirectEEGDenoiser(ConditionalDenoiser):
    """B3: same conditional noise-prediction interface, directly on [B,C,T]."""
    def __init__(self, channels, vision_dim=1024, width=64, subjects=1):
        super().__init__(channels, vision_dim, width, subjects)


def time_loss(pred, target, kind="l1"):
    """Waveform loss; both tensors must be [B,C,T] in the same representation."""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError("time loss requires matching [B,C,T]")
    if kind == "l1":
        return F.l1_loss(pred, target)
    if kind == "mse":
        return F.mse_loss(pred, target)
    raise ValueError("time loss kind must be l1 or mse")


def spectral_loss(pred, target, sfreq=250.0, low=2.0, high=30.0, eps=1e-8):
    """Hann-window log-power error in a predeclared reliable band."""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError("spectral loss requires matching [B,C,T]")
    length = pred.shape[-1]
    frequencies = torch.fft.rfftfreq(length, d=1.0 / sfreq).to(pred.device)
    keep = (frequencies >= low) & (frequencies <= high)
    if not torch.any(keep):
        raise ValueError("frequency band has no bins")
    window = torch.hann_window(length, device=pred.device, dtype=pred.dtype)
    pred_power = torch.fft.rfft(pred * window, dim=-1).abs().square()
    true_power = torch.fft.rfft(target * window, dim=-1).abs().square()
    return F.l1_loss(torch.log(pred_power[..., keep] + eps),
                     torch.log(true_power[..., keep] + eps))


def alignment_loss(eeg_semantic, vision, stimulus_id=None, temperature=0.07):
    """Symmetric InfoNCE; duplicate stimuli in a batch are rejected."""
    if eeg_semantic is None or vision is None or eeg_semantic.ndim != 2 or eeg_semantic.shape != vision.shape:
        raise ValueError("semantic vectors must have matching [B,V]")
    if eeg_semantic.shape[0] < 2 or temperature <= 0:
        raise ValueError("need at least two pairs and positive temperature")
    if stimulus_id is not None and len(set(stimulus_id)) != len(stimulus_id):
        raise ValueError("duplicate stimulus would create false negatives")
    logits = F.normalize(eeg_semantic, dim=-1) @ F.normalize(vision.detach(), dim=-1).T
    logits = logits / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


LOSS_MODES = {
    "A": (True, False, False),
    "B": (False, False, True),
    "C": (True, True, False),
    "D": (True, False, True),
    "E": (True, True, True),
}


def training_objective(mode, *, predicted=None, target=None, semantic=None,
                       vision=None, stimulus_id=None, lambda_f=1.0,
                       lambda_s=1.0, sfreq=250.0, time_kind="l1"):
    """Independent A-E objectives; returns total and active terms only."""
    if mode not in LOSS_MODES:
        raise ValueError("unknown loss mode")
    use_time, use_spec, use_align = LOSS_MODES[mode]
    if (use_spec and lambda_f <= 0) or (use_align and lambda_s <= 0):
        raise ValueError("active auxiliary losses require positive weights")
    terms = {}
    if use_time:
        terms["time"] = time_loss(predicted, target, time_kind)
    if use_spec:
        terms["spec"] = spectral_loss(predicted, target, sfreq=sfreq)
    if use_align:
        terms["align"] = alignment_loss(semantic, vision, stimulus_id)
    total = sum((terms[name] * weight for name, weight in
                 (("time", 1.0), ("spec", lambda_f), ("align", lambda_s))
                 if name in terms))
    return total, terms
