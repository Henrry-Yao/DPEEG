"""Waveform metrics in the existing unitless whitened 63x250 representation."""
import torch
from torch.nn import functional as F


def _psd(x):
    window = torch.hann_window(x.shape[-1], device=x.device)
    power = torch.fft.rfft(x * window, dim=-1).abs().square()
    return power[..., 2:31]


def _covariance(x):
    centered = x - x.mean(-1, keepdim=True)
    return centered @ centered.transpose(-1, -2) / (x.shape[-1] - 1)


@torch.no_grad()
def waveform_rows(pred, truth, baseline=None):
    """Per-stimulus waveform scores. pred/truth/baseline are [B,63,250]."""
    if pred.shape != truth.shape or pred.shape[1:] != (63, 250):
        raise ValueError("waveform metric shape mismatch")
    diff = pred - truth
    mse = diff.square().mean((1, 2))
    pc = pred - pred.mean(-1, keepdim=True)
    tc = truth - truth.mean(-1, keepdim=True)
    pearson = ((pc * tc).sum(-1) /
               (pc.square().sum(-1) * tc.square().sum(-1)).sqrt().clamp_min(1e-8)).mean(1)
    psd = (torch.log10(_psd(pred) + 1e-8) - torch.log10(_psd(truth) + 1e-8)).abs().mean((1, 2))
    covariance = F.cosine_similarity(_covariance(pred).flatten(1),
                                     _covariance(truth).flatten(1), dim=1)
    result = {"rmse": mse.sqrt(), "mse": mse, "pearson": pearson,
              "psd_log10_mae_2_30": psd, "spatial_cov_cosine": covariance}
    if baseline is not None:
        if baseline.shape != pred.shape:
            raise ValueError("baseline shape mismatch")
        reference = (baseline - truth).square().mean((1, 2))
        result["r2_vs_train_mean"] = 1 - mse / reference.clamp_min(1e-8)
    return result


def summarize(rows):
    return {key: float(value.float().mean()) for key, value in rows.items()}


@torch.no_grad()
def signal_stats(samples):
    """samples: [images,draws,63,250]."""
    values = samples.float()
    centered = values - values.mean(1, keepdim=True)
    return {"mean": float(values.mean()), "std": float(values.std()),
            "abs_max": float(values.abs().max()),
            "abs_q99": float(torch.quantile(values.abs().flatten(), .99)),
            "repeat_variance": float(centered.square().mean()),
            "finite": bool(torch.isfinite(values).all())}
