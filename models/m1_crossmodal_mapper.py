"""M1.3 image-token to M1.2 EEG-mu mapper (candidate, not trained).

The frozen OpenCLIP ViT-L/14 supplies projected tokens [B,257,768].
No target EEG enters `forward` or `generate`.
"""
import torch
from torch import nn
from torch.nn import functional as F


class QueryBlock(nn.Module):
    def __init__(self, width=384, heads=6):
        super().__init__()
        self.q_norm = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.v_norm = nn.LayerNorm(width)
        self.t_norm = nn.LayerNorm(width)
        self.cross_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                nn.Linear(4 * width, width))

    def forward(self, queries, tokens):
        q = self.q_norm(queries)
        queries = queries + self.self_attn(q, q, q, need_weights=False)[0]
        queries = queries + self.cross_attn(
            self.v_norm(queries), self.t_norm(tokens), self.t_norm(tokens),
            need_weights=False)[0]
        return queries + self.ff(self.ff_norm(queries))


class ImageToEEGMeanLatent(nn.Module):
    """32 query, 4 block, 384 width, 6 head mapper to [B,4,16,63]."""
    def __init__(self, token_dim=768, queries=32, layers=4, width=384,
                 heads=6, latent_shape=(4, 16, 63)):
        super().__init__()
        if latent_shape != (4, 16, 63):
            raise ValueError("current M1.2 VAE requires latent [4,16,63]")
        self.token_dim = token_dim
        self.latent_shape = latent_shape
        self.queries = nn.Parameter(torch.randn(1, queries, width) * 0.02)
        self.token_projection = nn.Linear(token_dim, width)
        self.blocks = nn.ModuleList([QueryBlock(width, heads) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(width)
        self.out_projection = nn.Linear(width, 4 * 16)
        self.time_mix = nn.Conv1d(4 * 16, 4 * 16, 5, padding=2)

    def forward(self, visual_tokens):
        if visual_tokens.ndim != 3 or visual_tokens.shape[1:] != (257, self.token_dim):
            raise ValueError("expected frozen ViT-L/14 tokens [B,257,768]")
        if not torch.isfinite(visual_tokens).all():
            raise ValueError("nonfinite visual tokens")
        tokens = self.token_projection(visual_tokens.float())
        queries = self.queries.expand(tokens.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, tokens)
        coarse = self.out_projection(self.out_norm(queries)).transpose(1, 2)
        latent = self.time_mix(F.interpolate(coarse, size=63, mode="linear", align_corners=False))
        return latent.reshape(len(tokens), *self.latent_shape)

    def generate(self, visual_tokens, frozen_decoder):
        """Image tokens -> full 63x250 EEG; requires a pretrained frozen decoder."""
        mu = self(visual_tokens)
        eeg = frozen_decoder(mu)
        if eeg.shape != (len(mu), 1, 63, 250):
            raise ValueError("decoder must return [B,1,63,250]")
        return eeg
