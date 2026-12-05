"""Beam-count-agnostic blockage predictors.

All RF encoders share one property: they process each beam's time series with
the same weights and then pool over beams with attention.  The model therefore
accepts any number of beams, which is what makes zero-shot transfer from the
16-beam generated data to the 64-beam DeepSense 6G recordings possible.
"""

from __future__ import annotations

import torch
from torch import nn


def snr_features(x: torch.Tensor) -> torch.Tensor:
    """Torch twin of :func:`blockwatch.data.features.features_from_snr`.

    ``x`` is ``(B, T, K)`` dB; the result is ``(B, T, K, 4)``.
    """
    base = x[:, : min(8, x.shape[1])].mean(dim=1, keepdim=True)
    d1 = torch.diff(x, dim=1, prepend=x[:, :1])
    d2 = torch.diff(d1, dim=1, prepend=d1[:, :1])
    feats = torch.stack([(x - 20.0) / 10.0, (x - base) / 5.0, d1 / 1.5, d2 / 0.5], dim=-1)
    return feats.clamp(-8.0, 8.0)


class DepthwiseTemporalBlock(nn.Module):
    """Depthwise-separable causal-ish temporal block (cheap on CPU)."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.dw = nn.Conv1d(in_ch, in_ch, kernel, padding=pad, dilation=dilation, groups=in_ch)
        self.pw = nn.Conv1d(in_ch, out_ch, 1)
        self.norm = nn.GroupNorm(4, out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.act(self.norm(self.pw(self.dw(x)))))


class BeamTemporalEncoder(nn.Module):
    """Shared per-beam temporal CNN + attention pooling over time and beams."""

    def __init__(self, in_ch: int = 4, hidden: int = 48, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 24, 5, stride=2, padding=2),
            nn.GroupNorm(4, 24),
            nn.GELU(),
        )
        self.net = nn.Sequential(
            DepthwiseTemporalBlock(24, 32, 5, 1, dropout),
            DepthwiseTemporalBlock(32, hidden, 5, 2, dropout),
        )
        self.time_score = nn.Linear(hidden, 1)
        self.beam_score = nn.Linear(hidden * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, k, c = x.shape
        h = x.permute(0, 2, 3, 1).reshape(b * k, c, t)
        h = self.net(self.stem(h))  # (B*K, H, T/2)
        att = torch.softmax(self.time_score(h.transpose(1, 2)).squeeze(-1), dim=-1)
        pooled = (h * att.unsqueeze(1)).sum(-1)
        maxed = h.max(dim=-1).values
        g = torch.cat([pooled, maxed], dim=-1).reshape(b, k, -1)
        w = torch.softmax(self.beam_score(g).squeeze(-1), dim=-1)
        return (g * w.unsqueeze(-1)).sum(1)


class BeamGRUEncoder(nn.Module):
    """Shared per-beam GRU + attention pooling."""

    def __init__(self, in_ch: int = 4, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(in_ch, hidden, batch_first=True)
        self.beam_score = nn.Linear(hidden * 2, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, k, c = x.shape
        h = x.permute(0, 2, 1, 3).reshape(b * k, t, c)
        out, _ = self.gru(h)
        pooled = out[:, -1]
        maxed = out.max(dim=1).values
        g = torch.cat([pooled, maxed], dim=-1).reshape(b, k, -1)
        w = torch.softmax(self.beam_score(g).squeeze(-1), dim=-1)
        return (g * w.unsqueeze(-1)).sum(1)


class CameraEncoder(nn.Module):
    """Small CNN over a stack of recent RGB frames."""

    def __init__(self, in_frames: int = 4, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3 * in_frames, 16, 3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, hidden, 3, stride=2, padding=1),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out_dim = hidden

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        b, f, c, h, w = images.shape
        return self.net(images.reshape(b, f * c, h, w)).flatten(1)


class BlockageNet(nn.Module):
    """Lead-time-conditioned multi-task blockage predictor.

    Heads: a blockage logit for the requested lead time and a normalised
    time-to-onset regression used by the countdown overlay.
    """

    def __init__(
        self,
        arch: str = "tcn",
        in_ch: int = 4,
        hidden: int = 40,
        dropout: float = 0.1,
        in_frames: int = 4,
        fusion: bool = False,
    ):
        super().__init__()
        self.arch = arch
        self.fusion = fusion
        if arch == "gru":
            self.encoder = BeamGRUEncoder(in_ch, hidden, dropout)
            enc_dim = hidden * 2
        else:
            self.encoder = BeamTemporalEncoder(in_ch, hidden, dropout)
            enc_dim = hidden * 2
        self.camera = CameraEncoder(in_frames, hidden) if fusion else None
        if fusion:
            enc_dim += hidden
        self.lead_mlp = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 16))
        self.trunk = nn.Sequential(
            nn.Linear(enc_dim + 16, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.cls = nn.Linear(128, 1)
        self.tto = nn.Linear(128, 1)

    def forward(self, x, lead, images=None):
        if x.dim() == 3:
            x = snr_features(x)
        z = self.encoder(x)
        if self.camera is not None:
            if images is None:
                raise ValueError("fusion model requires images")
            z = torch.cat([z, self.camera(images)], dim=-1)
        lead_in = (lead.float().view(-1, 1) / 500.0).clamp(0.0, 1.5)
        h = self.trunk(torch.cat([z, self.lead_mlp(lead_in)], dim=-1))
        return self.cls(h).squeeze(-1), self.tto(h).squeeze(-1) * 500.0


def build_model(
    arch: str, hidden: int = 40, dropout: float = 0.1, in_frames: int = 4
) -> BlockageNet:
    fusion = arch == "fusion"
    base = "tcn" if arch in ("tcn", "fusion") else "gru"
    return BlockageNet(
        arch=base, hidden=hidden, dropout=dropout, in_frames=in_frames, fusion=fusion
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
