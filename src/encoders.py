"""Encoders compared in the study.

All encoders share the same convolutional front-end (CNNEncoder) and differ only in the
temporal module that follows it. Each model exposes encode(x), which maps a batch of
windows (B, 6, L) to 128-dimensional embeddings by averaging the temporal module's output
over time. The verification experiments use encode() only.

Temporal modules (names used throughout the repository):
  cnn_bimamba       two BiMamba blocks, separate forward and backward Mamba layers
  cnn_bimamba_tied  two BiMamba blocks, one Mamba layer shared by both directions
  cnn_mamba_uni     two Mamba blocks, forward direction only
  cnn_gru           one GRU layer, 128 units
  cnn_lstm          one LSTM layer, 128 units
  cnn_bilstm        two bidirectional LSTM layers, 64 units per direction
  cnn_transformer   two Transformer encoder layers, 4 heads, feed-forward 256
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mamba_minimal import ModelArgs as _MinimalArgs, ResidualBlock as _MambaMinimalBlock

try:
    from mamba_ssm import Mamba as _MambaFast
    _MAMBA_FAST_IMPORT_ERROR: Exception | None = None
except Exception as e:  # mamba-ssm not installed or no CUDA build available
    _MambaFast = None
    _MAMBA_FAST_IMPORT_ERROR = e

ARCHS = ["cnn_bimamba", "cnn_bimamba_tied", "cnn_lstm", "cnn_gru", "cnn_transformer", "cnn_bilstm", "cnn_mamba_uni"]


# --------------------------------------------------------------------------- front-end

class CNNEncoder(nn.Module):
    """Three 1-D convolutional layers (64/128/128 filters, kernels 7/5/3), each followed by
    batch normalization and ReLU; max pooling with stride 2 after the first two layers.
    Input (B, 6, L) -> output (B, L/4, 128), channel-last."""

    def __init__(self, in_channels: int = 6) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)

        self.relu1 = nn.ReLU(inplace=True)
        self.relu2 = nn.ReLU(inplace=True)
        self.relu3 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.relu3(self.bn3(self.conv3(x)))
        return x.transpose(1, 2)


class AuthClassifier(nn.Module):
    """Binary classification head on the 128-d embedding. Part of every model's parameter
    count, but not used by the verification experiments (which score embeddings)."""

    def __init__(self, in_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# --------------------------------------------------------------------------- recurrent

class CNNLSTM(nn.Module):
    """CNN front-end -> LSTM (1 layer, 128 units) -> mean over time."""

    def __init__(self, in_channels: int = 6, hidden_dim: int = 128) -> None:
        super().__init__()
        self.spatial = CNNEncoder(in_channels=in_channels)
        self.temporal = nn.LSTM(input_size=128, hidden_size=hidden_dim, batch_first=True)
        self.classifier = AuthClassifier(in_dim=hidden_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.spatial(x)
        out, _ = self.temporal(feats)
        return out.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(x))


# --------------------------------------------------------------------------- Mamba

class _MambaMinimalAdapter(nn.Module):
    """Pure-PyTorch Mamba layer (mamba_minimal.ResidualBlock) behind the same interface as
    mamba_ssm.Mamba, so that both backends can be used interchangeably."""

    def __init__(self, dim: int, d_state: int, d_conv: int, expand: int) -> None:
        super().__init__()
        args = _MinimalArgs(d_model=dim, n_layer=1, vocab_size=1, d_state=d_state, expand=expand, d_conv=d_conv)
        self.block = _MambaMinimalBlock(args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _make_mamba(backend: str, dim: int, d_state: int, d_conv: int, expand: int) -> nn.Module:
    """backend 'fast': fused CUDA kernel of mamba-ssm (GPU); 'minimal': pure PyTorch (CPU or GPU)."""
    if backend == "fast":
        if _MambaFast is None:
            raise ImportError("backend='fast' requires mamba-ssm; use backend='minimal' instead.") from _MAMBA_FAST_IMPORT_ERROR
        return _MambaFast(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
    if backend == "minimal":
        return _MambaMinimalAdapter(dim=dim, d_state=d_state, d_conv=d_conv, expand=expand)
    raise ValueError(f"backend must be 'fast' or 'minimal', got {backend!r}")


class BiMambaBlock(nn.Module):
    """One Mamba layer on the sequence and one on the time-reversed sequence (output reversed
    back); the two outputs are summed, projected and added to the input, followed by layer
    normalization:  y = LayerNorm(x + W(Mamba_f(x) + flip(Mamba_b(flip(x))))).
    With tie_weights=True both directions share one Mamba layer."""

    def __init__(self, dim: int = 128, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 backend: str = "minimal", tie_weights: bool = False) -> None:
        super().__init__()
        self.fwd_mamba = _make_mamba(backend, dim, d_state, d_conv, expand)
        self.bwd_mamba = self.fwd_mamba if tie_weights else _make_mamba(backend, dim, d_state, d_conv, expand)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fwd = self.fwd_mamba(x)
        bwd = self.bwd_mamba(x.flip(dims=[1])).flip(dims=[1])
        return self.norm(x + self.proj(fwd + bwd))


class UniMambaBlock(BiMambaBlock):
    """BiMambaBlock without the backward direction:  y = LayerNorm(x + W Mamba(x))."""

    def __init__(self, dim: int = 128, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 backend: str = "minimal") -> None:
        nn.Module.__init__(self)
        self.fwd_mamba = _make_mamba(backend, dim, d_state, d_conv, expand)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.proj(self.fwd_mamba(x)))


class BiMambaEncoder(nn.Module):
    """Two stacked BiMamba blocks."""

    def __init__(self, dim: int = 128, n_blocks: int = 2, backend: str = "minimal", **mamba_kwargs) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([BiMambaBlock(dim=dim, backend=backend, **mamba_kwargs) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class CNNBiMamba(nn.Module):
    """CNN front-end -> two BiMamba blocks -> mean over time."""

    def __init__(self, in_channels: int = 6, dim: int = 128, n_blocks: int = 2, backend: str = "minimal",
                 **mamba_kwargs) -> None:
        super().__init__()
        self.spatial = CNNEncoder(in_channels=in_channels)
        self.temporal = BiMambaEncoder(dim=dim, n_blocks=n_blocks, backend=backend, **mamba_kwargs)
        self.classifier = AuthClassifier(in_dim=dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.temporal(self.spatial(x)).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(x))


# --------------------------------------------------------------------------- Transformer

class TransformerTemporalEncoder(nn.Module):
    """Fixed sinusoidal positional encoding followed by a standard Transformer encoder."""

    def __init__(self, dim: int = 128, n_heads: int = 4, n_layers: int = 2,
                 dim_feedforward: int = 256, dropout: float = 0.1, max_len: int = 64) -> None:
        super().__init__()
        self.register_buffer("pos_encoding", sinusoidal_table(max_len, dim))
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=n_heads, dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pos_encoding[:, :x.shape[1], :]
        return self.encoder(x)


class CNNTransformer(nn.Module):
    """CNN front-end -> Transformer encoder -> mean over time."""

    def __init__(self, in_channels: int = 6, dim: int = 128, n_heads: int = 4, n_layers: int = 2,
                 dim_feedforward: int = 256) -> None:
        super().__init__()
        self.spatial = CNNEncoder(in_channels=in_channels)
        self.temporal = TransformerTemporalEncoder(dim=dim, n_heads=n_heads, n_layers=n_layers,
                                                   dim_feedforward=dim_feedforward)
        self.classifier = AuthClassifier(in_dim=dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.temporal(self.spatial(x)).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(x))


def sinusoidal_table(length: int, dim: int) -> torch.Tensor:
    """Fixed sinusoidal positional encoding, shape (1, length, dim)."""
    pe = torch.zeros(length, dim)
    pos = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2).float() * (-torch.log(torch.tensor(10000.0)) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


def extend_positional_encoding(model: nn.Module, steps: int) -> None:
    """Extend the Transformer's positional table to at least `steps` positions with the same
    formula (it holds no parameters). No effect on the other encoders."""
    t = getattr(model, "temporal", None)
    if t is None or not hasattr(t, "pos_encoding") or t.pos_encoding.shape[1] >= steps:
        return
    t.pos_encoding = sinusoidal_table(steps, t.pos_encoding.shape[-1]).to(t.pos_encoding.device)


# --------------------------------------------------------------------------- factory

def build_encoder(arch: str, backend: str = "fast") -> nn.Module:
    """Build one of the seven encoders (see ARCHS)."""
    if arch == "cnn_bimamba":
        return CNNBiMamba(backend=backend)
    if arch == "cnn_bimamba_tied":
        return CNNBiMamba(backend=backend, tie_weights=True)
    if arch == "cnn_lstm":
        return CNNLSTM()
    if arch == "cnn_gru":
        m = CNNLSTM()
        m.temporal = nn.GRU(input_size=128, hidden_size=128, batch_first=True)
        return m
    if arch == "cnn_transformer":
        return CNNTransformer()
    if arch == "cnn_bilstm":
        m = CNNLSTM()
        m.temporal = nn.LSTM(input_size=128, hidden_size=64, num_layers=2, bidirectional=True, batch_first=True)
        return m
    if arch == "cnn_mamba_uni":
        m = CNNBiMamba(backend=backend)
        m.temporal.blocks = nn.ModuleList([UniMambaBlock(backend=backend) for _ in range(2)])
        return m
    raise ValueError(f"unknown encoder {arch!r}; choose from {ARCHS}")


def remove_pooling(model: nn.Module) -> nn.Module:
    """128-step variant: replace the two max-pooling layers of the front-end by identity, so
    the temporal module receives every time step of the window."""
    model.spatial.pool1 = nn.Identity()
    model.spatial.pool2 = nn.Identity()
    return model


def encoder_params(model: nn.Module) -> int:
    """Parameters of the encoder (front-end and temporal module), excluding the classification head."""
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("classifier."))
