"""PyTorch RTX 4060 Multi-Scale Order-Domain & Hilbert-Envelope 1D-SE-ResNet.

Supports:
  - OrderEnvelopeSEResNet: 16-channel input (8 order waveforms + 8 order Hilbert envelopes, L=1024)
    with multi-scale inception stem (k=3, 7, 15, 31), residual Squeeze-and-Excitation blocks,
    dual avg+max pooling, and inside-train-ONLY domain-randomization augmentation (0-15 dB noise,
    random 20% channel dropout, random circular angular phase shift, amplitude jitter).
  - Vanilla1DCNN: Raw time-domain 8-channel 1D-CNN baseline (no order-tracking, no envelope,
    no SE blocks, no stress augmentation) for clean ablation contrast.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class SEBlock1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(-1)
        return x * w


class ResSEBlock1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.skip = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.silu(h + self.skip(x))


class OrderEnvelopeSEResNet(nn.Module):
    """Multi-scale 1D-SE-ResNet operating on 16-channel order-domain + Hilbert-envelope tensors."""

    def __init__(self, in_channels: int = 16, n_classes: int = 5) -> None:
        super().__init__()
        # Multi-scale inception stem capturing narrow impulses (k=3,7) & mesh cycles (k=15,31)
        self.b3 = nn.Conv1d(in_channels, 24, kernel_size=3, stride=2, padding=1, bias=False)
        self.b7 = nn.Conv1d(in_channels, 24, kernel_size=7, stride=2, padding=3, bias=False)
        self.b15 = nn.Conv1d(in_channels, 24, kernel_size=15, stride=2, padding=7, bias=False)
        self.b31 = nn.Conv1d(in_channels, 24, kernel_size=31, stride=2, padding=15, bias=False)
        self.bn0 = nn.BatchNorm1d(96)
        self.se0 = SEBlock1d(96)

        self.stage1 = ResSEBlock1d(96, 128, kernel_size=7, stride=2, dropout=0.15)
        self.stage2 = ResSEBlock1d(128, 192, kernel_size=5, stride=2, dropout=0.15)
        self.stage3 = ResSEBlock1d(192, 256, kernel_size=3, stride=2, dropout=0.20)
        self.head = nn.Sequential(
            nn.Linear(512, 128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b3(x), self.b7(x), self.b15(x), self.b31(x)], dim=1)
        h = self.se0(F.silu(self.bn0(h)))
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(pooled)


class Vanilla1DCNN(nn.Module):
    """Standard raw time-domain 8-channel 1D-CNN baseline (no order tracking, no SE, no stress aug)."""

    def __init__(self, in_channels: int = 8, n_classes: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(x).squeeze(-1))


def _augment_order_batch(x: torch.Tensor, stress_aug: bool = True) -> torch.Tensor:
    """Strictly inside-train domain randomization for cross-load + sensor-stress invariance."""
    B, C, L = x.shape
    out = x.clone()
    # 1. Random circular angular phase shift (order-domain shift invariance!)
    shift = int(torch.randint(0, L, (1,)).item())
    if shift > 0:
        out = torch.roll(out, shifts=shift, dims=-1)
    # 2. Random per-channel gain jitter (load invariance)
    gain = 0.85 + 0.30 * torch.rand((B, C, 1), device=x.device, dtype=x.dtype)
    out = out * gain
    if stress_aug:
        # 3. Additive Gaussian noise on 55% of training examples (SNR in [0, 15] dB)
        n_mask = (torch.rand((B, 1, 1), device=x.device) < 0.55).to(x.dtype)
        snr_db = torch.rand((B, 1, 1), device=x.device, dtype=x.dtype) * 15.0
        sigma = 10.0 ** (-snr_db / 20.0)
        out = out + n_mask * sigma * torch.randn_like(out)
        # 4. Coordinated sensor-channel dropout (zeros both waveform ch c and envelope ch c+8!)
        if C == 16:
            d_mask = (torch.rand((B, 8, 1), device=x.device) < 0.22).to(x.dtype)
            d_mask_16 = torch.cat([d_mask, d_mask], dim=1)
            apply_d = (torch.rand((B, 1, 1), device=x.device) < 0.55).to(x.dtype)
            out = out * (1.0 - apply_d * d_mask_16)
    return out


def _copy_bn_stats(model: nn.Module) -> dict:
    return {
        name: (m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
        for name, m in model.named_modules()
        if isinstance(m, nn.BatchNorm1d)
    }


def _restore_bn_stats(model: nn.Module, stats: dict) -> None:
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm1d):
            rm, rv, nb = stats[name]
            m.running_mean.copy_(rm)
            m.running_var.copy_(rv)
            m.num_batches_tracked.copy_(nb)


def _adapt_bn_unsupervised(model: nn.Module, Xe: np.ndarray, device: torch.device, batch_size: int = 128) -> None:
    """Zero-label Adaptive Batch Normalization (AdaBN, Li et al. 2018) on unlabeled target stream."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.reset_running_stats()
            m.momentum = None  # Exact cumulative mean/var over unlabeled target domain
            m.train()
        else:
            m.eval()
    use_bf16 = device.type == "cuda"
    with torch.no_grad():
        for start in range(0, len(Xe), batch_size):
            xb = torch.from_numpy(Xe[start:start + batch_size].astype(np.float32)).to(device)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(xb)
            else:
                _ = model(xb)
    model.eval()


def train_and_predict_cnn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval_list: list[np.ndarray],
    model_type: str = "order_se_resnet",
    n_classes: int = 5,
    epochs: int = 24,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    stress_aug: bool = True,
    adabn: bool = False,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> list[np.ndarray]:
    """Train 1D CNN strictly on X_tr, y_tr and return softmax probabilities for each eval array."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if model_type == "order_se_resnet":
        model: nn.Module = OrderEnvelopeSEResNet(in_channels=X_tr.shape[1], n_classes=n_classes).to(device)
    else:
        model = Vanilla1DCNN(in_channels=X_tr.shape[1], n_classes=n_classes).to(device)

    X_gpu = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    y_gpu = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    N_tr = X_gpu.shape[0]
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_bf16 = device.type == "cuda"

    model.train()
    for _ep in range(epochs):
        perm = torch.randperm(N_tr, generator=g, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            xb = X_gpu[idx]
            yb = y_gpu[idx]
            if model_type == "order_se_resnet":
                xb = _augment_order_batch(xb, stress_aug=stress_aug)
            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                    loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    src_bn = _copy_bn_stats(model)
    probs_out = []
    for Xe in X_eval_list:
        _restore_bn_stats(model, src_bn)
        if adabn:
            _adapt_bn_unsupervised(model, Xe, device=device, batch_size=batch_size)
        else:
            model.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(Xe), 128):
                xb = torch.from_numpy(Xe[start:start + 128].astype(np.float32)).to(device)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(xb)
                else:
                    lg = model(xb)
                preds.append(F.softmax(lg.float(), dim=-1).cpu().numpy())
        probs_out.append(np.concatenate(preds, axis=0).astype(np.float64))
    return probs_out
