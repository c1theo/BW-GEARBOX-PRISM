"""Strictly Per-Window Isolated Order-Normalized Cyclostationary & Envelope-Spectrum Physics.

Every transformation operates strictly on a single window x of shape (2048, 8) with
its tachometer shaft frequency shaft_hz (20.0 or 30.0 Hz), guaranteeing bit-exact
0.000000e+00 cross-window isolation under hostile +1e9 corruption of all other windows.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from typing import Tuple

import numpy as np
from scipy.signal import hilbert

FS_HZ = 5120.0
N_REVS = 8
PTS_PER_REV = 128
ORDER_LEN = N_REVS * PTS_PER_REV  # 1024 samples -> 0.125X exact order resolution, Nyquist 64X
EPS = 1e-12


def _safe_skew_kurt(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized zero-warning skewness and excess kurtosis along axis=0 for (L, C)."""
    mu = np.mean(x, axis=0, keepdims=True)
    xc = x - mu
    m2 = np.mean(xc * xc, axis=0)
    valid = m2 > 1e-24
    std = np.sqrt(np.where(valid, m2, 1.0))
    z = xc / std[None, :]
    skew = np.where(valid, np.mean(z * z * z, axis=0), 0.0)
    kurt = np.where(valid, np.mean((z * z) ** 2, axis=0) - 3.0, 0.0)
    return skew, kurt


def apply_sensor_stress_single(
    x_win: np.ndarray,
    ch_std_tr: np.ndarray,
    rng: np.random.Generator,
    snr_db: float = 0.0,
    dropout_p: float = 0.20,
) -> np.ndarray:
    """Strictly per-window isolated Protocol B sensor stress (0 dB noise + 20% channel dropout).

    Uses ONLY training-regime channel std (ch_std_tr) for noise scaling; zero test-window stats.
    """
    out = x_win.astype(np.float64, copy=True)
    noise_scale = ch_std_tr.astype(np.float64) * (10.0 ** (-snr_db / 20.0))
    noise = rng.standard_normal(out.shape) * noise_scale[None, :]
    out += noise
    drop_mask = rng.random(out.shape[1]) < dropout_p
    if np.all(drop_mask):
        drop_mask[int(rng.integers(0, out.shape[1]))] = False
    out[:, drop_mask] = 0.0
    return out.astype(np.float32)


def apply_sensor_stress_batch(
    X: np.ndarray,
    ch_std_tr: np.ndarray,
    seed: int = 2026,
    snr_db: float = 0.0,
    dropout_p: float = 0.20,
) -> np.ndarray:
    """Apply Protocol B sensor stress strictly per-window using deterministic per-index seeds."""
    N = X.shape[0]
    out = np.empty_like(X, dtype=np.float32)
    for i in range(N):
        rng = np.random.default_rng(seed + i * 1009)
        out[i] = apply_sensor_stress_single(X[i], ch_std_tr, rng, snr_db=snr_db, dropout_p=dropout_p)
    return out


def resample_window_to_order(x_win: np.ndarray, shaft_hz: float, fs_hz: float = FS_HZ) -> np.ndarray:
    """Resample (L, 8) time-domain window into exact N_REVS=8 shaft revolutions (ORDER_LEN=1024, 8)."""
    L, C = x_win.shape
    span_samples = (N_REVS / float(shaft_hz)) * fs_hz
    span_samples = min(span_samples, float(L - 1))
    # Use prefix [0, span_samples] uniformly sampled at ORDER_LEN points
    t_old = np.arange(L, dtype=np.float64)
    t_new = np.linspace(0.0, span_samples, ORDER_LEN, endpoint=False, dtype=np.float64)
    # Vectorized linear interpolation across all 8 channels
    idx0 = np.floor(t_new).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, L - 1)
    frac = (t_new - idx0)[:, None]
    x64 = x_win.astype(np.float64, copy=False)
    return (1.0 - frac) * x64[idx0] + frac * x64[idx1]


def compute_order_envelope(x_win: np.ndarray, shaft_hz: float, fs_hz: float = FS_HZ) -> np.ndarray:
    """High-frequency structural resonance bandpass [600, 2200] Hz -> Hilbert envelope -> order grid."""
    L, C = x_win.shape
    x64 = x_win.astype(np.float64, copy=False)
    x64 = x64 - np.mean(x64, axis=0, keepdims=True)
    # Zero-phase FFT bandpass [600, 2200] Hz (physical housing resonance band, speed-invariant!)
    freqs = np.fft.rfftfreq(L, d=1.0 / fs_hz)
    spec = np.fft.rfft(x64, axis=0)
    bp_mask = (freqs >= 600.0) & (freqs <= 2200.0)
    spec_bp = spec * bp_mask[:, None]
    x_bp = np.fft.irfft(spec_bp, n=L, axis=0)
    env = np.abs(hilbert(x_bp, axis=0))
    return resample_window_to_order(env, shaft_hz, fs_hz=fs_hz)


def build_order_tensor_single(x_win: np.ndarray, shaft_hz: float) -> np.ndarray:
    """Build 16-channel (16, 1024) scale-invariant order-domain + Hilbert-envelope tensor for CNN."""
    x_ord = resample_window_to_order(x_win, shaft_hz)      # (1024, 8)
    e_ord = compute_order_envelope(x_win, shaft_hz)        # (1024, 8)

    # Strictly per-channel scale-invariant z-score (zeroed channel stays 0.0 -> signals dropout!)
    def _norm(arr: np.ndarray) -> np.ndarray:
        mu = np.mean(arr, axis=0, keepdims=True)
        sd = np.std(arr, axis=0, keepdims=True)
        active = sd > 1e-9
        return np.where(active, (arr - mu) / np.where(active, sd, 1.0), 0.0)

    x_n = _norm(x_ord)
    e_n = _norm(e_ord)
    out = np.concatenate([x_n.T, e_n.T], axis=0)  # (16, 1024)
    return np.clip(out, -12.0, 12.0).astype(np.float32)


def build_order_tensors_batch(X: np.ndarray, shaft_hz: np.ndarray) -> np.ndarray:
    N = X.shape[0]
    out = np.empty((N, 16, ORDER_LEN), dtype=np.float32)
    for i in range(N):
        out[i] = build_order_tensor_single(X[i], float(shaft_hz[i]))
    return out


def extract_raw_features_single(x_win: np.ndarray) -> np.ndarray:
    """Baseline fixed-Hz raw time-frequency statistics (88-D = 11 features x 8 channels)."""
    x = x_win.astype(np.float64, copy=False)
    L, C = x.shape
    mu = np.mean(x, axis=0)
    sd = np.std(x, axis=0)
    rms = np.sqrt(np.mean(x * x, axis=0))
    p2p = np.max(x, axis=0) - np.min(x, axis=0)
    skew, kurt = _safe_skew_kurt(x)
    crest = np.max(np.abs(x), axis=0) / (rms + EPS)

    # Fixed-Hz FFT power bands (non-order-normalized!)
    freqs = np.fft.rfftfreq(L, d=1.0 / FS_HZ)
    psd = np.abs(np.fft.rfft(x - mu[None, :], axis=0)) ** 2 / float(L)
    bands = [(0.0, 100.0), (100.0, 500.0), (500.0, 1200.0), (1200.0, 2560.0)]
    b_feats = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        b_feats.append(np.log1p(np.sum(psd[m], axis=0)))
    feats = np.stack([mu, sd, rms, p2p, skew, kurt, crest] + b_feats, axis=1)  # (8, 11)
    return feats.reshape(-1).astype(np.float32)


def extract_raw_features_batch(X: np.ndarray) -> np.ndarray:
    N = X.shape[0]
    out = np.empty((N, 88), dtype=np.float32)
    for i in range(N):
        out[i] = extract_raw_features_single(X[i])
    return out


def extract_order_physics_single(x_win: np.ndarray, shaft_hz: float) -> np.ndarray:
    """OP-22B Dual-Domain Order-Normalized Cyclostationary, Envelope & Resonance Physics (396-D).

    Strictly per-window isolated (0.000000e+00 cross-window drift):
      - 224-D: Per-channel shaft-order PSD bands (8), order spectral shape (6),
               Hilbert structural-resonance envelope order bands & shape (8),
               normalized TKEO & impulsiveness (5), active-channel flag (1) x 8 channels.
      - 28-D:  Cross-axis planetary & parallel triaxial directional energy ratios,
               correlations, order-domain spectral coherences, inter-stage transfer ratios,
               and per-channel relative log-RMS dropout diagnostics.
      - 144-D: Per-channel fixed-Hz structural resonance log-spectral bands (16 log-spaced
               bands in [10, 2560] Hz on unit-RMS signal) + log1p(RMS) + log1p(p2p) (18 x 8).
               Captures speed-invariant housing structural resonances alongside RPM-tracked
               gear-mesh and bearing defect orders.
    """
    x_ord = resample_window_to_order(x_win, shaft_hz)      # (1024, 8)
    e_ord = compute_order_envelope(x_win, shaft_hz)        # (1024, 8)
    L, C = x_ord.shape

    # Demean
    xc = x_ord - np.mean(x_ord, axis=0, keepdims=True)
    ec = e_ord - np.mean(e_ord, axis=0, keepdims=True)
    rms = np.sqrt(np.mean(xc * xc, axis=0))
    active = (rms > 1e-9).astype(np.float64)

    # 1. Order-Domain PSD (exact 0.125X resolution, 0..64X)
    orders = np.fft.rfftfreq(L, d=1.0 / float(PTS_PER_REV))  # 0.0, 0.125, ..., 64.0
    spec_x = np.fft.rfft(xc, axis=0)
    psd_x = (np.abs(spec_x) ** 2)
    tot_x = np.sum(psd_x[1:], axis=0) + EPS
    p_x = psd_x / tot_x[None, :]  # Scale-invariant normalized spectrum!

    ord_bands = [
        (0.25, 0.9), (0.9, 1.5), (1.5, 3.5), (3.5, 8.5),
        (8.5, 16.5), (16.5, 28.5), (28.5, 44.5), (44.5, 64.1),
    ]
    ob_feats = [np.sum(p_x[(orders >= lo) & (orders < hi)], axis=0) for lo, hi in ord_bands]

    # Order spectral shape descriptors (100% scale-invariant)
    ord_pos = orders[1:]
    p_pos = p_x[1:]
    p_pos_norm = p_pos / (np.sum(p_pos, axis=0, keepdims=True) + EPS)
    centroid = np.sum(ord_pos[:, None] * p_pos_norm, axis=0) / 64.0
    bw = np.sqrt(np.sum(((ord_pos[:, None] - centroid[None, :] * 64.0) ** 2) * p_pos_norm, axis=0)) / 64.0
    spec_ent = -np.sum(p_pos_norm * np.log(p_pos_norm + EPS), axis=0) / np.log(float(len(ord_pos)))
    spec_flat = np.exp(np.mean(np.log(p_pos_norm + EPS), axis=0)) / (np.mean(p_pos_norm, axis=0) + EPS)
    peak_ord = ord_pos[np.argmax(p_pos, axis=0)] / 64.0
    # Harmonic comb energy at integer shaft orders 1X..32X (bins 8, 16, ..., 256 +/- 1)
    harm_mask = np.zeros_like(orders, dtype=bool)
    for h in range(1, 33):
        b = h * N_REVS
        harm_mask[max(1, b - 1): min(len(orders), b + 2)] = True
    harm_ratio = np.sum(p_x[harm_mask], axis=0)

    # 2. Hilbert Envelope Order Spectrum (Cyclostationary Demodulation!)
    spec_e = np.fft.rfft(ec, axis=0)
    psd_e = np.abs(spec_e) ** 2
    tot_e = np.sum(psd_e[1:], axis=0) + EPS
    p_e = psd_e / tot_e[None, :]
    env_bands = [(0.25, 0.9), (0.9, 2.5), (2.5, 6.5), (6.5, 14.5), (14.5, 32.5)]
    eb_feats = [np.sum(p_e[(orders >= lo) & (orders < hi)], axis=0) for lo, hi in env_bands]
    _, env_kurt = _safe_skew_kurt(e_ord)
    env_rms = np.sqrt(np.mean(e_ord * e_ord, axis=0))
    env_crest = np.max(e_ord, axis=0) / (env_rms + EPS)
    pe_pos = p_e[1:] / (np.sum(p_e[1:], axis=0, keepdims=True) + EPS)
    env_ent = -np.sum(pe_pos * np.log(pe_pos + EPS), axis=0) / np.log(float(len(ord_pos)))

    # 3. Scale-Invariant Impulsiveness & Teager-Kaiser Energy Operator (TKEO)
    var_x = np.mean(xc * xc, axis=0) + EPS
    tkeo = (xc[1:-1] ** 2 - xc[:-2] * xc[2:]) / var_x[None, :]
    tkeo_mean = np.mean(np.abs(tkeo), axis=0)
    _, tkeo_kurt = _safe_skew_kurt(tkeo)
    skew_x, kurt_x = _safe_skew_kurt(xc)
    crest_x = np.max(np.abs(xc), axis=0) / (rms + EPS)

    per_ch_list = (
        ob_feats
        + [centroid, bw, spec_ent, spec_flat, peak_ord, harm_ratio]
        + eb_feats
        + [np.clip(env_kurt, -10.0, 50.0), np.clip(env_crest, 0.0, 20.0), env_ent]
        + [np.clip(tkeo_mean, 0.0, 50.0), np.clip(tkeo_kurt, -10.0, 50.0),
           np.clip(skew_x, -10.0, 10.0), np.clip(kurt_x, -10.0, 50.0), np.clip(crest_x, 0.0, 20.0), active]
    )
    per_ch = np.stack(per_ch_list, axis=1)  # (8, 28) = 224-D
    per_ch[:, :-1] *= active[:, None]

    # 4. Cross-Axis Triaxial Coherence & Scale-Invariant Energy-Transfer Ratios (28-D)
    cross_feats = []
    mesh_mask = (orders >= 1.0) & (orders <= 32.0)
    for trio in [(1, 2, 3), (5, 6, 7)]:
        a, b, c = trio
        e_trio = np.array([var_x[a], var_x[b], var_x[c]]) * np.array([active[a], active[b], active[c]])
        e_sum = float(np.sum(e_trio)) + EPS
        cross_feats.extend((e_trio / e_sum).tolist())
        for u, v in [(a, b), (a, c), (b, c)]:
            if active[u] > 0.5 and active[v] > 0.5:
                corr = float(np.mean(xc[:, u] * xc[:, v]) / (rms[u] * rms[v] + EPS))
                su = np.abs(spec_x[mesh_mask, u])
                sv = np.abs(spec_x[mesh_mask, v])
                coh = float(np.dot(su, sv) / (np.linalg.norm(su) * np.linalg.norm(sv) + EPS))
            else:
                corr, coh = 0.0, 0.0
            cross_feats.extend([corr, coh])
    e_plan = float(np.sum(var_x[[1, 2, 3]] * active[[1, 2, 3]])) + EPS
    e_par = float(np.sum(var_x[[5, 6, 7]] * active[[5, 6, 7]])) + EPS
    e_mot = float(var_x[0] * active[0]) + EPS
    cross_feats.append(float(np.clip(np.log((e_plan + EPS) / (e_par + EPS)), -10.0, 10.0)))
    cross_feats.append(float(np.clip(np.log((e_mot + EPS) / (e_plan + EPS)), -10.0, 10.0)))

    act_rms = rms[active > 0.5]
    med_rms = float(np.median(act_rms)) if len(act_rms) > 0 else 1.0
    rel_log_rms = np.where(active > 0.5, np.clip(np.log((rms + EPS) / (med_rms + EPS)), -8.0, 8.0), -10.0)
    cross_feats.extend(rel_log_rms.tolist())

    # 5. Fixed-Hz Structural Resonance Bands on unit-RMS window + log-energy (144-D = 18 x 8)
    xw = x_win.astype(np.float64, copy=False)
    xw_c = xw - np.mean(xw, axis=0, keepdims=True)
    rms_raw = np.sqrt(np.mean(xw_c * xw_c, axis=0))
    p2p_raw = np.max(xw, axis=0) - np.min(xw, axis=0)
    act_raw = (rms_raw > 1e-9).astype(np.float64)
    xn = np.where(act_raw[None, :] > 0.5, xw_c / (rms_raw[None, :] + EPS), 0.0)
    freqs_raw = np.fft.rfftfreq(len(xw), d=1.0 / FS_HZ)
    psd_raw = np.abs(np.fft.rfft(xn, axis=0)) ** 2
    psd_raw = psd_raw / (np.sum(psd_raw[1:], axis=0, keepdims=True) + EPS)
    f_edges = np.geomspace(10.0, 2560.0, 17)
    res_bands = [
        np.log1p(100.0 * np.sum(psd_raw[(freqs_raw >= f_edges[b]) & (freqs_raw < f_edges[b + 1])], axis=0))
        * act_raw
        for b in range(16)
    ]
    res_block = np.stack(res_bands, axis=1).reshape(-1)  # (8, 16) = 128-D (100% scale-invariant!)
    log_rms = np.where(act_raw > 0.5, np.log(rms_raw + 1e-6), -14.0)
    log_p2p = np.where(act_raw > 0.5, np.log(p2p_raw + 1e-6), -14.0)

    out = np.concatenate([
        per_ch.reshape(-1),
        np.asarray(cross_feats, dtype=np.float64),
        res_block,
        log_rms,
        log_p2p,
    ])
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32)  # 224 + 28 + 128 + 16 = 396-D (first 380-D 100% scale-invariant!)


def extract_order_physics_batch(X: np.ndarray, shaft_hz: np.ndarray) -> np.ndarray:
    N = X.shape[0]
    out = np.empty((N, 396), dtype=np.float32)
    for i in range(N):
        out[i] = extract_order_physics_single(X[i], float(shaft_hz[i]))
    return out
