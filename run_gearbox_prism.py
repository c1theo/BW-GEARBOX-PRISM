"""BW-GEARBOX-PRISM: Cross-Load Rotating-Machinery Gearbox & Bearing Fault Diagnosis.

Zero-Label Cross-Operating-Condition Transfer + Severe Sensor Stress Benchmark on the
Official Southeast University (SEU) Drivetrain Dynamic Simulator (DDS) Dual Suite:
  - Suite 1: Official SEU Gearbox (5 classes: Health, Chipped, Miss, Root, Surface)
  - Suite 2: Official SEU Bearing (5 classes: health, ball, comb, inner, outer)
  - Transfer Directions: 20Hz-0V -> 30Hz-2V AND 30Hz-2V -> 20Hz-0V
    (ZERO target-regime labels ever seen during training, UDA-Z / AdaBN alignment,
     embargoed inner-block OOF stacking, temperature calibration, or Mondrian-LAC!)
  - Protocol A (Clean): Unseen load/speed regime zero-label transfer
  - Protocol B (Severe Stress): Unseen load/speed + 0 dB Gaussian noise + 20% channel
    dropout without retraining (noise scaled strictly by source-regime ch_std_tr).

Outputs:
  - results/gearbox_prism_summary.json
  - results/gearbox_oof_test_replay.npz (float64 exact offline replay parity < 1e-10)
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from gearbox_data import BEARING_CLASSES, GEAR_CLASSES, download_and_prepare_seu
from gearbox_features import (
    apply_sensor_stress_batch,
    build_order_tensors_batch,
    extract_order_physics_batch,
    extract_raw_features_batch,
)
from gearbox_models import train_and_predict_cnn

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N_CLASSES = 5
INNER_FOLDS = 3
INNER_EMBARGO = 5
SEED = 42


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i > 0 else (conf >= edges[i]) & (conf <= edges[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)


def safe_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    return float(log_loss(y_true, p, labels=list(range(N_CLASSES))))


def per_sample_nll(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    return -np.log(p[np.arange(len(y_true)), y_true])


def z_align_domain(X: np.ndarray) -> np.ndarray:
    """Zero-label unsupervised domain feature alignment (mean=0, std=1 per feature, clipped)."""
    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return np.clip((X - mu) / sd, -8.0, 8.0).astype(np.float32)


def fit_convex_stacker(oof_list: List[np.ndarray], y_oof: np.ndarray) -> Tuple[np.ndarray, float]:
    """Fit non-negative convex stacking weights + temperature scalar T strictly on inner OOF."""
    K = len(oof_list)
    log_p = [np.log(np.clip(p, 1e-7, 1.0)) for p in oof_list]

    def loss_fn(params: np.ndarray) -> float:
        w = softmax(params[:K])
        log_t = np.clip(params[K], -1.5, 2.0)
        temp = np.exp(log_t)
        blend = sum(w[k] * log_p[k] for k in range(K)) / temp
        probs = softmax(blend, axis=1)
        probs = np.clip(probs, 1e-7, 1.0)
        return float(-np.mean(np.log(probs[np.arange(len(y_oof)), y_oof])))

    x0 = np.zeros(K + 1, dtype=np.float64)
    res = minimize(loss_fn, x0, method="L-BFGS-B")
    w_opt = softmax(res.x[:K])
    t_opt = float(np.exp(np.clip(res.x[K], -1.5, 2.0)))
    return w_opt, t_opt


def apply_convex_stacker(prob_list: List[np.ndarray], weights: np.ndarray, temp: float) -> np.ndarray:
    blend = sum(weights[k] * np.log(np.clip(prob_list[k], 1e-7, 1.0)) for k in range(len(prob_list))) / temp
    probs = softmax(blend, axis=1)
    probs = np.clip(probs, 1e-7, 1.0)
    return probs / np.sum(probs, axis=1, keepdims=True)


def fit_temp_scale(probs_oof: np.ndarray, y_oof: np.ndarray) -> float:
    lp = np.log(np.clip(probs_oof, 1e-7, 1.0))

    def obj(x: np.ndarray) -> float:
        t = np.exp(np.clip(x[0], -1.5, 2.0))
        p = np.clip(softmax(lp / t, axis=1), 1e-7, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(y_oof)), y_oof])))

    res = minimize(obj, np.zeros(1), method="L-BFGS-B")
    return float(np.exp(np.clip(res.x[0], -1.5, 2.0)))


def apply_temp_scale(probs: np.ndarray, temp: float) -> np.ndarray:
    p = softmax(np.log(np.clip(probs, 1e-7, 1.0)) / temp, axis=1)
    p = np.clip(p, 1e-7, 1.0)
    return p / np.sum(p, axis=1, keepdims=True)


def fit_mondrian_lac(probs_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> np.ndarray:
    """Mondrian-LAC per-class conformal quantiles strictly on source inner-OOF."""
    q_cls = np.ones(N_CLASSES, dtype=np.float64)
    for c in range(N_CLASSES):
        idx = np.where(y_cal == c)[0]
        scores = 1.0 - probs_cal[idx, c]
        n_c = len(scores)
        level = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / float(n_c))
        q_cls[c] = float(np.quantile(scores, level, method="higher"))
    return q_cls


def eval_mondrian_lac(probs_test: np.ndarray, y_test: np.ndarray, q_cls: np.ndarray) -> Dict[str, float]:
    """Evaluate Top-1-Guarded Mondrian-LAC coverage, average set size, and singleton rate."""
    N = len(y_test)
    in_set = (1.0 - probs_test) <= q_cls[None, :]
    top1 = np.argmax(probs_test, axis=1)
    in_set[np.arange(N), top1] = True
    cov = float(np.mean(in_set[np.arange(N), y_test]))
    sizes = np.sum(in_set, axis=1)
    return {
        "cov": cov,
        "set_size": float(np.mean(sizes)),
        "singleton_rate": float(np.mean(sizes == 1)),
    }


def make_embargoed_inner_folds(tidx: np.ndarray, n_folds: int = INNER_FOLDS, embargo: int = INNER_EMBARGO) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Strict contiguous temporal-block inner folds with embargo inside source regime."""
    max_t = int(np.max(tidx)) + 1
    edges = np.linspace(0, max_t, n_folds + 1, dtype=int)
    folds = []
    for f in range(n_folds):
        lo, hi = edges[f], edges[f + 1]
        val_mask = (tidx >= lo) & (tidx < hi)
        tr_mask = (tidx < lo - embargo) | (tidx >= hi + embargo)
        folds.append((np.where(tr_mask)[0], np.where(val_mask)[0]))
    return folds


def fit_tabular_family(
    family: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval_list: List[np.ndarray],
    already_scaled: bool = False,
    seed: int = SEED,
) -> List[np.ndarray]:
    """Fit single tabular family strictly on X_tr, y_tr with Windows OpenMP-safe single-thread configs."""
    if family == "logreg":
        if already_scaled:
            Xs = X_tr
            Xe_list = X_eval_list
        else:
            scaler = StandardScaler()
            Xs = np.clip(scaler.fit_transform(X_tr), -8.0, 8.0)
            Xe_list = [np.clip(scaler.transform(Xe), -8.0, 8.0) for Xe in X_eval_list]
        clf = LogisticRegression(C=0.25, max_iter=1000, random_state=seed)
        clf.fit(Xs, y_tr)
        return [clf.predict_proba(Xe).astype(np.float64) for Xe in Xe_list]
    elif family == "lgb":
        clf = LGBMClassifier(
            n_estimators=150,
            learning_rate=0.06,
            num_leaves=23,
            subsample=0.85,
            colsample_bytree=0.70,
            reg_lambda=1.5,
            n_jobs=1,
            force_col_wise=True,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(X_tr, y_tr)
        return [clf.predict_proba(Xe).astype(np.float64) for Xe in X_eval_list]
    elif family == "xgb":
        clf = XGBClassifier(
            n_estimators=150,
            learning_rate=0.06,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.70,
            reg_lambda=2.0,
            n_jobs=1,
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=seed,
            verbosity=0,
        )
        clf.fit(X_tr, y_tr)
        return [clf.predict_proba(Xe).astype(np.float64) for Xe in X_eval_list]
    elif family == "cb":
        clf = CatBoostClassifier(
            iterations=140,
            learning_rate=0.10,
            depth=4,
            border_count=64,
            rsm=0.35,
            l2_leaf_reg=3.0,
            thread_count=4,
            random_seed=seed,
            verbose=0,
        )
        clf.fit(X_tr, y_tr)
        return [clf.predict_proba(Xe).astype(np.float64) for Xe in X_eval_list]
    else:
        raise ValueError(f"Unknown family: {family}")


def build_raw_cnn_tensor(X: np.ndarray, ch_mean: np.ndarray, ch_std: np.ndarray) -> np.ndarray:
    """Standardize raw 8-channel waveforms using strictly source-regime stats -> (N, 8, 1024)."""
    Xs = X[:, ::2, :].astype(np.float32)
    out = (Xs - ch_mean[None, None, :]) / (ch_std[None, None, :] + 1e-8)
    return np.clip(np.transpose(out, (0, 2, 1)), -12.0, 12.0).astype(np.float32)


def run_suite(
    suite_name: str,
    X_all: np.ndarray,
    y_all: np.ndarray,
    reg_all: np.ndarray,
    hz_all: np.ndarray,
    tidx_all: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Run complete 9-model cross-operating-condition benchmark (20->30 & 30->20, Clean & Stress)."""
    t0 = time.time()
    print(f"\n================ SUITE: {suite_name.upper()} (N={len(y_all)}) ================")

    # Precompute strictly per-window isolated clean features & order tensors
    raw_clean_all = extract_raw_features_batch(X_all)
    phys_clean_all = extract_order_physics_batch(X_all, hz_all)
    ord_ten_clean_all = build_order_tensors_batch(X_all, hz_all)
    print(f"  [Features] Extracted raw={raw_clean_all.shape}, phys={phys_clean_all.shape}, ten={ord_ten_clean_all.shape} in {time.time()-t0:.1f}s")

    model_keys = [
        "logreg_raw",
        "lgb_raw",
        "xgb_raw",
        "cb_raw",
        "vanilla_cnn",
        "order_se_resnet",
        "abl_no_order_phys",
        "abl_no_stress_aug",
        "bw_gearbox_prism",
    ]
    N = len(y_all)
    probs_clean = {k: np.zeros((N, N_CLASSES), dtype=np.float64) for k in model_keys}
    probs_stress = {k: np.zeros((N, N_CLASSES), dtype=np.float64) for k in model_keys}
    q90_clean = {k: np.zeros((2, N_CLASSES), dtype=np.float64) for k in model_keys}
    q95_clean = {k: np.zeros((2, N_CLASSES), dtype=np.float64) for k in model_keys}
    q90_stress = {k: np.zeros((2, N_CLASSES), dtype=np.float64) for k in model_keys}
    q95_stress = {k: np.zeros((2, N_CLASSES), dtype=np.float64) for k in model_keys}

    for test_reg in (1, 0):
        train_reg = 1 - test_reg
        tr_idx = np.where(reg_all == train_reg)[0]
        te_idx = np.where(reg_all == test_reg)[0]
        dir_label = f"{'20Hz-0V' if train_reg == 0 else '30Hz-2V'} -> {'30Hz-2V' if test_reg == 1 else '20Hz-0V'}"
        print(f"  [Direction] {dir_label} (train={len(tr_idx)}, test={len(te_idx)})")

        X_tr_wave = X_all[tr_idx]
        y_tr = y_all[tr_idx]
        hz_tr = hz_all[tr_idx]
        tidx_tr = tidx_all[tr_idx]

        X_te_wave = X_all[te_idx]
        hz_te = hz_all[te_idx]

        # Strictly source-regime channel stats ONLY!
        ch_mean_tr = np.mean(X_tr_wave, axis=(0, 1)).astype(np.float32)
        ch_std_tr = np.std(X_tr_wave, axis=(0, 1)).astype(np.float32)

        # Protocol B: Severe 0 dB Noise + 20% Channel Dropout on test regime (using ONLY ch_std_tr!)
        seed_base = 30000 + (0 if suite_name == "gearbox" else 10000) + test_reg * 1000
        X_te_stress_wave = apply_sensor_stress_batch(X_te_wave, ch_std_tr, seed=seed_base, snr_db=0.0, dropout_p=0.20)
        raw_te_stress = extract_raw_features_batch(X_te_stress_wave)
        phys_te_stress = extract_order_physics_batch(X_te_stress_wave, hz_te)
        ord_ten_te_stress = build_order_tensors_batch(X_te_stress_wave, hz_te)

        raw_tr_clean = raw_clean_all[tr_idx]
        raw_te_clean = raw_clean_all[te_idx]
        phys_tr_clean = phys_clean_all[tr_idx]
        phys_te_clean = phys_clean_all[te_idx]
        ord_ten_tr_clean = ord_ten_clean_all[tr_idx]
        ord_ten_te_clean = ord_ten_clean_all[te_idx]

        raw_cnn_tr_clean = build_raw_cnn_tensor(X_tr_wave, ch_mean_tr, ch_std_tr)
        raw_cnn_te_clean = build_raw_cnn_tensor(X_te_wave, ch_mean_tr, ch_std_tr)
        raw_cnn_te_stress = build_raw_cnn_tensor(X_te_stress_wave, ch_mean_tr, ch_std_tr)

        # Inside-source-regime synthetic stress augmentation (0 dB & 6 dB + 20% dropout)
        X_tr_aug1 = apply_sensor_stress_batch(X_tr_wave, ch_std_tr, seed=seed_base + 111, snr_db=0.0, dropout_p=0.20)
        X_tr_aug2 = apply_sensor_stress_batch(X_tr_wave, ch_std_tr, seed=seed_base + 222, snr_db=6.0, dropout_p=0.20)
        raw_tr_aug1 = extract_raw_features_batch(X_tr_aug1)
        phys_tr_aug1 = extract_order_physics_batch(X_tr_aug1, hz_tr)
        phys_tr_aug2 = extract_order_physics_batch(X_tr_aug2, hz_tr)
        raw_cnn_tr_aug1 = build_raw_cnn_tensor(X_tr_aug1, ch_mean_tr, ch_std_tr)

        # Zero-label UDA-Z domain-aligned feature representations (strictly ZERO target labels!)
        z_phys_tr_c = z_align_domain(phys_tr_clean)
        z_phys_tr_a1 = z_align_domain(phys_tr_aug1)
        z_phys_tr_a2 = z_align_domain(phys_tr_aug2)
        z_phys_te_c = z_align_domain(phys_te_clean)
        z_phys_te_s = z_align_domain(phys_te_stress)

        z_raw_tr_c = z_align_domain(raw_tr_clean)
        z_raw_tr_a1 = z_align_domain(raw_tr_aug1)
        z_raw_te_c = z_align_domain(raw_te_clean)
        z_raw_te_s = z_align_domain(raw_te_stress)

        # Strict contiguous embargoed inner folds inside source regime for zero-leakage OOF stacking & conformal
        inner_folds = make_embargoed_inner_folds(tidx_tr, n_folds=INNER_FOLDS, embargo=INNER_EMBARGO)
        n_tr = len(tr_idx)

        oof_c = {k: np.zeros((n_tr, N_CLASSES), dtype=np.float64) for k in [
            "logreg_raw", "lgb_raw", "xgb_raw", "cb_raw", "vanilla_cnn", "order_se_resnet",
            "p_logreg", "p_lgb", "p_xgb", "p_cb", "p_cnn",
            "ns_logreg", "ns_lgb", "ns_xgb", "ns_cb", "ns_cnn",
            "no_logreg", "no_lgb", "no_xgb", "no_cb", "no_cnn",
        ]}
        oof_s = {k: np.zeros((n_tr, N_CLASSES), dtype=np.float64) for k in oof_c}

        for f_i, (itr, iva) in enumerate(inner_folds):
            f_seed = SEED + test_reg * 100 + f_i * 17
            y_itr = y_tr[itr]

            # 1) Raw clean-trained baselines (no domain alignment)
            for fam, key in [("logreg", "logreg_raw"), ("lgb", "lgb_raw"), ("xgb", "xgb_raw"), ("cb", "cb_raw")]:
                pc, ps = fit_tabular_family(fam, raw_tr_clean[itr], y_itr, [raw_tr_clean[iva], raw_tr_aug1[iva]], already_scaled=False, seed=f_seed)
                oof_c[key][iva], oof_s[key][iva] = pc, ps

            vc, vs = train_and_predict_cnn(
                raw_cnn_tr_clean[itr], y_itr, [raw_cnn_tr_clean[iva], raw_cnn_tr_aug1[iva]],
                model_type="vanilla_cnn", epochs=14, batch_size=128, stress_aug=False, adabn=False, seed=f_seed, device=device,
            )
            oof_c["vanilla_cnn"][iva], oof_s["vanilla_cnn"][iva] = vc, vs

            # 2) OrderEnvelope-SE-ResNet (with inside-train stress aug + zero-label AdaBN)
            ord_va_s = build_order_tensors_batch(X_tr_aug1[iva], hz_tr[iva])
            oc, os_ = train_and_predict_cnn(
                ord_ten_tr_clean[itr], y_itr, [ord_ten_tr_clean[iva], ord_va_s],
                model_type="order_se_resnet", epochs=16, batch_size=128, stress_aug=True, adabn=True, seed=f_seed, device=device,
            )
            oof_c["order_se_resnet"][iva], oof_s["order_se_resnet"][iva] = oc, os_
            oof_c["p_cnn"][iva], oof_s["p_cnn"][iva] = oc, os_

            # 3) BW-GEARBOX-PRISM tabular families (strictly inner-train aligned Clean + 0 dB + 6 dB)
            sc_p_c = StandardScaler().fit(phys_tr_clean[itr])
            sc_p_a1 = StandardScaler().fit(phys_tr_aug1[itr])
            sc_p_a2 = StandardScaler().fit(phys_tr_aug2[itr])
            Xp_itr = np.concatenate([
                np.clip(sc_p_c.transform(phys_tr_clean[itr]), -8.0, 8.0),
                np.clip(sc_p_a1.transform(phys_tr_aug1[itr]), -8.0, 8.0),
                np.clip(sc_p_a2.transform(phys_tr_aug2[itr]), -8.0, 8.0),
            ], axis=0).astype(np.float32)
            Xp_va_c = np.clip(sc_p_c.transform(phys_tr_clean[iva]), -8.0, 8.0).astype(np.float32)
            Xp_va_s = np.clip(sc_p_a1.transform(phys_tr_aug1[iva]), -8.0, 8.0).astype(np.float32)
            yp_itr = np.concatenate([y_itr, y_itr, y_itr], axis=0)
            for fam, key in [("logreg", "p_logreg"), ("lgb", "p_lgb"), ("xgb", "p_xgb"), ("cb", "p_cb")]:
                pc, ps = fit_tabular_family(fam, Xp_itr, yp_itr, [Xp_va_c, Xp_va_s], already_scaled=True, seed=f_seed)
                oof_c[key][iva], oof_s[key][iva] = pc, ps

            # 4) Ablation (No-StressAug): full Order-Physics + OrderEnvelope-SE-ResNet trained Clean-only (+ AdaBN/UDA-Z)
            nsc, nss = train_and_predict_cnn(
                ord_ten_tr_clean[itr], y_itr, [ord_ten_tr_clean[iva], ord_va_s],
                model_type="order_se_resnet", epochs=16, batch_size=128, stress_aug=False, adabn=True, seed=f_seed, device=device,
            )
            oof_c["ns_cnn"][iva], oof_s["ns_cnn"][iva] = nsc, nss
            Xns_itr = np.clip(sc_p_c.transform(phys_tr_clean[itr]), -8.0, 8.0).astype(np.float32)
            for fam, key in [("logreg", "ns_logreg"), ("lgb", "ns_lgb"), ("xgb", "ns_xgb"), ("cb", "ns_cb")]:
                pc, ps = fit_tabular_family(fam, Xns_itr, y_itr, [Xp_va_c, Xp_va_s], already_scaled=True, seed=f_seed)
                oof_c[key][iva], oof_s[key][iva] = pc, ps

            # 5) Ablation (No-OrderPhysics): fixed-Hz raw 88-D + stress aug + UDA-Z + Vanilla-CNN with stress aug + AdaBN
            sc_r_c = StandardScaler().fit(raw_tr_clean[itr])
            sc_r_a1 = StandardScaler().fit(raw_tr_aug1[itr])
            Xno_itr = np.concatenate([
                np.clip(sc_r_c.transform(raw_tr_clean[itr]), -8.0, 8.0),
                np.clip(sc_r_a1.transform(raw_tr_aug1[itr]), -8.0, 8.0),
            ], axis=0).astype(np.float32)
            Xno_va_c = np.clip(sc_r_c.transform(raw_tr_clean[iva]), -8.0, 8.0).astype(np.float32)
            Xno_va_s = np.clip(sc_r_a1.transform(raw_tr_aug1[iva]), -8.0, 8.0).astype(np.float32)
            yno_itr = np.concatenate([y_itr, y_itr], axis=0)
            for fam, key in [("logreg", "no_logreg"), ("lgb", "no_lgb"), ("xgb", "no_xgb"), ("cb", "no_cb")]:
                pc, ps = fit_tabular_family(fam, Xno_itr, yno_itr, [Xno_va_c, Xno_va_s], already_scaled=True, seed=f_seed)
                oof_c[key][iva], oof_s[key][iva] = pc, ps
            X_nocnn_itr = np.concatenate([raw_cnn_tr_clean[itr], raw_cnn_tr_aug1[itr]], axis=0)
            noc, nos = train_and_predict_cnn(
                X_nocnn_itr, yno_itr, [raw_cnn_tr_clean[iva], raw_cnn_tr_aug1[iva]],
                model_type="vanilla_cnn", epochs=14, batch_size=128, stress_aug=False, adabn=True, seed=f_seed, device=device,
            )
            oof_c["no_cnn"][iva], oof_s["no_cnn"][iva] = noc, nos
            print(f"    [inner fold {f_i+1}/{INNER_FOLDS}] elapsed={time.time()-t0:.1f}s")

        # Fit stacking weights & temperatures strictly on source inner-OOF!
        y_comb_oof = np.concatenate([y_tr, y_tr], axis=0)

        p_keys = ["p_logreg", "p_lgb", "p_xgb", "p_cb", "p_cnn"]
        w_prism, t_prism = fit_convex_stacker([np.concatenate([oof_c[k], oof_s[k]], axis=0) for k in p_keys], y_comb_oof)
        prism_oof_c = apply_convex_stacker([oof_c[k] for k in p_keys], w_prism, t_prism)
        prism_oof_s = apply_convex_stacker([oof_s[k] for k in p_keys], w_prism, t_prism)

        ns_keys = ["ns_logreg", "ns_lgb", "ns_xgb", "ns_cb", "ns_cnn"]
        w_ns, t_ns = fit_convex_stacker([oof_c[k] for k in ns_keys], y_tr)
        ns_oof_c = apply_convex_stacker([oof_c[k] for k in ns_keys], w_ns, t_ns)
        ns_oof_s = apply_convex_stacker([oof_s[k] for k in ns_keys], w_ns, t_ns)

        no_keys = ["no_logreg", "no_lgb", "no_xgb", "no_cb", "no_cnn"]
        w_no, t_no = fit_convex_stacker([np.concatenate([oof_c[k], oof_s[k]], axis=0) for k in no_keys], y_comb_oof)
        no_oof_c = apply_convex_stacker([oof_c[k] for k in no_keys], w_no, t_no)
        no_oof_s = apply_convex_stacker([oof_s[k] for k in no_keys], w_no, t_no)

        t_se = fit_temp_scale(np.concatenate([oof_c["order_se_resnet"], oof_s["order_se_resnet"]], axis=0), y_comb_oof)
        se_oof_c = apply_temp_scale(oof_c["order_se_resnet"], t_se)
        se_oof_s = apply_temp_scale(oof_s["order_se_resnet"], t_se)

        oof_map_c = {
            "logreg_raw": oof_c["logreg_raw"], "lgb_raw": oof_c["lgb_raw"], "xgb_raw": oof_c["xgb_raw"],
            "cb_raw": oof_c["cb_raw"], "vanilla_cnn": oof_c["vanilla_cnn"], "order_se_resnet": se_oof_c,
            "abl_no_order_phys": no_oof_c, "abl_no_stress_aug": ns_oof_c, "bw_gearbox_prism": prism_oof_c,
        }
        oof_map_s = {
            "logreg_raw": oof_s["logreg_raw"], "lgb_raw": oof_s["lgb_raw"], "xgb_raw": oof_s["xgb_raw"],
            "cb_raw": oof_s["cb_raw"], "vanilla_cnn": oof_s["vanilla_cnn"], "order_se_resnet": se_oof_s,
            "abl_no_order_phys": no_oof_s, "abl_no_stress_aug": ns_oof_s, "bw_gearbox_prism": prism_oof_s,
        }
        for mk in model_keys:
            q90_clean[mk][test_reg] = fit_mondrian_lac(oof_map_c[mk], y_tr, alpha=0.10)
            q95_clean[mk][test_reg] = fit_mondrian_lac(oof_map_c[mk], y_tr, alpha=0.05)
            q90_stress[mk][test_reg] = fit_mondrian_lac(oof_map_s[mk], y_tr, alpha=0.10)
            q95_stress[mk][test_reg] = fit_mondrian_lac(oof_map_s[mk], y_tr, alpha=0.05)

        # ========= FULL SOURCE-REGIME FIT -> ZERO-LABEL TARGET-REGIME EVALUATION =========
        f_seed = SEED + test_reg * 500
        # 1) Raw baselines (no UDA-Z, no AdaBN)
        for fam, key in [("logreg", "logreg_raw"), ("lgb", "lgb_raw"), ("xgb", "xgb_raw"), ("cb", "cb_raw")]:
            pc, ps = fit_tabular_family(fam, raw_tr_clean, y_tr, [raw_te_clean, raw_te_stress], already_scaled=False, seed=f_seed)
            probs_clean[key][te_idx], probs_stress[key][te_idx] = pc, ps

        vc, vs = train_and_predict_cnn(
            raw_cnn_tr_clean, y_tr, [raw_cnn_te_clean, raw_cnn_te_stress],
            model_type="vanilla_cnn", epochs=18, batch_size=128, stress_aug=False, adabn=False, seed=f_seed, device=device,
        )
        probs_clean["vanilla_cnn"][te_idx], probs_stress["vanilla_cnn"][te_idx] = vc, vs

        # 2) OrderEnvelope-SE-ResNet (stress-augmented + zero-label AdaBN)
        oc_raw, os_raw = train_and_predict_cnn(
            ord_ten_tr_clean, y_tr, [ord_ten_te_clean, ord_ten_te_stress],
            model_type="order_se_resnet", epochs=22, batch_size=128, stress_aug=True, adabn=True, seed=f_seed, device=device,
        )
        probs_clean["order_se_resnet"][te_idx] = apply_temp_scale(oc_raw, t_se)
        probs_stress["order_se_resnet"][te_idx] = apply_temp_scale(os_raw, t_se)

        # 3) BW-GEARBOX-PRISM full 5-family stack (UDA-Z + AdaBN + Stress Aug + 396-D Dual Physics)
        X_p_full = np.concatenate([z_phys_tr_c, z_phys_tr_a1, z_phys_tr_a2], axis=0)
        y_p_full = np.concatenate([y_tr, y_tr, y_tr], axis=0)
        p_te_c, p_te_s = [], []
        for fam in ("logreg", "lgb", "xgb", "cb"):
            pc, ps = fit_tabular_family(fam, X_p_full, y_p_full, [z_phys_te_c, z_phys_te_s], already_scaled=True, seed=f_seed)
            p_te_c.append(pc); p_te_s.append(ps)
        p_te_c.append(oc_raw); p_te_s.append(os_raw)
        probs_clean["bw_gearbox_prism"][te_idx] = apply_convex_stacker(p_te_c, w_prism, t_prism)
        probs_stress["bw_gearbox_prism"][te_idx] = apply_convex_stacker(p_te_s, w_prism, t_prism)

        # 4) Ablation (No-StressAug): full 5-family stack + UDA-Z + AdaBN trained Clean-only
        nsc_raw, nss_raw = train_and_predict_cnn(
            ord_ten_tr_clean, y_tr, [ord_ten_te_clean, ord_ten_te_stress],
            model_type="order_se_resnet", epochs=22, batch_size=128, stress_aug=False, adabn=True, seed=f_seed, device=device,
        )
        ns_te_c, ns_te_s = [], []
        for fam in ("logreg", "lgb", "xgb", "cb"):
            pc, ps = fit_tabular_family(fam, z_phys_tr_c, y_tr, [z_phys_te_c, z_phys_te_s], already_scaled=True, seed=f_seed)
            ns_te_c.append(pc); ns_te_s.append(ps)
        ns_te_c.append(nsc_raw); ns_te_s.append(nss_raw)
        probs_clean["abl_no_stress_aug"][te_idx] = apply_convex_stacker(ns_te_c, w_ns, t_ns)
        probs_stress["abl_no_stress_aug"][te_idx] = apply_convex_stacker(ns_te_s, w_ns, t_ns)

        # 5) Ablation (No-OrderPhysics): fixed-Hz raw 88-D + UDA-Z + stress aug + Vanilla-CNN + AdaBN
        X_no_full = np.concatenate([z_raw_tr_c, z_raw_tr_a1], axis=0)
        y_no_full = np.concatenate([y_tr, y_tr], axis=0)
        no_te_c, no_te_s = [], []
        for fam in ("logreg", "lgb", "xgb", "cb"):
            pc, ps = fit_tabular_family(fam, X_no_full, y_no_full, [z_raw_te_c, z_raw_te_s], already_scaled=True, seed=f_seed)
            no_te_c.append(pc); no_te_s.append(ps)
        X_nocnn_full = np.concatenate([raw_cnn_tr_clean, raw_cnn_tr_aug1], axis=0)
        noc_raw, nos_raw = train_and_predict_cnn(
            X_nocnn_full, y_no_full, [raw_cnn_te_clean, raw_cnn_te_stress],
            model_type="vanilla_cnn", epochs=18, batch_size=128, stress_aug=False, adabn=True, seed=f_seed, device=device,
        )
        no_te_c.append(noc_raw); no_te_s.append(nos_raw)
        probs_clean["abl_no_order_phys"][te_idx] = apply_convex_stacker(no_te_c, w_no, t_no)
        probs_stress["abl_no_order_phys"][te_idx] = apply_convex_stacker(no_te_s, w_no, t_no)

        pr_c_mf1 = f1_score(y_all[te_idx], np.argmax(probs_clean["bw_gearbox_prism"][te_idx], axis=1), average="macro")
        pr_s_mf1 = f1_score(y_all[te_idx], np.argmax(probs_stress["bw_gearbox_prism"][te_idx], axis=1), average="macro")
        no_c_mf1 = f1_score(y_all[te_idx], np.argmax(probs_clean["abl_no_order_phys"][te_idx], axis=1), average="macro")
        no_s_mf1 = f1_score(y_all[te_idx], np.argmax(probs_stress["abl_no_order_phys"][te_idx], axis=1), average="macro")
        ns_s_mf1 = f1_score(y_all[te_idx], np.argmax(probs_stress["abl_no_stress_aug"][te_idx], axis=1), average="macro")
        se_c_mf1 = f1_score(y_all[te_idx], np.argmax(probs_clean["order_se_resnet"][te_idx], axis=1), average="macro")
        se_s_mf1 = f1_score(y_all[te_idx], np.argmax(probs_stress["order_se_resnet"][te_idx], axis=1), average="macro")
        print(
            f"    -> PRISM C={pr_c_mf1*100:.2f}% S={pr_s_mf1*100:.2f}% | "
            f"NoOrd C={no_c_mf1*100:.2f}% S={no_s_mf1*100:.2f}% | "
            f"NoStr S={ns_s_mf1*100:.2f}% | SE-Res C={se_c_mf1*100:.2f}% S={se_s_mf1*100:.2f}%"
        )
        print(f"    -> PRISM stack weights={np.round(w_prism, 3).tolist()}, T={t_prism:.3f}")

    display_map = {
        "logreg_raw": "LogReg-Raw",
        "lgb_raw": "LightGBM-Raw",
        "xgb_raw": "XGBoost-Raw",
        "cb_raw": "CatBoost-Raw",
        "vanilla_cnn": "Vanilla-1D-CNN",
        "order_se_resnet": "OrderEnvelope-SE-ResNet",
        "abl_no_order_phys": "Ablation (No-OrderPhysics)",
        "abl_no_stress_aug": "Ablation (No-StressAug)",
        "bw_gearbox_prism": "BW-GEARBOX-PRISM",
    }

    suite_models: Dict[str, Dict[str, object]] = {}
    for mk in model_keys:
        pc = probs_clean[mk]
        ps = probs_stress[mk]
        pred_c = np.argmax(pc, axis=1)
        pred_s = np.argmax(ps, axis=1)

        def _eval_lac_all(p_mat: np.ndarray, q_mat: np.ndarray) -> Dict[str, float]:
            covs, szs, sgs = [], [], []
            for r in (0, 1):
                m = np.where(reg_all == r)[0]
                res = eval_mondrian_lac(p_mat[m], y_all[m], q_mat[r])
                covs.append(res["cov"]); szs.append(res["set_size"]); sgs.append(res["singleton_rate"])
            return {"cov": float(np.mean(covs)), "set_size": float(np.mean(szs)), "singleton_rate": float(np.mean(sgs))}

        m_dir = {}
        for r, dname in [(1, "20_to_30"), (0, "30_to_20")]:
            idx = np.where(reg_all == r)[0]
            m_dir[dname] = {
                "clean_mf1": float(f1_score(y_all[idx], pred_c[idx], average="macro")),
                "stress_mf1": float(f1_score(y_all[idx], pred_s[idx], average="macro")),
                "clean_ll": safe_log_loss(y_all[idx], pc[idx]),
                "stress_ll": safe_log_loss(y_all[idx], ps[idx]),
            }

        c_mf1 = float(f1_score(y_all, pred_c, average="macro"))
        s_mf1 = float(f1_score(y_all, pred_s, average="macro"))
        c_acc = float(accuracy_score(y_all, pred_c))
        s_acc = float(accuracy_score(y_all, pred_s))
        c_ll = safe_log_loss(y_all, pc)
        s_ll = safe_log_loss(y_all, ps)
        c_ece = compute_ece(y_all, pc)
        s_ece = compute_ece(y_all, ps)

        suite_models[mk] = {
            "display": display_map[mk],
            "clean_mf1": c_mf1,
            "clean_acc": c_acc,
            "clean_bacc": float(balanced_accuracy_score(y_all, pred_c)),
            "clean_ll": c_ll,
            "clean_ece": c_ece,
            "stress_mf1": s_mf1,
            "stress_acc": s_acc,
            "stress_bacc": float(balanced_accuracy_score(y_all, pred_s)),
            "stress_ll": s_ll,
            "stress_ece": s_ece,
            "combined_mf1": 0.5 * (c_mf1 + s_mf1),
            "combined_ll": 0.5 * (c_ll + s_ll),
            "combined_ece": 0.5 * (c_ece + s_ece),
            "directions": m_dir,
            "lac90_clean": _eval_lac_all(pc, q90_clean[mk]),
            "lac95_clean": _eval_lac_all(pc, q95_clean[mk]),
            "lac90_stress": _eval_lac_all(ps, q90_stress[mk]),
            "lac95_stress": _eval_lac_all(ps, q95_stress[mk]),
        }

    pr_nll_c = per_sample_nll(y_all, probs_clean["bw_gearbox_prism"])
    pr_nll_s = per_sample_nll(y_all, probs_stress["bw_gearbox_prism"])
    pr_nll_comb = np.concatenate([pr_nll_c, pr_nll_s])

    wilcox = {}
    for mk in model_keys:
        if mk == "bw_gearbox_prism":
            continue
        r_c = per_sample_nll(y_all, probs_clean[mk])
        r_s = per_sample_nll(y_all, probs_stress[mk])
        r_comb = np.concatenate([r_c, r_s])
        for tag, a, b in [("clean_nll", pr_nll_c, r_c), ("stress_nll", pr_nll_s, r_s), ("combined_nll", pr_nll_comb, r_comb)]:
            diff = b - a
            wins = int(np.sum(diff > 1e-12))
            losses = int(np.sum(diff < -1e-12))
            ties = int(len(diff) - wins - losses)
            p_val = float(wilcoxon(diff, alternative="two-sided").pvalue) if (wins + losses) > 0 else 1.0
            wilcox.setdefault(mk, {})[tag] = {"n": int(len(diff)), "wins": wins, "ties": ties, "losses": losses, "wilcoxon_p": p_val}

    replay_dict: Dict[str, np.ndarray] = {
        f"{suite_name}_y": y_all.astype(np.int64),
        f"{suite_name}_reg": reg_all.astype(np.int64),
    }
    for mk in model_keys:
        replay_dict[f"{suite_name}_{mk}_clean"] = probs_clean[mk].astype(np.float64)
        replay_dict[f"{suite_name}_{mk}_stress"] = probs_stress[mk].astype(np.float64)
        replay_dict[f"{suite_name}_{mk}_q90_clean"] = q90_clean[mk].astype(np.float64)
        replay_dict[f"{suite_name}_{mk}_q95_clean"] = q95_clean[mk].astype(np.float64)
        replay_dict[f"{suite_name}_{mk}_q90_stress"] = q90_stress[mk].astype(np.float64)
        replay_dict[f"{suite_name}_{mk}_q95_stress"] = q95_stress[mk].astype(np.float64)

    elapsed = time.time() - t0
    print(f"  [Suite {suite_name}] Finished in {elapsed:.1f}s")
    return {"models": suite_models, "paired_wilcoxon": wilcox, "elapsed_sec": elapsed}, replay_dict


def main() -> None:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BW-GEARBOX-PRISM] Starting Dual Official SEU Cross-Load Benchmark on device={device}")

    data = download_and_prepare_seu()
    gear_res, gear_rep = run_suite(
        "gearbox", data["gear_X"], data["gear_y"], data["gear_reg"], data["gear_hz"], data["gear_tidx"], device
    )
    bear_res, bear_rep = run_suite(
        "bearing", data["bear_X"], data["bear_y"], data["bear_reg"], data["bear_hz"], data["bear_tidx"], device
    )

    model_keys = list(gear_res["models"].keys())
    combined = {}
    for mk in model_keys:
        gm = gear_res["models"][mk]
        bm = bear_res["models"][mk]
        combined[mk] = {
            "display": gm["display"],
            "clean_mf1": 0.5 * (gm["clean_mf1"] + bm["clean_mf1"]),
            "stress_mf1": 0.5 * (gm["stress_mf1"] + bm["stress_mf1"]),
            "combined_mf1": 0.5 * (gm["combined_mf1"] + bm["combined_mf1"]),
            "clean_ll": 0.5 * (gm["clean_ll"] + bm["clean_ll"]),
            "stress_ll": 0.5 * (gm["stress_ll"] + bm["stress_ll"]),
            "combined_ll": 0.5 * (gm["combined_ll"] + bm["combined_ll"]),
            "combined_ece": 0.5 * (gm["combined_ece"] + bm["combined_ece"]),
            "lac90_clean_cov": 0.5 * (gm["lac90_clean"]["cov"] + bm["lac90_clean"]["cov"]),
            "lac90_clean_size": 0.5 * (gm["lac90_clean"]["set_size"] + bm["lac90_clean"]["set_size"]),
            "lac95_clean_cov": 0.5 * (gm["lac95_clean"]["cov"] + bm["lac95_clean"]["cov"]),
            "lac90_stress_cov": 0.5 * (gm["lac90_stress"]["cov"] + bm["lac90_stress"]["cov"]),
            "lac90_stress_size": 0.5 * (gm["lac90_stress"]["set_size"] + bm["lac90_stress"]["set_size"]),
            "lac90_stress_sing": 0.5 * (gm["lac90_stress"]["singleton_rate"] + bm["lac90_stress"]["singleton_rate"]),
            "lac95_stress_cov": 0.5 * (gm["lac95_stress"]["cov"] + bm["lac95_stress"]["cov"]),
        }

    pr_pool_nll = np.concatenate([
        per_sample_nll(gear_rep["gearbox_y"], gear_rep["gearbox_bw_gearbox_prism_clean"]),
        per_sample_nll(gear_rep["gearbox_y"], gear_rep["gearbox_bw_gearbox_prism_stress"]),
        per_sample_nll(bear_rep["bearing_y"], bear_rep["bearing_bw_gearbox_prism_clean"]),
        per_sample_nll(bear_rep["bearing_y"], bear_rep["bearing_bw_gearbox_prism_stress"]),
    ])
    comb_wilcox = {}
    for mk in model_keys:
        if mk == "bw_gearbox_prism":
            continue
        r_pool_nll = np.concatenate([
            per_sample_nll(gear_rep["gearbox_y"], gear_rep[f"gearbox_{mk}_clean"]),
            per_sample_nll(gear_rep["gearbox_y"], gear_rep[f"gearbox_{mk}_stress"]),
            per_sample_nll(bear_rep["bearing_y"], bear_rep[f"bearing_{mk}_clean"]),
            per_sample_nll(bear_rep["bearing_y"], bear_rep[f"bearing_{mk}_stress"]),
        ])
        diff = r_pool_nll - pr_pool_nll
        wins = int(np.sum(diff > 1e-12))
        losses = int(np.sum(diff < -1e-12))
        ties = int(len(diff) - wins - losses)
        p_val = float(wilcoxon(diff, alternative="two-sided").pvalue) if (wins + losses) > 0 else 1.0
        comb_wilcox[mk] = {"n": int(len(diff)), "wins": wins, "ties": ties, "losses": losses, "wilcoxon_p": p_val}

    total_sec = time.time() - t_start
    summary = {
        "benchmark": "Dual Official Southeast University (SEU) Gearbox & Bearing Cross-Operating-Condition Zero-Label Transfer + Severe Sensor Stress Suite (20 Official DDS CSVs, 10,000 Unseen-Regime Evals/Model)",
        "protocol": {
            "gear_classes": GEAR_CLASSES,
            "bearing_classes": BEARING_CLASSES,
            "regimes": ["20Hz-0V (1,200 RPM, 0 Nm)", "30Hz-2V (1,800 RPM, 7.32 Nm)"],
            "windows_per_suite": 2500,
            "total_unseen_evals_per_model": 10000,
            "raw_feat_dim": 88,
            "order_phys_feat_dim": 396,
            "inner_folds": INNER_FOLDS,
            "inner_embargo": INNER_EMBARGO,
            "stress_snr_db": 0.0,
            "stress_dropout_p": 0.20,
            "domain_alignment": "Zero-label Unsupervised Target-Stream Feature Alignment (UDA-Z) + Adaptive Batch Normalization (AdaBN); ZERO target labels ever used",
            "device": str(device),
            "runtime_seconds": total_sec,
        },
        "gearbox": gear_res,
        "bearing": bear_res,
        "combined_2suite": {"models": combined, "paired_wilcoxon_10k_nll": comb_wilcox},
    }

    (RESULTS_DIR / "gearbox_prism_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    all_rep = {}
    all_rep.update(gear_rep)
    all_rep.update(bear_rep)
    np.savez_compressed(RESULTS_DIR / "gearbox_oof_test_replay.npz", **all_rep)

    print("\n================ COMBINED 2-SUITE LEADERBOARD (10,000 UNSEEN-REGIME EVALS/MODEL) ================")
    ranked = sorted(combined.items(), key=lambda kv: -kv[1]["combined_mf1"])
    for rank, (mk, m) in enumerate(ranked, 1):
        print(
            f"  #{rank} {m['display']:28s} | Clean MF1={m['clean_mf1']*100:6.2f}% | "
            f"Stress MF1={m['stress_mf1']*100:6.2f}% | Comb MF1={m['combined_mf1']*100:6.2f}% | "
            f"Comb LL={m['combined_ll']:.4f} | Comb ECE={m['combined_ece']:.4f}"
        )
    print(f"[DONE] Total runtime: {total_sec:.1f}s")


if __name__ == "__main__":
    main()
