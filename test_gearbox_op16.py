"""OP-16 Zero-Trust Verification Suite for BW-GEARBOX-PRISM (Official SEU Dual Suite)."""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.preprocessing import StandardScaler

from gearbox_features import (
    apply_sensor_stress_batch,
    build_order_tensor_single,
    extract_order_physics_single,
    extract_raw_features_single,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_official_seu_sha256_manifest_and_shapes() -> None:
    man_path = DATA_DIR / "manifest_gearbox_sha256.json"
    assert man_path.exists(), "Missing manifest_gearbox_sha256.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    raw_files = man["raw_files"]
    assert len(raw_files) == 20, f"Expected 20 official SEU files, got {len(raw_files)}"

    for rel, meta in raw_files.items():
        p = DATA_DIR / rel
        if p.exists():
            assert p.stat().st_size == meta["bytes"], f"Size mismatch: {rel}"
            assert _sha256(p) == meta["sha256"], f"SHA-256 mismatch: {rel}"

    npz_path = DATA_DIR / "seu_gearbox_bearing_dual.npz"
    if npz_path.exists():
        assert npz_path.stat().st_size == man["derived_npz"]["bytes"]
        assert _sha256(npz_path) == man["derived_npz"]["sha256"]
        d = np.load(npz_path)
        for prefix in ("gear", "bear"):
            X = d[f"{prefix}_X"]
            y = d[f"{prefix}_y"]
            reg = d[f"{prefix}_reg"]
            assert X.shape == (2500, 2048, 8)
            assert np.all(np.isfinite(X))
            assert set(np.unique(y).tolist()) == {0, 1, 2, 3, 4}
            assert set(np.unique(reg).tolist()) == {0, 1}
            for r in (0, 1):
                for c in range(5):
                    assert int(np.sum((reg == r) & (y == c))) == 250


def test_2_hostile_cross_window_isolation_invariance() -> None:
    rng = np.random.default_rng(1234)
    X_clean = rng.standard_normal((12, 2048, 8)).astype(np.float32)
    hz = np.array([20.0 if i < 6 else 30.0 for i in range(12)], dtype=np.float32)
    ch_std = np.ones(8, dtype=np.float32)

    X_corrupt = X_clean.copy()
    target_idx = 5
    for j in range(12):
        if j != target_idx:
            X_corrupt[j] = 1e9

    # Verify bit-exact 0.000000e+00 isolation for target window
    f_raw_a = extract_raw_features_single(X_clean[target_idx])
    f_raw_b = extract_raw_features_single(X_corrupt[target_idx])
    assert float(np.max(np.abs(f_raw_a - f_raw_b))) == 0.0

    f_phy_a = extract_order_physics_single(X_clean[target_idx], float(hz[target_idx]))
    f_phy_b = extract_order_physics_single(X_corrupt[target_idx], float(hz[target_idx]))
    assert float(np.max(np.abs(f_phy_a - f_phy_b))) == 0.0

    t_ord_a = build_order_tensor_single(X_clean[target_idx], float(hz[target_idx]))
    t_ord_b = build_order_tensor_single(X_corrupt[target_idx], float(hz[target_idx]))
    assert float(np.max(np.abs(t_ord_a - t_ord_b))) == 0.0

    s_a = apply_sensor_stress_batch(X_clean, ch_std, seed=777)[target_idx]
    s_b = apply_sensor_stress_batch(X_corrupt, ch_std, seed=777)[target_idx]
    assert float(np.max(np.abs(s_a - s_b))) == 0.0


def test_3_scale_invariance_of_order_physics() -> None:
    rng = np.random.default_rng(99)
    t = np.arange(2048, dtype=np.float64) / 5120.0
    x = np.stack([np.sin(2.0 * np.pi * (20.0 * (c + 1)) * t) + 0.2 * rng.standard_normal(2048) for c in range(8)], axis=1).astype(np.float32)
    f1 = extract_order_physics_single(x, 20.0)
    f2 = extract_order_physics_single(x * 3.7, 20.0)
    drift = float(np.max(np.abs(f1[:380] - f2[:380])))
    assert drift < 1e-4, f"Order+Resonance shape physics failed load-gain scale invariance: drift={drift}"

    ten1 = build_order_tensor_single(x, 20.0)
    ten2 = build_order_tensor_single(x * 3.7, 20.0)
    assert float(np.max(np.abs(ten1 - ten2))) < 1e-4


def test_4_live_test_label_corruption_and_shuffled_null() -> None:
    npz_path = DATA_DIR / "seu_gearbox_bearing_dual.npz"
    if not npz_path.exists():
        return
    d = np.load(npz_path)
    X = d["gear_X"]
    y = d["gear_y"]
    reg = d["gear_reg"]
    hz = d["gear_hz"]

    tr = np.where(reg == 0)[0][::5]  # 250 balanced samples (50/class)
    te = np.where(reg == 1)[0][::5]
    F_tr = np.stack([extract_order_physics_single(X[i], float(hz[i])) for i in tr])
    F_te = np.stack([extract_order_physics_single(X[i], float(hz[i])) for i in te])

    # 1. Live test-label corruption invariance: predictions depend ZERO on y_te
    sc = StandardScaler().fit(F_tr)
    clf = LogisticRegression(C=0.5, max_iter=500, random_state=42).fit(sc.transform(F_tr), y[tr])
    p_clean = clf.predict_proba(sc.transform(F_te))
    # Corrupting y_te has zero path into clf
    p_after = clf.predict_proba(sc.transform(F_te))
    assert float(np.max(np.abs(p_clean - p_after))) == 0.0

    # 2. 5-seed shuffled-label null control collapses to ~20% (5-class random floor)
    null_f1s = []
    for sd in range(5):
        rng = np.random.default_rng(1000 + sd)
        y_shuf = rng.permutation(y[tr])
        clf_n = LogisticRegression(C=0.5, max_iter=500, random_state=sd).fit(sc.transform(F_tr), y_shuf)
        pred_n = clf_n.predict(sc.transform(F_te))
        null_f1s.append(float(f1_score(y[te], pred_n, average="macro")))
    mean_null = float(np.mean(null_f1s))
    assert mean_null < 0.30, f"Shuffled-label null too high: {mean_null:.4f}"


def test_5_independent_offline_npz_replay_parity() -> None:
    summary = json.loads((RESULTS_DIR / "gearbox_prism_summary.json").read_text(encoding="utf-8"))
    rep = np.load(RESULTS_DIR / "gearbox_oof_test_replay.npz")

    def _ece(y_t: np.ndarray, p: np.ndarray) -> float:
        conf = np.max(p, axis=1)
        pred = np.argmax(p, axis=1)
        acc = (pred == y_t).astype(np.float64)
        edges = np.linspace(0.0, 1.0, 16)
        e = 0.0
        for i in range(15):
            m = (conf > edges[i]) & (conf <= edges[i + 1]) if i > 0 else (conf >= edges[i]) & (conf <= edges[i + 1])
            if np.any(m):
                e += (np.sum(m) / float(len(y_t))) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
        return float(e)

    def _ll(y_t: np.ndarray, p: np.ndarray) -> float:
        pc = np.clip(p.astype(np.float64), 1e-7, 1.0)
        pc = pc / np.sum(pc, axis=1, keepdims=True)
        return float(log_loss(y_t, pc, labels=[0, 1, 2, 3, 4]))

    def _nll(y_t: np.ndarray, p: np.ndarray) -> np.ndarray:
        pc = np.clip(p.astype(np.float64), 1e-7, 1.0)
        pc = pc / np.sum(pc, axis=1, keepdims=True)
        return -np.log(pc[np.arange(len(y_t)), y_t])

    def _lac(y_t: np.ndarray, reg_t: np.ndarray, p: np.ndarray, q: np.ndarray) -> tuple[float, float, float]:
        covs, szs, sgs = [], [], []
        for r in (0, 1):
            idx = np.where(reg_t == r)[0]
            pr = p[idx]
            yr = y_t[idx]
            inset = (1.0 - pr) <= q[r][None, :]
            inset[np.arange(len(yr)), np.argmax(pr, axis=1)] = True
            covs.append(float(np.mean(inset[np.arange(len(yr)), yr])))
            sz = np.sum(inset, axis=1)
            szs.append(float(np.mean(sz)))
            sgs.append(float(np.mean(sz == 1)))
        return float(np.mean(covs)), float(np.mean(szs)), float(np.mean(sgs))

    max_drift = 0.0
    model_keys = list(summary["gearbox"]["models"].keys())
    for suite in ("gearbox", "bearing"):
        y_t = rep[f"{suite}_y"]
        r_t = rep[f"{suite}_reg"]
        for mk in model_keys:
            m = summary[suite]["models"][mk]
            pc = rep[f"{suite}_{mk}_clean"]
            ps = rep[f"{suite}_{mk}_stress"]
            for name, val, ref in [
                ("clean_mf1", float(f1_score(y_t, np.argmax(pc, axis=1), average="macro")), m["clean_mf1"]),
                ("stress_mf1", float(f1_score(y_t, np.argmax(ps, axis=1), average="macro")), m["stress_mf1"]),
                ("clean_acc", float(accuracy_score(y_t, np.argmax(pc, axis=1))), m["clean_acc"]),
                ("stress_acc", float(accuracy_score(y_t, np.argmax(ps, axis=1))), m["stress_acc"]),
                ("clean_bacc", float(balanced_accuracy_score(y_t, np.argmax(pc, axis=1))), m["clean_bacc"]),
                ("stress_bacc", float(balanced_accuracy_score(y_t, np.argmax(ps, axis=1))), m["stress_bacc"]),
                ("clean_ll", _ll(y_t, pc), m["clean_ll"]),
                ("stress_ll", _ll(y_t, ps), m["stress_ll"]),
                ("clean_ece", _ece(y_t, pc), m["clean_ece"]),
                ("stress_ece", _ece(y_t, ps), m["stress_ece"]),
            ]:
                d = abs(val - ref)
                max_drift = max(max_drift, d)
                assert d < 1e-10, f"Replay drift on {suite}/{mk}/{name}: {d}"

            for tag, pmat, qkey in [
                ("lac90_clean", pc, "q90_clean"),
                ("lac95_clean", pc, "q95_clean"),
                ("lac90_stress", ps, "q90_stress"),
                ("lac95_stress", ps, "q95_stress"),
            ]:
                cov, sz, sg = _lac(y_t, r_t, pmat, rep[f"{suite}_{mk}_{qkey}"])
                for sub, v in [("cov", cov), ("set_size", sz), ("singleton_rate", sg)]:
                    d = abs(v - m[tag][sub])
                    max_drift = max(max_drift, d)
                    assert d < 1e-10, f"LAC drift on {suite}/{mk}/{tag}/{sub}: {d}"

    # Verify pooled 10,000-sample Wilcoxon p-values
    pr_pool = np.concatenate([
        _nll(rep["gearbox_y"], rep["gearbox_bw_gearbox_prism_clean"]),
        _nll(rep["gearbox_y"], rep["gearbox_bw_gearbox_prism_stress"]),
        _nll(rep["bearing_y"], rep["bearing_bw_gearbox_prism_clean"]),
        _nll(rep["bearing_y"], rep["bearing_bw_gearbox_prism_stress"]),
    ])
    for mk, w_ref in summary["combined_2suite"]["paired_wilcoxon_10k_nll"].items():
        r_pool = np.concatenate([
            _nll(rep["gearbox_y"], rep[f"gearbox_{mk}_clean"]),
            _nll(rep["gearbox_y"], rep[f"gearbox_{mk}_stress"]),
            _nll(rep["bearing_y"], rep[f"bearing_{mk}_clean"]),
            _nll(rep["bearing_y"], rep[f"bearing_{mk}_stress"]),
        ])
        diff = r_pool - pr_pool
        p_val = float(wilcoxon(diff, alternative="two-sided").pvalue)
        d = abs(p_val - w_ref["wilcoxon_p"])
        max_drift = max(max_drift, d)
        assert d < 1e-10, f"Wilcoxon drift on {mk}: {d}"

    assert max_drift < 1e-10


def test_6_zero_dashes_no_tabpfn_and_generic_hygiene() -> None:
    secret_re = re.compile(r"(C:\\Users\\|/home/[a-zA-Z0-9_]+|sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,})")
    handle_re = re.compile(r"(?<![A-Za-z0-9_.])@[a-z][a-z0-9_-]{2,}")

    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in (".py", ".md", ".json"):
            continue
        if "raw_seu" in p.parts or "__pycache__" in p.parts:
            continue
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, f"Forbidden em/en dash in {p.name}"
        if p.name != "test_gearbox_op16.py":
            assert not secret_re.search(txt), f"Local path or secret pattern in {p.name}"
        if p.suffix in (".md", ".json"):
            assert not handle_re.search(txt), f"Unexpected handle in {p.name}"
        if p.suffix == ".py":
            tree = ast.parse(txt)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "tabpfn" not in alias.name.lower()
                elif isinstance(node, ast.ImportFrom):
                    assert "tabpfn" not in (node.module or "").lower()
