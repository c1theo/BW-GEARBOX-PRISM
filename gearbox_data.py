"""Official Southeast University (SEU) Gearbox & Bearing Multi-Sensor Corpus Loader.

Downloads verbatim official SEU Drivetrain Dynamic Simulator (DDS) CSV files from:
  https://github.com/cathysiyu/Mechanical-datasets
Pins 64-hex SHA-256 digests of all 20 raw CSV files (10 Gearbox + 10 Bearing) in
data/manifest_gearbox_sha256.json and extracts strictly non-overlapping steady-state
windows into data/seu_gearbox_bearing_dual.npz.

Operating conditions:
  - Regime 0 ("20_0"): 20 Hz shaft frequency (1,200 RPM), 0 V load (0 Nm)
  - Regime 1 ("30_2"): 30 Hz shaft frequency (1,800 RPM), 2 V load (7.32 Nm)

Sampling frequency: fs = 5,120 Hz (DAQ Frequency Limit 2,000 Hz x 2.56).
8 simultaneous channels:
  0: Motor vibration
  1, 2, 3: Planetary gearbox vibration (X, Y, Z)
  4: Motor torque
  5, 6, 7: Parallel gearbox vibration (X, Y, Z)
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw_seu"
MANIFEST_PATH = DATA_DIR / "manifest_gearbox_sha256.json"
CACHE_NPZ = DATA_DIR / "seu_gearbox_bearing_dual.npz"

BASE_URL = "https://raw.githubusercontent.com/cathysiyu/Mechanical-datasets/master/gearbox"
FS_HZ = 5120.0
WIN_LEN = 2048          # 0.40 s -> exactly 8 shaft revs at 20 Hz, 12 shaft revs at 30 Hz
START_OFFSET = 20000    # Skip initial DAQ transient
N_WINDOWS_PER_FILE = 250  # 250 non-overlapping windows = 512,000 samples (< 1,048,560)

GEAR_CLASSES = ["Health", "Chipped", "Miss", "Root", "Surface"]
BEARING_CLASSES = ["health", "ball", "comb", "inner", "outer"]
REGIMES = [("20_0", 20.0, 0.0), ("30_2", 30.0, 2.0)]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_one(args: Tuple[str, Path]) -> Tuple[str, int, str]:
    url, dst = args
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size < 10_000_000:
        tmp = dst.with_suffix(".tmp")
        urllib.request.urlretrieve(url, str(tmp))
        tmp.replace(dst)
    size = dst.stat().st_size
    digest = sha256_file(dst)
    return dst.name, size, digest


def parse_seu_csv(path: Path, start_row: int = START_OFFSET, n_rows: int = N_WINDOWS_PER_FILE * WIN_LEN) -> np.ndarray:
    """Parse an official SEU DDS CSV handling both tab and comma delimiters (ball_20_0 quirk)."""
    data_start_idx = None
    sep = "\t"
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for idx in range(30):
            line = f.readline()
            if not line:
                break
            s = line.strip()
            if s.lower().startswith("data"):
                # Peek next numeric line to detect delimiter
                nxt = f.readline().strip()
                if "," in nxt and "\t" not in nxt:
                    sep = ","
                data_start_idx = idx + 1
                break
    if data_start_idx is None:
        raise RuntimeError(f"Could not locate 'Data' marker in {path}")

    out = np.empty((n_rows, 8), dtype=np.float32)
    collected = 0
    seen_data = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for _ in range(data_start_idx):
            f.readline()
        for line in f:
            if seen_data < start_row:
                seen_data += 1
                continue
            parts = [p for p in line.strip().split(sep) if p]
            if len(parts) < 8:
                continue
            out[collected, 0] = float(parts[0])
            out[collected, 1] = float(parts[1])
            out[collected, 2] = float(parts[2])
            out[collected, 3] = float(parts[3])
            out[collected, 4] = float(parts[4])
            out[collected, 5] = float(parts[5])
            out[collected, 6] = float(parts[6])
            out[collected, 7] = float(parts[7])
            collected += 1
            seen_data += 1
            if collected >= n_rows:
                break
    if collected != n_rows:
        raise RuntimeError(f"Expected {n_rows} rows from {path}, got {collected}")
    if not np.all(np.isfinite(out)):
        raise RuntimeError(f"Non-finite values found in {path}")
    return out


def download_and_prepare_seu(force_rebuild: bool = False) -> Dict[str, np.ndarray]:
    """Download all 20 official SEU CSVs, pin SHA-256 manifest, and build dual-suite NPZ."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, Path, str, int, int, float]] = []
    for cls_idx, cls_name in enumerate(GEAR_CLASSES):
        for reg_idx, (reg_tag, rpm_hz, _load_v) in enumerate(REGIMES):
            fname = f"{cls_name}_{reg_tag}.csv"
            url = f"{BASE_URL}/gearset/{fname}"
            dst = RAW_DIR / "gearset" / fname
            tasks.append((url, dst, "gearset", cls_idx, reg_idx, rpm_hz))

    for cls_idx, cls_name in enumerate(BEARING_CLASSES):
        for reg_idx, (reg_tag, rpm_hz, _load_v) in enumerate(REGIMES):
            fname = f"{cls_name}_{reg_tag}.csv"
            url = f"{BASE_URL}/bearingset/{fname}"
            dst = RAW_DIR / "bearingset" / fname
            tasks.append((url, dst, "bearingset", cls_idx, reg_idx, rpm_hz))

    if CACHE_NPZ.exists() and MANIFEST_PATH.exists() and not force_rebuild:
        d = np.load(CACHE_NPZ)
        return {k: d[k] for k in d.files}

    print(f"[SEU] Downloading/verifying {len(tasks)} official SEU DDS CSV files...")
    dl_args = [(t[0], t[1]) for t in tasks]
    manifest_raw: Dict[str, Dict[str, object]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_download_one, dl_args))
    for (url, dst, suite, cls_idx, reg_idx, rpm_hz), (fname, size, digest) in zip(tasks, results):
        rel = f"raw_seu/{suite}/{fname}"
        manifest_raw[rel] = {
            "url": url,
            "suite": suite,
            "class_idx": cls_idx,
            "regime_idx": reg_idx,
            "shaft_hz": rpm_hz,
            "bytes": size,
            "sha256": digest,
        }
        print(f"  [OK] {rel:36s} | {size:11,d} B | {digest[:16]}...")

    # Parse into strictly non-overlapping windows (N_files * N_WINDOWS_PER_FILE, WIN_LEN, 8)
    g_X, g_y, g_reg, g_hz, g_blk = [], [], [], [], []
    b_X, b_y, b_reg, b_hz, b_blk = [], [], [], [], []

    for (_url, dst, suite, cls_idx, reg_idx, rpm_hz) in tasks:
        arr = parse_seu_csv(dst)  # (N_WINDOWS_PER_FILE * WIN_LEN, 8)
        wins = arr.reshape(N_WINDOWS_PER_FILE, WIN_LEN, 8)
        y_vec = np.full(N_WINDOWS_PER_FILE, cls_idx, dtype=np.int64)
        r_vec = np.full(N_WINDOWS_PER_FILE, reg_idx, dtype=np.int64)
        h_vec = np.full(N_WINDOWS_PER_FILE, rpm_hz, dtype=np.float32)
        t_idx = np.arange(N_WINDOWS_PER_FILE, dtype=np.int64)
        if suite == "gearset":
            g_X.append(wins); g_y.append(y_vec); g_reg.append(r_vec); g_hz.append(h_vec); g_blk.append(t_idx)
        else:
            b_X.append(wins); b_y.append(y_vec); b_reg.append(r_vec); b_hz.append(h_vec); b_blk.append(t_idx)

    payload = {
        "gear_X": np.concatenate(g_X, axis=0),      # (2500, 2048, 8) float32
        "gear_y": np.concatenate(g_y, axis=0),      # (2500,) int64
        "gear_reg": np.concatenate(g_reg, axis=0),  # (2500,) int64 (0=20_0, 1=30_2)
        "gear_hz": np.concatenate(g_hz, axis=0),    # (2500,) float32
        "gear_tidx": np.concatenate(g_blk, axis=0), # (2500,) int64 chronological index within recording
        "bear_X": np.concatenate(b_X, axis=0),      # (2500, 2048, 8) float32
        "bear_y": np.concatenate(b_y, axis=0),      # (2500,) int64
        "bear_reg": np.concatenate(b_reg, axis=0),  # (2500,) int64
        "bear_hz": np.concatenate(b_hz, axis=0),    # (2500,) float32
        "bear_tidx": np.concatenate(b_blk, axis=0), # (2500,) int64
    }
    np.savez_compressed(CACHE_NPZ, **payload)
    npz_bytes = CACHE_NPZ.stat().st_size
    npz_sha = sha256_file(CACHE_NPZ)

    manifest = {
        "corpus": "Official Southeast University (SEU) Gearbox & Bearing Drivetrain Dynamic Simulator (DDS) Dataset",
        "source_repo": "https://github.com/cathysiyu/Mechanical-datasets",
        "fs_hz": FS_HZ,
        "window_len": WIN_LEN,
        "start_offset": START_OFFSET,
        "windows_per_file": N_WINDOWS_PER_FILE,
        "gear_classes": GEAR_CLASSES,
        "bearing_classes": BEARING_CLASSES,
        "regimes": {"0": "20Hz-0V", "1": "30Hz-2V"},
        "raw_files": manifest_raw,
        "derived_npz": {
            "path": "data/seu_gearbox_bearing_dual.npz",
            "bytes": npz_bytes,
            "sha256": npz_sha,
            "gear_shape": list(payload["gear_X"].shape),
            "bear_shape": list(payload["bear_X"].shape),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Built {CACHE_NPZ.name} ({npz_bytes:,d} B, SHA={npz_sha[:16]}...) and {MANIFEST_PATH.name}!")
    return payload


if __name__ == "__main__":
    download_and_prepare_seu()
