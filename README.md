# BW-GEARBOX-PRISM

**Order-Normalized Cyclostationary Physics, Hilbert-Envelope SE-ResNet, and Mondrian Conformal Triage Under Cross-Load Speed Shift and Severe Sensor Stress**

- **Author:** Theo Coleman (BespokeWorks AI Ltd, Birmingham, United Kingdom)
- **Website:** https://bespokeworks.ai
- **Paper:** Paper #187 (CC-BY-4.0), included verbatim as [`BW_GEARBOX_PRISM_PREPRINT.pdf`](BW_GEARBOX_PRISM_PREPRINT.pdf)
- **License:** MIT (Code) / CC-BY-4.0 (Preprint & Figures)

## Headline Verified Results (20 Official SEU DDS CSVs, 10,000 Unseen-Regime Evals/Model)

| Model | Clean MF1 | Stress MF1 | Combined MF1 | Combined LL | Comb ECE | 10k NLL vs PRISM (p) |
|---|---:|---:|---:|---:|---:|---:|
| **BW-GEARBOX-PRISM** | **76.01%** | **68.73%** | **72.37%** | **1.3935** | **0.1926** | - |
| Ablation (No-OrderPhysics) | 67.23% | 58.94% | 63.09% | 2.0714 | 0.2604 | 5754W-3800L (6.55e-85) |
| Ablation (No-StressAug) | 74.21% | 36.14% | 55.18% | 2.0185 | 0.3025 | 7208W-2456L (1.26e-267) |
| OrderEnvelope-SE-ResNet | 53.52% | 35.06% | 44.29% | 1.9470 | 0.3348 | 7975W-2025L (0.00e+00) |
| Vanilla-1D-CNN | 27.04% | 20.67% | 23.86% | 3.7937 | 0.5378 | 7995W-2003L (0.00e+00) |
| LogReg-Raw | 31.37% | 16.20% | 23.79% | 8.9373 | 0.6520 | 8039W-1850L (0.00e+00) |
| LightGBM-Raw | 22.13% | 22.87% | 22.50% | 4.4556 | 0.5739 | 8607W-1393L (0.00e+00) |
| XGBoost-Raw | 20.48% | 22.51% | 21.50% | 3.7995 | 0.5751 | 8544W-1456L (0.00e+00) |
| CatBoost-Raw | 15.55% | 18.20% | 16.88% | 2.6442 | 0.4901 | 8042W-1958L (0.00e+00) |

![BW-GEARBOX-PRISM Dashboard](results/bw_gearbox_prism_dashboard.png)

## Reproducibility & Verification

All 20 verbatim official Southeast University (SEU) DDS CSVs (`10` Gearbox + `10` Bearing) are SHA-256 pinned in [`data/manifest_gearbox_sha256.json`](data/manifest_gearbox_sha256.json). Independent offline float64 replay (`0.000e+00` drift across all `9` models x `2` suites x `2` protocols + Mondrian-LAC + pooled `10,000`-sample Wilcoxon NLL) is bundled in [`results/gearbox_oof_test_replay.npz`](results/gearbox_oof_test_replay.npz).

```bash
python gearbox_data.py
python run_gearbox_prism.py
python generate_gearbox_report_and_plots.py
python -m pytest -v test_gearbox_op16.py
```
