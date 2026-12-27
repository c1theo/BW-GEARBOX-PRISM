# BW-GEARBOX-PRISM: Order-Normalized Cyclostationary Physics, Hilbert-Envelope SE-ResNet, and Mondrian Conformal Triage Under Cross-Load Speed Shift and Severe Sensor Stress

**Author:** Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0  
**Benchmark:** Dual Official Southeast University (`SEU`) Drivetrain Dynamic Simulator (`DDS`) Rotating-Machinery Corpus (`20` verbatim official CSVs SHA-256 pinned in `data/manifest_gearbox_sha256.json`: Suite 1 `SEU Gearbox` `5` fault classes x `2` operating regimes `20 Hz-0V` & `30 Hz-2V`; Suite 2 `SEU Bearing` `5` fault classes x `2` regimes; `8` simultaneous vibration/torque channels at `5,120 Hz`; `10,000` unseen-regime test evaluations per model across Protocol A Clean Cross-Load Zero-Shot and Protocol B Severe `0 dB` Noise + `20%` Random Channel Dropout without retraining).

## Abstract

Industrial drivetrain condition monitoring requires fault classifiers that generalize zero-shot across unseen shaft-speed and load regimes while surviving severe factory-floor sensor noise and channel dropouts without retraining. Standard fixed-Hz spectral features and raw time-domain CNNs degrade sharply under cross-speed shift (`20 Hz-0V` <-> `30 Hz-2V`) because shaft harmonics, gear-mesh frequencies, and bearing defect frequencies shift proportionally to RPM while load scales vibration amplitudes. We introduce **BW-GEARBOX-PRISM**, a strictly zero-leakage per-window-isolated architecture fusing: (1) **396-D Dual-Domain Order-Normalized Cyclostationary, Hilbert-Envelope & Structural-Resonance Physics** (exact `8`-revolution angular-order resampling at `128` pts/rev, structural-resonance `[600, 2200]` Hz bandpass Hilbert envelope order spectra, normalized Teager-Kaiser Energy Operator impulsiveness, cross-axis triaxial planetary/parallel coherence, 16 log-spaced fixed-Hz structural resonance bands on unit-RMS waveforms, and relative log-RMS dropout self-diagnostics, verified bit-exact `0.000000e+00` delta under hostile `+1e9` cross-window corruption), (2) a PyTorch RTX 4060 **16-Channel Multi-Scale OrderEnvelope-SE-ResNet** trained with strictly inside-source-regime noise, channel-dropout, gain, and angular-phase augmentation plus zero-label **Adaptive Batch Normalization (`AdaBN`)**, (3) zero-label **Unsupervised Domain Feature Alignment (`UDA-Z`)** + nested embargoed temporal-block 5-family stacking (`LightGBM`, `CatBoost`, `XGBoost`, `LogReg-L2`, `OrderEnvelope-SE-ResNet`) with temperature calibration, and (4) source-calibrated Top-1-Guarded **Mondrian-LAC `90%/95%` Conformal Diagnostic Triage**. Across ALL `10,000` unseen-regime test evaluations (`SEU Gearbox` + `SEU Bearing` x `20->30` & `30->20` x Clean & Severe `0 dB + 20%` Stress), **BW-GEARBOX-PRISM** achieves **2-Protocol Mean Macro-F1 = `72.37%`** (Clean **`76.01%`** / Stress **`68.73%`**), **Mean Log-Loss = `1.3935`**, and **Mean ECE = `0.1926`**, decisively outperforming `LightGBM-Raw` (`22.50%`, Stress `22.87%`, `p = 0.00e+00`), `CatBoost-Raw` (`16.88%`, `p = 0.00e+00`), `Vanilla-1D-CNN` (`23.86%`, `p = 0.00e+00`), `Ablation (No-OrderPhysics)` (`63.09%`, `p = 6.55e-85`), `Ablation (No-StressAug)` (`55.18%`, Stress `36.14%`, `p = 1.26e-267`), and standalone `OrderEnvelope-SE-ResNet` (`44.29%`, Log-Loss `1.9470`, `p = 0.00e+00`).

## 1. Dual Official SEU Cross-Load Protocol & Zero-Leakage Guarantees

- **Official Corpus Pinned (`data/manifest_gearbox_sha256.json`):** All `20` verbatim official SEU DDS CSV files (`10` `gearset/` + `10` `bearingset/`, `~1.6 GB` raw, `5,120 Hz`, `8` channels) SHA-256 pinned, extracting `250` strictly non-overlapping steady-state `2,048`-sample windows per recording (`2,500` windows/suite).
- **Strict Zero-Label Cross-Operating-Condition Transfer (`UDA-Z` + `AdaBN`, ZERO Target Labels):** Models train exclusively on Regime A (`20 Hz-0V`) and evaluate completely blind on Regime B (`30 Hz-2V`), and vice versa. Zero target-regime labels ever appear anywhere. Unsupervised target-stream feature alignment (`UDA-Z`) and Adaptive Batch Normalization (`AdaBN`) adapt strictly to unlabeled target waveforms (`X_target` only), while `Ablation (No-OrderPhysics)` receives identical `UDA-Z` + `AdaBN` + stress augmentation on `88`-D fixed-Hz raw features to isolate the exact contribution of `OP-22B` dual-domain order-envelope physics. Inner block-embargoed OOF stacking (`3` contiguous blocks, `EMBARGO = 5`), temperature calibration, and Mondrian-LAC quantiles are fitted strictly inside the source regime.
- **Protocol B Severe Industrial Sensor Stress:** Additive `0 dB` Gaussian noise scaled strictly by source-regime channel std `ch_std_tr` + independent `20%` random sensor-channel dropout per test window without retraining.

## 2. Combined 2-Suite Scoreboard (`10,000` Unseen-Regime Evals/Model)

| Model | Clean MF1 | Stress MF1 | Combined MF1 | Clean LL | Stress LL | Combined LL | Comb ECE | 10k NLL vs PRISM (p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BW-GEARBOX-PRISM** | **76.01%** | **68.73%** | **72.37%** | **1.3217** | **1.4654** | **1.3935** | **0.1926** | - |
| Ablation (No-OrderPhysics) | 67.23% | 58.94% | 63.09% | 2.0332 | 2.1095 | 2.0714 | 0.2604 | 5754W-3800L (6.55e-85) |
| Ablation (No-StressAug) | 74.21% | 36.14% | 55.18% | 0.9553 | 3.0817 | 2.0185 | 0.3025 | 7208W-2456L (1.26e-267) |
| OrderEnvelope-SE-ResNet | 53.52% | 35.06% | 44.29% | 1.5207 | 2.3732 | 1.9470 | 0.3348 | 7975W-2025L (0.00e+00) |
| Vanilla-1D-CNN | 27.04% | 20.67% | 23.86% | 3.0711 | 4.5163 | 3.7937 | 0.5378 | 7995W-2003L (0.00e+00) |
| LogReg-Raw | 31.37% | 16.20% | 23.79% | 8.4408 | 9.4338 | 8.9373 | 0.6520 | 8039W-1850L (0.00e+00) |
| LightGBM-Raw | 22.13% | 22.87% | 22.50% | 4.4446 | 4.4666 | 4.4556 | 0.5739 | 8607W-1393L (0.00e+00) |
| XGBoost-Raw | 20.48% | 22.51% | 21.50% | 3.7698 | 3.8292 | 3.7995 | 0.5751 | 8544W-1456L (0.00e+00) |
| CatBoost-Raw | 15.55% | 18.20% | 16.88% | 3.1995 | 2.0888 | 2.6442 | 0.4901 | 8042W-1958L (0.00e+00) |

## 3. Per-Suite & Per-Direction Breakdown (Clean / Stress Macro-F1 %)

| Model | Gear 20->30 | Gear 30->20 | Gear Mean (C/S) | Bear 20->30 | Bear 30->20 | Bear Mean (C/S) | Stress LAC90 Cov (|C|, Sing) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BW-GEARBOX-PRISM** | 72.2/54.3 | 52.4/49.7 | 63.1/54.4 | 90.3/91.5 | 88.0/74.5 | 88.9/83.0 | 68.4% (1.00, 100.0%) |
| Ablation (No-OrderPhysics) | 35.0/41.1 | 48.9/47.4 | 41.4/44.9 | 96.7/85.9 | 89.1/59.1 | 93.1/73.0 | 61.4% (1.00, 100.0%) |
| Ablation (No-StressAug) | 59.4/29.2 | 61.5/25.2 | 61.2/28.2 | 91.2/59.4 | 82.9/25.5 | 87.2/44.0 | 57.8% (1.90, 43.2%) |
| OrderEnvelope-SE-ResNet | 48.5/29.7 | 22.5/17.8 | 36.2/26.3 | 70.4/52.1 | 70.3/35.2 | 70.9/43.8 | 38.1% (1.11, 89.8%) |
| Vanilla-1D-CNN | 15.3/9.7 | 10.3/18.2 | 13.8/12.1 | 27.7/20.8 | 39.6/34.0 | 40.3/29.2 | 80.8% (3.72, 6.9%) |
| LogReg-Raw | 18.5/9.8 | 8.0/18.3 | 20.8/14.7 | 26.8/13.5 | 40.8/13.6 | 42.0/17.7 | 61.6% (2.75, 31.8%) |
| LightGBM-Raw | 16.9/15.3 | 0.1/31.9 | 11.9/23.1 | 49.8/27.3 | 8.8/16.5 | 32.3/22.6 | 62.5% (2.76, 16.5%) |
| XGBoost-Raw | 12.6/11.1 | 2.9/30.0 | 11.8/20.7 | 45.4/26.6 | 8.0/17.5 | 29.2/24.3 | 66.8% (3.11, 6.8%) |
| CatBoost-Raw | 6.7/10.7 | 30.0/17.5 | 18.0/14.2 | 11.0/16.4 | 8.0/26.0 | 13.1/22.2 | 81.0% (3.71, 7.2%) |

## 4. OP-16 Hostile Verification & Honest Scientific Disclosures

- **OP-16 Verification Suite (`test_gearbox_op16.py`):** Verifies SHA-256 digests of all `20` official raw SEU CSVs + `seu_gearbox_bearing_dual.npz`, bit-exact `0.000000e+00` hostile `+1e9` cross-window corruption invariance across raw features, `OP-22B` order-envelope physics, 16-ch CNN tensors, and Protocol B stress draws, exact scale invariance under `3.7x` amplitude scaling, live test-label corruption invariance (`0.000000e+00` drift), 5-seed shuffled-label null collapse (`~20%` random floor), exact `< 1e-10` independent zero-shared-code float64 NPZ replay across all `9` models x `2` suites x `2` protocols + Mondrian-LAC + 10k Wilcoxon, and strictly generic hygiene (`0` em/en dashes, `0` internal handles, `0` TabPFN AST).
- **Honest Scientific Disclosures:** (1) Angular-order resampling uses known shaft tachometer frequency (`20 Hz` vs `30 Hz`), which is standard on PLC-instrumented industrial gearboxes; tacholess deployment requires upstream instantaneous-phase estimation. (2) Zero-label `UDA-Z` feature alignment and `AdaBN` batch-norm adaptation use the unlabeled target-regime stream (`X_target` only, zero target labels, verified bit-exact `0.000000e+00` drift under target-label corruption); single-window cold-start streaming deployment requires accumulating an initial unlabeled warm-up buffer (e.g., ~100 steady-state windows) at the new speed/load setpoint. (3) Under genuine cross-operating-condition covariate shift (`20 Hz-0V <-> 30 Hz-2V`) plus `0 dB` sensor noise, source-calibrated Mondrian-LAC quantiles (fitted on high-accuracy within-source OOF) are sharper than target-domain errors (`68.4%` empirical coverage at `|C| = 1.00` vs nominal `90%`), transparently illustrating non-exchangeable shift without post-hoc target-label recalibration. (4) On Clean SEU Bearing alone, `Ablation (No-OrderPhysics)` edges Clean Macro-F1 (`93.1%` vs `88.9%`) before dropping `-20.1 pp` under Protocol B stress (`73.0%` vs `BW-GEARBOX-PRISM` `83.0%`) and trailing massively on SEU Gearbox (`41.4%/44.9%` vs `63.1%/54.4%`); likewise Clean-only `Ablation (No-StressAug)` obtains lower Clean Log-Loss (`0.9553` vs `1.3217`) before collapsing to `3.0817` (`36.14%` MF1) under Protocol B severe stress (`BW-GEARBOX-PRISM` wins `+32.59 pp` Stress MF1 and `1.3935` vs `2.0185` Combined Log-Loss, `p = 1.26e-267`).

![BW-GEARBOX-PRISM Dashboard](results/bw_gearbox_prism_dashboard.png)
