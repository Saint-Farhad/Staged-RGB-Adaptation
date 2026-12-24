# Parameter-Efficient Low-Light Object Detection via Staged RGB Adaptation

**Farhad Shafiee, Heidar Javadi, Mohammad Hossein Moattar**

*Mohammad Hossein Moattar — Corresponding author*  
*Department of Computer Engineering, Ma.C., Islamic Azad University, Mashhad, Iran*

[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.13.16-informational.svg)](docs/ENVIRONMENT.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu130-ee4c2c.svg)](docs/ENVIRONMENT.md)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.137-0052cc.svg)](docs/THIRD_PARTY_NOTICES.md)

> **Public Release Scope:** Repository software and the 10 lightweight `LowLightCorrectionModule` checkpoints (`checkpoints/module_only/*.pt`) are released under **GNU AGPL-3.0** ([`LICENSE`](LICENSE)). Third-party datasets, large detector/hybrid checkpoints, qualitative dataset-image exhibits (`Figure 9`, `gate_samples.png`), and raw ExDark ground-truth bounding-box files (`ground_truth.json`, `shared_ground_truth_coco.json`) are intentionally withheld; see [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md).

---

## Overview & Motivation

Low-light object detection suffers from weak local contrast, spatially uneven illumination, and sensor noise that degrade representations learned by standard detectors. Adapting the detector via unrestricted full fine-tuning on small low-light datasets can discard useful pretrained representations, while heavy enhancement front-ends introduce substantial parameter and deployment overhead.

This repository accompanies the manuscript **"Parameter-Efficient Low-Light Object Detection via Staged RGB Adaptation"** and provides the locked implementation, sanitized experiment notebooks, reproducibility manifests, accepted metrics, statistical analyses, and lightweight correction weights.

### Main Scientific Contributions
1. **Staged Optimization Partition:** Separates Stage 1 head-only detector adaptation (freezing backbone and neck) from Stage 2 RGB input adaptation, in which every parameter and buffer of the task-adapted detector remains completely frozen (`0` trainable detector parameters).
2. **Compact Identity-Initialized RGB Correction (`5,106` Parameters):** Uses a full-resolution stem, local/coarse-context fusion, spatial gating, four capacity-bounded signed illumination updates, and darkness-weighted local-detail modulation without BatchNorm or detector-feature coupling.
3. **Controlled Empirical Characterization:** Evaluates held-out ExDark Test detection (`n = 626`), three paired Validation seeds (`42, 123, 2026`), architectural and loss ablations, unchanged-weight and re-trained transfer to YOLO11m, zero-shot cross-domain transfer to BDD100K Night (`n = 3,929`), and Tesla T4 latency/memory/FLOP trade-offs.

---

## Staged RGB Adaptation Framework

<p align="center">
  <img src="assets/Figure_1_Architecture.png" alt="Figure 1: Staged detection-guided RGB adaptation framework" width="90%">
</p>
<p align="center"><em>Figure 1. Staged detection-guided RGB adaptation: (A) Stage 1 head-only preparation precedes Stage 2 correction-only optimization; (B) local/context features predict illumination, Gate, and detail modulation tensors with original RGB bypasses; (C) input gradients traverse the frozen adapted detector without updating detector parameters or buffers.</em></p>

1. **Stage 1 (`Head_Only`):** Initializes from COCO-pretrained detector weights (`yolov8m.pt` or `yolo11m.pt`) and trains only the detection head (`3,782,628` trainable detector parameters out of `25,863,268` total detector parameters on YOLOv8m).
2. **Stage 2 (`Module_Only`):** Freezes the complete Stage 1 detector state (`0` trainable detector parameters; all `25,863,268` detector parameters and BatchNorm buffers fixed) and trains only `LowLightCorrectionModule` (`5,106` trainable correction parameters in `src/core/modules.py`; `25,868,374` total combined parameters) using native detection gradients plus object-informed tone and photometric preservation losses (`TaskOrientedLowLightLoss` in `src/core/integration.py`). Zero initialization of the prediction heads ensures exact identity behavior at initialization (`T08_Identity` confirms `0.0` metric difference across `70,783` post-NMS predictions on ExDark Validation).

---

## Key Experimental Results

> **Reporting & Timing Conventions:**
> - **Units & Precision:** Detection scores are reported in percentages (`%`) and model differences in percentage points (`pp`). Summary tables round values to two decimal places; full-precision values are preserved in `results/` CSV and JSON artifacts.
> - **Split Separation:** Validation (`n = 1,237`) and held-out Test (`n = 626`) metrics are reported separately. All checkpoint selections and operating points (`conf = 0.397`) were locked on Validation prior to Test evaluation.
> - **Statistical Scope:** In the supplementary ExDark Test paired bootstrap (`2,000` replicates), `Module-Only - Head-Only` on 12-class `COCO12` mAP50–95 is the **primary** comparison; all other bootstrap comparisons (`COCO12` mAP50, `COCO5`, and `Module-Only - Full`) are **exploratory**.
> - **Epoch Timing:** Reported training epoch durations (`mean_epoch_seconds`) include in-loop validation and per-epoch logging overhead.

### 1. Held-Out ExDark Test Results (`T21-A`, 12 Classes, 626 Images, Seed 42)

<p align="center">
  <img src="assets/Figure_2_Test_Performance.png" alt="Figure 2: ExDark Test performance and contribution levels" width="85%">
</p>
<p align="center"><em>Figure 2. ExDark Test performance and contribution levels: (A) absolute mAP50 and mAP50–95 for five configurations; (B) complete framework gain (Module-Only minus Full Fine-Tuning) separated from Stage 2 correction gain (Module-Only minus Head-Only).</em></p>

| Method (YOLOv8m) | Total Params | Trainable Detector Params | Trainable Module Params | Precision (%) | Recall (%) | mAP50 (%) | mAP50–95 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Fine-Tuning | 25,863,268 | 25,863,252 | 0 | 82.06 | 68.86 | 78.88 | 52.86 |
| Head-Only (Stage 1 Parent) | 25,863,268 | 3,782,628 | 0 | 81.68 | 76.10 | 83.68 | 55.85 |
| **Module-Only (Stage 2 Proposed)** | **25,868,374** | **0** | **5,106** | **79.81** | **77.25** | **83.72** | **56.03** |
| Head Continuation (40 epochs) | 25,863,268 | 3,782,628 | 0 | 80.07 | 76.24 | 83.31 | 55.70 |
| Hybrid (Joint Head + Module) | 25,868,374 | 3,782,628 | 5,106 | 79.98 | 75.81 | 82.88 | 55.23 |

*(Note: `Full Fine-Tuning` optimizes `25,863,252` trainable detector parameters out of `25,863,268` total detector parameters recorded in `T18` complexity profiling; `16` parameters remain non-trainable.)*

- **Framework vs. Full Fine-Tuning:** `Module-Only` improves over `Full Fine-Tuning` by **+4.84 pp** mAP50 and **+3.18 pp** mAP50–95 on ExDark Test. Most of this gain is established by the frozen-backbone `Head-Only` parent (`+4.80 pp` mAP50, `+2.99 pp` mAP50–95 vs. `Full Fine-Tuning`).
- **Stage 2 Correction Increment (`Module-Only` vs. `Head-Only`):** Adds **+0.04 pp** mAP50 and **+0.18 pp** mAP50–95 while leaving all `25,863,268` detector parameters and buffers unaltered.
- **Shared 5-Class ExDark Test (`COCOeval`, `conf = 0.397`):** `Head-Only` achieves `88.31%` AP50 / `61.86%` AP50–95 (`P = 87.23%`, `R = 80.62%`); `Module-Only` achieves `88.39%` AP50 / `62.07%` AP50–95 (`P = 85.96%`, `R = 80.64%`). *(Qualitative ExDark image panels in manuscript Figure 9 are intentionally withheld from this public repository due to third-party image rights.)*

### 2. Ablations & Second-Detector Generalization (ExDark Validation, 1,237 Images)

- **Component Ablations (`T11`, vs. `T09` Full Module `83.15%` mAP50 / `55.09%` mAP50–95):**
  - Context branch neutralized (`3,966` trainable module params): `83.16%` mAP50 (`+0.02 pp`), `55.10%` mAP50–95 (`+0.00 pp`).
  - Detail modulation neutralized (`4,465` trainable module params): `83.08%` mAP50 (`-0.07 pp`), `55.01%` mAP50–95 (`-0.09 pp`).
  - Gate fixed at `0.5` (`4,465` trainable module params): `83.10%` mAP50 (`-0.05 pp`), `55.07%` mAP50–95 (`-0.02 pp`).
- **Loss Ablations (`T12`, vs. `T09` Full Module):**
  - Detection-Only (`aux = 0`): `82.97%` mAP50 (`-0.17 pp`), `55.07%` mAP50–95 (`-0.03 pp`).
  - Structure-Off: `83.16%` mAP50 (`+0.01 pp`), `55.12%` mAP50–95 (`+0.02 pp`).
  - Bright-Protection-Off: `83.18%` mAP50 (`+0.03 pp`), `55.14%` mAP50–95 (`+0.05 pp`).
- **Second Detector — YOLO11m (`T15`, ExDark Validation):**
  - `YOLO11m Head-Only` / `Identity` (`20,062,260` total detector params): `83.11%` mAP50, `55.44%` mAP50–95.
  - **Direct Transfer** (unchanged `T09` YOLOv8m correction weights attached to `YOLO11m`): `83.28%` mAP50 (**+0.17 pp**), `55.61%` mAP50–95 (**+0.17 pp**).
  - **Detector-Specific `Module-Only`** (re-trained on frozen `YOLO11m`): `83.33%` mAP50 (**+0.22 pp**), `55.76%` mAP50–95 (**+0.32 pp**).

### 3. Zero-Shot Cross-Dataset Evaluation (`T21-B`, BDD100K Night, 3,929 Images)

<p align="center">
  <img src="assets/Figure_8_Domain_Transfer.png" alt="Figure 8: Shared-five-class transfer on ExDark Test and BDD100K-Night" width="85%">
</p>
<p align="center"><em>Figure 8. Shared-five-class transfer under a common COCO evaluator: (A) absolute ExDark Test and BDD100K-Night mAP50–95; (B) within-domain Module-minus-Head differences showing negative transfer on BDD100K-Night.</em></p>

On `BDD100K 100k/val` night scenes (`5` shared classes, `39,359` positives, `125` `rider` crowd-ignore boxes, `conf = 0.397`), **negative transfer is observed** for the ExDark-trained correction module:
- `Head-Only`: `32.43%` AP50, `14.88%` AP50–95 (`P = 68.64%`, `R = 25.74%`).
- `Module-Only`: `31.89%` AP50 (**-0.54 pp**), `14.71%` AP50–95 (**-0.16 pp**; `P = 65.14%`, `R = 25.99%`).

This confirms that RGB adaptation learned on ExDark does not automatically generalize zero-shot to nighttime driving imagery under severe domain and scale shifts.

### 4. Statistical Uncertainty & Seed Consistency (`08_analysis/`, Supplementary Analysis)

<p align="center">
  <img src="assets/Figure_4_Bootstrap_CI.png" alt="Figure 4: Paired 2,000-replicate image-level bootstrap AP differences and 95% CIs" width="85%">
</p>
<p align="center"><em>Figure 4. Paired 2,000-replicate image-level bootstrap AP differences and 95% percentile confidence intervals (percentage points) on the 626-image ExDark Test set under the supplementary 12-class COCO-style evaluator.</em></p>

- **Paired Validation Seed Repeats (`T16`, `n = 3`: seeds `42, 123, 2026`, [Figure 3](assets/Figure_3_Paired_Seeds.png)):** `Module-Only` improves directionally over `Head-Only` in all 3 seeds:
  - Seed 42: `+0.67 pp` mAP50 (`82.48% -> 83.15%`), `+0.27 pp` mAP50–95 (`54.82% -> 55.09%`)
  - Seed 123: `+0.09 pp` mAP50 (`82.21% -> 82.31%`), `+0.11 pp` mAP50–95 (`54.65% -> 54.76%`)
  - Seed 2026: `+0.64 pp` mAP50 (`82.31% -> 82.95%`), `+0.41 pp` mAP50–95 (`54.90% -> 55.31%`)
  - Mean paired delta: **+0.47 pp** (SD `0.32 pp`) mAP50 and **+0.26 pp** (SD `0.15 pp`) mAP50–95. Exact two-sided Wilcoxon signed-rank `p = 0.25` (the minimum possible at `n = 3`; **not statistically significant** at `α = 0.05`).
- **Paired Image-Level Bootstrap (`2,000` Replicates, `COCOeval` on ExDark Test):**
  - **Primary (`Module-Only - Head-Only`, `COCO12` mAP50–95):** **+0.25 pp**, 95% CI **[-0.21, +0.78] pp** (confidence interval includes zero).
  - **Exploratory (`Module-Only - Full Fine-Tuning`, `COCO12` mAP50–95):** **+3.51 pp**, 95% CI **[+1.94, +4.89] pp** (confidence interval excludes zero).

### 5. Computational Efficiency & Trade-Offs (`T17`, `T18`, Tesla T4 FP32)

| Metric (`1×3×640×640`, FP32) | Head-Only | Module-Only | Overhead |
|---|---:|---:|---:|
| Total Parameters | 25,863,268 | 25,868,374 | +5,106 (+0.02%) |
| Trainable Parameters (Stage) | 3,782,628 (head) | 5,106 (module; 0 detector) | — |
| Conv MACs | 39.36 GMACs | 41.01 GMACs | +1.65 GMACs (+4.19%) |
| Profiler-Supported FLOPs | 78.72 GFLOPs | 82.07 GFLOPs | +3.35 GFLOPs (+4.25%) |
| Peak Allocated / Reserved VRAM | 170.21 / 198.00 MiB | 331.80 / 362.00 MiB | +161.59 / +164.00 MiB |
| Forward Latency (Batch 1, mean) | 51.66 ms (19.36 FPS) | 69.50 ms (14.39 FPS) | +17.84 ms |
| End-to-End Latency (Batch 1, mean) | 82.73 ms (12.09 FPS) | 101.84 ms (9.82 FPS) | +19.11 ms |
| Training Time per Epoch (Seed 42, incl. val/log) | 74.39 s/epoch | 631.72 s/epoch | ~8.5× slower per epoch |

See [Figure 5 (Adaptation capacity vs. inference latency)](assets/Figure_5_Adaptation_Cost.png), [Figure 6 (Within-stage convergence trajectories)](assets/Figure_6_Convergence.png), and [Figure 7 (Cumulative training-time convergence)](assets/Figure_7_Cumulative_Convergence.png).

---

## Figures Index

| Figure | File / Status | Placement | Notes |
|---|---|---|---|
| Figure 1 | [`assets/Figure_1_Architecture.png`](assets/Figure_1_Architecture.png) | Embedded above | Author-created diagram |
| Figure 2 | [`assets/Figure_2_Test_Performance.png`](assets/Figure_2_Test_Performance.png) | Embedded above | Author-created chart |
| Figure 3 | [`assets/Figure_3_Paired_Seeds.png`](assets/Figure_3_Paired_Seeds.png) | Linked above | Author-created chart |
| Figure 4 | [`assets/Figure_4_Bootstrap_CI.png`](assets/Figure_4_Bootstrap_CI.png) | Embedded above | Author-created chart |
| Figure 5 | [`assets/Figure_5_Adaptation_Cost.png`](assets/Figure_5_Adaptation_Cost.png) | Linked above | Author-created chart |
| Figure 6 | [`assets/Figure_6_Convergence.png`](assets/Figure_6_Convergence.png) | Linked above | Author-created chart |
| Figure 7 | [`assets/Figure_7_Cumulative_Convergence.png`](assets/Figure_7_Cumulative_Convergence.png) | Linked above | Author-created chart |
| Figure 8 | [`assets/Figure_8_Domain_Transfer.png`](assets/Figure_8_Domain_Transfer.png) | Embedded above | Author-created chart |
| Figure 9 | *Withheld from public repository* | — | Contains third-party ExDark imagery |

---

## Repository Structure

```text
Staged-RGB-Adaptation/
├── LICENSE                                  # Official GNU AGPL-3.0 license
├── README.md
├── CITATION.cff                             # CFF 1.2.0 citation metadata (AGPL-3.0)
├── .gitignore                               # Excludes checkpoints by default (except module_only)
├── requirements.txt                         # Pinned historical GPU stack
├── environment.lock.json                    # Full GPU & CPU stack record
├── assets/                                  # 8 verified author-created manuscript figures (Fig 1–8)
├── configs/
│   └── paths.example.json                   # Configurable dataset/weight/output paths
├── src/
│   ├── release_paths.py                     # Path & release-aware provenance verifier
│   └── core/
│       ├── __init__.py
│       ├── modules.py                       # LowLightCorrectionModule (5,106 params)
│       ├── integration.py                   # TaskOrientedLowLightLoss & LowLightTrainer
│       └── diagnostics.py                   # Optional read-only diagnostics
├── checkpoints/
│   └── module_only/                         # 10 lightweight .pt state_dicts (AGPL-3.0)
├── manifests/                               # Dataset manifests, class mappings, configs, envs
├── notebooks/                               # 34 sanitized experiment & analysis notebooks
├── results/                                 # Accepted metrics CSV/JSON & analysis figures
└── docs/
    ├── EXPERIMENTAL_PROTOCOL.md             # Sanitized public protocol
    ├── EXECUTION_REGISTRY.csv               # Sanitized task & run registry
    ├── REPRODUCIBILITY.md                   # Availability & static validation guide
    ├── ENVIRONMENT.md                       # Historical stack vs untested install notes
    ├── DATASET_RECONSTRUCTION.md            # ExDark & BDD100K Night preparation rules
    ├── CHECKPOINTS_AND_EXTERNAL_ARTIFACTS.md
    ├── THIRD_PARTY_NOTICES.md
    ├── RELEASE_PROVENANCE.json              # Original-to-release SHA-256 index
    ├── T19_T20_TECHNICAL_VALIDATION_REPORT.md
    └── T20_REPRODUCTION_ACCEPTANCE.md
```

---

## Environment, Datasets & Checkpoints

- **Environment Setup:** See [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md), [`requirements.txt`](requirements.txt), and [`environment.lock.json`](environment.lock.json). The recorded GPU stack is `Python 3.13.16`, `torch==2.11.0+cu130`, `torchvision==0.26.0+cu130`, `ultralytics==8.4.137`, `numpy==2.1.3`, and `pycocotools==2.0.11` on CUDA 13.0 / Tesla T4. Clean-environment re-installation has **not** been execution-tested.
- **Path Configuration:** Copy [`configs/paths.example.json`](configs/paths.example.json) to `configs/paths.json` (gitignored) or set `STAGED_RGB_*` environment variables (`STAGED_RGB_EXDARK_ROOT`, `STAGED_RGB_BDD100K_ROOT`, `STAGED_RGB_WEIGHTS_DIR`, `STAGED_RGB_EXTERNAL_CHECKPOINTS_ROOT`, `STAGED_RGB_OUTPUT_ROOT`).
- **Dataset Preparation:** Raw datasets, derived BDD100K annotations, and raw ExDark Test bounding-box JSONs (`ground_truth.json`, `shared_ground_truth_coco.json`) are intentionally withheld. Follow [`docs/DATASET_RECONSTRUCTION.md`](docs/DATASET_RECONSTRUCTION.md) to download ExDark (`6,177` images, `content_sha256: 7bb5673b...`) and BDD100K `100k/val` (`3,929` night images) from their upstream providers.
- **Checkpoint Dependencies:** The 10 lightweight `Module_Only` checkpoints in `checkpoints/module_only/` are released under GNU AGPL-3.0 and require their exact parent `Head_Only` detector checkpoints (listed in [`manifests/CHECKPOINT_DEPENDENCY_MANIFEST.csv`](manifests/CHECKPOINT_DEPENDENCY_MANIFEST.csv)). The 7 large detector/hybrid checkpoints (`14.49–99.03 MiB`) and 8 raw prediction dumps (`>20 MiB`) are excluded from Git; see [`docs/CHECKPOINTS_AND_EXTERNAL_ARTIFACTS.md`](docs/CHECKPOINTS_AND_EXTERNAL_ARTIFACTS.md).
- **Reproducibility Status:** See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the exact distinction between statically verified artifacts, documented workflows, and withheld/externally dependent artifacts.
- **Quick Inspection:** For static code and weight inspection without full dataset reconstruction, review `src/core/modules.py`, `src/core/integration.py`, and the lightweight state dictionaries under `checkpoints/module_only/`.

---

## Authors

| Order | Author | Affiliation | Role |
|---:|---|---|---|
| 1 | **Farhad Shafiee** | Department of Computer Engineering, Ma.C., Islamic Azad University, Mashhad, Iran | Conceptualization, methodology, software, investigation, validation, formal analysis, visualization, and writing—original draft |
| 2 | **Heidar Javadi** | Department of Computer Engineering, Ma.C., Islamic Azad University, Mashhad, Iran | Conceptualization, investigation, validation, and writing—review and editing |
| 3 | **Mohammad Hossein Moattar**\* | Department of Computer Engineering, Ma.C., Islamic Azad University, Mashhad, Iran | Corresponding author; supervision, methodology, validation, and writing—review and editing |

---

## Citation & License

- **Citation:** See [`CITATION.cff`](CITATION.cff) (publication venue and DOI will be added only after formal publication).
- **License:** Released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [`LICENSE`](LICENSE). Third-party software, pretrained weight, and dataset restrictions are detailed in [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md). GNU AGPL-3.0 applies to the repository software and released `Module_Only` weights and does **not** grant rights to third-party dataset imagery or annotations.
