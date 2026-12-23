# Reproducibility Guide

This repository separates **pre-computed accepted evidence** from **workflows requiring external datasets, checkpoints, or withheld ground-truth annotations**, and distinguishes **static validation** from **execution testing**.

> **Important:** During release packaging, all Python modules and notebooks passed **static** syntax, JSON, path-resolution, and SHA-256 provenance checks. Clean-environment re-installation and end-to-end notebook re-execution were **not** performed.

---

## 1. Results Already Available in This Repository

All accepted experimental metric summaries, per-epoch histories, latency samples, complexity profiles, statistical test summaries (`paired_bootstrap_summary.csv`, `bootstrap_replicates.csv`, `wilcoxon_exact.csv`), and analytical figures are included in [`results/`](../results/) and [`manifests/`](../manifests/):
- **Validation & Main Runs (`T01`–`T10`):** `results/02_validation/`, `results/03_main_experiments/`
- **Ablations, YOLO11m Transfer, Seed Repeats (`T11`–`T16`):** `results/04_ablation_and_generalization/`
- **Latency, Complexity, ExDark Test & BDD100K Night (`T17`, `T18`, `T21`):** `results/05_efficiency_and_final_evaluation/`
- **Statistical & Convergence Analyses (`08_analysis/`):** `results/08_analysis/`
- **Formal Validation & Registry:** [`docs/EXECUTION_REGISTRY.csv`](EXECUTION_REGISTRY.csv), [`docs/EXPERIMENTAL_PROTOCOL.md`](EXPERIMENTAL_PROTOCOL.md), [`docs/T19_T20_TECHNICAL_VALIDATION_REPORT.md`](T19_T20_TECHNICAL_VALIDATION_REPORT.md)

---

## 2. Analyses Usable With Repository Artifacts & Withheld Ground-Truth Note

- **`notebooks/08_analysis/Training_Time_Analysis/training-time-convergence-analysis.ipynb`:** All **48** required input files (`results.csv`, `environment.json`, `validation_report.json`, `validation_metrics.json`, `latency_samples.csv`) are present in `results/` and `manifests/`.
- **`notebooks/08_analysis/Statistical_Analysis/statistical-significance-analysis.ipynb`:** **25 of 27** required input files (`T07`/`T09`/`T13`/`T14`/`T16` `validation_metrics.json` & `run_metadata.json`, plus `T21` ExDark Test `<10 MiB` prediction JSONs and `shared_5_class_metrics.csv`) are present in `results/`. The remaining **2** files (`ground_truth.json` and `shared_ground_truth_coco.json` in `T21_YOLOv8m_ExDark_Test_S42_R001`) are **intentionally withheld** to avoid redistributing raw ExDark bounding-box annotations (see [`docs/THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). Integrity checks are **not** weakened or bypassed: re-running the bootstrap cell locally requires regenerating those two files from your own ExDark download via `t21-yolov8m-exdark-test.ipynb`. All pre-computed bootstrap outputs remain preserved in `results/08_analysis/Statistical_Analysis/`.

---

## 3. Workflows Requiring External Datasets or Checkpoints

| Workflow | Required External Dependencies | Reference Guide |
|---|---|---|
| `T01`–`T06` (Validation & Weight/Core checks) | User-downloaded **ExDark** dataset and/or official `yolov8m.pt` | [`docs/DATASET_RECONSTRUCTION.md`](DATASET_RECONSTRUCTION.md) |
| `T07`–`T14`, `T16`–`T18`, `T21-A` (YOLOv8m training, ablations, efficiency, ExDark Test) | **ExDark**, `yolov8m.pt`, and (for `T08`–`T21`) external **`Head_Only` parent checkpoints** (`T07`, `T16`) | [`docs/CHECKPOINTS_AND_EXTERNAL_ARTIFACTS.md`](CHECKPOINTS_AND_EXTERNAL_ARTIFACTS.md) |
| `T15` Second Detector (`YOLO11m`) | **ExDark**, official `yolo11m.pt`, and external `T15_YOLO11m_Head_Only_S42_R001/best.pt` | [`manifests/CHECKPOINT_DEPENDENCY_MANIFEST.csv`](../manifests/CHECKPOINT_DEPENDENCY_MANIFEST.csv) |
| `T15` Cross-Dataset & `T21-B` (`BDD100K Night`) | User-downloaded **BDD100K `100k/val`**, local regeneration of `ground_truth_coco.json` & `labels/*.txt`, and external `T07_Head_Only` parent | [`docs/DATASET_RECONSTRUCTION.md`](DATASET_RECONSTRUCTION.md) |
| Raw post-NMS prediction inspection for `T08`, `T10`, `T15`, `T21-B` | **8** externally distributed prediction JSONs (`>20 MiB` each, `629.49 MiB` total) | [`docs/CHECKPOINTS_AND_EXTERNAL_ARTIFACTS.md`](CHECKPOINTS_AND_EXTERNAL_ARTIFACTS.md) |

---

## 4. Validation Status Summary

- **Statically Validated (Not Execution-Tested):** Python AST syntax (`src/core/*.py`, `src/release_paths.py`), notebook JSON & AST syntax (all 34 notebooks), `src/release_paths.py` path resolution, and static `EXPECTED` SHA-256 verification on all present files.
- **Historical Execution Environment:** Recorded in [`docs/ENVIRONMENT.md`](ENVIRONMENT.md), [`requirements.txt`](../requirements.txt), and [`environment.lock.json`](../environment.lock.json). Universal OS/hardware compatibility and offline execution (Ultralytics runtime asset downloads) are not claimed.
