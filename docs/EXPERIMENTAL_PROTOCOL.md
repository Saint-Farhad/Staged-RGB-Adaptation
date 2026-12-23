# Experimental Protocol (Public Sanitized Edition)

**Project:** Staged RGB Adaptation — Lightweight Detector-Independent Low-Light Correction  
**Derived From:** Locked Internal Research Protocol (`v1.0.2`, 2026-12-10) & T19/T20 Technical Validation Report (`2026-12-11`)  
**Status:** Public sanitized specification preserving all locked scientific decisions, splits, mappings, and evaluation policies.

---

## 1. Scientific Scope & Architectural Principles

1. **Detector-Independent Design:** The `LowLightCorrectionModule` (`src/core/modules.py`, default `C=20`, `5,106` trainable parameters) operates purely on `[B, 3, H, W]` RGB images in `[0, 1]` without detector features or ground-truth annotations at inference.
2. **Zero-Initialized Identity Property:** Final prediction convolutions (`correction_branch`, `gate_branch`, `detail_branch`) are zero-initialized so the initial mapping is exact identity for valid RGB inputs in `[0, 1]`. Bounded illumination (`n_curve_iterations=4`) and local-detail updates preserve `[0, 1]` intensity bounds without hard output clamping.
3. **Frozen-Detector Training (`src/core/integration.py`):** During `Module_Only` training, the detector remains completely frozen (zero trainable detector parameters; parameters and buffers verified unchanged). Auxiliary photometric losses (`TaskOrientedLowLightLoss`) use ground-truth box geometry only during training.
4. **Optional Diagnostics (`src/core/diagnostics.py`):** Read-only `torch.no_grad()` instrumentation is strictly separated from the scientific method and disabled in official runs.
5. **Generalization Scope:** Empirical detector-independence claims are bounded to the two tested detectors (**YOLOv8m** and **YOLO11m**) and the evaluated zero-shot domain (**BDD100K Night**).

---

## 2. Datasets, Splits & Class Mappings

### 2.1 Primary Domain: ExDark (12 Classes)
- **Splits (`T02_Dataset_Manifest_S42_R005`):**
  - `train`: **4,314** images (`13,803` valid boxes)
  - `val`: **1,237** images (`3,971` valid boxes)
  - `test`: **626** images (held out for locked final evaluation `T21-A`)
  - **Total:** **6,177** images (`content_sha256`: `7bb5673b98fd561f371a835c220393fdd4d3d60c0a68265eeeb3e684c916d0fd`)
- **12-Class YOLO Order (`nc=12`):**
  `0: Bicycle`, `1: Boat`, `2: Bottle`, `3: Bus`, `4: Car`, `5: Cat`, `6: Chair`, `7: Cup`, `8: Dog`, `9: Motorbike`, `10: People`, `11: Table`.

### 2.2 Zero-Shot Generalization Domain: BDD100K Night (5 Shared Classes)
- **Selection (`T15_BDD100K_Night_Manifest_S42_R001`):** Official BDD100K `100k/val` filtered by `attributes.timeofday == "night"` — **3,929** images, **39,359** shared positive boxes, **125** `rider` crowd-ignore boxes, **54** images without shared positives.
- **Shared 5-Class Mapping (`class_mapping.json`):**
  - `bike` -> ExDark `0` (`Bicycle`) -> COCO `1`
  - `bus` -> ExDark `3` (`Bus`) -> COCO `2`
  - `car` -> ExDark `4` (`Car`) -> COCO `3`
  - `motor` -> ExDark `9` (`Motorbike`) -> COCO `4`
  - `person` -> ExDark `10` (`People`) -> COCO `5`
  - `rider` -> `People` crowd-ignore (`iscrowd=1`), not positive ground truth.

---

## 3. Prespecified Experimental Design & Training Policy

1. **Base Detector Initialization:** Official Ultralytics `yolov8m.pt` (`SHA-256: 6c25b0b63b1a433843f06d821a9ac1deb8d5805f74f0f38772c7308c5adc55a5`) and `yolo11m.pt` (for `T15` second-detector study).
2. **Locked Training Settings (`T03`):** `imgsz=640`, `batch=8`, `epoch_cap=40`, `patience=10`, AMP enabled during training, FP32 independent validation, primary seed `42` (plus paired repeats at seeds `123` and `2026` in `T16`).
3. **Experimental Stages:**
   - **Validation (`T01`–`T06`):** Manifests, weight preservation, identity/gradient checks, diagnostics equivalence.
   - **Main Experiments (`T07`–`T10`, Seed 42):** `Full_Finetuning`, `Head_Only` (parent), `Identity` control, `Module_Only` (`T09`, `LR=0.001`), and `T10` validation lock.
   - **Ablations (`T11`–`T12`):** Module architecture (`Context`, `Detail`, `Gate`) and loss (`Detection_Only`, `Bright_Protection_Off`, `Structure_Off`).
   - **Controls (`T13`–`T14`):** `Head_Continuation` (40-epoch fixed budget) and `Hybrid` (joint head + module).
   - **Generalization (`T15`–`T16`):** `YOLO11m` (`Head_Only`, `Identity`, `Direct_Transfer` of `T09` module, `Module_Only`), `BDD100K Night` manifest, and paired seed repeats (`123`, `2026`).
   - **Efficiency & Final Evaluation (`T17`–`T18`, `T21`):** Tesla T4 latency, MACs/FLOPs/VRAM complexity, locked `T21-A` ExDark Test (`626` images, `conf=0.397` from `T10` validation), and `T21-B` BDD100K Night zero-shot (`pycocotools==2.0.11`, `maxDets=[1,10,300]`, `conf=0.397`).
4. **No Post-Hoc Test Tuning:** All checkpoint selections and operating points were locked on ExDark `val` prior to `T21` Test/BDD100K evaluation. Negative and null results are preserved in full.

---

## 4. Distinction: Subsequent Statistical & Convergence Analyses (`08_Analysis/`)

The analyses in `notebooks/08_analysis/` (`statistical-significance-analysis.ipynb` and `training-time-convergence-analysis.ipynb`, executed `2026-12-14`) are **subsequent post-completion supplementary analyses** performed after the prespecified `T01`–`T21` experimental protocol was completed and locked. Specifically:
- The original prespecified `T16` protocol reported paired seed differences (`n=3`, mean & SD).
- The subsequent `08_Analysis` notebooks computed paired bootstrap confidence intervals, exact Wilcoxon tests, and cumulative epoch-time convergence curves from the already-completed, unmodified `T07`–`T21` run artifacts.
