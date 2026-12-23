# Third-Party Notices & Redistribution Policy

This repository's original software and released `Module_Only` module weights are licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** ([`LICENSE`](../LICENSE)). GNU AGPL-3.0 does **not** grant rights to third-party datasets, dataset imagery, or third-party dataset annotations.

---

## 1. Software Dependencies

| Dependency | Version (Recorded) | Upstream License | Usage & Compliance |
|---|---|---|---|
| **Ultralytics** (`ultralytics`, `ultralytics-thop`, `ultralytics-platform`) | `8.4.137` / `2.2.5` / `0.2.1` | **GNU AGPL-3.0** | `src/core/integration.py` subclasses `DetectionTrainer`; training/evaluation notebooks invoke `YOLO`, `DetectionValidator`, and `ops`. This repository complies by releasing all source code, configs, and `Module_Only` weights under **GNU AGPL-3.0**. |
| **PyTorch & Torchvision** | `2.11.0+cu130` / `0.26.0+cu130` | BSD-3-Clause | Core tensor, autograd, and neural network runtime (`src/core/modules.py`, `integration.py`, `diagnostics.py`). |
| **pycocotools** | `2.0.11` | BSD-style | Shared COCO evaluation (`COCO`, `COCOeval`) in `T15_Cross_Dataset` and `T21`. |
| **NumPy, Pandas, SciPy, Matplotlib, OpenCV, Pillow, PyYAML** | `numpy==2.1.3` (others unpinned) | BSD / MIT / Apache-2.0 | Data handling, visualization, and statistical tests. |

---

## 2. Models & Checkpoints

- **10 Lightweight `Module_Only` Checkpoints (`checkpoints/module_only/*.pt`):** Author-owned `LowLightCorrectionModule` `state_dict` files (`3,966–5,106` parameters, `24.9–31.2 KiB` each; zero Ultralytics model layers or dataset bytes inside). Trained via `integration.py` / Ultralytics and released under **GNU AGPL-3.0** alongside full corresponding source code, consistent with Ultralytics' official AGPL-3.0 terms (`https://www.ultralytics.com/license`) and ExDark `DATASET_TERMS.md` Section 1(c) & Section 2. Each checkpoint still requires its excluded parent `Head_Only` detector checkpoint for detection inference.
- **Ultralytics Base Weights (`yolov8m.pt`, `yolo11m.pt`):** Excluded; obtain directly from Ultralytics (`assets` release `v0.0.0`).
- **7 Large Detector & Hybrid Checkpoints (`14.49–99.03 MiB`, `587.63 MiB` total):** Excluded from Git due to file size, embedded Ultralytics `DetectionModel` / head weights, and internal `train_args` mount strings.

---

## 3. Datasets & Intentionally Withheld Exhibits

- **ExDark (Loh & Chan, CVIU 2019; `cs-chan/Exclusively-Dark-Image-Dataset`):**
  - Raw ExDark images, label `.txt` files, and ExDark's original annotations are excluded. Only non-coordinate SHA-256 verification manifests and split inventories are included.
  - **Intentionally Withheld from Public Release:** Manuscript `Figure_9_Qualitative.png` (`11.04 MiB`), both `gate_samples.png` montages (`T10_Validation`, `T15_Direct_Transfer`), and `T21_ExDark_Test` raw bounding-box files (`ground_truth.json`, `shared_ground_truth_coco.json`) have been moved out of the public repository to avoid redistributing third-party ExDark photographs or bounding-box annotations (`DATASET_TERMS.md` Section 5 & Section 6).
- **BDD100K (Yu et al., CVPR 2020):** Subject to BDD100K license terms (`https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst`; historical annotation preparation used Kaggle mirror `solesensei/solesensei_bdd100k`). No BDD100K images, raw annotations, or derived `ground_truth_coco.json` / `labels/*.txt` files are distributed.
- **Third-Party Literature PDFs:** Completely excluded from the repository.
