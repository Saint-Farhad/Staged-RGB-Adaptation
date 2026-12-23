# Checkpoints, External Artifacts & Availability Matrix

## 1. Released Lightweight Module Checkpoints (10 Files in `checkpoints/module_only/`, GNU AGPL-3.0)
All 10 lightweight `LowLightCorrectionModule` checkpoints (~24–31 KiB each, `3,966`–`5,106` parameters) are included byte-identical to the original accepted runs and released under **GNU AGPL-3.0** (`LICENSE`). They contain only author-owned correction `state_dict` parameters, module/integration configs, and parent SHA-256 lineage (zero Ultralytics weights or dataset data inside).

Every lightweight checkpoint **requires its exact excluded parent `Head_Only` detector checkpoint** at inference:
- `T09_YOLOv8m_Module_Only_S42_R003_best.pt` + `T11_*` (3) + `T12_*` (3) -> require `T07_YOLOv8m_Head_Only_S42_R002/best.pt`
- `T15_YOLO11m_Module_Only_S42_R001_best.pt` -> requires `T15_YOLO11m_Head_Only_S42_R001/best.pt`
- `T16_YOLOv8m_Module_Only_S123_R001_best.pt` -> requires `T16_YOLOv8m_Head_Only_S123_R001/best.pt`
- `T16_YOLOv8m_Module_Only_S2026_R001_best.pt` -> requires `T16_YOLOv8m_Head_Only_S2026_R001/best.pt`

See [`manifests/CHECKPOINT_DEPENDENCY_MANIFEST.csv`](../manifests/CHECKPOINT_DEPENDENCY_MANIFEST.csv) for exact SHA-256 hashes and parent-child bindings.

---

## 2. Intentionally Excluded & Withheld Artifacts (Not in Public Repository)

### 2.1 Large Detector & Hybrid Checkpoints (7 Files, 587.63 MiB)
Excluded from Git due to file size (14.49–99.03 MiB) and embedded Ultralytics `DetectionModel` / head weights + internal `train_args` metadata:
- `T07_YOLOv8m_Full_Finetuning_S42_R002/best.pt` (99.03 MiB)
- `T07_YOLOv8m_Head_Only_S42_R002/best.pt` (99.03 MiB) — parent of `T08`, `T09`, `T11`, `T12`, `T13`, `T14`, `T17`, `T18`, `T21`
- `T13_YOLOv8m_Head_Continuation_S42_R001/best.pt` (99.03 MiB)
- `T14_YOLOv8m_Hybrid_S42_R002/best.pt` (14.49 MiB) — requires `T07_Head_Only` parent
- `T15_YOLO11m_Head_Only_S42_R001/best.pt` (77.01 MiB) — parent of `T15` YOLO11m evaluations
- `T16_YOLOv8m_Head_Only_S123_R001/best.pt` (99.03 MiB) — parent of `T16` Seed 123
- `T16_YOLOv8m_Head_Only_S2026_R001/best.pt` (99.03 MiB) — parent of `T16` Seed 2026

### 2.2 Large Raw Prediction JSON Dumps (8 Files, 629.49 MiB)
Excluded from Git due to file size (21.19–214.63 MiB, exceeding GitHub's 100 MiB file limit):
- `T08_YOLOv8m_Identity_S42_R001/predictions.json` (22.72 MiB)
- `T10_YOLOv8m_Validation_S42_R001/predictions.json` (23.80 MiB)
- `T15_YOLO11m_Direct_Transfer_S42_R001/predictions.json` (22.12 MiB)
- `T15_YOLO11m_Identity_S42_R001/predictions.json` (21.19 MiB)
- `T21_YOLOv8m_BDD100K_Night_ZeroShot_S42_R002/`: `Head_Only_predictions.json` (63.38 MiB), `Head_Only_shared_predictions_coco.json` (191.32 MiB), `Module_Only_predictions.json` (71.32 MiB), `Module_Only_shared_predictions_coco.json` (214.63 MiB)

### 2.3 Intentionally Withheld Third-Party Dataset Imagery & Raw Annotations (5 Files Moved to Private Holding)
Withheld to comply with third-party ExDark image rights and `DATASET_TERMS.md` Section 5 ("No Redistribution or Repackaging"):
- `assets/Figure_9_Qualitative.png` (11,044,495 B) — ExDark Test photographs
- `results/03_main_experiments/T10_Validation/.../gate_samples.png` (1,163,693 B) — ExDark Validation crops
- `results/04_ablation_and_generalization/T15_Second_Detector/Direct_Transfer/.../gate_samples.png` (1,163,693 B) — ExDark Validation crops
- `results/05_efficiency_and_final_evaluation/T21_Final_Evaluation/ExDark_Test/.../ground_truth.json` (102,900 B) — raw ExDark Test YOLO bounding boxes
- `results/05_efficiency_and_final_evaluation/T21_Final_Evaluation/ExDark_Test/.../shared_ground_truth_coco.json` (333,016 B) — raw ExDark Test COCO bounding boxes

### 2.4 Excluded Third-Party Datasets & Derived Labels
- ExDark raw images/labels, pretrained `yolov8m.pt` & `yolo11m.pt`, BDD100K raw images/annotations, and derived BDD100K `ground_truth_coco.json` & `labels/*.txt` are excluded.
