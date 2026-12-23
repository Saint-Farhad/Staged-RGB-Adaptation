# Dataset Reconstruction Requirements

No raw images or third-party dataset annotations are distributed in this repository. To reproduce dataset-dependent experiments locally, obtain both datasets from their upstream sources and configure paths in `configs/paths.json` (copied from `configs/paths.example.json`) or via `STAGED_RGB_EXDARK_ROOT` / `STAGED_RGB_BDD100K_ROOT`.

---

## 1. Primary Dataset: ExDark (12 Classes)

- **Upstream Source:** Exclusively Dark (ExDark) dataset (Loh & Chan, CVIU 2019).
- **Locked Splits (`manifests/T02_Dataset_Manifest_S42_R005/dataset_manifest.json`):**
  - `train`: **4,314** images (`13,803` valid boxes)
  - `val`: **1,237** images (`3,971` valid boxes)
  - `test`: **626** images (`6,177` total images across `train/val/test`)
- **Locked Content SHA-256:**
  - Full portable dataset (`19,716` files excluding `exdark.yaml` and `.cache`): `7bb5673b98fd561f371a835c220393fdd4d3d60c0a68265eeeb3e684c916d0fd`
  - Test split (`1,252` files): `ff080243f7ea2c96b99106244eab1533484c65b3eded2824657d265e1a8a9970`
- **12-Class YOLO Order (`nc: 12`):**
  `0: Bicycle`, `1: Boat`, `2: Bottle`, `3: Bus`, `4: Car`, `5: Cat`, `6: Chair`, `7: Cup`, `8: Dog`, `9: Motorbike`, `10: People`, `11: Table`
- **Directory Layout & `exdark.yaml`:**
  Arrange `ExDark/images/{train,val,test}/` and `ExDark/labels/{train,val,test}/` matching `manifests/T02_Dataset_Manifest_S42_R005/image_label_pairs.csv` (6,177 pairs), and place `exdark.yaml` in the parent directory with `path: <EXDARK_ROOT>/ExDark`, `train: images/train`, `val: images/val`, `test: images/test`, `nc: 12`, and `names: [Bicycle, ..., Table]`.
  Verify integrity with `notebooks/02_validation/T02_Dataset_Manifest/t02-dataset-manifest.ipynb`.

---

## 2. Zero-Shot Generalization Dataset: BDD100K Night (5 Shared Classes)

- **Upstream Source:** BDD100K `100k/val` images and detection validation labels (`https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst`; subject to BDD100K license).
- **Selection Rule (`manifests/T15_BDD100K_Night_Manifest_S42_R001/target_dataset_manifest.json`):**
  - Subset: `100k/val` filtered by `attributes.timeofday == "night"`
  - Counts: **3,929** images, **39,359** shared positive boxes, **125** `rider` crowd-ignore boxes, **54** images without shared positive boxes
  - Image list: `manifests/T15_BDD100K_Night_Manifest_S42_R001/image_manifest.csv` (`image_manifest_sha256`: `762dc1a4ab9ad9de4b436e2276780dd296dd4c5dfc4b5b7ca229f40584ad9e5b`)
- **Shared 5-Class Mapping (`manifests/T15_BDD100K_Night_Manifest_S42_R001/class_mapping.json`):**
  - `bike` -> ExDark `0` (`Bicycle`) -> COCO `1`
  - `bus` -> ExDark `3` (`Bus`) -> COCO `2`
  - `car` -> ExDark `4` (`Car`) -> COCO `3`
  - `motor` -> ExDark `9` (`Motorbike`) -> COCO `4`
  - `person` -> ExDark `10` (`People`) -> COCO `5`
  - `rider` -> `People` crowd-ignore region (`iscrowd=1`), not positive ground truth.
- **Regeneration Requirement:** Derived BDD100K `ground_truth_coco.json` and `labels/*.txt` are excluded pending BDD100K redistribution review. Re-generate them locally from your downloaded BDD100K `100k/val` using `notebooks/04_ablation_and_generalization/T15_Cross_Dataset/t15-bdd100k-night-manifest.ipynb` before running `T21` BDD100K Night evaluation.
