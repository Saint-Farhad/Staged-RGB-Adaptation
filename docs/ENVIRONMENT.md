# Environment Specification & Provenance

> **Important Scope Notice:** The versions below document the **exact historical execution environments** recorded in `manifests/*/environment.json` and `docs/T19_T20_TECHNICAL_VALIDATION_REPORT.md`. Clean-environment re-installation and end-to-end re-execution outside the original Kaggle/local sessions have **not** been tested during release packaging.

## 1. Historical GPU Execution Stack (28 Runs, NVIDIA Tesla T4)
- **Python:** `3.13.16`
- **PyTorch / Torchvision:** `torch==2.11.0+cu130`, `torchvision==0.26.0+cu130`
- **CUDA / cuDNN:** CUDA `13.0`; runtime `torch.backends.cudnn.version() == 92700` (pip metadata `nvidia-cudnn-cu13==9.19.0.56`)
- **Detector Framework:** `ultralytics==8.4.137` (`ultralytics-thop==2.2.5`, `ultralytics-platform==0.2.1`)
- **Numerics & Evaluation:** `numpy==2.1.3`, `pycocotools==2.0.11`
- **Runtime Downloads Observed:** Ultralytics downloaded `Arial.ttf` and `yolo26n.pt` (AMP check helper; not scientific detector initialization) at startup. Offline runs require pre-populated Ultralytics caches.

## 2. Historical CPU Manifest Stack (`T01`, `T02`, `T15_Cross_Dataset`)
- **Python:** `3.13.18` on `Linux-6.18.55+-x86_64-with-glibc2.39`
- **Packages:** `numpy==2.1.3`, `pycocotools==2.0.11`

## 3. Additional Unpinned Notebook Imports
- `pandas`, `scipy`, `matplotlib`, `opencv-python` (`cv2`), `pillow` (`PIL`), `pyyaml` (`yaml`) — versions were not recorded in `environment.json` (except `pandas`/`numpy` in `08_analysis` metadata).

## 4. Untested Local Installation Guidance
See [`requirements.txt`](../requirements.txt) and [`environment.lock.json`](../environment.lock.json). Because `torch==2.11.0+cu130` targets CUDA 13.0 wheels, install PyTorch matching your local CUDA driver/wheel index before installing the remaining packages. Compatibility on non-tested Python/PyTorch/Ultralytics builds is **not** guaranteed.
