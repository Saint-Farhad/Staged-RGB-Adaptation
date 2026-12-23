"""
V4.3 diagnostics extension — additive-only instrumentation.

This module contains NO training-time loss terms and does not change the
gradient path, the architecture, or any existing lambda/weighting math in
``modules.py`` / ``integration.py``. Everything here is read-only reporting:
scalar summaries computed under ``torch.no_grad()`` (or on already-detached
tensors) that are merged into the ``dict`` Ultralytics turns into
``train/*`` and ``val/*`` columns in ``results.csv``, or into the per-epoch
``metrics`` dict that becomes ``metrics/*`` columns.

Design notes / assumptions (read before trusting the numbers):

1. Ultralytics' own per-batch dict-averaging is what turns any key added to
   the ``loss()`` items dict into a ``train/<key>`` and ``val/<key>`` column,
   averaged over the epoch. Since the validation dataloader is deterministic
   (no shuffle, no augmentation) and iterates the *entire* validation split
   every epoch, the ``val/*`` columns produced this way are already exactly
   the "fixed validation subset, evaluated every epoch" diagnostics you
   asked for in item 1-4 of your list -- and they cover the whole val split,
   which is strictly more information than a hand-picked 32-image subset.
   That is why correction diagnostics / gate distribution / luminance-
   conditioned stats / weighted-aux breakdown are implemented as extra
   dict keys (see ``correction_diagnostics``, ``gate_distribution``,
   ``luminance_conditioned_stats``) rather than a separate subset runner.

2. Items 5 (baseline pairing), 6 (per-class mAP) and 7 (paired detection
   stats on a small fixed subset) are genuinely different: they need
   detector-level outputs (boxes, confidences, matching), not just the
   photometric tensors the loss already has in hand. They are implemented
   against the Ultralytics 8.x ``DetectionValidator`` / ``DetMetrics`` /
   ``ops`` API surface, which has been stable for a long time but is not
   pinned or version-tested here (no network access at authoring time).
   Every one of these functions is written to fail soft: on any
   AttributeError/ImportError/shape mismatch it logs a one-time warning and
   returns an empty dict (or NaN-filled columns) instead of raising, so a
   mismatch in your exact Ultralytics build degrades the *extra* CSV
   columns, not your training run. Verify column values against a short
   sanity run before trusting them for analysis -- see the docstring of
   ``run_fixed_subset_detection_diagnostics`` for a manual cross-check
   recipe.

3. Percentile/quantile diagnostics are computed per batch and then
   epoch-averaged by Ultralytics' existing mechanism (mean-of-per-batch-
   quantiles), not a single global quantile over every pixel in the epoch.
   For the batch sizes typical of this project the two are close, but they
   are not identical -- documented here rather than silently glossed over.
"""

from __future__ import annotations

import json
import os
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from core.modules import LocalDetailExtractor

_EPS = 1.0e-6
_detail_extractor = LocalDetailExtractor(kernel_size=3)

_warned_once: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key in _warned_once:
        return
    _warned_once.add(key)
    warnings.warn(f"[V4.3 diagnostics] {message}", RuntimeWarning, stacklevel=2)


# ---------------------------------------------------------------------------
# Small shared primitives (kept local so this file has no dependency on the
# loss class -- these mirror, but do not replace or alter, the equivalent
# helpers already used for training in integration.py / modules.py).
# ---------------------------------------------------------------------------


def _luminance(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _rgb_to_hsv(x: torch.Tensor, eps: float = 1.0e-8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized RGB->HSV. H in [0,1) (cyclic), S,V in [0,1]. Diagnostics only."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    maxc, _ = x.max(dim=1, keepdim=True)
    minc, _ = x.min(dim=1, keepdim=True)
    v = maxc
    diff = (maxc - minc).clamp_min(eps)
    s = torch.where(maxc > eps, diff / maxc.clamp_min(eps), torch.zeros_like(maxc))

    rc = (maxc - r) / diff
    gc = (maxc - g) / diff
    bc = (maxc - b) / diff

    h = torch.zeros_like(maxc)
    h = torch.where(maxc == r, bc - gc, h)
    h = torch.where(maxc == g, 2.0 + rc - bc, h)
    h = torch.where(maxc == b, 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    h = torch.where((maxc - minc) <= eps, torch.zeros_like(h), h)
    return h, s, v


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Weighted mean with a deterministic zero result for an empty mask."""
    w = weight.clamp_min(0.0)
    denom = w.sum()
    numer = (value * w).sum()
    return torch.where(denom > _EPS, numer / denom.clamp_min(_EPS), torch.zeros_like(numer))


def _subsample_flat(flat: torch.Tensor, max_samples: int = 200_000) -> torch.Tensor:
    n = flat.numel()
    if n <= max_samples:
        return flat
    stride = max(1, n // max_samples)
    return flat[::stride]


# ---------------------------------------------------------------------------
# 1. Gate distribution (item 2 of your list)
# ---------------------------------------------------------------------------


def gate_distribution(gate: torch.Tensor, prefix: str = "corr_gate") -> dict[str, torch.Tensor]:
    """Mean + p10/p50/p90/p95/p99 of the gate tensor.

    NOTE: this is in *addition* to the existing ``corr_gate`` (mean-only)
    column already produced elsewhere in the pipeline -- that column is left
    untouched. These new keys use the ``_p10`` / ``_p50`` / ... suffixes so
    nothing already in your CSV is renamed or removed.
    """
    with torch.no_grad():
        flat = _subsample_flat(gate.detach().float().reshape(-1))
        qs = torch.tensor([0.10, 0.50, 0.90, 0.95, 0.99], device=flat.device, dtype=flat.dtype)
        quantiles = torch.quantile(flat, qs)
        out = {f"{prefix}_p10": quantiles[0], f"{prefix}_p50": quantiles[1],
               f"{prefix}_p90": quantiles[2], f"{prefix}_p95": quantiles[3],
               f"{prefix}_p99": quantiles[4]}
    return out


# ---------------------------------------------------------------------------
# 2. Luminance-conditioned behaviour (item 3 of your list)
# ---------------------------------------------------------------------------


def luminance_bands(
    Y: torch.Tensor,
    dark_max: float = 1.0 / 3.0,
    bright_min: float = 2.0 / 3.0,
) -> dict[str, torch.Tensor]:
    dark = (Y < dark_max).float()
    bright = (Y >= bright_min).float()
    mid = (1.0 - dark - bright).clamp_min(0.0)
    return {"dark": dark, "mid": mid, "bright": bright}


def luminance_conditioned_stats(
    I_in: torch.Tensor,
    I_out: torch.Tensor,
    gate: torch.Tensor,
    dark_max: float = 1.0 / 3.0,
    bright_min: float = 2.0 / 3.0,
) -> dict[str, torch.Tensor]:
    """corr_deltaY_{dark,mid,bright} and gate_{dark,mid,bright}.

    Bands are defined on input luminance Y_in using fixed thirds
    (Y<1/3 / 1/3<=Y<2/3 / Y>=2/3). These thresholds are diagnostic-only and
    intentionally separate from the loss's own bright-region thresholds
    (``bright_start``/``bright_end``/``gate_bright_start``/``gate_bright_end``)
    so this file never has to read, or stay in sync with, the loss's
    internal schedule.
    """
    with torch.no_grad():
        I_in = I_in.detach().float()
        I_out = I_out.detach().float()
        Y_in = _luminance(I_in)
        Y_out = _luminance(I_out)
        delta_y = (Y_out - Y_in).abs()

        bands = luminance_bands(Y_in, dark_max, bright_min)
        gate = gate.detach().float()

        out: dict[str, torch.Tensor] = {}
        for name, mask in bands.items():
            out[f"corr_deltaY_{name}"] = _weighted_mean(delta_y, mask)
            gmask = mask
            if gate.shape[-2:] != mask.shape[-2:]:
                gmask = F.interpolate(mask, size=gate.shape[-2:], mode="nearest")
            out[f"gate_{name}"] = _weighted_mean(gate, gmask)
    return out


# ---------------------------------------------------------------------------
# 3. Correction diagnostics (item 1 of your list)
# ---------------------------------------------------------------------------


def correction_diagnostics(
    I_in: torch.Tensor,
    I_out: torch.Tensor,
    clip_eps: float = 1.0e-3,
    valid_color_threshold: float = 0.02,
    hue_saturation_floor: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Pure measurement of what the correction actually did to the image.

    None of these feed the loss; they exist so you can read, from the CSV
    alone, how much the module moved luminance/color/detail this epoch.
    """
    with torch.no_grad():
        I_in = I_in.detach().float()
        I_out = I_out.detach().float()

        Y_in = _luminance(I_in)
        Y_out = _luminance(I_out)
        delta_y_map = Y_out - Y_in
        delta_rgb_map = (I_out - I_in).abs()

        sum_in = I_in.sum(dim=1, keepdim=True)
        sum_out = I_out.sum(dim=1, keepdim=True)
        valid = (sum_in > valid_color_threshold).float()

        c_in = I_in / sum_in.clamp_min(1.0e-5)
        c_out = I_out / sum_out.clamp_min(1.0e-5)
        color_drift_map = (c_out - c_in).abs().mean(dim=1, keepdim=True)

        r_in, g_in = c_in[:, 0:1], c_in[:, 1:2]
        r_out, g_out = c_out[:, 0:1], c_out[:, 1:2]
        chroma_shift_map = torch.sqrt(
            (r_out - r_in) ** 2 + (g_out - g_in) ** 2 + 1.0e-12
        )

        h_in, s_in, _ = _rgb_to_hsv(I_in)
        h_out, s_out, _ = _rgb_to_hsv(I_out)
        hue_d = (h_out - h_in).abs()
        hue_d = torch.min(hue_d, 1.0 - hue_d) * 360.0
        # Hue is unstable/undefined on near-gray pixels; weight by input
        # saturation (with a floor) instead of throwing those pixels away
        # entirely, so the metric is not dominated by achromatic noise.
        hue_weight = s_in.clamp_min(hue_saturation_floor)
        sat_delta_map = s_out - s_in

        clip_mask = ((I_out < clip_eps) | (I_out > 1.0 - clip_eps)).float()

        D_in = _detail_extractor(Y_in).abs().mean()
        D_out = _detail_extractor(Y_out).abs().mean()

        out = {
            "corr_delta_y": delta_y_map.abs().mean(),
            "corr_residual_y": delta_y_map.mean(),
            "corr_delta_rgb": delta_rgb_map.mean(),
            "corr_color_drift": _weighted_mean(color_drift_map, valid),
            "corr_chromaticity_shift": _weighted_mean(chroma_shift_map, valid),
            "corr_hue_shift": _weighted_mean(hue_d, hue_weight),
            "corr_saturation_delta": sat_delta_map.mean(),
            "corr_clip_ratio": clip_mask.mean(),
            "corr_detail_energy_ratio": D_out / (D_in + _EPS),
        }
    return out


# ---------------------------------------------------------------------------
# 4. Weighted auxiliary-loss breakdown (item 4 of your list)
# ---------------------------------------------------------------------------


def weighted_aux_breakdown(
    raw: dict[str, torch.Tensor],
    lam: dict[str, float],
    guard_scale: float,
    drive_scale: float,
    aux_gain: float,
) -> dict[str, torch.Tensor]:
    """lambda-weighted contribution of every aux term, plus the schedule
    scalars that make raw values comparable across V4.1/V4.2/V4.3 runs.

    ``aux_total_weighted`` is the sum of the lambda-weighted raw terms
    *before* the batch-size scaling and ``aux_gain`` multiplication applied
    later in ``_prepare_detector_loss_output`` -- i.e. it is the per-sample
    weighted objective, independent of batch size. ``aux_total_after_gain`` is
    that same scalar after ``aux_gain`` but still before batch-size scaling.
    The existing ``aux_total`` column is left exactly as-is for backward
    compatibility with earlier runs.
    """
    with torch.no_grad():
        out: dict[str, torch.Tensor] = {}
        total = None
        for k, v in raw.items():
            w = float(lam.get(k, 0.0)) * v.detach()
            out[f"aux_weighted_{k}"] = w
            total = w if total is None else total + w
        if total is None:
            total = torch.zeros((), device=next(iter(raw.values())).device)
        out["aux_total_weighted"] = total
        # Per-sample objective after aux_gain, before Ultralytics batch-size
        # scaling. This is the clean schedule-aware scalar for cross-epoch/run
        # comparison. Existing ``aux_total`` remains untouched for backwards
        # compatibility and still reflects the actual batch-scaled auxiliary
        # loss added to the detector objective.
        out["aux_total_after_gain"] = total * float(aux_gain)
        out["guard_scale"] = torch.tensor(float(guard_scale), device=total.device)
        out["drive_scale"] = torch.tensor(float(drive_scale), device=total.device)
        out["aux_gain"] = torch.tensor(float(aux_gain), device=total.device)
    return out


def compute_batch_diagnostics(
    imgs: torch.Tensor,
    corrected: torch.Tensor,
    gate: torch.Tensor,
    raw: dict[str, torch.Tensor],
    lam: dict[str, float],
    guard_scale: float,
    drive_scale: float,
    aux_gain: float,
) -> dict[str, torch.Tensor]:
    """One call that produces every additive per-batch CSV column.

    Wrapped in try/except at the call site (see integration.py) so a shape
    surprise here degrades to "no extra columns this batch", never a
    training crash.
    """
    out: dict[str, torch.Tensor] = {}
    out.update(correction_diagnostics(imgs, corrected))
    out.update(gate_distribution(gate))
    out.update(luminance_conditioned_stats(imgs, corrected, gate))
    out.update(weighted_aux_breakdown(raw, lam, guard_scale, drive_scale, aux_gain))
    return out


# ---------------------------------------------------------------------------
# 5. Baseline (uncorrected) detector pairing (item 5 of your list)
# ---------------------------------------------------------------------------


@contextmanager
def identity_correction(correction_module: torch.nn.Module):
    """Temporarily make ``correction_module`` an identity pass-through.

    Implemented as a bound-method monkeypatch scoped to a ``with`` block so
    it never touches ``modules.py`` or the normal training/inference code
    path in ``integration.py``. Restores the original ``forward`` on exit
    even if the block raises.
    """
    original_forward = correction_module.forward

    def _identity_forward(x: torch.Tensor):
        b, _, h, w = x.shape
        gate = torch.ones((b, 1, h, w), device=x.device, dtype=x.dtype)
        zero3 = torch.zeros((b, 3, h, w), device=x.device, dtype=x.dtype)
        zero1 = torch.zeros((b, 1, h, w), device=x.device, dtype=x.dtype)
        return x, gate, zero3, zero1

    correction_module.forward = _identity_forward
    try:
        yield
    finally:
        correction_module.forward = original_forward


def compute_baseline_metrics(trainer) -> dict[str, float]:
    """Run the frozen detector once on *uncorrected* images and cache it.

    Meant to be called lazily (once per training run) from
    ``LowLightTrainer.validate()``. Re-uses the trainer's own validator so
    preprocessing / dataloader / metric computation exactly matches the
    corrected-model validation pass -- the only difference is the
    correction module is bypassed via ``identity_correction`` for the
    duration of this one extra validator call.

    NOTE: this calls ``trainer.validator(trainer)`` a second time on the
    epoch where it first runs (only once for the whole run, then cached).
    That means the first validation epoch costs roughly 2x its normal
    validator time; every subsequent epoch reads the cached dict instead.
    If your Ultralytics build has validator side effects that assume it is
    called exactly once per epoch (e.g. plot/prediction-file overwrites),
    this extra call will re-trigger them; a training crash is prevented by
    the caller's try/except, but a quick look at the run's val artifacts
    after epoch 1 is worth doing once.
    """
    validator = getattr(trainer, "validator", None)
    if validator is None:
        _warn_once("baseline_no_validator", "trainer.validator not found; skipping baseline pairing.")
        return {}

    model = trainer.ema.ema if getattr(trainer, "ema", None) is not None and trainer.ema.ema is not None else trainer.model
    actual = model.module if hasattr(model, "module") else model
    correction = getattr(actual, "correction", None)
    if correction is None:
        _warn_once("baseline_no_correction", "model.correction not found; skipping baseline pairing.")
        return {}

    with identity_correction(correction):
        stats = validator(trainer)

    return {
        "baseline_precision": float(stats.get("metrics/precision(B)", float("nan"))),
        "baseline_recall": float(stats.get("metrics/recall(B)", float("nan"))),
        "baseline_mAP50": float(stats.get("metrics/mAP50(B)", float("nan"))),
        "baseline_mAP50-95": float(stats.get("metrics/mAP50-95(B)", float("nan"))),
    }


def ensure_baseline_metrics(trainer) -> dict[str, float]:
    cached = getattr(trainer, "_baseline_metrics_cache", None)
    if cached is not None:
        return cached
    try:
        cached = compute_baseline_metrics(trainer)
    except Exception as exc:  # noqa: BLE001 - deliberate: never let this break training
        _warn_once("baseline_failed", f"baseline computation failed ({exc!r}); baseline_* columns disabled.")
        cached = {}
    trainer._baseline_metrics_cache = cached
    return cached


# ---------------------------------------------------------------------------
# 6. Per-class metrics (item 6 of your list)
# ---------------------------------------------------------------------------


def per_class_metrics(trainer, class_names: tuple[str, ...]) -> dict[str, float]:
    """mAP50 / mAP50-95 per ExDark class, read off the just-run validator.

    Call this right after ``super().validate()`` has populated
    ``trainer.validator.metrics``. Uses ``class_names`` (the trainer's own
    fixed 12-class list) rather than trying to recover names from the
    validator, since the class set/order is already known and fixed here.

    Defensive against Ultralytics attribute-name drift: every access is a
    ``getattr(..., None)`` with a bounds check, and any single class that
    can't be read falls back to 0.0 rather than aborting the whole dict.
    """
    validator = getattr(trainer, "validator", None)
    box = getattr(getattr(validator, "metrics", None), "box", None)
    if box is None:
        _warn_once("per_class_no_box", "validator.metrics.box not found; per-class columns disabled.")
        return {}

    out: dict[str, float] = {}
    try:
        maps = getattr(box, "maps", None)  # mAP50-95 per class, full length nc, 0 if absent
        ap_class_index = list(getattr(box, "ap_class_index", []))
        all_ap = getattr(box, "all_ap", None)  # (n_present, 10) AP @ 0.5:0.95 per present class

        for cls_idx, cls_name in enumerate(class_names):
            safe_name = str(cls_name).strip().replace(" ", "_").lower()

            map5095 = 0.0
            if maps is not None and cls_idx < len(maps):
                map5095 = float(maps[cls_idx])
            out[f"metrics/mAP50-95_{safe_name}(B)"] = map5095

            map50 = 0.0
            if all_ap is not None and cls_idx in ap_class_index:
                pos = ap_class_index.index(cls_idx)
                if pos < len(all_ap) and len(all_ap[pos]) > 0:
                    map50 = float(all_ap[pos][0])
            out[f"metrics/mAP50_{safe_name}(B)"] = map50
    except Exception as exc:  # noqa: BLE001
        _warn_once("per_class_failed", f"per-class extraction failed ({exc!r}); columns disabled.")
        return {}
    return out


# ---------------------------------------------------------------------------
# 7. Paired detection statistics on a fixed diagnostic subset (item 7)
# ---------------------------------------------------------------------------


def _pick_fixed_indices(n_total: int, n_images: int) -> list[int]:
    if n_total <= n_images:
        return list(range(n_total))
    stride = max(1, n_total // n_images)
    return list(range(0, n_total, stride))[:n_images]


def run_fixed_subset_detection_diagnostics(
    trainer,
    n_images: int = 32,
    iou_thresholds: tuple[float, ...] = (0.25, 0.50, 0.75),
    conf_thres: float = 0.25,
    nms_iou: float = 0.45,
    max_det: int = 300,
) -> dict[str, float]:
    """TP/FP/FN, mean confidence and detections/image on a small fixed set.

    Deterministically samples ``n_images`` (stride-sampled, so every epoch
    reads the exact same images) from the validator's own validation
    dataset, runs the *current* corrected model through the same
    ``preprocess_batch`` used in training/val, decodes raw head output with
    ``ultralytics.utils.ops.non_max_suppression``, and greedily matches
    predictions to GT boxes by IoU at each threshold in ``iou_thresholds``.

    This is the part of the request with the most Ultralytics-internal
    surface area (dataset ``.collate_fn``/``im_files``, raw head output
    shape, ``ops.non_max_suppression`` signature). It is wrapped so any
    failure returns an empty dict instead of raising.

    Manual cross-check recipe (do this once after wiring it in): compare
    ``TP@50 + FN@50`` against the total GT instance count printed by
    Ultralytics' own validator for the same subset, and sanity-check
    ``detections/image`` against a couple of images viewed directly.
    """
    try:
        from ultralytics.utils import ops
        from ultralytics.utils.metrics import box_iou
    except Exception as exc:  # noqa: BLE001
        _warn_once("subset_no_ultra", f"could not import ultralytics.utils ({exc!r}); subset diagnostics disabled.")
        return {}

    validator = getattr(trainer, "validator", None)
    dataloader = getattr(validator, "dataloader", None)
    dataset = getattr(dataloader, "dataset", None)
    if dataset is None:
        _warn_once("subset_no_dataset", "validator.dataloader.dataset not found; subset diagnostics disabled.")
        return {}

    try:
        from torch.utils.data import DataLoader, Subset

        indices = _pick_fixed_indices(len(dataset), n_images)
        subset = Subset(dataset, indices)
        collate_fn = getattr(dataset, "collate_fn", None)
        loader = DataLoader(
            subset,
            batch_size=min(8, max(1, n_images)),
            shuffle=False,
            collate_fn=collate_fn,
        )

        model = trainer.ema.ema if getattr(trainer, "ema", None) is not None and trainer.ema.ema is not None else trainer.model
        actual = model.module if hasattr(model, "module") else model
        was_training = actual.training
        actual.eval()

        counts = {thr: {"tp": 0, "fp": 0, "fn": 0} for thr in iou_thresholds}
        total_conf_sum = 0.0
        total_dets = 0
        total_images = 0

        device = next(actual.parameters()).device

        with torch.no_grad():
            for batch in loader:
                batch = trainer.preprocess_batch(batch)
                imgs = batch["img"].to(device)
                raw_preds = actual(imgs)
                if isinstance(raw_preds, (list, tuple)):
                    raw_preds = raw_preds[0]

                nms_out = ops.non_max_suppression(
                    raw_preds,
                    conf_thres=conf_thres,
                    iou_thres=nms_iou,
                    max_det=max_det,
                )

                H, W = imgs.shape[-2:]
                bboxes = batch.get("bboxes")
                batch_idx = batch.get("batch_idx")

                for b_i, dets in enumerate(nms_out):
                    total_images += 1
                    if dets is None or dets.numel() == 0:
                        pred_xyxy = dets.new_zeros((0, 4)) if dets is not None else torch.zeros((0, 4))
                        pred_conf = torch.zeros((0,))
                        pred_cls = torch.zeros((0,))
                    else:
                        pred_xyxy = dets[:, :4]
                        pred_conf = dets[:, 4]
                        pred_cls = dets[:, 5]
                        total_conf_sum += float(pred_conf.sum())
                        total_dets += int(pred_conf.numel())

                    if bboxes is not None and batch_idx is not None:
                        sel = (batch_idx.long() == b_i)
                        gt_norm = bboxes[sel]
                        gt_xyxy = ops.xywh2xyxy(gt_norm) if gt_norm.numel() else gt_norm.new_zeros((0, 4))
                        if gt_xyxy.numel():
                            gt_xyxy = gt_xyxy * torch.tensor([W, H, W, H], device=gt_xyxy.device, dtype=gt_xyxy.dtype)
                    else:
                        gt_xyxy = torch.zeros((0, 4))

                    n_gt = gt_xyxy.shape[0]
                    n_pred = pred_xyxy.shape[0]

                    for thr in iou_thresholds:
                        if n_gt == 0 and n_pred == 0:
                            continue
                        if n_gt == 0:
                            counts[thr]["fp"] += n_pred
                            continue
                        if n_pred == 0:
                            counts[thr]["fn"] += n_gt
                            continue

                        iou = box_iou(pred_xyxy.float().cpu(), gt_xyxy.float().cpu())
                        matched_gt: set[int] = set()
                        tp = 0
                        order = torch.argsort(pred_conf, descending=True).cpu()
                        for p in order.tolist():
                            best_iou, best_j = -1.0, -1
                            for j in range(n_gt):
                                if j in matched_gt:
                                    continue
                                v = float(iou[p, j])
                                if v > best_iou:
                                    best_iou, best_j = v, j
                            if best_j >= 0 and best_iou >= thr:
                                matched_gt.add(best_j)
                                tp += 1
                        counts[thr]["tp"] += tp
                        counts[thr]["fp"] += n_pred - tp
                        counts[thr]["fn"] += n_gt - len(matched_gt)

        actual.train(was_training)

        out: dict[str, float] = {
            "diag_mean_confidence": (total_conf_sum / total_dets) if total_dets else 0.0,
            "diag_detections_per_image": (total_dets / total_images) if total_images else 0.0,
        }
        for thr in iou_thresholds:
            tag = f"{int(round(thr * 100))}"
            out[f"diag_TP@{tag}"] = float(counts[thr]["tp"])
            out[f"diag_FP@{tag}"] = float(counts[thr]["fp"])
            out[f"diag_FN@{tag}"] = float(counts[thr]["fn"])
        return out

    except Exception as exc:  # noqa: BLE001
        _warn_once("subset_failed", f"fixed-subset detection diagnostics failed ({exc!r}); columns disabled.")
        return {}


# ---------------------------------------------------------------------------
# 8. Run metadata dump (item 9 of your list)
# ---------------------------------------------------------------------------


def write_run_metadata(trainer, extra: dict[str, Any], path: Path | str) -> None:
    """Write a best-effort run_metadata.json once at train start.

    ``extra`` should carry everything the trainer/model already know and
    that this function cannot safely infer generically (lambdas, guard/
    drive schedule, correction-module hyperparameters, class mapping).
    Environment fields (torch/cuda/ultralytics versions, GPU) are filled in
    here. Never raises: a failed write is logged once and skipped.
    """
    try:
        import torch as _torch

        meta: dict[str, Any] = dict(extra)

        meta["torch_version"] = _torch.__version__
        meta["cuda_version"] = getattr(_torch.version, "cuda", None)
        meta["cuda_available"] = bool(_torch.cuda.is_available())
        meta["device_count"] = int(_torch.cuda.device_count()) if _torch.cuda.is_available() else 0
        if _torch.cuda.is_available():
            meta["gpu"] = _torch.cuda.get_device_name(0)

        try:
            import ultralytics

            meta["ultralytics_version"] = ultralytics.__version__
        except Exception:  # noqa: BLE001
            meta["ultralytics_version"] = None

        meta["diagnostics_runtime"] = {
            "baseline_enabled": os.getenv("V43_DIAG_BASELINE", "0") == "1",
            "subset_enabled": os.getenv("V43_DIAG_SUBSET", "0") == "1",
            "ddp_world_size": int(os.getenv("WORLD_SIZE", "1")),
            "ema_progress_sync": True,
            "validation_progress_sync": True,
        }

        args = getattr(trainer, "args", None)
        if args is not None:
            try:
                meta["ultralytics_args"] = dict(vars(args))
            except Exception:  # noqa: BLE001
                meta["ultralytics_args"] = str(args)

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)
    except Exception as exc:  # noqa: BLE001
        _warn_once("metadata_failed", f"could not write run_metadata.json ({exc!r}).")
