"""Training and detector integration for lightweight low-light correction.

The detector remains frozen during optimization; only the correction module
is trainable. The training objective combines the detector loss with
darkness-selective tone supervision and photometric preservation terms.
Ground-truth box geometry is used only in the auxiliary training loss.

The auxiliary objective uses separate schedules for tone drive and
preservation guards. Exact integer downsampling uses fixed-window average
pooling; other resize shapes use nearest-exact interpolation.

The correction architecture and inference path are independent of detector
features and ground-truth annotations. Internal diagnostics are separate
from the scientific method.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.models.yolo.detect.train import DetectionTrainer

from core.modules import LowLightCorrectionModule


_DIAG_MODULE: Any = None
_DIAG_IMPORT_FAILED = False


def _get_optional_diagnostics():
    """Load and cache optional monitoring on first use when enabled.

    V43_DIAG_ENABLE=1 enables monitoring; V43_DIAG_ENABLE=0 disables it.
    If unset, either legacy baseline/subset flag can opt in. Set these
    flags before starting a training run and keep them fixed throughout
    that run. Failed imports are not retried in the same process.
    """
    global _DIAG_MODULE, _DIAG_IMPORT_FAILED

    enabled = os.getenv("V43_DIAG_ENABLE")
    if enabled is None:
        enabled = (
            "1"
            if (
                os.getenv("V43_DIAG_BASELINE", "0") == "1"
                or os.getenv("V43_DIAG_SUBSET", "0") == "1"
            )
            else "0"
        )
    if enabled != "1" or _DIAG_IMPORT_FAILED:
        return None

    if _DIAG_MODULE is None:
        try:
            from core import diagnostics as _diag

            _DIAG_MODULE = _diag
        except Exception as exc:
            _DIAG_IMPORT_FAILED = True
            print(
                f"Optional diagnostics unavailable ({exc!r}); "
                "continuing without it."
            )
            return None
    return _DIAG_MODULE


class TaskOrientedLowLightLoss(nn.Module):
    """Training-only, task-oriented photometric objective.

    Object-weighted and global tone terms guide dark regions toward target
    luminance. Preservation terms constrain bright regions, gate use, local
    structure, detail, chromaticity, and saturation. Ground-truth box geometry
    influences the tone objectives only; it is not an input to the correction
    module.
    """

    def __init__(
        self,
        gamma_obj: float = 0.72,
        gamma_bg: float = 0.80,
        fade_start: float = 0.35,
        fade_end: float = 0.65,
        tone_huber_beta: float = 0.03,
        tone_darkness_power: float = 1.50,
        bright_start: float = 0.55,
        bright_end: float = 0.75,
        bright_rgb_weight: float = 0.50,
        gate_bright_start: float = 0.55,
        gate_bright_end: float = 0.75,
        gate_bright_floor: float = 0.25,
        structure_window: int = 7,
        structure_var_floor: float = 2.0e-4,
        detail_kernel_size: int = 3,
        color_sum_threshold: float = 0.03,
        saturation_threshold: float = 0.98,
        gt_min_box_size: float = 0.015,
        gt_box_plateau: float = 0.35,
        gt_mask_max_size: int = 160,
        loss_max_size: int = 320,
    ) -> None:
        super().__init__()

        if not (0.0 < gamma_obj < 1.0 and 0.0 < gamma_bg < 1.0):
            raise ValueError("gamma_obj and gamma_bg must be in (0,1)")
        if gamma_obj > gamma_bg:
            raise ValueError(
                "gamma_obj should be <= gamma_bg so objects receive at least "
                "as much lift as the background."
            )
        if not (0.0 <= fade_start < fade_end <= 1.0):
            raise ValueError("Require 0 <= fade_start < fade_end <= 1")
        if tone_darkness_power <= 0.0:
            raise ValueError("tone_darkness_power must be > 0")
        if not (0.0 <= bright_start < bright_end <= 1.0):
            raise ValueError("Require 0 <= bright_start < bright_end <= 1")
        if bright_rgb_weight < 0.0:
            raise ValueError("bright_rgb_weight must be >= 0")
        if not (0.0 <= gate_bright_start < gate_bright_end <= 1.0):
            raise ValueError("Require 0 <= gate_bright_start < gate_bright_end <= 1")
        if not (0.0 <= gate_bright_floor < 1.0):
            raise ValueError("gate_bright_floor must be in [0,1)")
        if tone_huber_beta <= 0.0:
            raise ValueError("tone_huber_beta must be > 0")
        if structure_window < 3 or structure_window % 2 == 0:
            raise ValueError("structure_window must be odd and >= 3")
        if detail_kernel_size < 3 or detail_kernel_size % 2 == 0:
            raise ValueError("detail_kernel_size must be odd and >= 3")
        if gt_mask_max_size < 16 or loss_max_size < 32:
            raise ValueError("loss resolutions are unrealistically small")

        self.gamma_obj = float(gamma_obj)
        self.gamma_bg = float(gamma_bg)
        self.fade_start = float(fade_start)
        self.fade_end = float(fade_end)
        self.tone_huber_beta = float(tone_huber_beta)
        self.tone_darkness_power = float(tone_darkness_power)
        self.bright_start = float(bright_start)
        self.bright_end = float(bright_end)
        self.bright_rgb_weight = float(bright_rgb_weight)
        self.gate_bright_start = float(gate_bright_start)
        self.gate_bright_end = float(gate_bright_end)
        self.gate_bright_floor = float(gate_bright_floor)
        self.structure_window = int(structure_window)
        self.structure_var_floor = float(structure_var_floor)
        self.detail_kernel_size = int(detail_kernel_size)
        self.color_sum_threshold = float(color_sum_threshold)
        self.saturation_threshold = float(saturation_threshold)
        self.gt_min_box_size = float(gt_min_box_size)
        self.gt_box_plateau = float(gt_box_plateau)
        self.gt_mask_max_size = int(gt_mask_max_size)
        self.loss_max_size = int(loss_max_size)
        self._tone_eps = 1.0e-4
        self._structure_eps = 1.0e-5

    @staticmethod
    def luminance(image: torch.Tensor) -> torch.Tensor:
        return (
            0.299 * image[:, 0:1]
            + 0.587 * image[:, 1:2]
            + 0.114 * image[:, 2:3]
        )

    @staticmethod
    def darkness_map(Y: torch.Tensor) -> torch.Tensor:
        return (1.0 - Y).clamp(0.0, 1.0)

    @staticmethod
    def _smoothstep(x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    @staticmethod
    def _weighted_mean(
        value: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1.0e-6,
    ) -> torch.Tensor:
        return (value * weight).sum() / (weight.sum() + eps)

    def _tone_curve_target(
        self,
        Y: torch.Tensor,
        gamma: float,
    ) -> torch.Tensor:
        safe_luminance = Y.clamp_min(self._tone_eps)
        gamma_curve = safe_luminance.pow(gamma).clamp(0.0, 1.0)
        correction_demand = (
            (self.fade_end - Y)
            / max(self.fade_end - self.fade_start, 1.0e-6)
        ).clamp(0.0, 1.0)
        fade_weight = self._smoothstep(correction_demand)
        return Y + fade_weight * (gamma_curve - Y).clamp(min=0.0)

    @staticmethod
    def _local_stats(
        x: torch.Tensor,
        kernel_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        padding = kernel_size // 2
        local_mean = F.avg_pool2d(
            x,
            kernel_size,
            stride=1,
            padding=padding,
            count_include_pad=False,
        )
        local_mean_square = F.avg_pool2d(
            x * x,
            kernel_size,
            stride=1,
            padding=padding,
            count_include_pad=False,
        )
        local_variance = (local_mean_square - local_mean * local_mean).clamp_min(0.0)
        return local_mean, local_variance

    @staticmethod
    def _deterministic_resize(
        x: torch.Tensor,
        size: tuple[int, int],
    ) -> torch.Tensor:
        """Resize using the project's deterministic downsampling policy.

        Exact integer reductions use fixed-window average pooling. Other
        shapes use nearest-exact interpolation. Area interpolation and
        adaptive average pooling are avoided because their CUDA backward
        paths may be nondeterministic on the target training stack.
        """
        input_height, input_width = (int(x.shape[-2]), int(x.shape[-1]))
        target_height, target_width = (int(size[0]), int(size[1]))

        if target_height <= 0 or target_width <= 0:
            raise ValueError(f"Invalid resize target: {(target_height, target_width)}")

        if input_height == target_height and input_width == target_width:
            return x

        if (
            target_height <= input_height
            and target_width <= input_width
            and input_height % target_height == 0
            and input_width % target_width == 0
        ):
            kernel_height = input_height // target_height
            kernel_width = input_width // target_width
            return F.avg_pool2d(
                x,
                kernel_size=(kernel_height, kernel_width),
                stride=(kernel_height, kernel_width),
                count_include_pad=False,
            )

        return F.interpolate(
            x,
            size=(target_height, target_width),
            mode="nearest-exact",
        )

    def _resize_pair(
        self,
        I_in: torch.Tensor,
        I_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, height, width = I_in.shape
        if max(height, width) <= self.loss_max_size:
            return I_in, I_out

        scale = self.loss_max_size / float(max(height, width))
        size = (
            max(1, int(round(height * scale))),
            max(1, int(round(width * scale))),
        )

        return (
            self._deterministic_resize(I_in, size),
            self._deterministic_resize(I_out, size),
        )

    # ------------------------------------------------------------------
    # Tone objectives
    # ------------------------------------------------------------------

    def global_tone_loss(
        self,
        Y_out: torch.Tensor,
        Y_in: torch.Tensor,
        obj_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute darkness-weighted global tone error with object attenuation."""
        target = self._tone_curve_target(Y_in, self.gamma_bg).detach()
        tone_error = F.smooth_l1_loss(
            Y_out,
            target,
            reduction="none",
            beta=self.tone_huber_beta,
        )
        darkness = self.darkness_map(Y_in.detach())
        weight = darkness.pow(self.tone_darkness_power)
        if obj_mask is not None:
            # The object target has a separate, stronger term; leave only a
            # small amount of global context loss inside objects.
            weight = weight * (1.0 - 0.85 * obj_mask.detach())
        return self._weighted_mean(tone_error, weight)

    @staticmethod
    def _reduce_to_mask(
        x: torch.Tensor,
        size: tuple[int, int],
    ) -> torch.Tensor:
        """Reduce a spatial map using the deterministic resize policy."""
        return TaskOrientedLowLightLoss._deterministic_resize(x, size)

    def object_tone_loss(
        self,
        Y_out: torch.Tensor,
        Y_in: torch.Tensor,
        box_weight: torch.Tensor,
        batch_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-box tone error using soft geometry and darkness weights."""
        if box_weight.numel() == 0:
            return Y_out.sum() * 0.0

        mask_height, mask_width = box_weight.shape[-2:]
        target = self._tone_curve_target(Y_in, self.gamma_obj).detach()
        pixel_losses = F.smooth_l1_loss(
            Y_out,
            target,
            reduction="none",
            beta=self.tone_huber_beta,
        )
        pixel_losses = self._reduce_to_mask(
            pixel_losses,
            (mask_height, mask_width),
        ).squeeze(1)
        darkness = self._reduce_to_mask(
            self.darkness_map(Y_in.detach()),
            (mask_height, mask_width),
        ).squeeze(1)
        darkness_powered = darkness.pow(self.tone_darkness_power)

        box_pixel_losses = pixel_losses[batch_idx.long()]
        box_darkness_weights = darkness_powered[batch_idx.long()]
        effective_weight = box_weight * (0.25 + 0.75 * box_darkness_weights)
        weight_sum = effective_weight.flatten(1).sum(dim=1) + 1.0e-6
        box_losses = (
            (box_pixel_losses * effective_weight).flatten(1).sum(dim=1)
            / weight_sum
        )
        return box_losses.mean()

    def bright_preservation_loss(
        self,
        I_in: torch.Tensor,
        I_out: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize luminance and RGB changes in bright regions."""
        # Luminance alone may miss chromatic shifts. Constrain both
        # luminance and per-channel RGB residuals.
        input_luminance = self.luminance(I_in).detach()
        output_luminance = self.luminance(I_out)

        bright_weight = self._smoothstep(
            (input_luminance - self.bright_start)
            / max(self.bright_end - self.bright_start, 1.0e-6)
        )

        luminance_error = F.smooth_l1_loss(
            output_luminance,
            input_luminance,
            reduction="none",
            beta=0.02,
        )
        rgb_error = F.smooth_l1_loss(
            I_out,
            I_in.detach(),
            reduction="none",
            beta=0.02,
        ).mean(dim=1, keepdim=True)

        preservation_error = luminance_error + self.bright_rgb_weight * rgb_error
        return self._weighted_mean(preservation_error, bright_weight)

    def gate_bright_selectivity_loss(
        self,
        I_in: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize gate values above a floor in bright regions.

        Luminance-conditioned weights avoid globally suppressing correction
        in shadows. The term does not use ground-truth annotations.
        """
        input_luminance = self.luminance(I_in).detach()
        bright_weight = self._smoothstep(
            (input_luminance - self.gate_bright_start)
            / max(self.gate_bright_end - self.gate_bright_start, 1.0e-6)
        )
        gate_excess = F.relu(gate - self.gate_bright_floor)
        return self._weighted_mean(gate_excess, bright_weight)

    # ------------------------------------------------------------------
    # Preservation objectives
    # ------------------------------------------------------------------

    def structure_loss(
        self,
        I_in: torch.Tensor,
        I_out: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize local luminance decorrelation in non-flat windows."""
        resized_input, resized_output = self._resize_pair(I_in, I_out)
        input_luminance = self.luminance(resized_input).detach()
        output_luminance = self.luminance(resized_output)

        kernel_size = self.structure_window
        input_mean, input_variance = self._local_stats(input_luminance, kernel_size)
        output_mean, output_variance = self._local_stats(output_luminance, kernel_size)
        joint_mean = F.avg_pool2d(
            input_luminance * output_luminance,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
            count_include_pad=False,
        )
        covariance = joint_mean - input_mean * output_mean

        input_std = torch.sqrt(input_variance + self._structure_eps)
        output_std = torch.sqrt(output_variance + self._structure_eps)
        correlation = (
            covariance / (input_std * output_std + self._structure_eps)
        ).clamp(-1.0, 1.0)

        # Flat windows have no reliable structural orientation. Their weight
        # smoothly approaches zero instead of creating a constant loss offset.
        structure_weight = input_variance / (input_variance + self.structure_var_floor)
        loss = (1.0 - correlation).clamp_min(0.0)
        return self._weighted_mean(loss, structure_weight.detach())

    def detail_loss(
        self,
        I_in: torch.Tensor,
        I_out: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize local detail outside the permitted input-detail range."""
        resized_input, resized_output = self._resize_pair(I_in, I_out)
        input_luminance = self.luminance(resized_input).detach()
        output_luminance = self.luminance(resized_output)
        kernel_size = self.detail_kernel_size

        blurred_input = F.avg_pool2d(
            input_luminance,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
            count_include_pad=False,
        )
        blurred_output = F.avg_pool2d(
            output_luminance,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
            count_include_pad=False,
        )
        input_detail = (input_luminance - blurred_input).abs()
        output_detail = (output_luminance - blurred_output).abs()

        # Allow normal detail scaling caused by brightening (roughly 0.65x to
        # 1.80x), while penalising obvious blur and high-frequency hallucination.
        lower = 0.65 * input_detail
        upper = 1.80 * input_detail + 0.003
        detail_loss_below_range = F.relu(lower - output_detail)
        detail_excess = F.relu(output_detail - upper)
        loss = detail_loss_below_range + 0.5 * detail_excess

        weight = self.darkness_map(input_luminance) * (
            0.25 + 0.75 * (
                input_detail.detach() / (input_detail.detach() + 0.01)
            ).clamp(0, 1)
        )
        return self._weighted_mean(loss, weight)

    def color_loss(
        self,
        I_in: torch.Tensor,
        I_out: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize chromaticity drift, weighted by input RGB intensity."""
        eps = 1.0e-5
        input_channel_sum = I_in.detach().sum(dim=1, keepdim=True)
        output_channel_sum = I_out.sum(dim=1, keepdim=True)

        color_weight = torch.sigmoid(
            (input_channel_sum - self.color_sum_threshold) / 0.01
        )
        input_chromaticity = I_in.detach() / (input_channel_sum + eps)
        output_chromaticity = I_out / (output_channel_sum + eps)
        chromaticity_drift = (
            (output_chromaticity - input_chromaticity).abs().mean(
                dim=1, keepdim=True
            )
        )
        return self._weighted_mean(chromaticity_drift, color_weight)

    def saturation_loss(
        self,
        I_in: torch.Tensor,
        I_out: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize additional saturation relative to the input."""
        input_saturation_excess = F.relu(I_in.detach() - self.saturation_threshold)
        output_saturation_excess = F.relu(I_out - self.saturation_threshold)
        return F.relu(output_saturation_excess - input_saturation_excess).mean()

    # ------------------------------------------------------------------
    # GT geometry -- training loss only
    # ------------------------------------------------------------------

    def resolve_mask_size(self, feature_size: tuple[int, int]) -> tuple[int, int]:
        """Resolve the capped spatial resolution of the ground-truth masks."""
        height, width = feature_size
        cap = self.gt_mask_max_size
        if max(height, width) <= cap:
            return int(height), int(width)
        scale = cap / float(max(height, width))
        return (
            max(1, int(round(height * scale))),
            max(1, int(round(width * scale))),
        )

    def _build_box_weights(
        self,
        bboxes: torch.Tensor | None,
        mask_size: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Construct smooth elliptical weights from normalized XYWH boxes."""
        mask_height, mask_width = mask_size
        if bboxes is None or bboxes.numel() == 0:
            return torch.zeros((0, mask_height, mask_width), device=device, dtype=dtype)

        boxes = bboxes.to(device=device, dtype=dtype)
        center_x = boxes[:, 0].view(-1, 1, 1).clamp(0.0, 1.0)
        center_y = boxes[:, 1].view(-1, 1, 1).clamp(0.0, 1.0)
        box_width = boxes[:, 2].clamp(min=self.gt_min_box_size).view(-1, 1, 1)
        box_height = boxes[:, 3].clamp(min=self.gt_min_box_size).view(-1, 1, 1)

        grid_y = torch.linspace(
            0.0, 1.0, mask_height, device=device, dtype=dtype
        ).view(1, mask_height, 1)
        grid_x = torch.linspace(
            0.0, 1.0, mask_width, device=device, dtype=dtype
        ).view(1, 1, mask_width)

        normalized_squared_distance = (
            ((grid_x - center_x) / (0.5 * box_width)).pow(2)
            + ((grid_y - center_y) / (0.5 * box_height)).pow(2)
        )
        plateau = max(self.gt_box_plateau, 1.0e-3)
        weight = ((1.0 - normalized_squared_distance) / plateau).clamp(0.0, 1.0)
        return weight * weight * (3.0 - 2.0 * weight)

    def build_soft_object_mask(
        self,
        bboxes: torch.Tensor | None,
        batch_idx: torch.Tensor | None,
        batch_size: int,
        mask_size: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Merge soft box weights per image by their pixelwise maximum."""
        if bboxes is None or batch_idx is None or bboxes.numel() == 0:
            return None

        box_weights = self._build_box_weights(
            bboxes,
            mask_size,
            device,
            dtype,
        )
        mask = torch.zeros(
            (batch_size, *mask_size),
            device=device,
            dtype=dtype,
        )
        image_indices = batch_idx.to(device=device).long()
        for image_index in range(batch_size):
            selected_boxes = image_indices == image_index
            if selected_boxes.any():
                mask[image_index] = box_weights[selected_boxes].amax(dim=0)
        return mask.unsqueeze(1)

    def forward(
        self,
        I_in: torch.Tensor,
        I_out: torch.Tensor,
        bboxes: torch.Tensor | None = None,
        batch_idx: torch.Tensor | None = None,
        feature_size: tuple[int, int] | None = None,
        gate: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate the eight auxiliary photometric loss components.

        The returned dictionary contains unweighted scalar component losses.
        Inputs are converted to float32 for photometric calculations.
        Ground-truth masks and the correction gate are optional inputs.
        """
        # Convert both images before gamma, variance and chromaticity math.
        input_image_fp32 = I_in.float()
        corrected_image_fp32 = I_out.float()
        batch_size, _, height, width = corrected_image_fp32.shape

        input_luminance = self.luminance(input_image_fp32)
        output_luminance = self.luminance(corrected_image_fp32)

        feature_size = feature_size or (height, width)
        mask_size = self.resolve_mask_size(feature_size)

        has_boxes = (
            bboxes is not None
            and batch_idx is not None
            and bboxes.numel() > 0
        )

        if has_boxes:
            image_indices = batch_idx.to(device=corrected_image_fp32.device).long()
            box_weights = self._build_box_weights(
                bboxes,
                mask_size,
                corrected_image_fp32.device,
                corrected_image_fp32.dtype,
            )
            small_object_mask = torch.zeros(
                (batch_size, *mask_size),
                device=corrected_image_fp32.device,
                dtype=corrected_image_fp32.dtype,
            )
            for image_index in range(batch_size):
                selected_boxes = image_indices == image_index
                if selected_boxes.any():
                    small_object_mask[image_index] = box_weights[selected_boxes].amax(
                        dim=0
                    )
            object_mask = F.interpolate(
                small_object_mask.unsqueeze(1),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).clamp(0.0, 1.0)
        else:
            image_indices = None
            box_weights = torch.zeros(
                (0, *mask_size),
                device=corrected_image_fp32.device,
                dtype=corrected_image_fp32.dtype,
            )
            object_mask = None

        zero_loss = corrected_image_fp32.sum() * 0.0
        return {
            "tone_obj": (
                self.object_tone_loss(
                    output_luminance, input_luminance, box_weights, image_indices
                )
                if has_boxes
                else zero_loss
            ),
            "tone_global": self.global_tone_loss(
                output_luminance, input_luminance, object_mask
            ),
            "bright": self.bright_preservation_loss(
                input_image_fp32, corrected_image_fp32
            ),
            "gate_bright": (
                self.gate_bright_selectivity_loss(input_image_fp32, gate.float())
                if gate is not None
                else zero_loss
            ),
            "struct": self.structure_loss(input_image_fp32, corrected_image_fp32),
            "detail": self.detail_loss(input_image_fp32, corrected_image_fp32),
            "color": self.color_loss(input_image_fp32, corrected_image_fp32),
            "saturation": self.saturation_loss(input_image_fp32, corrected_image_fp32),
        }


class IntegratedLowLightModel(nn.Module):
    """Correction module and frozen detector with ground-truth-free inference."""

    GUARD_TERMS = ("bright", "gate_bright", "struct", "detail", "color", "saturation")

    def __init__(
        self,
        correction: LowLightCorrectionModule,
        yolo: nn.Module,
        aux_gain: float = 0.20,
        guard_warmup_frac: float = 0.60,
        guard_start_scale: float = 0.10,
        drive_decay_start_frac: float = 0.20,
        drive_end_scale: float = 0.35,
    ) -> None:
        super().__init__()
        if aux_gain < 0.0:
            raise ValueError("aux_gain must be >= 0")
        if not (0.0 <= guard_start_scale <= 1.0):
            raise ValueError("guard_start_scale must be in [0,1]")
        if not (0.0 <= drive_decay_start_frac <= 1.0):
            raise ValueError("drive_decay_start_frac must be in [0,1]")
        if not (0.0 <= drive_end_scale <= 1.0):
            raise ValueError("drive_end_scale must be in [0,1]")

        self.correction = correction
        self.yolo = yolo
        self.task_loss = TaskOrientedLowLightLoss()

        # Detector loss remains the task authority. The auxiliary objective is
        # deliberately modest because its purpose is to constrain the image
        # transformation, not to replace the detection objective.
        # Coefficients of the auxiliary photometric loss components.
        self.lambda_tone_obj = 3.0
        self.lambda_tone_global = 1.0
        self.lambda_bright = 0.60
        self.lambda_gate_bright = 0.20
        self.lambda_struct = 1.00
        self.lambda_detail = 0.55
        self.lambda_color = 0.35
        self.lambda_saturation = 0.50

        self.aux_gain = float(aux_gain)
        self.aux_scale_with_batch = True
        self.guard_warmup_frac = float(guard_warmup_frac)
        self.guard_start_scale = float(guard_start_scale)
        self.drive_decay_start_frac = float(drive_decay_start_frac)
        self.drive_end_scale = float(drive_end_scale)
        self._progress = 0.0

        self.last_components: dict[str, float] = {}
        self._last_forward_cache: dict[str, Any] | None = None
        self._diag_batch_warned = False

        for attr in (
            "names",
            "nc",
            "yaml",
            "stride",
            "args",
            "pt",
            "task",
            "metadata",
            "end2end",
        ):
            if hasattr(yolo, attr):
                setattr(self, attr, getattr(yolo, attr))

        self._gt_missing_warned = False
        # Ultralytics normalizes requires_grad during training setup.
        # Freeze immediately before optimizer creation and reassert the
        # invariant whenever train() is called.
        self.yolo.eval()

    def _freeze_detector(self) -> None:
        for parameter in self.yolo.parameters():
            parameter.requires_grad = False
        self.yolo.eval()

    def set_progress(self, progress: float) -> None:
        self._progress = float(min(max(progress, 0.0), 1.0))

    @property
    def drive_scale(self) -> float:
        """Return the tone-drive scale at the current training progress.

        Full drive is retained through the configured decay start, followed
        by linear decay to the configured end scale.
        """
        decay_start = self.drive_decay_start_frac
        if decay_start >= 1.0 or self._progress <= decay_start:
            return 1.0
        normalized_progress = (self._progress - decay_start) / max(
            1.0 - decay_start, 1.0e-6
        )
        return 1.0 - (1.0 - self.drive_end_scale) * normalized_progress

    @property
    def guard_scale(self) -> float:
        """Return the linear preservation-guard warm-up scale."""
        if self.guard_warmup_frac <= 0.0:
            return 1.0
        normalized_progress = min(self._progress / self.guard_warmup_frac, 1.0)
        return self.guard_start_scale + (
            1.0 - self.guard_start_scale
        ) * normalized_progress

    def lambdas(self) -> dict[str, float]:
        """Return the scheduled coefficients for all auxiliary loss components."""
        guard_scale = self.guard_scale
        drive_scale = self.drive_scale
        return {
            "tone_obj": self.lambda_tone_obj * drive_scale,
            "tone_global": self.lambda_tone_global * drive_scale,
            "bright": self.lambda_bright * guard_scale,
            "gate_bright": self.lambda_gate_bright * guard_scale,
            "struct": self.lambda_struct * guard_scale,
            "detail": self.lambda_detail * guard_scale,
            "color": self.lambda_color * guard_scale,
            "saturation": self.lambda_saturation * guard_scale,
        }

    @property
    def criterion(self):
        return getattr(self.yolo, "criterion", None)

    @criterion.setter
    def criterion(self, value):
        self.yolo.criterion = value

    def _sync_yolo_args(self) -> None:
        if hasattr(self, "args"):
            self.yolo.args = self.args

    def set_head_attr(self, *args, **kwargs):
        if hasattr(self.yolo, "set_head_attr"):
            return self.yolo.set_head_attr(*args, **kwargs)
        return None

    def preprocess_image(self, x: torch.Tensor) -> torch.Tensor:
        return self.correction(x)[0]

    def _extract_gt_boxes(
        self,
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        bboxes = batch.get("bboxes")
        batch_idx = batch.get("batch_idx")
        if bboxes is None or batch_idx is None:
            if not self._gt_missing_warned:
                print(
                    "V4: batch has no GT boxes; object-specific tone loss "
                    "is disabled for this run."
                )
                self._gt_missing_warned = True
            return None, None
        return bboxes, batch_idx

    def _compute_aux_loss(
        self,
        imgs: torch.Tensor,
        corrected: torch.Tensor,
        gate: torch.Tensor,
        bboxes: torch.Tensor | None,
        batch_idx: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute scheduled auxiliary loss and its unweighted components."""
        loss_components = self.task_loss(
            I_in=imgs,
            I_out=corrected,
            bboxes=bboxes,
            batch_idx=batch_idx,
            feature_size=gate.shape[-2:],
            gate=gate,
        )
        loss_weights = self.lambdas()
        auxiliary_loss = sum(
            loss_weights[component_name] * loss_components[component_name]
            for component_name in loss_components
        )
        return auxiliary_loss, loss_components

    def _merge_loss_items(
        self,
        yolo_items: Any,
        raw: dict[str, torch.Tensor],
        aux_loss: torch.Tensor,
        extra: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Collect detector and auxiliary losses for reporting."""
        if isinstance(yolo_items, dict):
            merged = dict(yolo_items)
        else:
            merged = {"detector": yolo_items}
        for component_name, component_value in raw.items():
            merged[f"aux_{component_name}"] = component_value.detach()
        merged["aux_total"] = aux_loss.detach()
        merged["corr_gate"] = torch.tensor(
            self.last_components.get("_mean_gate", 0.0),
            device=aux_loss.device,
        )
        # Optional monitoring columns never overwrite existing loss keys.
        if extra:
            for component_name, component_value in extra.items():
                if component_name not in merged:
                    merged[component_name] = (
                        component_value.detach()
                        if isinstance(component_value, torch.Tensor)
                        else component_value
                    )
        return merged

    def _update_diagnostics(
        self,
        raw: dict[str, torch.Tensor],
        aux_loss: torch.Tensor,
        yolo_loss: torch.Tensor,
        gate: torch.Tensor,
        residual: torch.Tensor,
    ) -> None:
        """Record detached scalar loss and correction summaries."""
        with torch.no_grad():
            self.last_components = {
                component_name: float(component_value.detach())
                for component_name, component_value in raw.items()
            }
            self.last_components.update(
                {
                    "_aux_total": float(aux_loss.detach()),
                    "_yolo": float(yolo_loss.detach()),
                    "_guard_scale": float(self.guard_scale),
                    "_drive_scale": float(self.drive_scale),
                    "_mean_residual": float(residual.mean().detach()),
                    "_mean_abs_residual": float(residual.abs().mean().detach()),
                    "_mean_gate": float(gate.mean().detach()),
                    "_alpha": float(self.correction.alpha.detach()),
                }
            )

    def _prepare_detector_loss_output(
        self,
        batch: dict[str, Any],
        yolo_result: Any,
        imgs: torch.Tensor,
        corrected: torch.Tensor,
        gate: torch.Tensor,
        residual: torch.Tensor,
    ):
        """Combine detector and auxiliary losses, then collect reporting items."""
        if not (isinstance(yolo_result, tuple) and len(yolo_result) == 2):
            return yolo_result

        yolo_loss, yolo_items = yolo_result
        if isinstance(yolo_loss, torch.Tensor) and yolo_loss.ndim > 0:
            yolo_loss = yolo_loss.sum()

        bboxes, batch_idx = self._extract_gt_boxes(batch)
        aux_loss, loss_components = self._compute_aux_loss(
            imgs,
            corrected,
            gate,
            bboxes,
            batch_idx,
        )

        if self.aux_scale_with_batch:
            aux_loss = aux_loss * imgs.shape[0]
        aux_loss = aux_loss * self.aux_gain

        total_loss = yolo_loss + aux_loss
        self._update_diagnostics(loss_components, aux_loss, yolo_loss, gate, residual)

        extra_diagnostics: dict[str, torch.Tensor] = {}
        diag = _get_optional_diagnostics()
        if diag is not None:
            try:
                extra_diagnostics = diag.compute_batch_diagnostics(
                    imgs=imgs,
                    corrected=corrected,
                    gate=gate,
                    raw=loss_components,
                    lam=self.lambdas(),
                    guard_scale=self.guard_scale,
                    drive_scale=self.drive_scale,
                    aux_gain=self.aux_gain,
                )
            except Exception as exc:  # noqa: BLE001 - diagnostics must never break training
                if not getattr(self, "_diag_batch_warned", False):
                    print(f"V4.3 diagnostics: per-batch diagnostics failed ({exc!r}); "
                          f"extra CSV columns disabled for the rest of this run.")
                    self._diag_batch_warned = True

        loss_items = self._merge_loss_items(
            yolo_items, loss_components, aux_loss, extra=extra_diagnostics
        )
        return total_loss, loss_items

    def forward(self, x, *args, **kwargs):
        self._sync_yolo_args()

        if isinstance(x, dict):
            input_images = x["img"]
            corrected_images, gate, _, residual = self.correction(input_images)
            batch = dict(x)
            batch["img"] = corrected_images
            yolo_result = self.yolo(batch, *args, **kwargs)
            result = self._prepare_detector_loss_output(
                batch,
                yolo_result,
                input_images,
                corrected_images,
                gate,
                residual,
            )
            self._last_forward_cache = None
            return result

        corrected_images, gate, _, residual = self.correction(x)
        self._last_forward_cache = {
            "imgs": x,
            "corrected": corrected_images,
            "gate": gate,
            "residual": residual,
        }
        return self.yolo(corrected_images, *args, **kwargs)

    def loss(self, batch: dict[str, Any], preds=None):
        self._sync_yolo_args()

        if preds is not None and self._last_forward_cache is not None:
            cache = self._last_forward_cache
            input_images = cache["imgs"]
            corrected_images = cache["corrected"]
            gate = cache["gate"]
            residual = cache["residual"]
            yolo_loss, yolo_items = self.yolo.loss(
                batch={**batch, "img": corrected_images}, preds=preds
            )
            return self._prepare_detector_loss_output(
                batch,
                (yolo_loss, yolo_items),
                input_images,
                corrected_images,
                gate,
                residual,
            )

        return self.forward(batch)

    def train(self, mode: bool = True):
        super().train(mode)
        self.yolo.eval()
        self._freeze_detector()
        self.correction.train(mode)
        return self


class LowLightTrainer(DetectionTrainer):
    """Ultralytics trainer for the lightweight low-light correction module."""

    EXDARK_CLASSES = (
        "Bicycle",
        "Boat",
        "Bottle",
        "Bus",
        "Car",
        "Cat",
        "Chair",
        "Cup",
        "Dog",
        "Motorbike",
        "People",
        "Table",
    )

    # ExDark index -> official COCO class index.
    EXDARK_TO_COCO_HEAD = {
        0: 1,    # bicycle
        1: 8,    # boat
        2: 39,   # bottle
        3: 5,    # bus
        4: 2,    # car
        5: 15,   # cat
        6: 56,   # chair
        7: 41,   # cup
        8: 16,   # dog
        9: 3,    # motorcycle
        10: 0,   # person
        11: 60,  # dining table
    }

    EXPECTED_COCO_NAMES = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        8: "boat",
        15: "cat",
        16: "dog",
        39: "bottle",
        41: "cup",
        56: "chair",
        60: "dining table",
    }

    # ---------------------------------------------------------------
    # COCO source loading / exact head verification
    # ---------------------------------------------------------------

    @staticmethod
    def _extract_detect_from_model(model_obj: Any):
        if model_obj is None:
            return None
        candidate = model_obj
        if hasattr(candidate, "model") and hasattr(candidate.model, "__getitem__"):
            candidate = candidate.model
            if len(candidate) == 0:
                return None
            candidate = candidate[-1]
        if hasattr(candidate, "cv3") and hasattr(candidate, "nc"):
            return candidate
        return None

    def _load_source_detect_head(self, source: Any):
        if isinstance(source, nn.Module):
            detect = self._extract_detect_from_model(source)
            if detect is not None:
                return detect

        if isinstance(source, dict):
            for key in ("model", "ema"):
                checkpoint_model = source.get(key)
                detect = self._extract_detect_from_model(checkpoint_model)
                if detect is not None:
                    return detect

        if source is None:
            return None

        path = Path(str(source))
        if not path.exists() or path.suffix.lower() not in {".pt", ".pth"}:
            return None

        # This is intentionally a narrow compatibility loader. The main
        # training path already lets Ultralytics load the actual checkpoint;
        # here we only need the source model to verify the 12 class rows.
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")

        for key in ("model", "ema"):
            checkpoint_model = (
                checkpoint.get(key) if isinstance(checkpoint, dict) else None
            )
            detect = self._extract_detect_from_model(checkpoint_model)
            if detect is not None:
                return detect
        return None

    @staticmethod
    def _head_row_tensors(detect, scale: int):
        layer = detect.cv3[scale][-1]
        if not isinstance(layer, nn.Conv2d):
            raise TypeError(
                f"Unexpected YOLO class head layout at scale {scale}: {type(layer)!r}"
            )
        return layer.weight, layer.bias

    def _repair_and_verify_class_head(self, yolo_model, source: Any) -> None:
        source_detect = self._load_source_detect_head(source)
        if source_detect is None:
            raise RuntimeError(
                "V4: could not recover the original 80-class source detector. "
                "A COCO-pretrained YOLOv8m checkpoint/model is required so the "
                "frozen 12-class head cannot contain random rows."
            )

        if getattr(source_detect, "nc", None) != 80:
            raise RuntimeError(
                "V4: source detector is not an 80-class COCO detector "
                f"(nc={getattr(source_detect, 'nc', None)})."
            )

        source_names = getattr(source_detect, "names", None)
        if source_names is not None:
            for coco_index, expected in self.EXPECTED_COCO_NAMES.items():
                actual_name = source_names[coco_index]
                if str(actual_name).strip().lower() != expected:
                    raise RuntimeError(
                        "V4: source checkpoint failed COCO class-name verification: "
                        f"index {coco_index} is {actual_name!r}, expected {expected!r}."
                    )

        new_detect = yolo_model.model[-1]
        if getattr(new_detect, "nc", None) != len(self.EXDARK_CLASSES):
            raise RuntimeError(
                "V4: target detector does not have the expected 12 ExDark classes "
                f"(nc={getattr(new_detect, 'nc', None)})."
            )
        if len(new_detect.cv3) != len(source_detect.cv3):
            raise RuntimeError(
                "V4: source and target detector have different numbers "
                "of detection scales."
            )

        with torch.no_grad():
            for scale in range(len(new_detect.cv3)):
                target_weights, target_bias = self._head_row_tensors(
                    new_detect, scale
                )
                source_weights, source_bias = self._head_row_tensors(
                    source_detect, scale
                )
                for exdark_index, coco_index in self.EXDARK_TO_COCO_HEAD.items():
                    target_weights[exdark_index].copy_(
                        source_weights[coco_index].to(
                            device=target_weights.device, dtype=target_weights.dtype
                        )
                    )
                    target_bias[exdark_index].copy_(
                        source_bias[coco_index].to(
                            device=target_bias.device, dtype=target_bias.dtype
                        )
                    )

        print("\nV4.3 exact COCO -> ExDark head verification")
        print("------------------------------------------")
        with torch.no_grad():
            all_exact = True
            for exdark_index, coco_index in self.EXDARK_TO_COCO_HEAD.items():
                row_name = self.EXDARK_CLASSES[exdark_index]
                max_weight_error = 0.0
                max_bias_error = 0.0
                for scale in range(len(new_detect.cv3)):
                    target_weights, target_bias = self._head_row_tensors(
                        new_detect, scale
                    )
                    source_weights, source_bias = self._head_row_tensors(
                        source_detect, scale
                    )
                    converted_source_weight = source_weights[coco_index].to(
                        device=target_weights.device, dtype=target_weights.dtype
                    )
                    converted_source_bias = source_bias[coco_index].to(
                        device=target_bias.device, dtype=target_bias.dtype
                    )
                    max_weight_error = max(
                        max_weight_error,
                        float(
                            (target_weights[exdark_index] - converted_source_weight)
                            .abs().max().item()
                        ),
                    )
                    max_bias_error = max(
                        max_bias_error,
                        float(
                            (target_bias[exdark_index] - converted_source_bias)
                            .abs().max().item()
                        ),
                    )
                exact = max_weight_error == 0.0 and max_bias_error == 0.0
                all_exact &= exact
                print(
                    f"{exdark_index:2d} {row_name:<10s} <- COCO[{coco_index:2d}] "
                    f"max|dW|={max_weight_error:.3e} max|db|={max_bias_error:.3e} "
                    f"{'OK' if exact else 'FAILED'}"
                )

        if not all_exact:
            raise RuntimeError(
                "V4.3: exact class-head verification failed. Training was stopped "
                "before freezing the detector."
            )
        print("V4.3: all 12 class rows verified exactly on every detection scale.\n")

    def get_model(self, cfg=None, weights=None, verbose=True):
        yolo_model = super().get_model(
            cfg=cfg,
            weights=weights,
            verbose=verbose,
        )

        # Use the exact source object passed by Ultralytics whenever possible.
        # This avoids reopening a possibly different checkpoint path and makes
        # the mapping traceable to the weights actually used to build the model.
        source = weights
        if source is None:
            source = getattr(self.args, "pretrained", None)
        if source is None or source is False:
            source = getattr(self.args, "model", None)

        self._repair_and_verify_class_head(yolo_model, source)

        # Defer detector freezing until build_optimizer() to accommodate
        # Ultralytics training-setup parameter normalization.
        correction_module = LowLightCorrectionModule(
            C=20,
            n_curve_iterations=4,
            epsilon=0.01,
            alpha_min=0.50,
            alpha_max=1.50,
            detail_max=0.20,
        ).to(next(yolo_model.parameters()).device)

        integrated_model = IntegratedLowLightModel(
            correction=correction_module,
            yolo=yolo_model,
            aux_gain=0.32,
            guard_warmup_frac=0.20,
            guard_start_scale=0.20,
            drive_decay_start_frac=0.20,
            drive_end_scale=0.35,
        )

        trainable_parameters = [
            parameter for parameter in integrated_model.correction.parameters()
            if parameter.requires_grad
        ]
        print(
            "V4.3 model audit: "
            "correction trainable="
            f"{sum(parameter.numel() for parameter in trainable_parameters):,}, "
            "detector trainable="
            f"{sum(parameter.numel() for parameter in integrated_model.yolo.parameters() if parameter.requires_grad):,}"
        )
        return integrated_model

    def _current_progress(self) -> float:
        """Return normalized epoch progress for the auxiliary loss schedules."""
        total_epochs = max(int(getattr(self, "epochs", 1)), 1)
        epoch = int(getattr(self, "epoch", 0))
        return float(epoch / max(total_epochs - 1, 1))

    @staticmethod
    def _unwrap_model(model: Any) -> Any:
        return model.module if hasattr(model, "module") else model

    def _set_progress_targets(self, progress: float) -> None:
        """Synchronize schedule progress on the trainer model and EMA model.

        ``_progress`` is intentionally a plain Python float, not a tensor/buffer,
        so Ultralytics EMA cannot synchronize it through ``state_dict()``. Any
        validation path that uses ``trainer.ema.ema`` therefore needs an explicit
        synchronization. The helper is idempotent and safe when EMA is absent.
        """
        targets = []
        primary_model = self._unwrap_model(getattr(self, "model", None))
        if primary_model is not None:
            targets.append(primary_model)

        ema_container = getattr(self, "ema", None)
        ema_model = self._unwrap_model(getattr(ema_container, "ema", None))
        if ema_model is not None:
            targets.append(ema_model)

        seen: set[int] = set()
        for target in targets:
            target_id = id(target)
            if target_id in seen:
                continue
            seen.add(target_id)
            if hasattr(target, "set_progress"):
                target.set_progress(progress)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        self._set_progress_targets(self._current_progress())
        return batch

    def validate(self):
        """Validate using ExDark mAP@0.5:0.95 as checkpoint fitness.

        Synchronize progress on the live model and EMA shadow before
        validation because the plain Python progress attribute is not part
        of the state dict. Restore training-side progress on exit.
        """
        previous_best = self.best_fitness
        training_progress = self._current_progress()
        self._validation_progress = training_progress
        self._set_progress_targets(self._validation_progress)

        try:
            metrics, fitness = super().validate()
            if metrics is None:
                return metrics, fitness

            fitness = float(metrics["metrics/mAP50-95(B)"])
            self.best_fitness = (
                fitness
                if previous_best is None
                else max(previous_best, fitness)
            )

            self._append_diagnostic_metrics(metrics)
            return metrics, fitness
        finally:
            # Restore the training-side progress on both objects. This matters
            # when validation returns through an exception or when an optional
            # post-validation diagnostic touches the model before the next step.
            self._set_progress_targets(training_progress)

    def _append_diagnostic_metrics(self, metrics: dict[str, Any]) -> None:
        """Append optional monitoring metrics after checkpoint fitness is set.

        Baseline and fixed-subset evaluation require additional validator
        or data-loader passes and are disabled under distributed training.
        """
        diag = _get_optional_diagnostics()
        if diag is None:
            return

        # Extra validator/data-loader passes are opt-in and disabled in DDP
        # to avoid synchronization hangs.
        world_size = int(os.getenv("WORLD_SIZE", "1"))
        baseline_enabled = (
            os.getenv("V43_DIAG_BASELINE", "0") == "1" and world_size <= 1
        )
        subset_enabled = (
            os.getenv("V43_DIAG_SUBSET", "0") == "1" and world_size <= 1
        )

        if baseline_enabled:
            try:
                baseline = diag.ensure_baseline_metrics(self)
                if baseline:
                    metrics["metrics/baseline_mAP50(B)"] = baseline.get(
                        "baseline_mAP50", float("nan")
                    )
                    metrics["metrics/baseline_mAP50-95(B)"] = baseline.get(
                        "baseline_mAP50-95", float("nan")
                    )
                    metrics["metrics/baseline_recall(B)"] = baseline.get(
                        "baseline_recall", float("nan")
                    )
                    metrics["metrics/baseline_precision(B)"] = baseline.get(
                        "baseline_precision", float("nan")
                    )
                    metrics["metrics/delta_mAP50(B)"] = (
                        float(metrics.get("metrics/mAP50(B)", float("nan")))
                        - baseline.get("baseline_mAP50", float("nan"))
                    )
                    metrics["metrics/delta_recall(B)"] = (
                        float(metrics.get("metrics/recall(B)", float("nan")))
                        - baseline.get("baseline_recall", float("nan"))
                    )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"V4.3 diagnostics: baseline pairing failed ({exc!r}); "
                    "baseline_*/delta_* columns skipped."
                )
        elif os.getenv("V43_DIAG_BASELINE", "0") == "1" and world_size > 1:
            print(
                "V4.3 diagnostics: V43_DIAG_BASELINE=1 ignored under DDP "
                "(WORLD_SIZE>1) to prevent validator hangs."
            )

        try:
            per_class = diag.per_class_metrics(self, self.EXDARK_CLASSES)
            metrics.update(per_class)
        except Exception as exc:  # noqa: BLE001
            print(
                f"V4.3 diagnostics: per-class metrics failed ({exc!r}); "
                "per-class columns skipped."
            )

        if subset_enabled:
            try:
                subset_stats = diag.run_fixed_subset_detection_diagnostics(self)
                for metric_name, metric_value in subset_stats.items():
                    metrics[f"metrics/{metric_name}(B)"] = metric_value
            except Exception as exc:  # noqa: BLE001
                print(
                    f"V4.3 diagnostics: fixed-subset detection diagnostics failed ({exc!r}); "
                    "diag_* columns skipped."
                )
        elif os.getenv("V43_DIAG_SUBSET", "0") == "1" and world_size > 1:
            print(
                "V4.3 diagnostics: V43_DIAG_SUBSET=1 ignored under DDP "
                "(WORLD_SIZE>1) to prevent validator/data-loader hangs."
            )

    def build_optimizer(
        self,
        model,
        name="AdamW",
        lr=0.001,
        momentum=0.937,
        decay=1e-4,
        iterations=None,
        **kwargs,
    ):
        integrated_model = model.module if hasattr(model, "module") else model
        if not isinstance(integrated_model, IntegratedLowLightModel):
            raise TypeError("V4.3 optimizer expects IntegratedLowLightModel")

        integrated_model._freeze_detector()

        weight_params = []
        no_decay_params = []

        for parameter_name, parameter in integrated_model.correction.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter_name.endswith("bias") or parameter_name.endswith("alpha_raw"):
                no_decay_params.append(parameter)
            else:
                weight_params.append(parameter)

        correction_trainable = sum(
            parameter.numel()
            for parameter in integrated_model.correction.parameters()
            if parameter.requires_grad
        )
        detector_trainable = sum(
            parameter.numel()
            for parameter in integrated_model.yolo.parameters()
            if parameter.requires_grad
        )

        if correction_trainable == 0:
            raise RuntimeError("V4.3: no trainable correction parameters")
        if detector_trainable != 0:
            raise RuntimeError(
                "V4.3: detector has trainable parameters; this violates the "
                "detector-independence constraint."
            )
        if str(name).lower() != "adamw":
            raise ValueError("V4.3 is tuned for AdamW; pass optimizer=AdamW")

        parameter_groups = [
            {
                "params": weight_params,
                "lr": lr,
                "weight_decay": decay,
                "betas": (momentum, 0.999),
                "param_group": "weight",
            },
            {
                # Deliberately tag this as "weight" for Ultralytics' warm-up:
                # its special 0.1 bias warm-up is too aggressive for the
                # zero-initialised correction heads. We still keep their weight
                # decay at 0, which is the property we actually want.
                "params": no_decay_params,
                "lr": lr,
                "weight_decay": 0.0,
                "betas": (momentum, 0.999),
                "param_group": "weight",
            },
        ]
        optimizer = torch.optim.AdamW(params=parameter_groups)

        optimizer_parameter_count = sum(
            parameter.numel()
            for group in optimizer.param_groups
            for parameter in group["params"]
        )
        if optimizer_parameter_count != correction_trainable:
            raise RuntimeError(
                "V4.3 optimizer safety check failed: "
                f"optimizer={optimizer_parameter_count:,}, "
                f"expected={correction_trainable:,}"
            )

        task_loss = integrated_model.task_loss
        print("\n" + "=" * 72)
        print("V4.3: IDENTITY-SAFE + LOCAL/CONTEXT + LUMINANCE-CONDITIONED GATE")
        print("=" * 72)
        print(f"Correction params : {correction_trainable:,}")
        print("Detector params   : 0 trainable")
        print(f"Optimizer         : AdamW(lr={lr}, wd={decay})")
        print(f"Aux gain          : {integrated_model.aux_gain} x batch-size")
        print(
            "Guard warm-up     : "
            f"{integrated_model.guard_start_scale:.0%} -> 100% over "
            f"{integrated_model.guard_warmup_frac:.0%} of training"
        )
        print(
            "Drive decay       : "
            f"100% until {integrated_model.drive_decay_start_frac:.0%}, "
            f"then -> {integrated_model.drive_end_scale:.0%}"
        )
        print(
            "Tone gamma        : "
            f"obj={task_loss.gamma_obj:.2f}, bg={task_loss.gamma_bg:.2f}"
        )
        print(
            "Tone fade         : "
            f"{task_loss.fade_start:.2f} -> {task_loss.fade_end:.2f}; "
            f"darkness power={task_loss.tone_darkness_power:.2f}"
        )
        print(f"Loss resolution   : <= {task_loss.loss_max_size}px")
        print("Resize policy     : AvgPool2d if divisible; nearest-exact otherwise")
        print(f"GT mask resolution: <= {task_loss.gt_mask_max_size}px")
        print(f"Curve iterations  : {integrated_model.correction.n_curve_iterations}")
        print(
            f"Alpha range       : [{integrated_model.correction.alpha_min}, "
            f"{integrated_model.correction.alpha_max}]"
        )
        print(f"Detail max        : {integrated_model.correction.detail_max}")
        print(
            "Gate bright prior : "
            f"Y={task_loss.gate_bright_start:.2f}->{task_loss.gate_bright_end:.2f}, "
            f"floor={task_loss.gate_bright_floor:.2f}, "
            f"lambda={integrated_model.lambda_gate_bright:.2f}"
        )
        print("Identity audit    : Delta=0, DetailMod=0 at init")
        print("=" * 72 + "\n")

        self._write_run_metadata_once(integrated_model, task_loss)

        return optimizer

    def _write_run_metadata_once(
        self, actual: "IntegratedLowLightModel", tl: "TaskOrientedLowLightLoss"
    ) -> None:
        """Record reproducibility metadata on the main process only."""
        rank = int(os.getenv("RANK", "-1"))
        if rank not in (-1, 0):
            return

        save_dir = getattr(self, "save_dir", None)
        if save_dir is None:
            return
        metadata = {
            "version": "V4.3.1-EMA-SYNC",
            "teacher": "yolov8m COCO",
            "correction_module": {
                "C": actual.correction.C,
                "n_curve_iterations": actual.correction.n_curve_iterations,
                "epsilon": actual.correction.epsilon,
                "alpha_min": actual.correction.alpha_min,
                "alpha_max": actual.correction.alpha_max,
                "detail_max": actual.correction.detail_max,
                "trainable_params": sum(
                    parameter.numel()
                    for parameter in actual.correction.parameters()
                    if parameter.requires_grad
                ),
            },
            "aux_gain": actual.aux_gain,
            "guard_warmup_frac": actual.guard_warmup_frac,
            "guard_start_scale": actual.guard_start_scale,
            "drive_decay_start_frac": actual.drive_decay_start_frac,
            "drive_end_scale": actual.drive_end_scale,
            "lambdas": {
                "tone_obj": actual.lambda_tone_obj,
                "tone_global": actual.lambda_tone_global,
                "bright": actual.lambda_bright,
                "gate_bright": actual.lambda_gate_bright,
                "struct": actual.lambda_struct,
                "detail": actual.lambda_detail,
                "color": actual.lambda_color,
                "saturation": actual.lambda_saturation,
            },
            "tone_gamma": {"obj": tl.gamma_obj, "bg": tl.gamma_bg},
            "tone_fade": {"start": tl.fade_start, "end": tl.fade_end},
            "tone_darkness_power": tl.tone_darkness_power,
            "bright_guard": {
                "bright_start": tl.bright_start,
                "bright_end": tl.bright_end,
                "bright_rgb_weight": tl.bright_rgb_weight,
            },
            "gate_bright_guard": {
                "gate_bright_start": tl.gate_bright_start,
                "gate_bright_end": tl.gate_bright_end,
                "gate_bright_floor": tl.gate_bright_floor,
            },
            "loss_max_size": tl.loss_max_size,
            "gt_mask_max_size": tl.gt_mask_max_size,
            "exdark_classes": list(self.EXDARK_CLASSES),
            "exdark_to_coco_head": dict(self.EXDARK_TO_COCO_HEAD),
        }
        # Reproducibility metadata is part of the core training output.
        # Preserve the original metadata schema without importing diagnostics.
        try:
            metadata["torch_version"] = torch.__version__
            metadata["cuda_version"] = getattr(torch.version, "cuda", None)
            metadata["cuda_available"] = bool(torch.cuda.is_available())
            metadata["device_count"] = (
                int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
            )
            if torch.cuda.is_available():
                metadata["gpu"] = torch.cuda.get_device_name(0)

            try:
                import ultralytics

                metadata["ultralytics_version"] = ultralytics.__version__
            except Exception:
                metadata["ultralytics_version"] = None

            diag = _get_optional_diagnostics()
            metadata["diagnostics_runtime"] = {
                "enabled": diag is not None,
                "baseline_enabled": os.getenv("V43_DIAG_BASELINE", "0") == "1",
                "subset_enabled": os.getenv("V43_DIAG_SUBSET", "0") == "1",
                "ddp_world_size": int(os.getenv("WORLD_SIZE", "1")),
                "ema_progress_sync": True,
                "validation_progress_sync": True,
            }

            args = getattr(self, "args", None)
            if args is not None:
                try:
                    metadata["ultralytics_args"] = dict(vars(args))
                except Exception:
                    metadata["ultralytics_args"] = str(args)

            output_path = Path(save_dir) / "run_metadata.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as metadata_file:
                json.dump(metadata, metadata_file, indent=2, default=str)
        except Exception as exc:
            if not getattr(self, "_metadata_write_warned", False):
                print(f"Could not write run_metadata.json ({exc!r}).")
                self._metadata_write_warned = True
