"""Detector-independent, lightweight low-light image correction.

The correction module uses full-resolution local features and coarse-context
features to predict a signed illumination direction, a correction gate, and
a local-detail modulation map. Bounded illumination and detail updates
preserve the valid RGB intensity range without an explicit output clamp.

The default configuration (C=20) has 5,106 trainable parameters. Zero
initialization of the final prediction layers produces an identity mapping
for valid RGB inputs at initialization, up to floating-point round-off.
The module requires only RGB images, not detector features or ground-truth
annotations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """Depthwise and pointwise convolutions, each followed by SiLU.

    Batch normalization is omitted to avoid coupling the correction of one
    image to the statistics of other images in the batch.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2

        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=True,
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=True,
        )
        self.activation = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.activation(x)
        x = self.pointwise(x)
        x = self.activation(x)
        return x


class DepthwiseConv(nn.Module):
    """Depthwise spatial convolution followed by SiLU."""

    def __init__(self, channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=channels,
            bias=True,
        )
        self.activation = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv(x))


class LightweightStem(nn.Module):
    """Full-resolution RGB feature extraction."""

    def __init__(self, in_channels: int = 3, out_channels: int = 20) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )
        self.activation = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv(x))


class LocalDetailExtractor(nn.Module):
    """Parameter-free local detail computed as the input minus its local mean."""

    def __init__(self, kernel_size: int = 3) -> None:
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 3:
            raise ValueError("kernel_size must be an odd integer >= 3")
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_mean = F.avg_pool2d(
            x,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.kernel_size // 2,
            count_include_pad=False,
        )
        return x - local_mean


class LowLightCorrectionModule(nn.Module):
    """Lightweight adaptive low-light correction.

    A shared full-resolution stem feeds a local encoder and a coarse-context
    branch. The context branch uses a stride-2 depthwise separable convolution
    followed by a stride-1, 5x5 depthwise convolution. Bilinear interpolation
    restores the original spatial resolution before concatenation and 1x1
    feature fusion.

    The fused features feed three prediction heads:

    * Delta: three-channel signed illumination direction in [-1, 1].
    * Gate: one-channel correction gate in [0, 1].
    * Detail modulation: one-channel signed modulation in [-1, 1].

    The final prediction convolutions are initialized to zero, giving zero
    delta, zero detail modulation, and a gate of 0.5. For finite RGB inputs in
    [0, 1], the initial output is the input image, independently of the
    randomly initialized hidden feature weights.

    Parameters
    ----------
    C : int
        Number of feature channels.
    n_curve_iterations : int
        Number of bounded illumination updates.
    epsilon : float
        Positive offset used in the illumination factor and bounded updates.
    alpha_min, alpha_max : float
        Lower and upper bounds of the learned illumination scale.
    detail_max : float
        Scale of the local-detail modulation.
    """

    def __init__(
        self,
        C: int = 20,
        n_curve_iterations: int = 4,
        epsilon: float = 0.01,
        alpha_min: float = 0.50,
        alpha_max: float = 1.50,
        detail_max: float = 0.20,
    ) -> None:
        super().__init__()

        if C <= 0:
            raise ValueError("C must be positive")
        if n_curve_iterations < 1:
            raise ValueError("n_curve_iterations must be >= 1")
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        if not (0.0 < alpha_min < alpha_max):
            raise ValueError("Require 0 < alpha_min < alpha_max")
        if detail_max <= 0:
            raise ValueError("detail_max must be > 0")

        self.C = int(C)
        self.n_curve_iterations = int(n_curve_iterations)
        self.epsilon = float(epsilon)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.detail_max = float(detail_max)

        # 1. Full-resolution feature extraction
        self.stem = LightweightStem(3, C)
        self.local_encoder = DepthwiseSeparableConv(C, C)

        # 2. Coarse-context feature extraction
        # A stride-2 operator reduces resolution; the depthwise convolution
        # expands spatial context without a pointwise convolution.
        self.context_down = DepthwiseSeparableConv(C, C, stride=2)
        self.context_block = DepthwiseConv(C, kernel_size=5)

        # 3. Local and contextual feature fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * C, C, kernel_size=1, bias=True),
            nn.SiLU(inplace=False),
        )

        # 4. Correction prediction heads
        # Zero initialization of the final convolutions provides an identity
        # mapping for valid inputs at initialization.
        self.correction_branch = nn.Sequential(
            DepthwiseSeparableConv(C, C),
            nn.Conv2d(C, 3, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.gate_branch = nn.Sequential(
            DepthwiseSeparableConv(C, C),
            nn.Conv2d(C, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.detail_branch = nn.Sequential(
            DepthwiseSeparableConv(C, C),
            nn.Conv2d(C, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        # Learn the illumination scale within the specified positive bounds.
        self.alpha_raw = nn.Parameter(torch.zeros(1))

        self._zero_initialize_prediction_heads()

    def _zero_initialize_prediction_heads(self) -> None:
        for branch_name in ("correction_branch", "gate_branch", "detail_branch"):
            final_conv = getattr(self, branch_name)[-2]
            if not isinstance(final_conv, nn.Conv2d):
                raise RuntimeError(f"Unexpected head layout in {branch_name}")
            nn.init.zeros_(final_conv.weight)
            nn.init.zeros_(final_conv.bias)

    @property
    def alpha(self) -> torch.Tensor:
        """Return the illumination scale bounded by alpha_min and alpha_max.

        Its initial value is the midpoint of the bounds (1.0 by default).
        """
        return self.alpha_min + (
            self.alpha_max - self.alpha_min
        ) * torch.sigmoid(self.alpha_raw)

    @staticmethod
    def _luminance(image: torch.Tensor) -> torch.Tensor:
        return (
            0.299 * image[:, 0:1]
            + 0.587 * image[:, 1:2]
            + 0.114 * image[:, 2:3]
        )

    def _bounded_illumination_step(
        self,
        current: torch.Tensor,
        delta: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        """Compute a signed illumination update bounded by intensity capacity.

        The signed update retains a gradient with respect to delta at zero
        where there is available intensity capacity. This allows the
        zero-initialized prediction head to learn a correction.

        The sign of the raw update selects the available brightening or
        darkening capacity. The tanh transformation limits the update to
        that capacity, preserving the valid intensity range.
        """
        brightening_capacity = (1.0 - current).clamp_min(0.0)
        darkening_capacity = current.clamp_min(0.0)

        # The symmetric illumination factor uses epsilon at both intensity
        # extremes. The update denominator uses epsilon to avoid division by
        # zero when no intensity capacity remains.
        curve_factor = (current + self.epsilon) * (1.0 - current + self.epsilon)
        raw_illumination_step = self.alpha * gate * delta * curve_factor

        is_nonnegative = raw_illumination_step >= 0.0
        available_range = torch.where(
            is_nonnegative,
            brightening_capacity,
            darkening_capacity,
        )
        bounded_step = available_range * torch.tanh(
            raw_illumination_step / (available_range + self.epsilon)
        )
        return bounded_step

    def forward(
        self,
        I_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Correct a batch of RGB images.

        Parameters
        ----------
        I_in : torch.Tensor
            Floating-point RGB image batch of shape [B, 3, H, W],
            normally in [0, 1].

        Returns
        -------
        corrected_image : torch.Tensor
            Corrected RGB images, shape [B, 3, H, W].
        gate : torch.Tensor
            Correction gate, shape [B, 1, H, W].
        delta : torch.Tensor
            Signed illumination direction, shape [B, 3, H, W].
        correction_residual : torch.Tensor
            Corrected image minus the original, unclamped input tensor,
            shape [B, 3, H, W].
        """
        if I_in.ndim != 4 or I_in.shape[1] != 3:
            raise ValueError(
                "Expected input shape [B,3,H,W], got "
                f"{tuple(I_in.shape)}"
            )

        # Restrict the input to the valid RGB intensity domain. The output
        # range is maintained by the bounded updates below.
        input_image = I_in.clamp(0.0, 1.0)
        _, _, height, width = input_image.shape

        # 1. Full-resolution feature extraction
        stem_features = self.stem(input_image)
        local_features = self.local_encoder(stem_features)

        # 2. Coarse-context feature extraction
        context_features = self.context_down(stem_features)
        context_features = self.context_block(context_features)
        context_features = F.interpolate(
            context_features,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

        # 3. Local and contextual feature fusion
        fused_features = self.fusion(
            torch.cat([local_features, context_features], dim=1)
        )

        # 4. Correction prediction heads
        delta = self.correction_branch(fused_features)
        gate = self.gate_branch(fused_features)
        detail_modulation = self.detail_branch(fused_features)

        # 5. Bounded illumination correction
        current_image = input_image
        for _ in range(self.n_curve_iterations):
            current_image = current_image + self._bounded_illumination_step(
                current=current_image,
                delta=delta,
                gate=gate,
            )

        illumination_corrected = current_image

        # 6. Local detail modulation
        input_luminance = self._luminance(input_image)
        darkness = (1.0 - input_luminance).clamp(0.0, 1.0)
        local_detail = LocalDetailExtractor(kernel_size=3)(input_image)

        # Bound the detail update using the remaining intensity capacity
        # after illumination correction.
        brightening_capacity = (1.0 - illumination_corrected).clamp_min(0.0)
        darkening_capacity = illumination_corrected.clamp_min(0.0)

        # Combine the signed local detail and modulation map with the
        # darkness and gate weights.
        raw_detail = (
            self.detail_max
            * gate
            * darkness
            * local_detail
            * detail_modulation
        )
        detail_available_range = torch.where(
            raw_detail >= 0.0,
            brightening_capacity,
            darkening_capacity,
        )
        bounded_detail = detail_available_range * torch.tanh(
            raw_detail / (detail_available_range + self.epsilon)
        )

        # 7. Output and correction residual
        corrected_image = illumination_corrected + bounded_detail
        correction_residual = corrected_image - I_in

        return corrected_image, gate, delta, correction_residual


if __name__ == "__main__":
    # Standalone initialization sanity check.
    torch.manual_seed(0)
    model = LowLightCorrectionModule()
    x = torch.rand(2, 3, 64, 64)
    y, gate, delta, residual = model(x)
    print(
        f"trainable params: "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )
    print(f"identity max error: {(y - x).abs().max().item():.3e}")
    print(f"output range: [{y.min().item():.4f}, {y.max().item():.4f}]")
    print(f"gate mean: {gate.mean().item():.4f}")
    print(f"delta abs max: {delta.abs().max().item():.4f}")
    print(f"residual abs max: {residual.abs().max().item():.3e}")
