"""
Controlled Modality Degradation Framework: RGB Suite
"""

from typing import Tuple, Union
import numpy as np
import torch


def apply_gamma_darkening(
    image: Union[torch.Tensor, np.ndarray],
    severity: int = 1,
    gamma_levels: Tuple[float, float] = (1.8, 2.8),
) -> Union[torch.Tensor, np.ndarray]:
    """
    Applies non-linear power-law gamma darkening: I_out = I_in ^ gamma.
    Simulates twilight/shadow entry (Severity 1) and pitch-black tunnels (Severity 2).

    Args:
        image: Float tensor/array scaled in [0.0, 1.0].
        severity: 1 (Mild) or 2 (Severe).
        gamma_levels: Tuple containing (gamma_sev1, gamma_sev2).

    Returns:
        Corrupted image with the exact same shape and type as input.
    """
    if severity not in (1, 2):
        raise ValueError(f"Severity must be 1 or 2, received {severity}")

    gamma = gamma_levels[severity - 1]

    if isinstance(image, torch.Tensor):
        return image.clamp(0.0, 1.0).pow(gamma)
    elif isinstance(image, np.ndarray):
        return np.clip(image, 0.0, 1.0) ** gamma
    else:
        # Fallback for plain Python lists
        return [
            [[max(0.0, min(1.0, val)) ** gamma for val in pixel] for pixel in row]
            for row in image
        ]


def apply_overexposure(
    image: Union[torch.Tensor, np.ndarray],
    severity: int = 1,
    scale_levels: Tuple[float, float] = (2.5, 3.5),
    shift_levels: Tuple[float, float] = (0.05, 0.15),
) -> Union[torch.Tensor, np.ndarray]:
    """
    Applies linear gain and shift with saturation clipping: I_out = min(1.0, I_in * s + c).
    Simulates harsh daylight (Severity 1) and oncoming headlight glare (Severity 2).

    Args:
        image: Float tensor/array scaled in [0.0, 1.0].
        severity: 1 (Mild) or 2 (Severe).
        scale_levels: Tuple containing multiplicative factors (s_sev1, s_sev2).
        shift_levels: Tuple containing additive offsets (c_sev1, c_sev2).

    Returns:
        Corrupted image clamped to [0.0, 1.0].
    """
    if severity not in (1, 2):
        raise ValueError(f"Severity must be 1 or 2, received {severity}")

    scale = scale_levels[severity - 1]
    shift = shift_levels[severity - 1]

    if isinstance(image, torch.Tensor):
        return (image * scale + shift).clamp(0.0, 1.0)
    elif isinstance(image, np.ndarray):
        return np.clip(image * scale + shift, 0.0, 1.0)
    else:
        # Fallback for plain Python lists
        return [
            [
                [min(1.0, max(0.0, val * scale + shift)) for val in pixel]
                for pixel in row
            ]
            for row in image
        ]
