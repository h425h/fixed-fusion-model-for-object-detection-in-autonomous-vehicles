"""
src/corruptions/__init__.py
Unified Controlled Modality Degradation Framework Package
"""

from .events import apply_background_noise, apply_event_dropout
from .modality import ModalityCorruptor
from .rgb import apply_gamma_darkening, apply_overexposure

__all__ = [
    "ModalityCorruptor",
    "apply_gamma_darkening",
    "apply_overexposure",
    "apply_event_dropout",
    "apply_background_noise",
]
