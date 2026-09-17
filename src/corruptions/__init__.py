"""
src/corruptions/__init__.py
Unified Controlled Modality Degradation Framework Package
"""

from .rgb import apply_gamma_darkening, apply_overexposure

__all__ = [
    "apply_gamma_darkening",
    "apply_overexposure",
]