"""Synthetic label-noise injection."""

from lq.noise.inject import (
    class_conditional_noise_matrix,
    inject_noise,
    uniform_noise_matrix,
    validate_noise_matrix,
)

__all__ = [
    "class_conditional_noise_matrix",
    "inject_noise",
    "uniform_noise_matrix",
    "validate_noise_matrix",
]
