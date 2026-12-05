"""Configuration package."""

from __future__ import annotations

from emg_client.config.models import (
    MAX_HARDWARE_SAMPLE_RATE_HZ,
    MAX_TARGET_SAMPLE_RATE_HZ,
    MIN_HARDWARE_SAMPLE_RATE_HZ,
    MIN_TARGET_SAMPLE_RATE_HZ,
    AppConfig,
    CloudPlatformConfig,
    ConfigValidationError,
    DiscreteCollectionConfig,
    EmgConfig,
    EmgResamplerConfig,
    GarbageCollectionConfig,
    GestureLabelItem,
    GuiConfig,
    VisionConfig,
)

__all__ = [
    "MAX_HARDWARE_SAMPLE_RATE_HZ",
    "MAX_TARGET_SAMPLE_RATE_HZ",
    "MIN_HARDWARE_SAMPLE_RATE_HZ",
    "MIN_TARGET_SAMPLE_RATE_HZ",
    "AppConfig",
    "CloudPlatformConfig",
    "ConfigValidationError",
    "DiscreteCollectionConfig",
    "EmgConfig",
    "EmgResamplerConfig",
    "GarbageCollectionConfig",
    "GestureLabelItem",
    "GuiConfig",
    "VisionConfig",
]
