"""Hardware probing and 4-tier GPU execution profile helpers."""

from __future__ import annotations

from rigslate_server.hardware.profiler import (
    NVIDIA_SMI_TIMEOUT_SEC,
    TIER_PROFILES,
    WINDOWS_WDDM_HEADROOM_FACTOR,
    TierExecutionProfile,
    classify_tier,
    get_tier_profile,
    parse_nvidia_smi_csv,
    probe_gpu_nvidia_smi,
    probe_hardware,
)

__all__ = [
    "NVIDIA_SMI_TIMEOUT_SEC",
    "TIER_PROFILES",
    "WINDOWS_WDDM_HEADROOM_FACTOR",
    "TierExecutionProfile",
    "classify_tier",
    "get_tier_profile",
    "parse_nvidia_smi_csv",
    "probe_gpu_nvidia_smi",
    "probe_hardware",
]
