"""Cross-platform 4-tier GPU hardware profiler and execution profile definitions."""

from __future__ import annotations

import asyncio
import csv
import logging
import math
import platform
import shutil
import subprocess
from pathlib import Path

import psutil
from pydantic import BaseModel, ConfigDict

from rigslate_server.media.ffmpeg import find_ffmpeg, find_ffprobe
from rigslate_server.schemas import HardwareStatusOut, HardwareTierId

logger = logging.getLogger(__name__)

WINDOWS_WDDM_HEADROOM_FACTOR: float = 0.85
NVIDIA_SMI_TIMEOUT_SEC: float = 2.5
MINIMUM_LOCAL_VRAM_MB: int = 8192

_TIER_PRO_MIN_EFFECTIVE_VRAM_MB = 22528
_TIER_STD_MIN_EFFECTIVE_VRAM_MB = 15360
_TIER_MID_MIN_EFFECTIVE_VRAM_MB = 10240

_MOCK_GPU_NAME = "Mock GPU (Zero-GPU Dev Mode)"
_MOCK_VRAM_TOTAL_MB = 12288
_MOCK_VRAM_FREE_MB = 10240
_MOCK_DETECTED_TIER: HardwareTierId = "tier_mid_12g"

_CPU_ONLY_GPU_NAME = "CPU Only (No CUDA GPU detected)"
_BYTES_PER_GIB = 1024**3


class TierExecutionProfile(BaseModel):
    """Static inference and memory-safeguard profile for a hardware VRAM tier."""

    model_config = ConfigDict(frozen=True)

    tier_id: HardwareTierId
    label: str
    min_vram_gb: int
    min_ram_gb: int
    default_video_model_id: str
    quantization: str
    max_width: int
    max_height: int
    draft_steps: int
    quality_steps: int
    tiled_vae_decode: bool
    # Tiled VAE encoding introduces visible grid seam artifacts on I2V start frames.
    tiled_vae_encode: bool = False
    cpu_text_encoder_offload: bool
    block_swap_count: int
    enable_teacache: bool
    workflow_template: str
    supports_uni3c: bool
    supports_recammaster: bool


TIER_PROFILES: dict[HardwareTierId, TierExecutionProfile] = {
    "tier_low_8g": TierExecutionProfile(
        tier_id="tier_low_8g",
        label="Low VRAM (8-10 GB)",
        min_vram_gb=8,
        min_ram_gb=24,
        default_video_model_id="wan22_ti2v_5b_gguf_q4_k_m",
        quantization="gguf_q4_k_m",
        max_width=832,
        max_height=480,
        draft_steps=6,
        quality_steps=8,
        tiled_vae_decode=True,
        tiled_vae_encode=False,
        cpu_text_encoder_offload=True,
        block_swap_count=20,
        enable_teacache=False,
        workflow_template="wan22_i2v_gguf.json",
        supports_uni3c=False,
        supports_recammaster=False,
    ),
    "tier_mid_12g": TierExecutionProfile(
        tier_id="tier_mid_12g",
        label="Mid VRAM (11-15 GB)",
        min_vram_gb=12,
        min_ram_gb=32,
        default_video_model_id="wan22_i2v_14b_gguf_q5_k_m",
        quantization="gguf_q5_k_m",
        max_width=832,
        max_height=480,
        draft_steps=8,
        quality_steps=10,
        tiled_vae_decode=True,
        tiled_vae_encode=False,
        cpu_text_encoder_offload=True,
        block_swap_count=12,
        enable_teacache=True,
        workflow_template="wan22_i2v_gguf.json",
        supports_uni3c=False,
        supports_recammaster=False,
    ),
    "tier_std_16g": TierExecutionProfile(
        tier_id="tier_std_16g",
        label="Standard VRAM (16-20 GB)",
        min_vram_gb=16,
        min_ram_gb=32,
        default_video_model_id="wan22_i2v_14b_fp8_e4m3fn",
        quantization="fp8_e4m3fn",
        max_width=1280,
        max_height=720,
        draft_steps=8,
        quality_steps=25,
        tiled_vae_decode=True,
        tiled_vae_encode=False,
        cpu_text_encoder_offload=True,
        block_swap_count=0,
        enable_teacache=True,
        workflow_template="wan22_i2v_fp8.json",
        supports_uni3c=True,
        supports_recammaster=False,
    ),
    "tier_pro_24g": TierExecutionProfile(
        tier_id="tier_pro_24g",
        label="Pro VRAM (24 GB+)",
        min_vram_gb=24,
        min_ram_gb=32,
        default_video_model_id="wan22_i2v_14b_fp8_e4m3fn",
        quantization="fp8_bf16",
        max_width=1280,
        max_height=720,
        draft_steps=8,
        quality_steps=25,
        tiled_vae_decode=False,
        tiled_vae_encode=False,
        cpu_text_encoder_offload=False,
        block_swap_count=0,
        enable_teacache=False,
        workflow_template="wan22_i2v_fp8.json",
        supports_uni3c=True,
        supports_recammaster=True,
    ),
}


def get_tier_profile(tier_id: HardwareTierId) -> TierExecutionProfile:
    """Return the static execution profile for a hardware tier identifier."""
    return TIER_PROFILES[tier_id]


def classify_tier(
    vram_total_mb: int,
    *,
    platform_name: str = "linux",
) -> tuple[HardwareTierId, int]:
    """Classify total GPU VRAM (MiB) into a hardware tier and effective VRAM budget."""
    clamped_vram_mb = max(0, vram_total_mb)
    # Windows WDDM reserves shared desktop GPU memory, requiring a 15% safety margin.
    effective_vram_mb = (
        int(clamped_vram_mb * WINDOWS_WDDM_HEADROOM_FACTOR)
        if platform_name.lower().startswith("win")
        else clamped_vram_mb
    )

    if effective_vram_mb >= _TIER_PRO_MIN_EFFECTIVE_VRAM_MB:
        tier_id: HardwareTierId = "tier_pro_24g"
    elif effective_vram_mb >= _TIER_STD_MIN_EFFECTIVE_VRAM_MB:
        tier_id = "tier_std_16g"
    elif effective_vram_mb >= _TIER_MID_MIN_EFFECTIVE_VRAM_MB:
        tier_id = "tier_mid_12g"
    else:
        tier_id = "tier_low_8g"

    return tier_id, effective_vram_mb


def parse_nvidia_smi_csv(stdout: str) -> tuple[str, int, int] | None:
    """Parse nvidia-smi CSV output and select the GPU with the highest total VRAM."""
    best: tuple[str, int, int] | None = None

    for raw_line in stdout.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        row = next(csv.reader([stripped]), [])
        if len(row) < 3:
            continue

        name_raw = ",".join(row[:-2]).strip()
        total_raw = row[-2].strip()
        free_raw = row[-1].strip()

        try:
            total_float = float(total_raw)
            free_float = float(free_raw)
        except ValueError:
            continue

        if not (math.isfinite(total_float) and math.isfinite(free_float)):
            continue

        total_mib = int(total_float)
        free_mib = int(free_float)
        if total_mib < 0 or free_mib < 0:
            continue

        gpu_name = name_raw or "NVIDIA GPU"
        if best is None or (total_mib, free_mib) > (best[1], best[2]):
            best = (gpu_name, total_mib, free_mib)

    return best


def probe_gpu_nvidia_smi() -> tuple[str, int, int] | None:
    """Query local NVIDIA GPU name, total VRAM, and free VRAM via nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug("nvidia-smi GPU probe unavailable", extra={"error": str(exc)})
        return None

    if result.returncode != 0 or not result.stdout:
        return None

    return parse_nvidia_smi_csv(result.stdout)


def _resolve_disk_probe_dir(disk_path: Path | None) -> Path:
    candidate = disk_path if disk_path is not None else Path.home()
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    if candidate.exists():
        return candidate
    home_dir = Path.home()
    if home_dir.exists():
        return home_dir
    return Path.cwd()


def _probe_host_metrics_sync(disk_path: Path | None) -> tuple[float, float, bool, bool]:
    ram_total_gb = round(psutil.virtual_memory().total / _BYTES_PER_GIB, 1)

    probe_dir = _resolve_disk_probe_dir(disk_path)
    try:
        disk_free_gb = round(shutil.disk_usage(probe_dir).free / _BYTES_PER_GIB, 2)
    except OSError as exc:
        logger.warning(
            "Disk usage probe failed",
            extra={"path": str(probe_dir), "error": str(exc)},
        )
        disk_free_gb = 0.0

    ffmpeg_available = find_ffmpeg() is not None
    ffprobe_available = find_ffprobe() is not None
    return ram_total_gb, disk_free_gb, ffmpeg_available, ffprobe_available


async def probe_hardware(
    *,
    mock_mode: bool = False,
    disk_path: Path | None = None,
    tier_override: HardwareTierId | None = None,
) -> HardwareStatusOut:
    """Probe host GPU, memory, storage, and FFmpeg status without blocking the event loop."""
    host_platform = platform.system().lower()

    if mock_mode:
        ram_total_gb, disk_free_gb, ffmpeg_available, ffprobe_available = await asyncio.to_thread(
            _probe_host_metrics_sync,
            disk_path,
        )
        gpu_name = _MOCK_GPU_NAME
        vram_total_mb = _MOCK_VRAM_TOTAL_MB
        vram_free_mb = _MOCK_VRAM_FREE_MB
        effective_vram_mb = _MOCK_VRAM_TOTAL_MB
        detected_tier: HardwareTierId = _MOCK_DETECTED_TIER
        below_minimum_vram = False
        minimum_vram_warning: str | None = None
    else:
        host_metrics, gpu_info = await asyncio.gather(
            asyncio.to_thread(_probe_host_metrics_sync, disk_path),
            asyncio.to_thread(probe_gpu_nvidia_smi),
        )
        ram_total_gb, disk_free_gb, ffmpeg_available, ffprobe_available = host_metrics

        if gpu_info is not None:
            gpu_name, vram_total_mb, vram_free_mb = gpu_info
            detected_tier, effective_vram_mb = classify_tier(
                vram_total_mb,
                platform_name=host_platform,
            )
        else:
            gpu_name = _CPU_ONLY_GPU_NAME
            vram_total_mb = 0
            vram_free_mb = 0
            effective_vram_mb = 0
            detected_tier = "tier_low_8g"

        below_minimum_vram = vram_total_mb < MINIMUM_LOCAL_VRAM_MB
        if vram_total_mb <= 0:
            minimum_vram_warning = (
                "No local CUDA GPU detected. Use Mock Mode to explore the studio "
                "or configure a Remote ComfyUI URL under Advanced Settings."
            )
        elif vram_total_mb < MINIMUM_LOCAL_VRAM_MB:
            minimum_vram_warning = (
                f"Detected {gpu_name} ({vram_total_mb / 1024:.1f} GB VRAM) is below the 8 GB "
                "local GPU floor. Local renders may be slow or hit CUDA_OOM; try Mock Mode "
                "or configure a Remote ComfyUI URL under Advanced Settings."
            )
        else:
            minimum_vram_warning = None

    active_tier: HardwareTierId = tier_override if tier_override is not None else detected_tier
    return HardwareStatusOut(
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        effective_vram_mb=effective_vram_mb,
        ram_total_gb=ram_total_gb,
        disk_free_gb=disk_free_gb,
        platform=host_platform,
        detected_tier=detected_tier,
        active_tier=active_tier,
        tier_overridden=tier_override is not None,
        ffmpeg_available=ffmpeg_available,
        ffprobe_available=ffprobe_available,
        below_minimum_vram=below_minimum_vram,
        minimum_vram_warning=minimum_vram_warning,
    )


__all__ = [
    "MINIMUM_LOCAL_VRAM_MB",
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
