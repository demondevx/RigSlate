# Changelog

All notable changes to RigSlate are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0]

### Added
- **1-Prompt Prompt-to-Film Director (up to 3 minutes):** Deterministic local storyboard planner (`10s`, `30s`, `1 min`, `3 min`, up to 36 shots) combining fresh PuLID / FaceID character-reference cuts with CIELAB-anchored last-frame chained beats, editable shot cards with calibrated per-GPU-tier render ETAs, unattended background film queue execution (`/api/v1/projects/{id}/films/plan`, `/films/generate`, `/films/{id}/resume`, `/films/{id}/cancel`), and automatic `-18 LUFS` loudness-normalized Final Film MP4 export (`<= 40 ms` A/V sync).
- **SeedVR2 1080p and 2K Temporal Video Upscaling:** Native ComfyUI core SeedVR2 pipeline (`engine/workflows/upscale_seedvr2.json`) supporting `SeedVR2 3B FP8` (`1080p` across all 8 GB+ GPU tiers) and `SeedVR2 7B Sharp FP8` (`2K / 2560x1440` on 16-24 GB+ GPU tiers) with tiled EMA VAE, CIELAB color preservation, proactive ComfyUI `POST /free` VRAM eviction, and synchronized AAC audio preservation.
- **LTX-2.3 Camera Control LoRA:** Real directional camera movement (`zoom in/out`, `pan left/right`, `tilt up/down`) compiled onto LTX-2.3 2-Stage HD Native AV via `camera-controls-ltx-2.3.safetensors` (`ltx23_camera_controls_lora`) with automatic trigger-phrase injection.
- **61 Verified Ungated Open-Weight Models:** Expanded [registry/models.json](registry/models.json) from 57 to 61 publicly downloadable `.safetensors` and `.gguf` weights with pinned 64-character SHA-256 checksums, adding `seedvr2_3b_fp8`, `seedvr2_7b_sharp_fp8`, `seedvr2_ema_vae_fp16`, and `ltx23_camera_controls_lora` with zero gated tokens and zero API keys.
- **CIELAB Luminance and Color Drift Matching:** Anchor-locked CIELAB color and luminance matching (`strength=0.65`) on chained shot continuations to prevent exposure and tint drift across multi-segment sequences up to 36 shots.
- **SQLite Crash-Restart Resume:** Automatic startup reconciliation (`reconcile_interrupted_takes` and `reconcile_interrupted_film_jobs`) that requeues in-flight takes and film jobs cleanly after unexpected restarts while reusing already-completed shots and valid start frames on disk without duplication.
- **One-Click Launchers (`Start-RigSlate.bat` and `start-rigslate.sh`):** Automatic prerequisite detection and installation (`git`, `uv`, `ffmpeg`, optional Node.js/pnpm), automatic skipping of Node.js/pnpm when a prebuilt `apps/web/dist` bundle is present, support for `--mock`, `--comfyui`, `--remote-url`, `--port`, and `--no-browser`, and safe quoting for folder paths containing spaces or parentheses.
- **Below-8 GB GPU Guidance and Remote / Colab GPU Connect:** Instant low-VRAM advisory banner for GPUs under 8 GB VRAM (`below_minimum_vram`), 1-click Remote/Colab ComfyUI endpoint connection and live latency/health verification (`POST /api/v1/system/engine/test-connection`), and seamless fallback to zero-GPU Mock Preview mode.

### Changed
- **Unified Hardware Profiler and Workflow Compiler:** Aligned block-swap counts (`20 / 12 / 0 / 0` blocks) and draft/quality step schedules (`6/8`, `8/10`, `8/25`, `8/25`) across `profiler.py`, `workflow_compiler.py`, and [docs/HARDWARE_TUNING.md](docs/HARDWARE_TUNING.md).
- **CI and Dependency Installation Resilience:** Upgraded GitHub Actions CI workflows to Node 24 action runtimes (`actions/checkout@v7`, `actions/setup-node@v7`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`, `pnpm/action-setup@v6`, `astral-sh/setup-uv@v10`) and standardized `pnpm install --config.minimum-release-age=0` across installers and CI.

## [0.1.0]

### Added
- **Multi-Engine Local Video Synthesis:** Wan 2.2 Dual-Expert MoE (HighNoise + LowNoise at native `1280x720` FP8 and `832x480` GGUF Q5_K_M, plus single-backbone Wan 2.2 TI2V 5B Q4_K_M on 8 GB GPUs), Official LTX-2.3 2-Stage HD (`1280x704`) Native Joint Audio+Video, Wan 2.1 I2V 14B, Uni3C 3D camera trajectories, and ReCamMaster V2V re-filming.
- **24 Built-In Camera Motion Presets:** Curated Wan Camera LoRAs in [registry/presets.json](registry/presets.json) with tuned strength bounds, prompt directives, verified trigger phrases, and custom `.rigpreset.json` / `.safetensors` import.
- **5 Opt-In Visual Style Modes and Local Start-Frame Studio:** `Live-Action Realism` (ungated `RealVisXL V5.0` + optional subtle 35mm film grain), `Anime / 2D`, `3D Animation / CGI`, `Cartoon / Stylized`, and zero-filter `Custom / Raw`, paired with 1 to 3 PuLID / IP-Adapter FaceID character references.
- **Universal 24 fps Synchronized Audio and Rough-Cut Timeline:** Post-render `MMAudio 44k v2` Foley/SFX across all video engines after `POST /free` VRAM eviction, 1-click Extend Shot continuation, unattended batch rendering, and FFmpeg Rough-Cut Timeline export with silence-guarded `-18 LUFS` loudness normalization, `0 / 150 / 300 ms` crossfades, and `<= 40 ms` A/V alignment.
- **4-Tier GPU VRAM Profiling and Security Hardening:** Automatic GPU profiling (`8 GB` to `24 GB+` VRAM) with Windows WDDM `0.85` headroom protection, 57 verified ungated Hugging Face open weights (pickle formats blocked), strict MIT vs. GPL-3.0 out-of-process ComfyUI/FFmpeg isolation, Docker Compose GPU and mock profiles, and `rigslate doctor` diagnostics.
