<p>
  <a href="../README.md"><img src="assets/btn-back-readme.svg" alt="Back to README" height="32" /></a>&nbsp;
  <a href="LOCAL_DEVELOPMENT.md"><img src="assets/btn-local-dev.svg" alt="Local Dev Guide" height="32" /></a>&nbsp;
  <a href="CUSTOM_LORAS.md"><img src="assets/btn-custom-loras.svg" alt="Custom LoRAs" height="32" /></a>&nbsp;
  <a href="TROUBLESHOOTING.md"><img src="assets/btn-troubleshooting.svg" alt="Troubleshooting" height="32" /></a>
</p>

# Hardware Tuning Guide

This guide documents how RigSlate v0.3.0 classifies local GPUs, configures Wan 2.2 Dual-Expert MoE (I2V and Start+End Frame FLF2V), Wan 2.2 S2V talking lip-sync, and LTX-2.3 2-Stage HD (including the LTX-2.3 Camera Control LoRA) per VRAM tier, applies Windows WDDM headroom, runs SeedVR2 `1080p` and `2K` temporal video upscaling, Practical-RIFE v4.26 frame interpolation, CPU Kokoro-82M voiceover, ACE-Step 1.5 music scores, 24 fps MMAudio Foley, CIELAB-anchored long-video chains, VRAM eviction across model switches, 3D camera layers, and CUDA smoke verification suites.

## 1. 4-Tier GPU VRAM Execution Matrix

At startup, RigSlate queries `nvidia-smi` for GPU model, total VRAM, and free VRAM alongside host RAM (`psutil`) and free disk capacity. From the effective VRAM budget, the control plane assigns one of four static execution profiles unified across `apps/server/rigslate_server/hardware/profiler.py` and `apps/server/rigslate_server/compiler/workflow_compiler.py`:

| Profile ID | Effective VRAM Threshold | Min System RAM | Default Video Backbone | Quantization / Loader | Base Resolution Ceiling | Draft / Quality Steps | Block-Swap Count | SeedVR2 Upscale Ceiling | Starter Pack Download | Recommended Free Disk | UMT5-XXL Offload | Tiled VAE Mode | TeaCache |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tier_low_8g` | `< 10240 MiB` (8-10 GB) | 24 GB | Single-backbone Wan 2.2 TI2V 5B (`Wan2.2-TI2V-5B-Q4_K_M.gguf`) | GGUF Q4_K_M (`UnetLoaderGGUF`) | `832x480` (480p) | `6 / 8` | `20` | `1080p` (`SeedVR2 3B FP8`) | ~10.14 GB (9.44 GiB) | 25 GB | CPU (`umt5-xxl-encoder-Q4_K_M.gguf`) | `VAEDecodeTiled`, `tiled_vae_encode=False` | Off |
| `tier_mid_12g` | `>= 10240 MiB` (11-15 GB) | 32 GB | Wan 2.2 I2V 14B Dual-Expert MoE (`HighNoise` + `LowNoise` Q5_K_M GGUF) | GGUF Q5_K_M (`UnetLoaderGGUF`) | `832x480` (480p) | `8 / 10` | `12` | `1080p` (`SeedVR2 3B FP8`) | ~29.21 GB (27.21 GiB) | 50 GB | CPU (`umt5-xxl-encoder-Q4_K_M.gguf`) | `VAEDecodeTiled`, `tiled_vae_encode=False` | On |
| `tier_std_16g` | `>= 15360 MiB` (16-20 GB) | 32 GB | Wan 2.2 I2V 14B Dual-Expert MoE (`HighNoise` + `LowNoise` FP8 720p) | FP8 E4M3FN (`UNETLoader`) | `1280x720` (720p) | `8 / 25` | `0` | `1080p` / `2K` (`3B` / `7B Sharp FP8`) | ~39.30 GB (36.60 GiB) | 65 GB | CPU (`umt5_xxl_fp8_e4m3fn_scaled.safetensors`) | `VAEDecodeTiled`, `tiled_vae_encode=False` | On |
| `tier_pro_24g` | `>= 22528 MiB` (24 GB+) | 32-64 GB | Wan 2.2 I2V 14B Dual-Expert MoE (`HighNoise` + `LowNoise` FP8 720p) | FP8 E4M3FN / BF16 (`UNETLoader`) | `1280x720` (720p native) | `8 / 25` | `0` | `1080p` / `2K` (`3B` / `7B Sharp FP8`) | ~41.38 GB (38.54 GiB) | 80 GB | GPU default (`umt5_xxl_fp8_e4m3fn_scaled.safetensors`) | Untiled `VAEDecode`, `tiled_vae_encode=False` | Off |

### Under-8 GB VRAM GPUs and Local Preview Mode

Local video diffusion requires at least `8 GB` (`8192 MiB`, `MINIMUM_LOCAL_VRAM_MB` in `profiler.py`) of dedicated NVIDIA CUDA VRAM. On laptops with 4 GB or 6 GB GPUs, integrated graphics, or CPU-only hosts:

- **Automatic first-run detection:** `/api/v1/system/status` reports `below_minimum_vram: true` with a plain-language `minimum_vram_warning`, and the first-run Welcome and Local GPU Setup modal offers 1-click **Preview Mode** instead of letting local renders fail with `CUDA_OOM`.
- **Smart launcher defaults:** `Start-RigSlate.bat` and `./start-rigslate.sh` detect GPUs below `7680 MiB` (distinguishing 8 GB class cards from 6 GB and lower) and automatically launch in zero-GPU Preview Mode (`--mock`) unless `--comfyui` or `--remote-url` is provided.
- **Full CPU capabilities on any PC:** Storyboard planning, Prompt-to-Film templates, local CPU Kokoro-82M ONNX voiceover (0 GB VRAM), `.mp3`/`.wav` soundtrack import, 3-stem auto-ducking, 5 3D Film LUTs, PIL titles/credits/subtitles, and FFmpeg delivery exports all run locally without a CUDA GPU.
- **Advanced Settings (Optional Remote ComfyUI URL):** If you run a separate LAN or remote GPU workstation hosting ComfyUI, you can optionally point RigSlate to it under Studio **Advanced Settings** (or via `--remote-url <url>`), where **Test Connection** (`POST /api/v1/system/engine/test-connection`) validates `/system_stats` and measures latency before saving `allow_lan_engine: true` with `managed_engine: false`.

### Starter Pack Contents and Disk Budgets

Every entry across the 73-model catalog in `registry/models.json` uses ungated `.safetensors`, `.gguf`, or `.onnx` weights with pinned SHA-256 checksums:

- **`tier_low_8g` (~10.14 GB / 9.44 GiB download, 25 GB free disk):** `wan22_ti2v_5b_gguf_q4_k_m`, `umt5_xxl_gguf_q4_k_m`, `wan22_vae_fp16`, `clip_vision_h_fp16`, `wan_lightx2v_rank32_lora`.
- **`tier_mid_12g` (~29.21 GB / 27.21 GiB download, 50 GB free disk):** `wan22_i2v_14b_gguf_q5_k_m` (HighNoise), `wan22_i2v_14b_low_noise_gguf_q5_k_m` (LowNoise), `umt5_xxl_gguf_q4_k_m`, `wan21_vae_fp16`, `clip_vision_h_fp16`, `wan_lightx2v_lightning_lora`, `wan_lightx2v_lightning_low_noise_lora`.
- **`tier_std_16g` (~39.30 GB / 36.60 GiB download, 65 GB free disk):** `wan22_i2v_14b_fp8_e4m3fn` (HighNoise), `wan22_i2v_14b_low_noise_fp8` (LowNoise), `umt5_xxl_fp8_e4m3fn`, `wan21_vae_fp16`, `clip_vision_h_fp16`, `wan_lightx2v_lightning_lora`, `wan_lightx2v_lightning_low_noise_lora`.
- **`tier_pro_24g` (~41.38 GB / 38.54 GiB download, 80 GB free disk):** `wan22_i2v_14b_fp8_e4m3fn`, `wan22_i2v_14b_low_noise_fp8`, `umt5_xxl_fp8_e4m3fn`, `wan21_vae_fp16`, `clip_vision_h_fp16`, `wan_lightx2v_lightning_lora`, `wan_lightx2v_lightning_low_noise_lora`, `uni3c_pcd_controller`, `realesrgan_x4plus`, `rife_v4` (`Practical-RIFE v4.26`).

Optional pipeline weights download on demand into dedicated subdirectories under `<models_dir>` (mapped automatically into ComfyUI via `extra_model_paths.yaml`):

- **Camera LoRAs (`models/loras/`):** ~150 MB to 360 MB each (~7.23 GB if all 24 Wan presets are installed), plus `camera-controls-ltx-2.3.safetensors` (`ltx23_camera_controls_lora`, ~337 MB) for LTX-2.3 directional camera motion.
- **Local CPU Voiceover TTS (`models/tts/`):** `kokoro_82m_v1.onnx` (FP32, ~325.5 MB) or compact `kokoro_82m_v1_q8f16.onnx` (Q8F16, ~86.0 MB), plus 6 pure `.safetensors` speaker voices (~522 KB each). Runs on CPU (`0 GB` VRAM).
- **Cinema Music Score (`models/checkpoints/`):** `ace_step_1.5_turbo_aio.safetensors` (`acestep_15_turbo_aio`, ~10.03 GB, 8 GB+ GPUs) for original instrumental film scores.
- **Practical-RIFE v4.26 Frame Interpolator (`models/frame_interpolation/`):** `rife_v4.26.safetensors` (`rife_v4`, ~22.7 MB, 8 GB+ GPUs) for `24`/`48`/`60 fps` interpolation.
- **Wan 2.2 S2V Talking Lip-Sync (`models/diffusion_models/` and `models/audio_encoders/`):** `wav2vec2_large_english_fp16.safetensors` (~631 MB) paired with `wan2.2_s2v_14B_fp8_scaled.safetensors` (~16.39 GB, 16-24 GB+) or `Wan2.2-S2V-14B-Q4_K_M.gguf` (~13.86 GB, 8-12 GB+).
- **SeedVR2 Temporal Video Upscaler Stack (`models/diffusion_models/` and `models/vae/`):**
  - `seedvr2_3b_fp8_e4m3fn.safetensors` (`seedvr2_3b_fp8`, ~3.39 GB) for `1080p` upscaling across all 8 GB+ tiers.
  - `seedvr2_7b_sharp_fp8_e4m3fn.safetensors` (`seedvr2_7b_sharp_fp8`, ~8.24 GB) for `2K (2560x1440)` and high-detail `1080p` upscaling on 16-24 GB+ tiers.
  - `seedvr2_ema_vae_fp16.safetensors` (`seedvr2_ema_vae_fp16`, ~501 MB) required by both SeedVR2 3B and 7B.
- **LTX-2.3 2x Spatial Latent Upscaler (`models/latent_upscale_models/`):** `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` (`ltx23_spatial_upscaler_x2`, ~996 MB).
- **Photorealistic Start-Frame Checkpoint (`models/checkpoints/`):** `RealVisXL_V5.0_fp16.safetensors` (`realvisxl_v5_fp16`, ~6.94 GB).
- **MMAudio Foley Stack (`models/mmaudio/`):** 4 FP16 weights totaling ~5.1 GB.

Keep the recommended free disk buffer available for resumable `.part` transfers in `<models_dir>/.downloads/`, intermediate frames, and rendered MP4 takes. You can inspect model disk consumption and reclaim unused non-Starter-Pack weights safely at any time via the Studio Model Disk Manager (`GET /api/v1/models/disk-usage` and `POST /api/v1/models/cleanup-unused`) or relocate your Models folder inline during first-run setup or in Settings.

### Decode-Only Tiled VAE (`VAEDecodeTiled`, `tiled_vae_encode=False`)

3D video VAEs exhibit a sharp VRAM peak during final latent decoding at the end of sampling. RigSlate splits encode and decode policy deliberately for diffusion generation:

- **Decode (`VAEDecodeTiled`):** Enabled automatically on `tier_low_8g`, `tier_mid_12g`, and `tier_std_16g` with `tile_size=256`, `overlap=64`, `temporal_size=16`, and `temporal_overlap=4`. Only `tier_pro_24g` uses untiled `VAEDecode`.
- **Encode (`tiled_vae_encode=False`):** Always disabled across all four tiers for I2V start-frame conditioning. Tiled VAE encoding introduces faint tile-boundary seams into the conditioned start-frame latent that propagate through the entire generated shot. (In contrast, the dedicated post-render `upscale_seedvr2.json` pipeline uses tiled SeedVR2 EMA VAE encoding/decoding across temporal chunks specifically to fit `1080p` and `2K` frames within VRAM budgets.)

### Offload and Canvas Alignment Rules

- **UMT5-XXL CPU offload:** Keeping UMT5-XXL on `device="cpu"` frees roughly 3.7 GB (GGUF Q4_K_M) to 6.7 GB (FP8 E4M3FN) of VRAM during prompt encoding on 8 GB, 12 GB, and 16 GB tiers. Prompt encoding adds only a few seconds on CPU while preventing immediate out-of-memory failures when the DiT loads.
- **Unified block swapping (`20 / 12 / 0 / 0`):** `tier_low_8g` streams `20` transformer blocks between host RAM and VRAM; `tier_mid_12g` streams `12` blocks; `tier_std_16g` and `tier_pro_24g` keep `0` blocks swapped. Ensure the host meets the minimum system RAM floor (24 GB for 8 GB GPUs, 32 GB for 12 GB GPUs) so OS paging does not stall sampling.
- **Dimension stride and temporal frame clamping:**
  - Wan 2.2 (I2V and FLF2V), Wan 2.1, Uni3C, and ReCamMaster align width and height to multiples of `16` and clamp frame counts to `4k + 1` (for example, 3s at 16 fps -> `49` frames; 5s at 16 fps -> `81` frames).
  - Wan 2.2 S2V talking lip-sync targets `768x768` on 16-24 GB+ GPUs (`wan22_s2v_fp8.json`) and `512x512` on 8-12 GB GPUs (`wan22_s2v_gguf.json`).
  - LTX-2.3 2-Stage HD aligns Stage-1 half-resolution latents to multiples of `32` (producing multiples of `64` after 2x spatial latent upscaling, such as `640x352 -> 1280x704` on 16-24 GB+ and `416x224 -> 832x448` on 8-12 GB) and clamps frame counts to `8k + 1` (minimum `25` frames for duration-based clips).
  - SeedVR2 delivers exact `1080p` and `2K` output dimensions per aspect ratio (table below).

| Aspect Ratio | 480p Ceiling (Wan, 8-12 GB) | 720p Ceiling (Wan, 16-24 GB+) | LTX-2.3 2-Stage (8-12 GB) | LTX-2.3 2-Stage HD (16-24 GB+) | SeedVR2 `1080p` (8-24 GB+) | SeedVR2 `2K` (16-24 GB+) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `16:9` | `832x480` | `1280x720` | `416x224` -> `832x448` | `640x352` -> `1280x704` | `1920x1080` | `2560x1440` |
| `9:16` | `480x832` | `720x1280` | `224x416` -> `448x832` | `352x640` -> `704x1280` | `1080x1920` | `1440x2560` |
| `1:1` | `480x480` | `720x720` | `224x224` -> `448x448` | `352x352` -> `704x704` | `1080x1080` | `1440x1440` |
| `2.39:1` | `832x352` | `1280x544` | `416x160` -> `832x320` | `640x256` -> `1280x512` | `1920x804` | `2560x1072` |

## 2. Windows WDDM 15% VRAM Headroom Rule

On Windows 10 and 11, the Windows Display Driver Model (WDDM) reserves dedicated GPU memory for the Desktop Window Manager, monitor framebuffers, and hardware-accelerated desktop applications. When CUDA allocations exceed the dedicated WDDM budget, Windows either falls back to Shared GPU Memory over PCIe (degrading sampling speed by 5x to 10x) or raises `CUDA_OOM`.

To protect Windows workstations from silent thrashing and end-of-render crashes, RigSlate applies a 15% headroom multiplier during tier classification:

```text
effective_vram = total_vram * 0.85   # Windows hosts (WINDOWS_WDDM_HEADROOM_FACTOR = 0.85)
effective_vram = total_vram          # Linux hosts
```

### Linux vs. Windows Tier Classification Examples

| Installed GPU VRAM | Linux `effective_vram_mb` | Linux Detected Tier | Windows `effective_vram_mb` (`* 0.85`) | Windows Detected Tier |
| :--- | :--- | :--- | :--- | :--- |
| 8 GB (`8192 MiB`) | `8192 MiB` | `tier_low_8g` | `6963 MiB` | `tier_low_8g` |
| 12 GB (`12288 MiB`) | `12288 MiB` | `tier_mid_12g` | `10444 MiB` | `tier_mid_12g` |
| 16 GB (`16384 MiB`) | `16384 MiB` | `tier_std_16g` | `13926 MiB` | `tier_mid_12g` |
| 24 GB (`24576 MiB`) | `24576 MiB` | `tier_pro_24g` | `20889 MiB` | `tier_std_16g` |

### Manual Tier Overrides and the Amber VRAM Warning

You can manually override the detected profile from three places:

1. **First-Run Welcome and Local GPU Setup:** Select a different tier in the Hardware Profile dropdown.
2. **Studio Top Bar:** Click the GPU Status Pill and choose a value under **Tier Override** (persisted via `PATCH /api/v1/system/settings`).
3. **Environment variable:** Set `RIGSLATE_HARDWARE_TIER_OVERRIDE=<tier_id>` before starting the server.

Whenever you select a tier above the detected profile (for example, forcing `tier_std_16g` on a 16 GB Windows GPU whose effective VRAM is `13926 MiB`), RigSlate displays an amber VRAM warning banner (`VRAM Warning: Selected tier exceeds detected GPU budget`) showing the tier's minimum VRAM requirement alongside your detected `effective_vram_mb`. This warning indicates that WDDM overhead or concurrent desktop apps may trigger `CUDA_OOM`.

Tips for running an overridden tier safely on Windows:

- Close GPU-accelerated browser tabs, video editors, screen recorders (OBS), and game overlays before rendering.
- Verify live free VRAM before queueing a 720p take or 2K SeedVR2 pass:

```powershell
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv
```

- If `CUDA_OOM` occurs, revert to automatic detection in the Top Bar Hardware Pill (select Auto) or via API:

```bash
curl -X PATCH http://127.0.0.1:8420/api/v1/system/settings \
  -H "Content-Type: application/json" \
  -d '{"clear_tier_override": true}'
```

## 3. Wan 2.2 Dual-Expert MoE (I2V & FLF2V), Wan 2.2 S2V, and LTX-2.3 2-Stage HD

### Wan 2.2 Dual-Expert MoE Architecture (I2V and Start+End Frame FLF2V)

On `tier_mid_12g`, `tier_std_16g`, and `tier_pro_24g`, RigSlate compiles Wan 2.2 I2V 14B (`wan22_i2v_gguf.json` and `wan22_i2v_fp8.json`) and Start+End Frame FLF2V (`wan22_flf2v_gguf.json` and `wan22_flf2v_fp8.json`) as a true two-expert Mixture-of-Experts denoising chain instead of a single-pass sampler:

- **16-24 GB+ FP8 720p (`tier_std_16g`, `tier_pro_24g`):** Loads `wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` (`HighNoise`) and `wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` (`LowNoise`) via `UNETLoader` at `1280x720`.
- **12 GB GGUF Q5_K_M (`tier_mid_12g`):** Loads `Wan2.2-I2V-A14B-HighNoise-Q5_K_M.gguf` (`HighNoise`) and `Wan2.2-I2V-A14B-LowNoise-Q5_K_M.gguf` (`LowNoise`) via `UnetLoaderGGUF` at `832x480`.
- **Zero-Extra-Download Start+End Frame (FLF2V):** Uses ComfyUI core `WanFirstLastFrameToVideo` with the exact same Wan 2.2 Dual-Expert MoE Starter Pack weights (`8` steps in `fast_draft`, `12` steps in quality modes) to interpolate smoothly from Frame A to Frame B with Stage Frame A -> Frame B preview.
- **Paired `ModelSamplingSD3(shift=5.0)` and chained `KSamplerAdvanced`:** Each expert branch runs through `ModelSamplingSD3(shift=5.0)`. The compiler splits denoising at `split_step = steps // 2`:
  - **Pass 1 (High-Noise Expert):** `KSamplerAdvanced` runs `start_at_step=0` to `end_at_step=split_step` with `add_noise="enable"` and `return_with_leftover_noise="enable"`, carrying the Camera Motion LoRA (and High-Noise LightX2V LoRA when step-distilled) to establish global scene layout and camera motion.
  - **Pass 2 (Low-Noise Expert):** Chained `KSamplerAdvanced` receives the noisy latent from Pass 1 and runs `start_at_step=split_step` to `end_at_step=steps` with `add_noise="disable"` and `return_with_leftover_noise="disable"` (with paired Low-Noise LightX2V LoRA when step-distilled) to sharpen micro-texture, lighting, and surface fidelity before VAE decoding.
- **8 GB Low-VRAM Preservation (`tier_low_8g`):** Preserves the compact single-backbone Wan 2.2 TI2V 5B (`Wan2.2-TI2V-5B-Q4_K_M.gguf`) with `ModelSamplingSD3(shift=5.0)` and a single `KSamplerAdvanced` pass (`start_at_step=0`, `end_at_step=steps`, `return_with_leftover_noise="disable"`, LightX2V Rank-32, CFG `1.5`), avoiding dual 14B model swaps on 8-10 GB cards.

### Wan 2.2 S2V 14B Talking Lip-Sync (`wan22_s2v`)

Audio-driven talking-character animation uses ComfyUI native core `AudioEncoderLoader`, `AudioEncoderEncode`, and `WanSoundImageToVideo` (`wan22_s2v_fp8.json` and `wan22_s2v_gguf.json`) driven directly by Kokoro-82M voiceover WAVs or uploaded dialogue tracks:

- **16-24 GB+ tiers (`tier_std_16g`, `tier_pro_24g`):** Loads `wan2.2_s2v_14B_fp8_scaled.safetensors` (~16.39 GB) + `wav2vec2_large_english_fp16.safetensors` (~631 MB) at `768x768`.
- **8-12 GB tiers (`tier_low_8g`, `tier_mid_12g`):** Uses quantized `Wan2.2-S2V-14B-Q4_K_M.gguf` (~13.86 GB) via `UnetLoaderGGUF` + `wav2vec2_large_english_fp16.safetensors` with `VAEDecodeTiled` at `512x512`.

### Step-Distillation vs. Full CFG Operating Regimes

Wan 2.2 sampling locks `(use_distill_lora, steps, split_step, cfg)` as an atomic schedule controlled by the active hardware tier and shot quality mode (`fast_draft`, `standard`, `high`):

| Regime | Distillation LoRA | CFG Scale | Step Range | When Selected Automatically | Trade-Off |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dual-Expert MoE Step-Distilled** | Paired HighNoise + LowNoise LightX2V Lightning LoRAs (`strength_model=1.0`) | `1.0` | `8-10` steps (`4+4` or `5+5`) | Always on `tier_mid_12g`; `fast_draft` on `tier_std_16g` and `tier_pro_24g` | 3x-4x faster iteration with clean High/Low-Noise handoff |
| **Dual-Expert MoE Full CFG Quality** | Omitted from both expert branches | `3.5` | `20-25` steps (`10+10` or `12+13`) | `standard` (20 steps) and `high` (25 steps) on `tier_std_16g` and `tier_pro_24g` | Maximum fine texture, natural lighting fidelity, and prompt adherence |
| **Single-Backbone 5B Distilled (`tier_low_8g`)** | LightX2V Rank-32 (`strength_model=1.0`) | `1.5` | `6-8` steps | All quality modes on `tier_low_8g` | Fits safely within 8 GB VRAM with 20-block swap and tiled decode |
| **Wan 2.1 / ReCamMaster Full CFG** | Omitted (`wan21_i2v` optional LightX2V Rank-32 uses `8` steps, CFG `1.0`) | `5.0` | `20-25` steps | `wan21_i2v` (`standard`/`high`, `shift=8.0`) and `recammaster_v2v` | Dedicated Wan 2.1 compatibility and video re-filming precision |

### Step Schedule by Tier and Quality Mode (Wan 2.2 Default Backend)

Draft (`fast_draft`) and quality (`high`) ceilings strictly match `TIER_PROFILES` in `profiler.py` (`6/8`, `8/10`, `8/25`, `8/25`):

| Tier Profile | `fast_draft` | `standard` | `high` |
| :--- | :--- | :--- | :--- |
| `tier_low_8g` (5B Single-Backbone, 20-block swap) | 6 steps, CFG `1.5` (LightX2V Rank-32) | 6 steps, CFG `1.5` (LightX2V Rank-32) | 8 steps, CFG `1.5` (LightX2V Rank-32) |
| `tier_mid_12g` (14B MoE GGUF, 12-block swap) | 8 steps (`4+4`), CFG `1.0` (Paired LightX2V) | 8 steps (`4+4`), CFG `1.0` (Paired LightX2V) | 10 steps (`5+5`), CFG `1.0` (Paired LightX2V) |
| `tier_std_16g` (14B MoE FP8, 0-block swap) | 8 steps (`4+4`), CFG `1.0` (Paired LightX2V) | 20 steps (`10+10`), CFG `3.5` (Full CFG MoE) | 25 steps (`12+13`), CFG `3.5` (Full CFG MoE) |
| `tier_pro_24g` (14B MoE FP8, 0-block swap) | 8 steps (`4+4`), CFG `1.0` (Paired LightX2V) | 20 steps (`10+10`), CFG `3.5` (Full CFG MoE) | 25 steps (`12+13`), CFG `3.5` (Full CFG MoE) |

### Avoiding Silent CFG Mismatch Artifacts

Step-distillation LoRAs bake classifier-free guidance behavior into the LoRA weights. Mismatching the LoRA state and CFG scale produces severe visual defects without raising an engine error:

- **LightX2V LoRA loaded + high CFG (`3.5-5.0`):** Causes "CFG burn" - clipped highlights, neon oversaturation, harsh edge haloing, and high-frequency temporal flicker.
- **No distillation LoRA + low CFG (`1.0-1.5`) at 6-10 steps:** Produces washed-out contrast, under-converged hazy frames, and weak adherence to camera motion cues.

If you export a compiled take JSON sidecar (`<projects_root>/<slug>/takes/<take_id>.json`) to experiment directly in ComfyUI, always update the distillation LoRA nodes, `steps`, split boundary, and `cfg` together:

- With Dual-Expert LightX2V enabled: keep both High-Noise and Low-Noise LoRAs loaded, `cfg=1.0`, and `steps` in `8-10`.
- With Dual-Expert LightX2V removed: remove both distillation LoRA nodes, set `cfg=3.5`, and run `20-25` steps.

### Camera LoRA Strength and Trigger Injection

Each preset in `registry/presets.json` clamps `motion_intensity` between `min_strength` (typically `0.30`) and `max_strength` (typically `1.30`, preset-tuned defaults such as `0.70` for `dolly_push_in`). When a Camera LoRA defines a `trigger_phrase` (for example, `Push-in camera` or `orbit 360`), the compiler injects it cleanly once without duplicating an identical phrase already present in the prompt prefix or subject text. Values above `1.10` amplify camera velocity but can distort foreground geometry on tight portrait close-ups.

### Official LTX-2.3 2-Stage HD Pipeline (`ltx_i2v`) and Camera Control LoRA

LTX-2.3 (`ltx_i2v_fast.json`) runs the official two-stage spatial refinement architecture using `ManualSigmas`, `CFGGuider(cfg=1.0)`, `KSamplerSelect(euler)`, and `SamplerCustomAdvanced` instead of legacy single-stage `KSampler`:

1. **Stage 1 (Half-Resolution Joint Latent Generation):** Pre-processes the start frame through `LTXVPreprocess(img_compression=33)`, initializes `EmptyLTXVLatentVideo` at half target resolution (`640x352` on 16-24 GB+, `416x224` on 8-12 GB), conditions via `LTXVImgToVideoInplace`, and samples 8 distilled steps using `ManualSigmas` (`1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0`).
2. **2x Spatial Latent Upscaling:** Loads `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` (`ltx23_spatial_upscaler_x2`, stored in `models/latent_upscale_models/`) through `LatentUpscaleModelLoader` and upscales the Stage-1 video latent 2x via `LTXVLatentUpsampler`.
3. **Stage 2 (HD Refinement):** Re-anchors the start frame with `LTXVImgToVideoInplace` and refines at full target resolution (`1280x704` on 16-24 GB+, `832x448` on 8-12 GB) over 3 steps via `ManualSigmas` (`0.909375, 0.725, 0.421875, 0.0`) and `SamplerCustomAdvanced`.

Tier weight routing, directional camera control, and native audio wiring:

- **16-24 GB+ tiers (`tier_std_16g`, `tier_pro_24g`):** Loads unified FP8 checkpoint `ltx-2.3-22b-distilled-fp8.safetensors` (`ltx23_distilled_fp8`) via `CheckpointLoaderSimple` with `gemma_3_12B_it_fp8_scaled.safetensors` via `LTXAVTextEncoderLoader` (CPU-offloaded on `tier_std_16g`).
- **8-12 GB tiers (`tier_low_8g`, `tier_mid_12g`):** Switches to GGUF Q4_K_M `ltx-2.3-22b-distilled-Q4_K_M.gguf` (`ltx23_distilled_gguf_q4_k_m`) via `UnetLoaderGGUF` with split video VAE, audio VAE, and text connector weights plus CPU-offloaded Gemma 3 12B and `VAEDecodeTiled`.
- **LTX-2.3 Camera Control LoRA (`ltx23_camera_controls_lora`):** Loads `camera-controls-ltx-2.3.safetensors` (~337 MB, OpenRAIL++) through `LoraLoaderModelOnly` upstream of `CFGGuider` and maps directional presets to the trained camera triggers (`the camera zooms in`, `the camera zooms out`, `the camera pans to the left`, `the camera pans to the right`, `the camera tilts up`, `the camera tilts down`) with clamped strength bounds.
- **Synchronized Native Joint Audio (`audio_mode="ltx_native"`):** Concatenates the video and audio latents across both stages via `LTXVAudioVAELoader`, `LTXVEmptyLatentAudio`, `LTXVConcatAVLatent`, `LTXVSeparateAVLatent`, and `LTXVAudioVAEDecode` before muxing in `VHS_VideoCombine`.

## 4. 5-Mode Multi-Style Prompt Engine and Photorealistic Start Frames

RigSlate provides five explicit `visual_style` modes shared across Start-Frame generation, Prompt-to-Film Director planning, video compilation, and shot-chaining (`extend`), while keeping `DEFAULT_NEGATIVE_PROMPT` free of hidden style bias:

| `visual_style` Mode | Prompt & Negative Shaping | Auto Start-Frame Model (`model_preference="auto"`) | Optional `subtle_film_grain` |
| :--- | :--- | :--- | :--- |
| `live_action_realism` | Adds photorealistic 35mm live-action lighting, authentic textures, and optical depth cues; suppresses anime/cartoon/CGI/plastic-skin artifacts in negative prompt | Ungated `RealVisXL V5.0` FP16 (`RealVisXL_V5.0_fp16.safetensors` in `models/checkpoints/`, `startframe_realvisxl.json`) | Supported: appends `subtle natural 35mm film grain` when `true` |
| `anime_2d` | Adds 2D anime cel-shaded linework and painterly background cues; keeps anime/illustration terms out of negative prompt | `FLUX.1-schnell FP8` (12 GB+) or `SDXL Turbo FP16` (8 GB) | Ignored |
| `cgi_3d` | Adds high-end 3D CGI feature animation, physically based shaders, and volumetric studio lighting cues | `FLUX.1-schnell FP8` (12 GB+) or `SDXL Turbo FP16` (8 GB) | Ignored |
| `cartoon_stylized` | Adds stylized animated cartoon art direction, bold clean shapes, and cohesive palette cues | `FLUX.1-schnell FP8` (12 GB+) or `SDXL Turbo FP16` (8 GB) | Ignored |
| `custom_raw` (default) | Zero hidden style filters: passes positive and negative prompts directly through without hidden style injections | `FLUX.1-schnell FP8` (12 GB+) or `SDXL Turbo FP16` (8 GB) | Ignored |

### RealVisXL V5.0 Start-Frame Tuning (`startframe_realvisxl.json`)

When `visual_style="live_action_realism"` (with `model_preference="auto"`) or `model_preference="realvisxl_v5"` is selected, RigSlate compiles `startframe_realvisxl.json` using `dpmpp_2m` + `karras` at `26` steps and `cfg=5.5`. Start-frame canvas sizing scales safely by VRAM tier (`1280x720` on 16-24 GB+, `1024x576` on 12 GB, `832x480` on 8 GB for `16:9`), with `VAEDecodeTiled` below 24 GB and optional SDXL IP-Adapter FaceID conditioning for 1-3 character reference portraits (InsightFace on CPU below 24 GB, CUDA on 24 GB+).

## 5. VRAM Eviction (`POST /free`), SeedVR2, Practical-RIFE v4.26, 3-Stem Audio, and Cinema Finishing

RigSlate enforces single-GPU serial execution (`_gpu_lock`) inside `RenderQueueWorker` so image generation, video diffusion, music synthesis, audio Foley, SeedVR2 upscaling, and Practical-RIFE interpolation never compete for VRAM concurrently.

Every compiled workflow computes a deterministic `model_signature` capturing the workflow template, diffusion weights, text encoder and device, VAE, distillation LoRAs, camera LoRA, and post-render enhancers. Pipeline families use non-overlapping signature prefixes:

- Start-frame generation: `startframe:` (`RealVisXL V5.0 FP16`, `FLUX.1-schnell FP8`, or `SDXL Turbo FP16`)
- Wan 2.2 I2V & FLF2V: `wan22_i2v_gguf.json|...`, `wan22_i2v_fp8.json|...`, `wan22_flf2v_gguf.json|...`, `wan22_flf2v_fp8.json|...`
- Wan 2.2 S2V Talking Lip-Sync: `wan22_s2v:`
- Wan 2.1 I2V: `wan21:`
- LTX-2.3 2-Stage HD I2V: `ltx23:`
- Uni3C 3D camera paths: `uni3c:`
- ReCamMaster V2V: `recammaster:`
- Universal Post-Render MMAudio Foley & SFX: `mmaudio:`
- ACE-Step 1.5 Turbo AIO Film Score: `acestep15:`
- SeedVR2 1080p / 2K Temporal Video Upscaling: `seedvr2:`
- Practical-RIFE v4.26 Frame Interpolation: `rife_v4|rife_v4.26.safetensors|...`

### Eviction Triggers

1. **Cross-pipeline and model-stack switches:** Whenever the next job's `model_signature` differs from the previous completed job (for example, switching from RealVisXL start-frame generation to Wan 2.2, then MMAudio, then ACE-Step 1.5, then SeedVR2, then Practical-RIFE v4.26), RigSlate sends ComfyUI:

```json
POST /free
{"unload_models": true, "free_memory": true}
```

2. **Proactive low-VRAM post-start-frame eviction:** On `tier_low_8g` and `tier_mid_12g`, RigSlate immediately issues `POST /free` after every completed start-frame generation so the follow-up video render begins with a clean GPU heap.
3. **Post-OOM recovery:** After any `CUDA_OOM` event, RigSlate flushes VRAM via `POST /free`, clears the tracked model signature, and computes a lower-tier fallback payload (`suggested_fallback`) for one-click retry.

### SeedVR2 1080p and 2K Temporal Video Upscaling (`seedvr2:`)

When a shot or Prompt-to-Film job requests `output_resolution="1080p"` or `"2k"` with `upscale_engine="seedvr2_3b"` or `"seedvr2_7b"`, RigSlate compiles ComfyUI native core SeedVR2 nodes (`engine/workflows/upscale_seedvr2.json`: `SeedVR2Preprocess`, `SeedVR2TemporalChunk`, `SeedVR2Conditioning`, `SeedVR2TemporalMerge`, `SeedVR2PostProcessing`, tiled EMA VAE, and CIELAB color correction) in a clean post-render GPU stage:

| Target Output | Supported Tiers | SeedVR2 Model Weight | VRAM Policy |
| :--- | :--- | :--- | :--- |
| **`1080p`** (`1920x1080` at `16:9`) | All 4 tiers (`tier_low_8g`, `tier_mid_12g`, `tier_std_16g`, `tier_pro_24g`) | `seedvr2_3b_fp8` (`seedvr2_3b_fp8_e4m3fn.safetensors`, ~3.39 GB) + `seedvr2_ema_vae_fp16` (~501 MB); 16-24 GB+ may also opt into `seedvr2_7b_sharp_fp8` | Requests for `seedvr2_7b` on 8-12 GB automatically fall back to `seedvr2_3b` for safe VRAM usage |
| **`2K`** (`2560x1440` at `16:9`) | 16-24 GB+ only (`tier_std_16g`, `tier_pro_24g`) | `seedvr2_7b_sharp_fp8` (`seedvr2_7b_sharp_fp8_e4m3fn.safetensors`, ~8.24 GB) + `seedvr2_ema_vae_fp16` (~501 MB) | Blocked cleanly on `tier_low_8g` and `tier_mid_12g` with an actionable error recommending `1080p` (`seedvr2_3b`) |

Execution sequence preserving VRAM and audio:

1. **Pre-upscale eviction:** After Stage-1 video generation (and Stage-2 MMAudio if enabled), `RenderQueueWorker` calls `POST /free` to evict video and audio models before loading SeedVR2.
2. **Temporal-consistent upscaling:** ComfyUI runs `upscale_seedvr2.json` at the clip's probed FPS and target `1080p` or `2K` dimensions using tiled EMA VAE encoding/decoding across temporal chunks.
3. **Post-upscale eviction and AAC audio preservation:** RigSlate flushes SeedVR2 weights via `POST /free` and automatically re-muxes the original synchronized AAC audio track onto the upscaled video with `probe_av_sync` verification so audio is never lost during upscaling.

### Practical-RIFE v4.26 Frame Interpolation (`interpolate_rife.json`)

When a shot requests `24`, `48`, or `60 fps` smooth frame interpolation, RigSlate executes ComfyUI native core `FrameInterpolationModelLoader` + `FrameInterpolate` (`rife_v4.26.safetensors`, ~22.7 MB in `models/frame_interpolation/`) in a dedicated VRAM-flushed post-pass (`POST /free` before and after) and automatically re-muxes the clip's existing synchronized AAC audio track so sound stays locked (`<= 40 ms` A/V sync).

### Local CPU Kokoro-82M Voiceover, ACE-Step 1.5 Music, and 24 fps MMAudio

- **Local CPU Kokoro-82M ONNX Voiceover (`0 GB` VRAM):** Executes directly inside the Python server via `onnxruntime` on CPU using `kokoro_82m_v1.onnx` (~325.5 MB FP32) or `kokoro_82m_v1_q8f16.onnx` (~86.0 MB compact) and 6 pure `.safetensors` voices (`af_heart`, `af_bella`, `am_adam`, `am_michael`, `bf_emma`, `bm_george`) with bundled Apache-2.0 US/UK IPA lexicons (zero GPL `espeak-ng`, zero GPU contention). Outputs 24 kHz WAV narration with exact per-sentence timings for `.srt` and burned-in subtitles.
- **ACE-Step 1.5 Turbo AIO Film Score (`acestep15:`):** Runs ComfyUI native `CheckpointLoaderSimple`, `ModelSamplingAuraFlow`, `TextEncodeAceStepAudio1.5`, `ConditioningZeroOut`, `EmptyAceStep1.5LatentAudio`, `KSampler`, `VAEDecodeAudio`, and `SaveAudio` (`music_acestep15.json`, ~10.03 GB checkpoint, 8 GB+ GPUs) with `POST /free` eviction before and after generation. Users can also import existing `.mp3` or `.wav` tracks directly with zero VRAM usage.
- **Smooth 24 fps MMAudio Foley (`mmaudio:`):** Executes in a VRAM-flushed post-pass (`POST /free` before/after) with 24 fps FFmpeg pre-conditioning (`minterpolate=fps=24:mi_mode=blend`) and grounded environmental ambient prompt fallback (~5.1 GB FP16, fits all 8 GB+ tiers).

Because video diffusion, MMAudio (~5.1 GB), ACE-Step 1.5 (~10.03 GB), SeedVR2 (~3.9-8.7 GB), and Practical-RIFE v4.26 (~22.7 MB) execute serially with `POST /free` eviction between stages, peak VRAM stays safely within budget across all four tiers.

### CIELAB Drift Matching, 3-Stem Auto-Ducking, and Cinema Finishing (CPU / FFmpeg + PIL)

All timeline assembly and Cinema Finishing operations run locally on CPU via out-of-process FFmpeg and Pillow (`PIL`, zero `libfreetype` dependency, zero VRAM impact):

- **CIELAB anchor matching (`match_frame_color_lab`, `strength=0.65`):** Aligns continuation frames back toward the sequence anchor frame across chained shots (up to 36 shots / 3 minutes) to prevent progressive exposure and tint drift.
- **3-stem auto-ducking and loudness normalization:** Mixes Dialogue/Voiceover, Foley/SFX, and Music stems using FFmpeg `sidechaincompress` (`-10 dB` music ducking under speech), silence-guarded EBU R128 loudness normalization (`-16` / `-18 LUFS`), and bounded `apad`/`atrim` alignment keeping `av_sync_delta_ms <= 40 ms`.
- **5 bundled 17x17x17 `.cube` 3D Film LUTs (`assets/luts/`):** Applies `Kodak 2383`, `Teal & Orange`, `Dark Fantasy Cold`, `Anime Vivid`, or `Cinema Noir` via FFmpeg `lut3d`.
- **Lockstep transitions, PIL overlays, and delivery framing:** Combines `xfade` + `acrossfade` (`dissolve`, `dip_to_black`, `whip`), PIL-rendered opening title cards, end credits, and burned-in cinema subtitles (plus sidecar `.srt`), and `16:9` / `2.39:1 Anamorphic` / `9:16 Vertical Reels` delivery framing (`cover` or `contain`).

### Manual VRAM Flush Commands

To evict cached weights manually between sessions or before running another GPU application:

- **Studio UI:** Click the Top Bar GPU Status Pill and choose **Flush VRAM Cache**.
- **RigSlate Control Plane API:**

```bash
curl -X POST http://127.0.0.1:8420/api/v1/system/engine/free
```

- **Direct ComfyUI loopback endpoint:**

```bash
curl -X POST http://127.0.0.1:8188/free \
  -H "Content-Type: application/json" \
  -d '{"unload_models": true, "free_memory": true}'
```

## 6. Advanced Camera Control Layers (16-24 GB+ Recommendations)

RigSlate organizes camera direction into three progressive control layers with distinct compute and VRAM envelopes:

| Control Layer | Backend ID | Additional Weights | Recommended VRAM | Minimum Practical Config | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Layer 1: Camera Motion LoRAs** | `wan22_i2v` / `wan22_flf2v` / `wan21_i2v` / `ltx_i2v` | Wan Camera LoRAs (~150-360 MB) or LTX-2.3 Camera Controls LoRA (~337 MB) | 8-24 GB+ (all tiers) | `tier_low_8g` @ 480p, 6 steps | Fastest path; 24 preset-driven cinematography moves with trigger-phrase injection |
| **Layer 2: 3D Camera Paths (Uni3C)** | `uni3c_3dcam` | `Wan21_Uni3C_controlnet_fp16.safetensors` (~2.0 GB) | **16-24 GB+** (`tier_std_16g`, `tier_pro_24g`) | `tier_std_16g`, 32 GB RAM | Conditions Wan I2V with per-frame `4x4 [R\|t]` camera extrinsics and FOV from the 3D spline viewport |
| **Layer 3: Video Re-Filming (ReCamMaster)** | `recammaster_v2v` | `Wan2_1_kwai_recammaster_1_3B_step20000_bf16.safetensors` (~3.0 GB) | **24 GB+** (`tier_pro_24g`; 16 GB at 480p/3s) | `tier_std_16g` @ 480p, 3s clip, 32-64 GB RAM | Encodes full source clip through 3D VAE and re-renders perspective along a new 3D trajectory at full CFG `5.0` |

### Tuning Layer 2 (Uni3C 3D Camera Paths)

Uni3C loads a 2.0 GB FP16 point-cloud ControlNet alongside the Wan DiT backbone. On `tier_low_8g` and `tier_mid_12g`, the Shot Inspector displays an amber VRAM notice warning that renders may swap aggressively or hit `CUDA_OOM`.

Recommended settings for 16 GB GPUs (`tier_std_16g`):

- Start with `fast_draft` (distilled LightX2V) while blocking camera keyframes in the 3D viewport, then switch to `standard` (20 steps) for final takes.
- Keep UMT5-XXL on CPU and `VAEDecodeTiled` enabled (both are default on `tier_std_16g`).
- If a 5-second 720p (`81` frames) Uni3C render nears your VRAM ceiling, reduce duration to 3 seconds (`49` frames) or render at 480p and apply SeedVR2 `1080p` upscaling.

### Tuning Layer 3 (ReCamMaster Video Re-Filming)

ReCamMaster runs in BF16 precision, encodes every frame of the uploaded source video via `VAEEncode`, and samples at full CFG (`5.0`) without step-distillation LoRAs. It has the highest peak memory footprint in RigSlate:

- **24 GB+ GPUs (`tier_pro_24g`):** Recommended target for 5-second (`81`-frame) 720p re-camera takes.
- **16 GB GPUs (`tier_std_16g`):** Trim source video clips to 3 seconds (`49` frames) and use 480p resolution ceiling (`832x480`) to avoid VAE encode + sampler VRAM spikes.
- **8-12 GB GPUs:** Not recommended; expect heavy host-RAM swapping or `CUDA_OOM`.

### Post-Render Enhancement Passes (`upscale_engine`, `upscale_2x`, and `interpolate_fps`)

- **SeedVR2 Temporal Upscaling (`seedvr2_3b` / `seedvr2_7b`, recommended for 1080p / 2K):** Temporal-aware video upscaling preserving fine textures and motion coherence across frames without per-frame shimmer (see Section 5 above).
- **Fast 2x Spatial Upscaling (`realesrgan_x4plus`, ~67 MB):** Runs Real-ESRGAN 4x followed by a 0.5x Lanczos downscale for fast per-frame 2x output (`832x480` -> `1664x960`) when speed is prioritized over temporal diffusion upscaling.
- **Practical-RIFE v4.26 Interpolation (`rife_v4`, ~22.7 MB):** Interpolates 16 fps or 24 fps renders to `24`, `48`, or `60 fps` in a VRAM-flushed ComfyUI native core post-pass (`interpolate_rife.json`) while preserving real audio streams verbatim (`<= 40 ms` A/V sync).

## 7. Live Hardware Telemetry and GPU Smoke Verification Runners

Query the local control plane at any time to confirm detected GPU metrics, effective VRAM after WDDM adjustment, active tier, and disk usage:

```bash
# Live hardware probe, engine health, and active tier
curl -s http://127.0.0.1:8420/api/v1/system/status | python -m json.tool

# Static 4-tier execution profile definitions
curl -s http://127.0.0.1:8420/api/v1/system/tiers | python -m json.tool

# Local model cache disk breakdown
curl -s http://127.0.0.1:8420/api/v1/models/disk-usage | python -m json.tool

# Reclaim unused non-Starter-Pack model weights (dry_run preview)
curl -X POST http://127.0.0.1:8420/api/v1/models/cleanup-unused \
  -H "Content-Type: application/json" \
  -d '{"dry_run": true}'
```

### CUDA GPU Verification Runners

RigSlate ships standalone verification runners under `tests/gpu_smoke/` for validating NVIDIA CUDA GPUs (8-24 GB RTX cards, L4, A100, H100). All runners refuse silent CPU fallback and exit with code `2` when no active CUDA GPU is detected:

| Runner Module | Verification Scope | Requires Live ComfyUI |
| :--- | :--- | :--- |
| `tests.gpu_smoke.gpu_smoke_runner` | Hardware profiling, WDDM fixtures, 4-tier compiler (Wan 2.2 Dual-Expert MoE, FLF2V, S2V, LTX-2.3 2-Stage HD + Camera Controls LoRA, SeedVR2 1080p/2K, ACE-Step 1.5, Practical-RIFE v4.26, 5-mode styles + RealVisXL V5.0, MMAudio), 73-model registry/download safety, CUDA OOM guard, 10-job swap stress, `-18 LUFS` timeline export (`<= 40 ms` A/V), and optional live ComfyUI `/object_info` + `/free` check | Optional (`--comfyui-url`) |
| `tests.gpu_smoke.real_cinema_e2e_runner` | Live two-stage start-frame + camera-controlled Wan I2V render with keyframe motion verification and `+faststart` H.264 validation | Yes |
| `tests.gpu_smoke.c3_audio_chaining_e2e_runner` | Live Wan + MMAudio Foley handoff, last-frame shot chaining (`extend`), crossfade reel export, and LTX-2.3 native joint AV rendering | Yes |
| `tests.gpu_smoke.c4_realism_multistyle_e2e_runner` | Live end-to-end validation of `RealVisXL V5.0` live-action start frames, Wan 2.2 Dual-Expert MoE 720p + 24 fps MMAudio Foley, LTX-2.3 2-Stage HD `1280x704` native joint AV, `anime_2d` multi-style synthesis, and `-18 LUFS` loudness-normalized 150 ms crossfade reel export | Yes |
| `tests.gpu_smoke.v02_film_upscale_e2e_runner` | Live multi-shot Prompt-to-Film Director + SeedVR2 1080p/2K temporal upscaling + LTX-2.3 Camera Controls LoRA end-to-end verification | Yes |

Example invocations:

```bash
# Core GPU smoke suite (pass --comfyui-url to also probe a running ComfyUI server)
python -m tests.gpu_smoke.gpu_smoke_runner \
  --cache-dir /path/to/cache \
  --comfyui-url http://127.0.0.1:8188

# Two-stage cinema start-frame + Wan I2V E2E runner
python -m tests.gpu_smoke.real_cinema_e2e_runner \
  --cache-dir /path/to/cache \
  --comfyui-url http://127.0.0.1:8188

# Dual-Expert MoE, LTX-2.3 2-Stage HD, RealVisXL realism & multi-style E2E runner
python -m tests.gpu_smoke.c4_realism_multistyle_e2e_runner \
  --comfyui-url http://127.0.0.1:8188 \
  --cache-dir /path/to/cache \
  --out-dir /path/to/cache/demos_c4 \
  --only all
```

Pass `--help` to any runner module to inspect available cache, output directory, timeout, and stage-selection options.
