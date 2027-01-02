<p>
  <a href="../README.md"><img src="assets/btn-back-readme.svg" alt="Back to README" height="32" /></a>&nbsp;
  <a href="HARDWARE_TUNING.md"><img src="assets/btn-hardware-tiers.svg" alt="Hardware Tiers" height="32" /></a>&nbsp;
  <a href="CUSTOM_LORAS.md"><img src="assets/btn-custom-loras.svg" alt="Custom LoRAs" height="32" /></a>&nbsp;
  <a href="LOCAL_DEVELOPMENT.md"><img src="assets/btn-local-dev.svg" alt="Local Dev Guide" height="32" /></a>
</p>

# Troubleshooting Guide

This guide covers diagnostic collection with `rigslate doctor`, All-in-One Windows Release ZIP and first-run onboarding troubleshooting, local voiceover / music / finishing checks, SQLite crash-restart resume recovery, step-by-step remediation for every RigSlate error code, attaching to external or LAN ComfyUI instances (Advanced Settings), verifying offline operation, and resolving NVIDIA Docker issues.

## 1. Run `rigslate doctor` Before Opening an Issue

Before filing a GitHub bug report, run the diagnostic command from the repository root so you have exact platform, GPU, FFmpeg, storage, model, and ComfyUI node status:

Linux / macOS:

```bash
uv run --directory apps/server python ../../scripts/rigslate.py doctor
```

Windows (PowerShell):

```powershell
uv run --directory apps/server python ..\..\scripts\rigslate.py doctor
```

### What `rigslate doctor` Checks

- Operating system, architecture, Python version, and `uv` availability
- NVIDIA GPU model, driver version, total/free/effective VRAM (including Windows WDDM 0.85 scaling and `< 8 GB` minimum-VRAM detection), host RAM, and detected vs. active hardware tier
- Free disk space on `~/.rigslate`, `projects_root`, and `models_dir`
- `ffmpeg` and `ffprobe` binary availability on `PATH`
- Inference engine reachability (`GET /system_stats` on configured `engine_url`)
- Required ComfyUI core and custom nodes (`GET /object_info` diff across all 17 workflow templates in `engine/nodes_manifest.json`)
- Installed model count (out of 73 verified ungated models) and Starter Pack readiness

### Collecting Engine Logs

If a render or engine startup fails, attach the last 100 lines of the ComfyUI log alongside the `rigslate doctor` output:

```bash
# Via local control plane API
curl -s "http://127.0.0.1:8420/api/v1/system/engine/logs?lines=100"
```

Or read the rotating log file directly at `~/.rigslate/logs/engine.log` (Windows: `%USERPROFILE%\.rigslate\logs\engine.log`). In the Studio UI, every error banner also provides a collapsible **Copy Diagnostic Details** button that copies the structured JSON error payload.

## 2. Release ZIP, Launchers, Onboarding, and v0.3.0 Audio / Finishing Checks

### 2.1 Windows All-in-One ZIP, Launchers, and `pnpm` Install Issues

- **All-in-One Windows Release ZIP (`rigslate-v0.3.0-windows-all-in-one.zip`):** Includes a prebuilt `apps/web/dist/index.html` Studio bundle. `Start-RigSlate.bat` and `scripts/install.bat` detect the prebuilt frontend and skip Node.js and pnpm completely. You only need Python/`uv` (auto-installed on Windows if missing) and `ffmpeg`.
- **Desktop shortcut creation (Windows):** Run `Start-RigSlate.bat --create-shortcut` to create a Windows Desktop shortcut without launching the server immediately.
- **First-Run Welcome and Local GPU Setup popup:** Appears automatically on first launch to show detected GPU/VRAM/disk, let you pick a different drive with the inline Models folder switcher, pull your tier Starter Pack in one click, or enter zero-GPU Preview Mode. You can re-open onboarding or change folders anytime from Studio Settings.
- **`pnpm install` fails with a release-age error on pnpm 10 (source builds):** pnpm 10 enforces a `minimumReleaseAge` cooldown for recently published packages unless overridden. Always install source builds with:
  ```bash
  pnpm install --config.minimum-release-age=0
  pnpm --dir apps/web build
  ```
- **Folder paths with spaces or parentheses:** `Start-RigSlate.bat`, `start-rigslate.sh`, `scripts/install.bat`, and `scripts/install.sh` use quoted path handling and support directories containing spaces or parentheses (for example `D:\My Studio (v0.3)\RigSlate`). If you invoke `uv` or `rigslate.py` manually from a shell, quote paths containing spaces.
- **`uv` or `ffmpeg` not found immediately after Windows auto-install:** `Start-RigSlate.bat` and `scripts/install.bat` reload registry `PATH` entries automatically after `winget` or `uv` installs. If a manual shell still cannot find `uv` or `ffmpeg`, close and reopen the terminal or add `%USERPROFILE%\.local\bin` to your user `PATH`.

### 2.2 Under-8 GB VRAM GPUs and Local Preview Mode

If your PC or laptop has an NVIDIA GPU with less than `8 GB` (`8192 MiB`) of VRAM or no CUDA GPU:

- `Start-RigSlate.bat` and `./start-rigslate.sh` automatically start in zero-GPU **Preview Mode** (`--mock`) so you can explore the Studio UI, Prompt-to-Film Director, local CPU Kokoro-82M voiceover, and FFmpeg Cinema Finishing immediately.
- If you have a separate LAN or remote GPU machine running ComfyUI, you can optionally connect to it under Studio **Advanced Settings** (see Section 4.2 below).

### 2.3 Local Voiceover, Film Score, RIFE, S2V, and Finishing Checks

- **Kokoro-82M voiceover reports missing weights:** Download either `kokoro_82m_v1_onnx` (FP32, ~325.5 MB) or `kokoro_82m_v1_q8f16_onnx` (compact Q8F16, ~86 MB) plus at least one of the 6 `.safetensors` voices (`kokoro_voice_af_heart`, etc.) from the **Models** view. They are stored in `<models_dir>/tts/` and run on CPU (`0 GB` VRAM) with zero GPL `espeak-ng` installation needed.
- **ACE-Step 1.5 music score or Practical-RIFE v4.26 / Wan 2.2 S2V missing node or model:** All 17 v0.3.0 workflows use ComfyUI native core nodes with zero new custom nodes required. Verify your ComfyUI core checkout matches the pinned commit in Section 4.3 (`engine/nodes_manifest.json`) and confirm `extra_model_paths.yaml` maps `checkpoints`, `diffusion_models`, `frame_interpolation`, and `audio_encoders`.
- **Opening titles, credits, or burned-in subtitles without `libfreetype`:** RigSlate renders title cards, end credits, and burned-in cinema subtitles locally as Pillow (`PIL`) PNG overlays composited by FFmpeg, so missing FFmpeg `drawtext`/`libfreetype` filters do not affect RigSlate exports.

### 2.4 SQLite Crash-Restart Resume and Interrupted Film Jobs

If RigSlate, Windows/Linux, or the GPU driver restarts unexpectedly during a single render or a multi-shot Prompt-to-Film Director run:

1. **Automatic startup recovery:** On next launch, `RenderQueueWorker` executes `reconcile_interrupted_takes()` and `reconcile_interrupted_film_jobs()`. Any take left in `preparing`, `running`, or `postprocessing` and any active film job is returned cleanly to `queued` (`crash_recovered: true`), emitting `job.state_changed` and `film.recovered` WebSocket events.
2. **Zero-duplication continuation:** Already-completed shots and valid start frames on disk are automatically reused; the worker resumes directly from the next incomplete beat.
3. **Manual resume for `paused`, `failed`, or `cancelled` film jobs:** After fixing the underlying error (such as `ENGINE_DISCONNECTED`, `DISK_LOW`, or `CUDA_OOM`), click **Resume Film** in the Studio UI or call:
   ```bash
   curl -X POST http://127.0.0.1:8420/api/v1/films/<film_id>/resume
   ```
4. **Stale SQLite WAL lock after a forced kill:** Ensure no orphaned `uvicorn` or `rigslate.py` process is still holding `~/.rigslate/rigslate.db`, then restart RigSlate normally. SQLite WAL recovers cleanly on open without manual intervention.

## 3. Error Code Recovery Reference

RigSlate maps every engine, storage, and integrity failure to one of six typed error codes:

| Error Code | HTTP Status | Displayed Studio Banner | Primary Action |
| :--- | :--- | :--- | :--- |
| `CUDA_OOM` | `507` | "GPU ran out of memory. VRAM cache has been cleared." | **Retry at 480p (Low-VRAM Tier)** |
| `ENGINE_DISCONNECTED` | `503` | "Local inference engine on `127.0.0.1:8188` is not responding." | **Restart Local Engine** |
| `MODEL_MISSING` | `409` | "Required model or camera LoRA weight is not downloaded." | **Download Now** |
| `NODE_MISSING` | `424` | "External ComfyUI is missing a required custom node." | **Copy Install Command** |
| `DISK_LOW` | `507` | "Less than 2 GB free on project drive. Free space or change storage path." | **Open Storage Settings** |
| `CHECKSUM_MISMATCH` | `422` | "Downloaded weight failed SHA-256 verification and was discarded." | **Retry Download** |

### 3.1 `CUDA_OOM`

**Cause:** CUDA or HIP VRAM exhausted during diffusion sampling, VAE decoding, SeedVR2 upscaling, ACE-Step 1.5 music generation, Wan 2.2 S2V lip-sync, or start-frame generation. RigSlate automatically sends `POST /free` (`unload_models=true, free_memory=true`) and computes a safer `suggested_fallback` configuration.

**Remediation:**

1. Click **Retry at 480p (Low-VRAM Tier)** in the error banner. RigSlate steps down deterministically:
   - `tier_pro_24g` / `tier_std_16g` -> `tier_mid_12g` (`832x480`, GGUF `Q5_K_M`, 12-block swap, `VAEDecodeTiled`, `fast_draft`, 5s)
   - `tier_mid_12g` -> `tier_low_8g` (`832x480`, GGUF `Q4_K_M`, 20-block swap, `VAEDecodeTiled`, `fast_draft`, 3s)
   - `tier_low_8g` -> 0.75x canvas dimensions (`min 256px`, stride 16), 3s low-VRAM safe mode
2. Confirm you have not manually overridden the hardware tier above your GPU's effective VRAM budget. Reset to automatic detection in the Top Bar Hardware Pill or run:
   ```bash
   curl -X PATCH http://127.0.0.1:8420/api/v1/system/settings \
     -H "Content-Type: application/json" \
     -d '{"clear_tier_override": true}'
   ```
3. Inspect competing GPU memory consumers with `nvidia-smi` and close browsers, OBS, games, or secondary Python ML processes.
4. Flush any residual engine cache manually:
   ```bash
   curl -X POST http://127.0.0.1:8420/api/v1/system/engine/free
   ```
5. On 8-12 GB cards, keep duration at 3s (`49` frames) or 5s (`81` frames), use `1080p` (`seedvr2_3b`) rather than `2K`, use `wan22_s2v_14b_q4_k_m` (`512x512`) for talking lip-sync, avoid Uni3C/ReCamMaster (which recommend 16-24 GB+ VRAM), and select `sdxl_turbo` instead of `flux1_schnell` for start-frame generation on 8 GB GPUs. See [HARDWARE_TUNING.md](HARDWARE_TUNING.md) for WDDM headroom details.

### 3.2 `ENGINE_DISCONNECTED`

**Cause:** The FastAPI control plane cannot connect to ComfyUI (`/system_stats`, `/prompt`, or `/ws`) at `engine_url`, or the managed ComfyUI child process exited before becoming ready.

**Remediation:**

1. Click **Restart Local Engine** in the banner or Hardware Status Pill (or run `curl -X POST http://127.0.0.1:8420/api/v1/system/engine/restart`).
2. Check if ComfyUI is listening directly:
   ```bash
   curl -s http://127.0.0.1:8188/system_stats
   ```
3. Inspect `~/.rigslate/logs/engine.log` for Python import errors, CUDA driver mismatches, or OOM kills during startup.
4. Verify no stale process is holding port `8188`:
   - Linux/macOS: `ss -tlnp | grep 8188` or `lsof -i :8188`
   - Windows (PowerShell): `Get-NetTCPConnection -LocalPort 8188 -ErrorAction SilentlyContinue`
5. In Managed Mode (`managed_engine: true`), verify `~/.rigslate/engine/ComfyUI/main.py` and its Python virtual environment exist (`~/.rigslate/engine/ComfyUI/.venv`). If the environment is broken, re-run `scripts/install.sh` (Linux/macOS) or `scripts/install.bat` (Windows).
6. In External Attach Mode (`managed_engine: false`), verify your external ComfyUI instance is reachable and confirm `engine_url` in `~/.rigslate/config.json` matches its host and port.

### 3.3 `MODEL_MISSING`

**Cause:** One or more weights required by the compiled workflow (base DiT, UMT5-XXL text encoder, VAE, CLIP Vision, LightX2V LoRA, Wan or LTX-2.3 Camera LoRA, Kokoro-82M ONNX + voice, ACE-Step 1.5, Practical-RIFE v4.26, Wan 2.2 S2V + Wav2Vec2, SeedVR2 3B/7B + EMA VAE, Uni3C/ReCamMaster checkpoint, or upscaler) are missing from `models_dir` or not registered in SQLite.

**Remediation:**

1. Click **Download Now** in the error banner or open the **Models** view to download the missing weight or complete your tier's Starter Pack.
2. From the CLI, pull the Starter Pack for your tier:
   ```bash
   uv run --directory apps/server python ../../scripts/rigslate.py download --tier tier_mid_12g
   ```
3. Verify `~/.rigslate/config.json` points `models_dir` to the directory holding your weights, and confirm `~/.rigslate/extra_model_paths.yaml` maps `checkpoints`, `diffusion_models`, `loras`, `vae`, `text_encoders`, `clip_vision`, `upscale_models`, `latent_upscale_models`, `mmaudio`, `frame_interpolation`, and `audio_encoders` under that `base_path` (with Kokoro-82M weights under `<models_dir>/tts/`).
4. If you copied weights manually from another machine:
   - Place files in the exact `target_subdir` and `filename` listed in `registry/models.json`.
   - Use only `.safetensors`, `.gguf`, or `.onnx` files (`.ckpt`, `.pt`, `.pth`, `.bin`, and `.pkl` are rejected by `validate_weight_filename`).
   - Register and checksum an on-disk weight via API:
     ```bash
     curl -X POST http://127.0.0.1:8420/api/v1/models/<model_id>/verify
     ```
5. If attaching to an external ComfyUI process, make sure ComfyUI was started with `--extra-model-paths-config ~/.rigslate/extra_model_paths.yaml` and restart ComfyUI so it re-indexes new weight files.

### 3.4 `NODE_MISSING`

**Cause:** ComfyUI's `/object_info` registry does not expose one or more `class_type` nodes required by the selected workflow (for example `UnetLoaderGGUF`, `SeedVR2Preprocess`, `TextEncodeAceStepAudio1.5`, `FrameInterpolate`, `WanFirstLastFrameToVideo`, `WanSoundImageToVideo`, `WanVideoSampler`, `ImageResizeKJv2`, or `VHS_VideoCombine`). This happens either because a custom node repository is not installed, ComfyUI core is on an older commit missing native SeedVR2 / LTX-2.3 / ACE-Step / RIFE / FLF2V / S2V nodes, or a pack failed to import at ComfyUI boot.

**Remediation:**

1. Click **Copy Install Command** in the error banner. RigSlate generates exact `git clone`, `git checkout`, and `pip install -r requirements.txt` commands from `engine/nodes_manifest.json`.
2. Inspect the exact list of missing nodes:
   ```bash
   curl -s http://127.0.0.1:8420/api/v1/system/status | python -c "import json,sys; print(json.load(sys.stdin)['engine']['missing_nodes'])"
   ```
3. Align ComfyUI core and the 5 pinned custom node repositories inside ComfyUI's `custom_nodes/` directory to the exact commits in Section 4.3 below, installing each pack's `requirements.txt` into ComfyUI's own Python virtual environment (not the RigSlate server venv).
4. Check `~/.rigslate/logs/engine.log` (or the external ComfyUI terminal) for `IMPORT FAILED` lines. Missing `gguf`, `opencv-python`, `imageio-ffmpeg`, or mismatched `torch` wheels will silently prevent a node pack from registering even when the folder exists.
5. Restart ComfyUI and verify `missing_nodes` is empty via `rigslate doctor`.

### 3.5 `DISK_LOW`

**Cause:** RigSlate's pre-flight disk check requires at least `2 GB` (`2147483648` bytes) free on the drive hosting `projects_root` before starting a render or start-frame job. Downloads also require sufficient free space on `models_dir`.

**Remediation:**

1. Click **Open Storage Settings** or inspect current model disk consumption:
   ```bash
   curl -s http://127.0.0.1:8420/api/v1/models/disk-usage | python -m json.tool
   ```
2. Use the **Model Disk Manager** in the **Models** view (or `POST /api/v1/models/cleanup-unused`) to preview and remove unused non-Starter-Pack weights safely. Active Starter Pack models and weights referenced by running or queued takes are protected automatically:
   ```bash
   # Preview removable unused models first
   curl -X POST http://127.0.0.1:8420/api/v1/models/cleanup-unused \
     -H "Content-Type: application/json" \
     -d '{"dry_run": true}'
   ```
   Or delete an individual weight via `curl -X DELETE http://127.0.0.1:8420/api/v1/models/<model_id>`.
3. Clear abandoned partial transfers under `<models_dir>/.downloads/*.part`.
4. Delete unneeded draft takes or old exports under `<projects_root>/<project-slug>/takes/` and `exports/`.
5. Relocate `models_dir` or `projects_root` to a drive with more free space (recommended 25-80 GB depending on tier) using the inline Models folder switcher in Settings or via API:
   ```bash
   curl -X PATCH http://127.0.0.1:8420/api/v1/system/settings \
     -H "Content-Type: application/json" \
     -d '{"models_dir": "/mnt/nvme/rigslate/models", "projects_root": "/mnt/nvme/rigslate/projects"}'
   ```
   Updating `models_dir` automatically rewrites `~/.rigslate/extra_model_paths.yaml`. Restart ComfyUI so it reads the new model path.

### 3.6 `CHECKSUM_MISMATCH`

**Cause:** A finished `.part` download or an installed weight checked via `POST /api/v1/models/{model_id}/verify` produced a SHA-256 digest that does not match `registry/models.json`. RigSlate deletes corrupt `.part` files automatically and refuses to load unverified binaries.

**Remediation:**

1. Click **Retry Download** in the banner or Model Manager. RigSlate automatically retries the primary Hugging Face URL and falls back to mirror URLs in `registry/models.json` using HTTP `Range` resume.
2. If repeated downloads fail with `CHECKSUM_MISMATCH`, check for network intermediaries modifying responses:
   - Corporate HTTP proxies, captive portals, or antivirus HTTPS scanning returning HTML error pages instead of binary file bytes.
   - Unstable Wi-Fi or storage write errors (run disk health checks if local files fail verification after previously passing).
3. Compute the local SHA-256 manually and compare it against the `sha256` field in `registry/models.json`:
   - Linux/macOS: `sha256sum ~/.rigslate/models/loras/<filename>`
   - Windows (PowerShell): `Get-FileHash -Algorithm SHA256 "$env:USERPROFILE\.rigslate\models\loras\<filename>"`
4. Delete the corrupted file (`curl -X DELETE http://127.0.0.1:8420/api/v1/models/<model_id>`) and enqueue a fresh download.

## 4. Attaching to an External or LAN ComfyUI Engine (Advanced Settings)

By default, RigSlate runs ComfyUI locally as a managed child process bound strictly to `127.0.0.1:8188`. If you already maintain a separate local ComfyUI installation or a dedicated GPU workstation on your private LAN, use External Attach mode.

### 4.1 Local External ComfyUI (Loopback)

1. Launch your existing ComfyUI installation pointing at RigSlate's generated model paths file so weights are shared without duplication:
   ```bash
   python /path/to/ComfyUI/main.py \
     --listen 127.0.0.1 \
     --port 8188 \
     --extra-model-paths-config ~/.rigslate/extra_model_paths.yaml
   ```
2. Start RigSlate attached to that endpoint (disabling managed child-process spawning):
   ```bash
   uv run --directory apps/server python ../../scripts/rigslate.py start --engine comfyui --engine-url http://127.0.0.1:8188
   ```
   Or via environment variables when running Uvicorn directly:
   ```bash
   RIGSLATE_ENGINE=comfyui \
   RIGSLATE_MANAGED_ENGINE=false \
   RIGSLATE_ENGINE_URL=http://127.0.0.1:8188 \
   uv run --directory apps/server uvicorn rigslate_server.main:app --host 127.0.0.1 --port 8420
   ```

### 4.2 Advanced Settings: External LAN / Remote ComfyUI (`--remote-url` / `RIGSLATE_ALLOW_LAN_ENGINE=1`)

For local safety, `validate_engine_url()` rejects any non-loopback host (`127.0.0.1`, `localhost`, `::1`), embedded URL credentials, query strings, and unspecified/link-local/multicast IPs unless LAN/remote engine access is explicitly enabled.

1. On the target GPU workstation (inside a trusted private LAN behind a firewall), start ComfyUI with the required model files from `registry/models.json` accessible in its model directories.
2. Connect via Studio **Advanced Settings** (enter the ComfyUI URL and click **Test Connection** to validate `/system_stats` and round-trip latency) or launch with `--remote-url`:

Linux / macOS:

```bash
./start-rigslate.sh --remote-url http://192.168.1.50:8188
```

Windows:

```cmd
Start-RigSlate.bat --remote-url http://192.168.1.50:8188
```

Or via `rigslate.py` directly:

```bash
RIGSLATE_ALLOW_LAN_ENGINE=1 uv run --directory apps/server python ../../scripts/rigslate.py start --engine comfyui --engine-url http://192.168.1.50:8188 --allow-lan
```

If you persist a remote/LAN `engine_url` via `PATCH /api/v1/system/settings`, ensure `"allow_lan_engine": true` and `"managed_engine": false` are set in `~/.rigslate/config.json`. Note that managed local child processes always bind strictly to `127.0.0.1` regardless of `RIGSLATE_ALLOW_LAN_ENGINE`.

- **Common external ComfyUI connection issues:**
  - *HTML response instead of JSON (`not a valid ComfyUI /system_stats object`):* A reverse proxy or login page returned HTML instead of the ComfyUI JSON API. Verify the endpoint serves `/system_stats` JSON directly.
  - *`NODE_MISSING` on external host:* Align the external ComfyUI core commit and 5 custom node packs using Section 4.3 below.
  - *`2K` SeedVR2 rejected when targeting a 16 GB+ LAN GPU from an under-8 GB laptop:* Select `tier_std_16g` or `tier_pro_24g` under **Tier Override** in the Studio Top Bar.

### 4.3 Validating Custom Nodes via `/object_info` and Pinned Commits

RigSlate validates every external ComfyUI instance by querying `GET /object_info` and diffing registered node classes against all 17 workflows in `engine/nodes_manifest.json`. Run this check manually against any local or LAN engine:

```bash
uv run --directory apps/server python -c '
import json, urllib.request
manifest = json.load(open("../../engine/nodes_manifest.json"))
info = json.loads(urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=10).read())
available = set(info.keys())
for wf_name, spec in manifest["workflows"].items():
    missing = sorted(n for n in spec["required_nodes"] if n not in available)
    status = "OK" if not missing else f"MISSING: {missing}"
    print(f"{wf_name}: {status}")
'
```

Replace `127.0.0.1:8188` with your external host address when validating a LAN engine.

Match your external ComfyUI installation to the exact pinned commits tracked in `engine/nodes_manifest.json`:

| Component | Repository | Pinned Commit SHA | Required Tiers |
| :--- | :--- | :--- | :--- |
| ComfyUI Core (incl. native SeedVR2, LTX-2.3, ACE-Step 1.5, RIFE, FLF2V, S2V nodes) | `https://github.com/comfyanonymous/ComfyUI.git` | `b1236404b5548be324833da7504bf4152eface82` | All tiers |
| ComfyUI-GGUF | `https://github.com/city96/ComfyUI-GGUF.git` | `6ea2651e7df66d7585f6ffee804b20e92fb38b8a` | `tier_low_8g`, `tier_mid_12g` |
| ComfyUI-KJNodes | `https://github.com/kijai/ComfyUI-KJNodes.git` | `01cec8f4519e35fdbd4f3e40c8e72bcf3fe692db` | All tiers |
| ComfyUI-WanVideoWrapper | `https://github.com/kijai/ComfyUI-WanVideoWrapper.git` | `a7439db30bed0c5b5fa437d77ae8a7bb220dfd00` | All tiers |
| ComfyUI-VideoHelperSuite | `https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git` | `079c7abc852394afeec2f516696b13372e23fb35` | All tiers |
| ComfyUI-MMAudio | `https://github.com/kijai/ComfyUI-MMAudio.git` | `8eaeb72edc3aaf2059b57f2d96a1f6f689f19ae2` | All tiers |

Example commands to align an external ComfyUI checkout (run from inside your ComfyUI root directory with ComfyUI's virtual environment activated):

```bash
git fetch origin
git checkout b1236404b5548be324833da7504bf4152eface82

git clone https://github.com/city96/ComfyUI-GGUF.git custom_nodes/ComfyUI-GGUF
(cd custom_nodes/ComfyUI-GGUF && git checkout 6ea2651e7df66d7585f6ffee804b20e92fb38b8a && pip install -r requirements.txt)

git clone https://github.com/kijai/ComfyUI-KJNodes.git custom_nodes/ComfyUI-KJNodes
(cd custom_nodes/ComfyUI-KJNodes && git checkout 01cec8f4519e35fdbd4f3e40c8e72bcf3fe692db && pip install -r requirements.txt)

git clone https://github.com/kijai/ComfyUI-WanVideoWrapper.git custom_nodes/ComfyUI-WanVideoWrapper
(cd custom_nodes/ComfyUI-WanVideoWrapper && git checkout a7439db30bed0c5b5fa437d77ae8a7bb220dfd00 && pip install -r requirements.txt)

git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git custom_nodes/ComfyUI-VideoHelperSuite
(cd custom_nodes/ComfyUI-VideoHelperSuite && git checkout 079c7abc852394afeec2f516696b13372e23fb35 && pip install -r requirements.txt)

git clone https://github.com/kijai/ComfyUI-MMAudio.git custom_nodes/ComfyUI-MMAudio
(cd custom_nodes/ComfyUI-MMAudio && git checkout 8eaeb72edc3aaf2059b57f2d96a1f6f689f19ae2 && pip install -r requirements.txt)
```

Restart ComfyUI after checking out commits or installing requirements.

## 5. Offline Verification Checklist (Airplane Mode)

Once your tier's Starter Pack and desired optional models (Camera LoRAs, Kokoro-82M voiceover, ACE-Step 1.5, Practical-RIFE v4.26) are downloaded and verified, RigSlate operates fully offline on `127.0.0.1`. Use this checklist to verify air-gapped readiness:

1. **Confirm Starter Pack readiness before disconnecting:**
   ```bash
   curl -s http://127.0.0.1:8420/api/v1/models/starter-packs | python -m json.tool
   ```
   Verify `"ready": true` for your active tier and confirm at least one camera LoRA (for example `wan_cam_dolly_in_v1`) shows `"installed": true` in `GET /api/v1/models`.
2. **Confirm engine and nodes are green:** Run `uv run --directory apps/server python ../../scripts/rigslate.py doctor` and verify `connected: true`, `missing_nodes: []`, and `ffmpeg_available: true`.
3. **Disconnect network / enable Airplane Mode:** Turn off Wi-Fi and unplug Ethernet.
4. **Verify Studio UI loads with zero network errors:** Open `http://127.0.0.1:8420` (or `http://127.0.0.1:3000` in dev mode). Confirm all views load without blocked external requests.
5. **Run a complete local render offline:**
   - Create a project and upload a local start-frame image (or generate a start frame locally if `realvisxl_v5_fp16`, `flux1_schnell_fp8`, or `sdxl_turbo_fp16` is cached).
   - Select a cached camera preset (green readiness indicator) and click **Render Take**.
   - Verify live WebSocket step progress, preview frames, H.264 MP4 playback in the Center Stage, poster thumbnail in the Take Bin, and reproducibility JSON sidecar on disk.
6. **Verify local voiceover and cinema timeline export offline:** Synthesize a narration line with cached Kokoro-82M weights, mark takes as Hero (`H`), open **Timeline**, apply a bundled 3D Film LUT and subtitles, and export a mastered MP4 via local FFmpeg.
7. **Proxy note while offline:** `ComfyUIAdapter` sets `trust_env=False` so stale OS `HTTP_PROXY`/`HTTPS_PROXY` variables never intercept `127.0.0.1` traffic. If you run manual `curl` checks while offline, pass `--noproxy '*'` or unset proxy variables in your shell.

## 6. Docker and NVIDIA Container Toolkit Troubleshooting

RigSlate ships a GPU-enabled Compose stack under `docker/docker-compose.yml` separating the MIT server container from the GPL-3.0 ComfyUI engine container.

### 6.1 Verify Host Driver and Container GPU Passthrough

Before starting Compose, verify that the host NVIDIA driver (CUDA 12.4+) and NVIDIA Container Toolkit work inside a container:

```bash
# 1. Confirm host NVIDIA driver
nvidia-smi

# 2. Confirm Docker can pass the GPU into a CUDA container
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

If step 2 fails with `could not select device driver "nvidia" with capabilities: [[gpu]]` or `unknown or invalid runtime name: nvidia`:

```bash
# Configure Docker runtime for NVIDIA Container Toolkit (Linux)
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Verify `/etc/docker/daemon.json` registers the `nvidia` runtime and re-run the `docker run --rm --gpus all` test.

### 6.2 Windows Docker Desktop (WSL2) GPU Passthrough

- Confirm Docker Desktop is configured to use the **WSL 2 based engine** (Settings -> General).
- Update the Windows NVIDIA host driver to a CUDA 12.4+ release (R550 or newer).
- Do not install a separate Linux NVIDIA GPU driver package inside your WSL2 distribution; WSL2 forwards `/usr/lib/wsl/lib` from the Windows host driver automatically.
- Run `nvidia-smi` inside your WSL2 shell to confirm GPU visibility before running `docker compose -f docker/docker-compose.yml up`.

### 6.3 Common Docker Runtime Failures

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Server reports `ENGINE_DISCONNECTED` inside Docker | Engine container still booting, crashed on CUDA init, or `RIGSLATE_ALLOW_LAN_ENGINE=1` not set for container DNS (`http://engine:8188`) | Check `docker compose -f docker/docker-compose.yml logs -f engine server`; ensure `RIGSLATE_ENGINE_URL=http://engine:8188` and `RIGSLATE_ALLOW_LAN_ENGINE=1` are set on the `server` service |
| PyTorch / DataLoader / FFmpeg bus error or sudden exit | Default Docker `/dev/shm` size is `64 MB` | Set `shm_size: "4gb"` (or `"8gb"` on 24 GB GPUs) on the `engine` service in `docker/docker-compose.yml` |
| `torch.cuda.is_available()` returns `False` inside engine container | Missing `--gpus` reservation or host driver older than container CUDA wheel | Confirm Compose `deploy.resources.reservations.devices` specifies `driver: nvidia` and `capabilities: [gpu]`, then test `docker compose -f docker/docker-compose.yml exec engine python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` |
| Downloaded weights vanish after `docker compose down` or engine reports `MODEL_MISSING` | Model volume not mounted persistently or mismatched between `server` and `engine` containers | Mount the same named volume or host path to both containers and verify `extra_model_paths.yaml` points to the container mount path |
| Permission denied writing to bind-mounted `./models` or `./projects` on Linux | Container process UID/GID lacks write permission on host bind directory | Match directory ownership (`chown -R $(id -u):$(id -g)`) or set explicit `user:` mapping matching your host user |
| Port `8420` or `8188` already allocated | Local non-Docker RigSlate or ComfyUI process already listening | Stop local processes or remap host ports in `docker/docker-compose.yml` keeping loopback binding (`127.0.0.1:8420:8420`) |
