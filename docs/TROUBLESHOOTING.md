<p>
  <a href="../README.md"><img src="assets/btn-back-readme.svg" alt="Back to README" height="32" /></a>&nbsp;
  <a href="HARDWARE_TUNING.md"><img src="assets/btn-hardware-tiers.svg" alt="Hardware Tiers" height="32" /></a>&nbsp;
  <a href="CUSTOM_LORAS.md"><img src="assets/btn-custom-loras.svg" alt="Custom LoRAs" height="32" /></a>&nbsp;
  <a href="LOCAL_DEVELOPMENT.md"><img src="assets/btn-local-dev.svg" alt="Local Dev Guide" height="32" /></a>
</p>

# Troubleshooting Guide

This guide covers diagnostic collection with `rigslate doctor`, step-by-step remediation for every RigSlate error code, attaching to external or LAN ComfyUI instances, verifying offline operation, and resolving NVIDIA Docker issues.

## 1. Run `rigslate doctor` Before Opening an Issue

Before filing a GitHub bug report, run the diagnostic command from the repository root so you have exact platform, GPU, FFmpeg, storage, model, and ComfyUI node status:

Linux / macOS:

```bash
python scripts/rigslate.py doctor
```

Windows (PowerShell):

```powershell
python scripts\rigslate.py doctor
```

### What `rigslate doctor` Checks

- Operating system, architecture, Python version, and `uv` availability
- NVIDIA GPU model, driver version, total/free/effective VRAM (including Windows WDDM 0.85 scaling), host RAM, and detected vs. active hardware tier
- Free disk space on `~/.rigslate`, `projects_root`, and `models_dir`
- `ffmpeg` and `ffprobe` binary availability on `PATH`
- Inference engine reachability (`GET /system_stats` on configured `engine_url`)
- Required ComfyUI custom nodes (`GET /object_info` diff against `engine/nodes_manifest.json`)
- Installed model count and Starter Pack readiness

### Collecting Engine Logs

If a render or engine startup fails, attach the last 100 lines of the ComfyUI log alongside the `rigslate doctor` output:

```bash
# Via local control plane API
curl -s "http://127.0.0.1:8420/api/v1/system/engine/logs?lines=100"
```

Or read the rotating log file directly at `~/.rigslate/logs/engine.log` (Windows: `%USERPROFILE%\.rigslate\logs\engine.log`). In the Studio UI, every error banner also provides a collapsible **Copy Diagnostic Details** button that copies the structured JSON error payload.

## 2. Error Code Recovery Reference

RigSlate maps every engine, storage, and integrity failure to one of six typed error codes:

| Error Code | HTTP Status | Displayed Studio Banner | Primary Action |
| :--- | :--- | :--- | :--- |
| `CUDA_OOM` | `507` | "GPU ran out of memory. VRAM cache has been cleared." | **Retry at 480p (Low-VRAM Tier)** |
| `ENGINE_DISCONNECTED` | `503` | "Local inference engine on `127.0.0.1:8188` is not responding." | **Restart Local Engine** |
| `MODEL_MISSING` | `409` | "Required model or camera LoRA weight is not downloaded." | **Download Now** |
| `NODE_MISSING` | `424` | "External ComfyUI is missing a required custom node." | **Copy Install Command** |
| `DISK_LOW` | `507` | "Less than 2 GB free on project drive. Free space or change storage path." | **Open Storage Settings** |
| `CHECKSUM_MISMATCH` | `422` | "Downloaded weight failed SHA-256 verification and was discarded." | **Retry Download** |

### 2.1 `CUDA_OOM`

**Cause:** CUDA or HIP VRAM exhausted during diffusion sampling, VAE decoding, or start-frame generation. RigSlate automatically sends `POST /free` (`unload_models=true, free_memory=true`) and computes a safer `suggested_fallback` configuration.

**Remediation:**

1. Click **Retry at 480p (Low-VRAM Tier)** in the error banner. RigSlate steps down deterministically:
   - `tier_pro_24g` / `tier_std_16g` -> `tier_mid_12g` (`832x480`, GGUF `Q5_K_M`, `VAEDecodeTiled`, `fast_draft`, 5s)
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
5. On 8-12 GB cards, keep duration at 3s (`49` frames) or 5s (`81` frames), avoid Uni3C/ReCamMaster (which recommend 16-24 GB+ VRAM), and select `sdxl_turbo` instead of `flux1_schnell` for start-frame generation on 8 GB GPUs. See [HARDWARE_TUNING.md](HARDWARE_TUNING.md) for WDDM headroom details.

### 2.2 `ENGINE_DISCONNECTED`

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
6. In External Attach Mode (`managed_engine: false`), start your external ComfyUI instance manually and confirm `engine_url` in `~/.rigslate/config.json` matches its host and port.

### 2.3 `MODEL_MISSING`

**Cause:** One or more weights required by the compiled workflow (base DiT, UMT5-XXL text encoder, VAE, CLIP Vision, LightX2V LoRA, Camera LoRA, Uni3C/ReCamMaster checkpoint, or upscaler/interpolator) are missing from `models_dir` or not registered in SQLite.

**Remediation:**

1. Click **Download Now** in the error banner or open the **Models** view to download the missing weight or complete your tier's Starter Pack.
2. From the CLI, pull the Starter Pack for your tier:
   ```bash
   python scripts/rigslate.py download --tier tier_mid_12g
   ```
3. Verify `~/.rigslate/config.json` points `models_dir` to the directory holding your weights, and confirm `~/.rigslate/extra_model_paths.yaml` maps `checkpoints`, `diffusion_models`, `loras`, `vae`, `text_encoders`, `clip_vision`, `upscale_models`, `latent_upscale_models`, and `mmaudio` under that `base_path`.
4. If you copied weights manually from another machine:
   - Place files in the exact `target_subdir` and `filename` listed in `registry/models.json`.
   - Use only `.safetensors` or `.gguf` files (`.ckpt`, `.pt`, `.pth`, `.bin`, and `.pkl` are rejected by `validate_weight_filename`).
   - Register and checksum an on-disk weight via API:
     ```bash
     curl -X POST http://127.0.0.1:8420/api/v1/models/<model_id>/verify
     ```
5. If attaching to an external ComfyUI process, make sure ComfyUI was started with `--extra-model-paths-config ~/.rigslate/extra_model_paths.yaml` and restart ComfyUI so it re-indexes new weight files.

### 2.4 `NODE_MISSING`

**Cause:** ComfyUI's `/object_info` registry does not expose one or more `class_type` nodes required by the selected workflow (for example `UnetLoaderGGUF`, `WanVideoSampler`, `ImageResizeKJv2`, or `VHS_VideoCombine`). This happens either because a custom node repository is not installed, is checked out at an incompatible commit, or failed to import at ComfyUI boot.

**Remediation:**

1. Click **Copy Install Command** in the error banner. RigSlate generates exact `git clone`, `git checkout`, and `pip install -r requirements.txt` commands from `engine/nodes_manifest.json`.
2. Inspect the exact list of missing nodes:
   ```bash
   curl -s http://127.0.0.1:8420/api/v1/system/status | python -c "import json,sys; print(json.load(sys.stdin)['engine']['missing_nodes'])"
   ```
3. Install or pin the missing custom node repositories inside ComfyUI's `custom_nodes/` directory using the exact commits in Section 3.3 below, installing each pack's `requirements.txt` into ComfyUI's own Python virtual environment (not the RigSlate server venv).
4. Check `~/.rigslate/logs/engine.log` (or the external ComfyUI terminal) for `IMPORT FAILED` lines. Missing `gguf`, `opencv-python`, `imageio-ffmpeg`, or mismatched `torch` wheels will silently prevent a node pack from registering even when the folder exists.
5. Restart ComfyUI and verify `missing_nodes` is empty via `python scripts/rigslate.py doctor`.

### 2.5 `DISK_LOW`

**Cause:** RigSlate's pre-flight disk check requires at least `2 GB` (`2147483648` bytes) free on the drive hosting `projects_root` before starting a render or start-frame job. Downloads also require sufficient free space on `models_dir`.

**Remediation:**

1. Click **Open Storage Settings** or inspect current model disk consumption:
   ```bash
   curl -s http://127.0.0.1:8420/api/v1/models/disk-usage | python -m json.tool
   ```
2. Delete unused models from the **Models** view (or `curl -X DELETE http://127.0.0.1:8420/api/v1/models/<model_id>`). Deletion is blocked only if a model is referenced by an actively running or queued take.
3. Clear abandoned partial transfers under `<models_dir>/.downloads/*.part`.
4. Delete unneeded draft takes or old exports under `<projects_root>/<project-slug>/takes/` and `exports/`.
5. Relocate `models_dir` or `projects_root` to a drive with more free space (recommended 25-60 GB depending on tier):
   ```bash
   curl -X PATCH http://127.0.0.1:8420/api/v1/system/settings \
     -H "Content-Type: application/json" \
     -d '{"models_dir": "/mnt/nvme/rigslate/models", "projects_root": "/mnt/nvme/rigslate/projects"}'
   ```
   Updating `models_dir` automatically rewrites `~/.rigslate/extra_model_paths.yaml`. Restart ComfyUI so it reads the new model path.

### 2.6 `CHECKSUM_MISMATCH`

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

## 3. Attaching to an External or LAN ComfyUI Engine

By default, RigSlate runs ComfyUI as a managed child process bound strictly to `127.0.0.1:8188`. If you already maintain a ComfyUI installation locally or on a dedicated GPU machine on your private network, use External Attach Mode.

### 3.1 Local External ComfyUI (Loopback)

1. Launch your existing ComfyUI installation pointing at RigSlate's generated model paths file so weights are shared without duplication:
   ```bash
   python /path/to/ComfyUI/main.py \
     --listen 127.0.0.1 \
     --port 8188 \
     --extra-model-paths-config ~/.rigslate/extra_model_paths.yaml
   ```
2. Start RigSlate attached to that endpoint (disabling managed child-process spawning):
   ```bash
   python scripts/rigslate.py start --engine-url http://127.0.0.1:8188
   ```
   Or via environment variables when running Uvicorn directly:
   ```bash
   RIGSLATE_ENGINE=comfyui \
   RIGSLATE_MANAGED_ENGINE=false \
   RIGSLATE_ENGINE_URL=http://127.0.0.1:8188 \
   uv run --directory apps/server uvicorn rigslate_server.main:app --host 127.0.0.1 --port 8420
   ```

### 3.2 Remote LAN ComfyUI (`RIGSLATE_ALLOW_LAN_ENGINE=1`)

For local safety, `validate_engine_url()` rejects any non-loopback host (`127.0.0.1`, `localhost`, `::1`), embedded URL credentials, query strings, and unspecified/link-local/multicast IPs unless LAN engine access is explicitly enabled.

1. On the remote GPU workstation (inside a trusted private LAN behind a firewall; never expose ComfyUI directly to the public internet), start ComfyUI listening on its LAN interface:
   ```bash
   python /path/to/ComfyUI/main.py \
     --listen 0.0.0.0 \
     --port 8188 \
     --extra-model-paths-config /path/to/extra_model_paths.yaml
   ```
2. Ensure the remote ComfyUI host has the same model filenames from `registry/models.json` accessible in its model directories.
3. On the RigSlate control-plane host, enable `RIGSLATE_ALLOW_LAN_ENGINE=1` and pass `--engine-url`:

Linux / macOS:

```bash
RIGSLATE_ALLOW_LAN_ENGINE=1 python scripts/rigslate.py start --engine-url http://192.168.1.50:8188
```

Windows (PowerShell):

```powershell
$env:RIGSLATE_ALLOW_LAN_ENGINE = "1"
python scripts\rigslate.py start --engine-url http://192.168.1.50:8188
```

If you persist the LAN `engine_url` via `PATCH /api/v1/system/settings`, ensure `"allow_lan_engine": true` and `"managed_engine": false` are set in `~/.rigslate/config.json`. Note that managed local child processes always bind strictly to `127.0.0.1` regardless of `RIGSLATE_ALLOW_LAN_ENGINE`.

### 3.3 Validating Custom Nodes via `/object_info` and Pinned Commits

RigSlate validates every external ComfyUI instance by querying `GET /object_info` and diffing registered node classes against `engine/nodes_manifest.json`. Run this check manually against any local or LAN engine:

```bash
python -c '
import json, urllib.request
manifest = json.load(open("engine/nodes_manifest.json"))
info = json.loads(urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=10).read())
available = set(info.keys())
for wf_name, spec in manifest["workflows"].items():
    missing = sorted(n for n in spec["required_nodes"] if n not in available)
    status = "OK" if not missing else f"MISSING: {missing}"
    print(f"{wf_name}: {status}")
'
```

Replace `127.0.0.1:8188` with your LAN host address when validating a remote engine.

Match your external ComfyUI installation to the exact pinned commits tracked in `engine/nodes_manifest.json`:

| Component | Repository | Pinned Commit SHA | Required Tiers |
| :--- | :--- | :--- | :--- |
| ComfyUI Core | `https://github.com/comfyanonymous/ComfyUI.git` | `b1236404b5548be324833da7504bf4152eface82` | All tiers |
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

## 4. Offline Verification Checklist (Airplane Mode)

Once your tier's Starter Pack and desired Camera LoRAs are downloaded and verified, RigSlate operates fully offline on `127.0.0.1`. Use this checklist to verify air-gapped readiness:

1. **Confirm Starter Pack readiness before disconnecting:**
   ```bash
   curl -s http://127.0.0.1:8420/api/v1/models/starter-packs | python -m json.tool
   ```
   Verify `"ready": true` for your active tier and confirm at least one camera LoRA (for example `wan_cam_dolly_in_v1`) shows `"installed": true` in `GET /api/v1/models`.
2. **Confirm engine and nodes are green:** Run `python scripts/rigslate.py doctor` and verify `connected: true`, `missing_nodes: []`, and `ffmpeg_available: true`.
3. **Disconnect network / enable Airplane Mode:** Turn off Wi-Fi and unplug Ethernet.
4. **Verify Studio UI loads with zero network errors:** Open `http://127.0.0.1:8420` (or `http://127.0.0.1:3000` in dev mode). Confirm all views load without blocked external requests.
5. **Run a complete local render offline:**
   - Create a project and upload a local start-frame image (or generate a start frame locally if `realvisxl_v5_fp16`, `flux1_schnell_fp8`, or `sdxl_turbo_fp16` is cached).
   - Select a cached camera preset (green readiness indicator) and click **Render Take**.
   - Verify live WebSocket step progress, preview frames, H.264 MP4 playback in the Center Stage, poster thumbnail in the Take Bin, and reproducibility JSON sidecar on disk.
6. **Verify local timeline export offline:** Mark the take as Hero (`H`), open **Timeline**, and export a concatenated MP4 via local FFmpeg.
7. **Proxy note while offline:** `ComfyUIAdapter` sets `trust_env=False` so stale OS `HTTP_PROXY`/`HTTPS_PROXY` variables never intercept `127.0.0.1` traffic. If you run manual `curl` checks while offline, pass `--noproxy '*'` or unset proxy variables in your shell.

## 5. Docker and NVIDIA Container Toolkit Troubleshooting

RigSlate ships a GPU-enabled Compose stack under `docker/docker-compose.yml` separating the MIT server container from the GPL-3.0 ComfyUI engine container.

### 5.1 Verify Host Driver and Container GPU Passthrough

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

### 5.2 Windows Docker Desktop (WSL2) GPU Passthrough

- Confirm Docker Desktop is configured to use the **WSL 2 based engine** (Settings -> General).
- Update the Windows NVIDIA host driver to a CUDA 12.4+ release (R550 or newer).
- Do not install a separate Linux NVIDIA GPU driver package inside your WSL2 distribution; WSL2 forwards `/usr/lib/wsl/lib` from the Windows host driver automatically.
- Run `nvidia-smi` inside your WSL2 shell to confirm GPU visibility before running `docker compose -f docker/docker-compose.yml up`.

### 5.3 Common Docker Runtime Failures

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Server reports `ENGINE_DISCONNECTED` inside Docker | Engine container still booting, crashed on CUDA init, or `RIGSLATE_ALLOW_LAN_ENGINE=1` not set for container DNS (`http://engine:8188`) | Check `docker compose -f docker/docker-compose.yml logs -f engine server`; ensure `RIGSLATE_ENGINE_URL=http://engine:8188` and `RIGSLATE_ALLOW_LAN_ENGINE=1` are set on the `server` service |
| PyTorch / DataLoader / FFmpeg bus error or sudden exit | Default Docker `/dev/shm` size is `64 MB` | Set `shm_size: "4gb"` (or `"8gb"` on 24 GB GPUs) on the `engine` service in `docker/docker-compose.yml` |
| `torch.cuda.is_available()` returns `False` inside engine container | Missing `--gpus` reservation or host driver older than container CUDA wheel | Confirm Compose `deploy.resources.reservations.devices` specifies `driver: nvidia` and `capabilities: [gpu]`, then test `docker compose -f docker/docker-compose.yml exec engine python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` |
| Downloaded weights vanish after `docker compose down` or engine reports `MODEL_MISSING` | Model volume not mounted persistently or mismatched between `server` and `engine` containers | Mount the same named volume or host path to both containers and verify `extra_model_paths.yaml` points to the container mount path |
| Permission denied writing to bind-mounted `./models` or `./projects` on Linux | Container process UID/GID lacks write permission on host bind directory | Match directory ownership (`chown -R $(id -u):$(id -g)`) or set explicit `user:` mapping matching your host user |
| Port `8420` or `8188` already allocated | Local non-Docker RigSlate or ComfyUI process already listening | Stop local processes or remap host ports in `docker/docker-compose.yml` keeping loopback binding (`127.0.0.1:8420:8420`) |
