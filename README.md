<p align="center">
  <img src="docs/assets/rigslate-hero.svg" alt="RigSlate - Self-hosted local-first AI cinema camera and synchronized audio studio" width="100%" />
</p>

<p align="center">
  <a href="#installation-and-single-port-launch"><img src="docs/assets/btn-quick-start.svg" alt="Quick Start" height="36" /></a>&nbsp;
  <a href="https://demondevx.github.io/RigSlate/"><img src="docs/assets/btn-live-showcase.svg" alt="Live Web Showcase" height="36" /></a>&nbsp;
  <a href="#showcase-demos"><img src="docs/assets/btn-showcase-demos.svg" alt="Showcase Demos" height="36" /></a>&nbsp;
  <a href="docs/HARDWARE_TUNING.md"><img src="docs/assets/btn-hardware-tiers.svg" alt="Hardware Tiers" height="36" /></a>&nbsp;
  <a href="#24-built-in-camera-presets"><img src="docs/assets/btn-camera-presets.svg" alt="24 Camera Presets" height="36" /></a>&nbsp;
  <a href="CONTRIBUTING.md"><img src="docs/assets/btn-contributing.svg" alt="Contributing" height="36" /></a>&nbsp;
  <a href="LICENSE"><img src="docs/assets/btn-license.svg" alt="MIT License" height="36" /></a>
</p>

<p align="center">
  <a href="https://praxloop.pro"><img src="docs/assets/btn-built-with-praxloop.svg" alt="Built with Praxloop" height="34" /></a>
  <br />
  <sub>Built with <a href="https://praxloop.pro">Praxloop</a> (<a href="https://github.com/demondevx/praxloop">GitHub</a>)</sub>
</p>

---

**RigSlate** is an open-source, self-hosted, local-first AI video synthesis and cinematography studio (`MIT` license). It pairs a dark-room web workstation (`React 19`, `TypeScript`, `Vite`, `Tailwind CSS v4`, `Zustand`, `Three.js`) with a local `FastAPI` and `SQLite (WAL)` control plane that orchestrates an isolated `ComfyUI` inference runtime over loopback HTTP and WebSockets (or connects on demand to a remote / Colab ComfyUI GPU).

Once open-weight models and camera adapters are cached locally, RigSlate runs entirely on `127.0.0.1` with zero API keys, zero cloud subscriptions, and zero telemetry.

## Showcase Demos

All four videos below were rendered end-to-end through RigSlate's compiled workflows and ungated open-weight catalog. Click the button beneath any preview to open the full MP4 with synchronized sound (or watch all four with inline HTML5 audio controls on the [Live Web Showcase](https://demondevx.github.io/RigSlate/#showcase)).

<table>
  <tr>
    <td width="50%" valign="top">
      <p align="center"><strong>Live-Action 720p: Wan 2.2 Dual-Expert MoE + Dolly Push-In + MMAudio</strong></p>
      <p align="center">
        <a href="docs/media/live_action_wan22_dual_moe_720p.mp4">
          <img src="docs/media/live_action_wan22_preview.gif" alt="Live-Action 720p Wan 2.2 Dual-Expert MoE Dolly Push-In preview" width="100%" />
        </a>
      </p>
      <p align="center">
        <a href="docs/media/live_action_wan22_dual_moe_720p.mp4">
          <img src="docs/assets/btn-watch-sound-live-action.svg" alt="Watch 720p Live-Action MP4 with Sound" height="34" />
        </a>
      </p>
      <p>RealVisXL V5.0 natural-light 35mm start frame animated with Wan 2.2 Dual-Expert MoE (HighNoise + LowNoise), <code>dolly_push_in</code> (<code>Push-in camera</code> trigger), and 24 fps frame-synced MMAudio coastal ambience (<code>0.5 ms</code> A/V sync).</p>
    </td>
    <td width="50%" valign="top">
      <p align="center"><strong>2D Anime 720p: Visual Style Selector + MMAudio Synced Sound</strong></p>
      <p align="center">
        <a href="docs/media/stylized_anime_720p_mmaudio.mp4">
          <img src="docs/media/stylized_anime_preview.gif" alt="2D Anime 720p Seaside Train with MMAudio preview" width="100%" />
        </a>
      </p>
      <p align="center">
        <a href="docs/media/stylized_anime_720p_mmaudio.mp4">
          <img src="docs/assets/btn-watch-sound-anime.svg" alt="Watch 720p 2D Anime MP4 with Sound" height="34" />
        </a>
      </p>
      <p>Generated with the opt-in <code>Anime / 2D</code> visual style (zero anti-anime negative prompt bleed), Wan 2.2 Dual-Expert MoE 720p, and 24 fps MMAudio rail and sea breeze foley (<code>0.5 ms</code> A/V sync).</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <p align="center"><strong>LTX-2.3 2-Stage HD (1280x704): Official Native Joint Audio+Video</strong></p>
      <p align="center">
        <a href="docs/media/live_action_ltx23_2stage_hd_av.mp4">
          <img src="docs/media/live_action_ltx23_preview.gif" alt="LTX-2.3 2-Stage HD 1280x704 Native Joint Audio+Video preview" width="100%" />
        </a>
      </p>
      <p align="center">
        <a href="docs/media/live_action_ltx23_2stage_hd_av.mp4">
          <img src="docs/assets/btn-watch-sound-ltx23.svg" alt="Watch LTX-2.3 1280x704 Native AV MP4" height="34" />
        </a>
      </p>
      <p>Compiled through LTX-2.3's official 2-stage pipeline (<code>640x352 -&gt; 1280x704</code> via <code>ManualSigmas</code>, <code>SamplerCustomAdvanced</code>, and 2x <code>LTXVLatentUpsampler</code>) with clean buzz-free native audio (<code>9.67 ms</code> A/V sync).</p>
    </td>
    <td width="50%" valign="top">
      <p align="center"><strong>Rough-Cut Storyboard Reel: -18 LUFS Loudness + 150 ms Crossfade</strong></p>
      <p align="center">
        <a href="docs/media/c4_loudness_crossfade_reel.mp4">
          <img src="docs/media/loudness_crossfade_reel_preview.gif" alt="Loudness-normalized multi-shot crossfaded reel preview" width="100%" />
        </a>
      </p>
      <p align="center">
        <a href="docs/media/c4_loudness_crossfade_reel.mp4">
          <img src="docs/assets/btn-watch-sound-reel.svg" alt="Watch Crossfaded -18 LUFS Reel with Sound" height="34" />
        </a>
      </p>
      <p>Stitched by RigSlate's FFmpeg Rough-Cut Timeline exporter with silence-guarded per-clip EBU R128 <code>-18 LUFS</code> normalization, <code>150 ms</code> audio crossfades, and bounded <code>apad/atrim</code> alignment (<code>20.67 ms</code> A/V sync).</p>
    </td>
  </tr>
</table>

## Dark-Room Studio Interface

RigSlate replaces raw node graphs with a three-pane dark-room workstation featuring framing guides (`Clean`, `3rds`, `2.39:1`, `Safe`), interactive A/B take comparison, keyboard shortcuts, and mobile-responsive layouts.

<p align="center">
  <img src="docs/media/studio-desktop.png" alt="RigSlate 3-pane dark-room Studio desktop workspace with live-action take, Take Bin, and Visual Style Inspector" width="100%" />
</p>

<table>
  <tr>
    <td width="42%" valign="top">
      <img src="docs/media/start-frame-studio.png" alt="Local Start-Frame Studio modal with 5-mode Visual Style selector, RealVisXL V5.0, and Character Reference Bank" width="100%" />
      <p align="center"><sub><strong>Local Start-Frame Studio:</strong> 5 visual styles, RealVisXL V5.0 / FLUX.1-schnell / SDXL Turbo, and 1 to 3 PuLID character refs.</sub></p>
    </td>
    <td width="42%" valign="top">
      <img src="docs/media/timeline-audio-sync.png" alt="Rough-Cut Storyboard Timeline with -18 LUFS loudness normalization, audio crossfade, and master reel preview" width="100%" />
      <p align="center"><sub><strong>Rough-Cut Storyboard Timeline:</strong> Per-clip trim sliders, batch render queue, -18 LUFS loudness normalization, and audio crossfades.</sub></p>
    </td>
    <td width="16%" valign="top">
      <img src="docs/media/studio-mobile.png" alt="RigSlate mobile 390x844 responsive view showing 2D Anime take and transport controls" width="100%" />
      <p align="center"><sub><strong>Mobile Ready:</strong> 0 px overflow at 390 px.</sub></p>
    </td>
  </tr>
</table>

## What Ships in v0.2.0

- **1-Click Launch (`Start-RigSlate.bat` / `start-rigslate.sh`):**
  - Automatically detects and installs missing prerequisites (`git`, `uv`, `ffmpeg`, optional Node.js/pnpm) on first launch, skips Node.js and pnpm completely when running from a prebuilt `v0.2.0` web bundle (`apps/web/dist`), and handles repository folder paths with spaces or parentheses cleanly.
- **1-Prompt Prompt-to-Film Director (`10s`, `30s`, `1 min`, `3 min`):**
  - Deterministically plans multi-shot storyboards (up to 36 shots) combining fresh PuLID / FaceID character-reference cuts with CIELAB-anchored last-frame chained beats, editable shot cards with calibrated per-GPU-tier render ETAs, unattended background film queue execution with SQLite crash-restart resume, and automatic `-18 LUFS` loudness-normalized Final Film MP4 export (`<= 40 ms` A/V sync).
- **SeedVR2 1080p / 2K Temporal Video Upscaling:**
  - Runs ComfyUI native core `SeedVR2 3B FP8` (`1080p` across all 8 GB+ GPU tiers) and `SeedVR2 7B Sharp FP8` (`2K / 2560x1440` on 16-24 GB+ GPU tiers) with tiled EMA VAE and CIELAB color preservation after proactive `POST /free` VRAM eviction while preserving synchronized AAC audio.
- **LTX-2.3 Camera Control LoRA:**
  - Adds directional camera movement control (`zoom in/out`, `pan left/right`, `tilt up/down`) directly onto the Official LTX-2.3 2-Stage HD Native AV pipeline via `camera-controls-ltx-2.3.safetensors` with automatic trigger-phrase injection.
- **Remote / Colab GPU Connect and `< 8 GB` GPU Support:**
  - Displays an immediate low-VRAM advisory on laptops or GPUs with under 8 GB VRAM and offers 1-click Remote/Colab ComfyUI URL connection (`--remote-url <url>` or Studio Settings with live `/system_stats` latency test) alongside zero-GPU Mock Preview mode.
- **61 Verified Ungated Open-Weight Models and Strict Security:**
  - Every model in [registry/models.json](registry/models.json) is publicly downloadable from Hugging Face (`requires_auth: false`) in safe `.safetensors` or `.gguf` format with pinned 64-char SHA-256 checksums, zero gated tokens, and zero API keys. Pickle formats (`.ckpt`, `.pt`, `.pth`, `.bin`) are blocked.
- **Multi-Engine Video Synthesis:**
  - **Wan 2.2 Dual-Expert MoE (HighNoise + LowNoise):** Native `1280x720` FP8 on 16-24 GB+ GPUs and `832x480` GGUF Q5_K_M on 12 GB GPUs via `ModelSamplingSD3(shift=5.0)` and chained `KSamplerAdvanced`, plus single-backbone Wan 2.2 TI2V 5B Q4_K_M on 8 GB GPUs.
  - **Official LTX-2.3 2-Stage HD Native Joint Audio+Video:** `LTXVPreprocess` + distilled `ManualSigmas` + `SamplerCustomAdvanced` + 2x `LTXVLatentUpsampler` (`640x352 -> 1280x704` on 16-24 GB+, `416x224 -> 832x448` on 8-12 GB).
  - **Wan 2.1 I2V 14B**, **Uni3C 3D Camera Paths** (`Three.js` 6-DoF spline editor), and **ReCamMaster V2V** (re-film existing clips along a new trajectory).
- **5 Visual Style Modes and Universal 24 fps Synchronized Audio:**
  - Choose `Live-Action Realism` (ungated `RealVisXL V5.0` at 26 steps + optional `Subtle 35mm Film Grain`), `Anime / 2D`, `3D Animation / CGI`, `Cartoon / Stylized`, or zero-filter `Custom / Raw`, paired with post-render `MMAudio 44k v2` Foley/SFX across every video engine after flushing video VRAM (`POST /free`).
- **4-Tier Hardware Profiling and Strict MIT vs. GPL-3.0 Isolation:**
  - Auto-probes GPU VRAM (with Windows WDDM `0.85` headroom protection), system RAM, and free disk space, unifying block-swap counts (`20 / 12 / 0 / 0`), CPU text-encoder offload, and decode-only tiled VAE (`VAEDecodeTiled`). All RigSlate code is MIT-licensed and communicates with external GPL-3.0 ComfyUI (pinned in [engine/nodes_manifest.json](engine/nodes_manifest.json)) and FFmpeg strictly across out-of-process HTTP/WebSocket and CLI boundaries.

See [CHANGELOG.md](CHANGELOG.md) for the complete release history.

## 4-Tier GPU VRAM Support

| Tier Profile | Effective VRAM | Video Backbone | Base Resolution | SeedVR2 Upscale | Starter Pack |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tier_low_8g` | 8-10 GB | Wan 2.2 TI2V 5B (GGUF Q4_K_M, 20-block swap) | `832x480` (480p) | `1080p` (`SeedVR2 3B FP8`) | ~10.14 GB |
| `tier_mid_12g` | 11-15 GB | Wan 2.2 I2V 14B Dual-Expert MoE (GGUF Q5_K_M, 12-block swap) | `832x480` (480p) | `1080p` (`SeedVR2 3B FP8`) | ~29.21 GB |
| `tier_std_16g` | 16-20 GB | Wan 2.2 I2V 14B Dual-Expert MoE (FP8) + LTX-2.3 HD | `1280x720` / `1280x704` | `1080p` / `2K` (`3B` / `7B Sharp FP8`) | ~39.30 GB |
| `tier_pro_24g` | 24 GB+ | Wan 2.2 I2V 14B Dual-Expert MoE (FP8) + LTX-2.3 HD + Uni3C | `1280x720` / `1280x704` | `1080p` / `2K` (`3B` / `7B Sharp FP8`) | ~41.37 GB |

**Under 8 GB VRAM or No Local NVIDIA GPU?** RigSlate launches cleanly in zero-GPU Mock Mode or connects directly to a cloud / Google Colab ComfyUI GPU via `--remote-url <url>` or Studio Settings. See [docs/HARDWARE_TUNING.md](docs/HARDWARE_TUNING.md) for WDDM headroom rules, unified block-swap settings, SeedVR2 sizing, and Remote / Colab GPU Connect instructions.

## 24 Built-In Camera Presets

Every built-in preset in [registry/presets.json](registry/presets.json) pairs a verified Wan Camera LoRA with tuned strength bounds, prompt directives, and its exact trained LoRA trigger phrase (and maps cleanly to directional triggers when using the LTX-2.3 Camera Control LoRA):

| Category | Built-In Presets |
| :--- | :--- |
| **Push / Pull** | `dolly_push_in` (Dolly Push-In), `dolly_pull_out` (Dolly Pull-Out), `crash_zoom_in` (Crash Zoom In), `vertigo_dolly_zoom` (Dolly Zoom / Vertigo) |
| **Dolly & Track** | `truck_left` (Lateral Track Left), `truck_right` (Lateral Track Right), `pan_left` (Tripod Pan Left), `pan_right` (Tripod Pan Right) |
| **Orbit & Arc** | `orbit_cw_180` (Half Orbit CW), `orbit_ccw_180` (Half Orbit CCW), `orbit_360_hero` (360 Hero Orbit), `low_arc_reveal` (Low-Angle Arc) |
| **Crane & Aerial** | `crane_up_reveal` (Crane Up Reveal), `crane_down_land` (Crane Down Descent), `fpv_dive` (FPV Drone Dive), `overhead_godseye` (Top-Down Pullback) |
| **Handheld & Rig** | `locked_tripod` (Locked Tripod), `handheld_doc` (Documentary Handheld), `snorricam_chest` (Snorricam Body Rig), `follow_behind` (Over-Shoulder Follow) |
| **Stylized & Lens** | `whip_pan_right` (Whip Pan Right), `dutch_tilt_roll` (Dutch Roll Tilt), `bullet_time_freeze` (Bullet-Time Orbit), `rack_focus_push` (Slow Push + Rack Focus) |

Import community `.rigpreset.json` packs or local `.safetensors` LoRAs directly from the Studio UI; see [docs/CUSTOM_LORAS.md](docs/CUSTOM_LORAS.md).

## Installation and Single-Port Launch

End users do not need Node.js or pnpm installed locally when running RigSlate from a prebuilt `v0.2.0` web bundle (`apps/web/dist`). FastAPI serves the Studio UI, REST API, media streams, and WebSocket events from a single loopback port at `http://127.0.0.1:8420`.

### One-Click Launch (Recommended)

Both root launchers run first-time setup automatically if needed (`git`, `uv`, `ffmpeg`, optional Node.js/pnpm when building from source), detect local 8 GB+ GPUs automatically, work safely in directories containing spaces or parentheses, and open `http://127.0.0.1:8420` once healthy:

**Windows (double-click or run in terminal):**

```cmd
Start-RigSlate.bat
```

**Linux / macOS:**

```bash
./start-rigslate.sh
```

**Launcher options (both platforms):**

```bash
# Explore without a local GPU (Mock Preview mode)
./start-rigslate.sh --mock

# Connect to a Remote or Google Colab ComfyUI GPU endpoint
./start-rigslate.sh --remote-url https://your-colab-or-lan-comfyui-url

# Force local ComfyUI engine or custom local port
./start-rigslate.sh --comfyui --port 8420 --no-browser
```

On Windows, substitute `Start-RigSlate.bat` for `./start-rigslate.sh`.

### Manual Installer and CLI Launch

If you prefer explicit installation and launch steps:

```bash
# Linux / macOS
bash scripts/install.sh
uv run --directory apps/server python ../../scripts/rigslate.py start --engine comfyui --managed-engine
```

```cmd
:: Windows
scripts\install.bat
uv run --directory apps\server python ..\..\scripts\rigslate.py start --engine comfyui --managed-engine
```

Open `http://127.0.0.1:8420` in your browser.

## Docker Compose (NVIDIA GPU and Zero-GPU Mock)

### NVIDIA GPU Stack

Requires Docker Engine with the NVIDIA Container Toolkit. Runs the isolated GPL-3.0 ComfyUI `engine` container alongside the MIT RigSlate `server` control plane defined in [docker/docker-compose.yml](docker/docker-compose.yml) on `http://127.0.0.1:8420`:

```bash
docker compose -f docker/docker-compose.yml up
```

### Zero-GPU Mock Profile

Explore the full Studio UI, Prompt-to-Film Director, SQLite project management, workflow compiler, and FFmpeg timeline exporter without a GPU:

```bash
docker compose -f docker/docker-compose.yml --profile mock up server-mock
```

## CLI Diagnostics

Generate a redacted local diagnostic report via [scripts/rigslate.py](scripts/rigslate.py) covering OS, NVIDIA GPU/VRAM detection, active tier, FFmpeg/FFprobe availability, disk space, and ComfyUI `/object_info` custom node status:

```bash
uv run --directory apps/server python ../../scripts/rigslate.py doctor
```

Pass `--json` for machine-readable output or `--mock` to validate the local environment without a GPU.

## Quick Start (Frontend + Backend Dev Loop)

Install dependencies (pass `--config.minimum-release-age=0` on pnpm 10 if needed):

```bash
uv sync --directory apps/server --dev
pnpm install --config.minimum-release-age=0
```

Terminal 1 (FastAPI control plane in zero-GPU mock mode):

```bash
RIGSLATE_ENGINE=mock uv run --directory apps/server uvicorn rigslate_server.main:app --host 127.0.0.1 --port 8420
```

Terminal 2 (Vite dev server proxying `/api`, `/media`, and `/ws` to `:8420`):

```bash
pnpm --dir apps/web dev
```

Open `http://127.0.0.1:3000`.

## Repository Layout

```text
RigSlate/
  Start-RigSlate.bat  One-click Windows launcher with auto-setup and GPU/Remote detection
  start-rigslate.sh   One-click Linux/macOS launcher with auto-setup and GPU/Remote detection
  CHANGELOG.md        Release history (v0.2.0 and v0.1.0)
  apps/
    web/              React 19 + TypeScript + Vite + Tailwind CSS v4 Studio frontend
    server/           Python 3.11+ FastAPI control plane, Film Director, SQLite WAL, compiler
  engine/             Parameterized ComfyUI API workflow templates and pinned node manifest
  registry/           61-model ungated Hugging Face lockfile and 24 camera preset manifests
  scripts/            Platform installers, rigslate CLI, and Pinokio recipe
  docker/             NVIDIA GPU and zero-GPU mock Docker Compose stack
  tests/              Unit, mock-engine integration, and CUDA GPU verification suites
  docs/               Operator guides, showcase media, SVG UI assets, and static showcase page
```

## Documentation

<p>
  <a href="docs/LOCAL_DEVELOPMENT.md"><img src="docs/assets/btn-local-dev.svg" alt="Local Dev Guide" height="34" /></a>&nbsp;
  <a href="docs/HARDWARE_TUNING.md"><img src="docs/assets/btn-hardware-tiers.svg" alt="Hardware Tiers" height="34" /></a>&nbsp;
  <a href="docs/CUSTOM_LORAS.md"><img src="docs/assets/btn-custom-loras.svg" alt="Custom LoRAs" height="34" /></a>&nbsp;
  <a href="docs/TROUBLESHOOTING.md"><img src="docs/assets/btn-troubleshooting.svg" alt="Troubleshooting" height="34" /></a>&nbsp;
  <a href="CONTRIBUTING.md"><img src="docs/assets/btn-contributing.svg" alt="Contributing" height="34" /></a>
</p>

| Guide | Scope |
| :--- | :--- |
| [CHANGELOG.md](CHANGELOG.md) | Release notes for v0.2.0 and v0.1.0 |
| [docs/LOCAL_DEVELOPMENT.md](docs/LOCAL_DEVELOPMENT.md) | One-click launchers, prebuilt bundle mode, zero-GPU mock harness, SQLite crash recovery, and Alembic migrations |
| [docs/HARDWARE_TUNING.md](docs/HARDWARE_TUNING.md) | 8 GB / 12 GB / 16 GB / 24 GB+ VRAM profiles, `< 8 GB` Remote/Colab Connect, Dual-Expert MoE, LTX-2.3 Camera LoRA, SeedVR2 1080p/2K, MMAudio, and WDDM tuning |
| [docs/CUSTOM_LORAS.md](docs/CUSTOM_LORAS.md) | Authoring, trigger phrases, SHA-256 verification, and importing `.rigpreset.json` packs |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | `rigslate doctor`, launcher setup, `< 8 GB` / Remote GPU Connect, SQLite crash resume, error codes, offline checks, and Docker GPU |
| [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md) | MIT process boundary, upstream open-weight model licenses, and external ComfyUI/FFmpeg notices |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution workflow, quality gates, Conventional Commits, and security rules |

## License

RigSlate application code, server control plane, workflow templates, registry manifests, and scripts are released under the [MIT License](LICENSE). See [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md) for upstream open-weight model licenses and out-of-process runtime dependency notices (ComfyUI and FFmpeg).
