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

**RigSlate** is an open-source, self-hosted, 100% local-first AI cinema, video synthesis, and finishing studio (`MIT` license). It pairs a dark-room web workstation (`React 19`, `TypeScript`, `Vite`, `Tailwind CSS v4`, `Zustand`, `Three.js`) with a local `FastAPI` and `SQLite (WAL)` control plane that orchestrates an isolated `ComfyUI` inference runtime over `127.0.0.1` HTTP and WebSockets alongside local CPU voiceover synthesis and FFmpeg cinema finishing.

Once open-weight models and camera adapters are cached locally on your PC, RigSlate runs completely offline on `127.0.0.1` with zero API keys, zero cloud subscriptions, and zero telemetry.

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
      <p align="center"><sub><strong>Rough-Cut Storyboard Timeline:</strong> Per-clip trim sliders, 3-stem audio mix, LUT grading, transitions, titles, and subtitles.</sub></p>
    </td>
    <td width="16%" valign="top">
      <img src="docs/media/studio-mobile.png" alt="RigSlate mobile 390x844 responsive view showing 2D Anime take and transport controls" width="100%" />
      <p align="center"><sub><strong>Mobile Ready:</strong> 0 px overflow at 390 px.</sub></p>
    </td>
  </tr>
</table>

## What Ships in v0.3.0

- **First-Run Local PC Onboarding and All-in-One Windows Release ZIP:**
  - Extract a single archive (`rigslate-v0.3.0-windows-all-in-one.zip` with prebuilt Studio UI, zero Node.js/pnpm needed) and double-click `Start-RigSlate.bat` (or pass `--create-shortcut` for a Windows Desktop shortcut).
  - First launch opens the Welcome and Local GPU Setup popup automatically with live GPU/VRAM/disk detection, an inline Models folder switcher, 1-click Starter Pack download, and zero-GPU Preview Mode.
  - Includes the Prompt-to-Film Welcome Hero with curated starter templates, a deterministic Polish Prompt enhancer, and a Model Disk Manager (`POST /api/v1/models/cleanup-unused`).
- **3-Stem Cinema Audio, Local Voiceover, and Subtitles:**
  - **Local CPU Kokoro-82M v1.0 ONNX Voiceover:** 6 pure `.safetensors` US/UK speaker voices powered by bundled Apache-2.0 `hexgrad/misaki` IPA lexicons and `onnxruntime` (0 GB VRAM, zero GPL `espeak-ng` dependency).
  - **ACE-Step 1.5 Turbo AIO Film Score + Soundtrack Import:** Generate original instrumental scores locally (`engine/workflows/music_acestep15.json`) or import custom `.mp3`/`.wav` soundtracks.
  - **FFmpeg 3-Stem Auto-Ducking and Subtitles:** Mixes dialogue/voiceover, foley/SFX, and music with `sidechaincompress` (`-10 dB` ducking), `-16` / `-18 LUFS` loudness normalization (`<= 40 ms` A/V sync), synced `.srt` export, and PIL-overlay burned-in cinema subtitles.
- **Cinema Finishing Suite:**
  - **Native ComfyUI Core Practical-RIFE v4.26:** Smooth `24`, `48`, or `60 fps` optical-flow frame interpolation (`engine/workflows/interpolate_rife.json`) in a VRAM-flushed post-pass preserving synchronized audio.
  - **5 Bundled 17x17x17 `.cube` 3D Film LUTs:** Calibrated looks in `assets/luts/` (`Kodak 2383`, `Teal & Orange`, `Dark Fantasy Cold`, `Anime Vivid`, `Cinema Noir`).
  - **Transitions, Titles, Credits, and Multi-Aspect Delivery:** Lockstep `xfade`/`acrossfade` visual transitions (`dissolve`, `dip_to_black`, `whip`), PIL opening titles and end credits (zero `libfreetype` dependency), and `16:9` / `2.39:1 Anamorphic` / `9:16 Vertical Reels` delivery framing (`cover` or `contain`).
- **Start+End Frame (FLF2V), Wan 2.2 S2V Talking Lip-Sync, and Upgraded Film Director:**
  - **Zero-Extra-Download FLF2V:** Animate directly between Frame A and Frame B via Wan 2.2 Dual-Expert MoE (`WanFirstLastFrameToVideo`) with Stage Frame A -> Frame B preview.
  - **Wan 2.2 S2V 14B Talking Lip-Sync:** Audio-driven talking character animation (`FP8` on 16-24 GB+ and `GGUF Q4_K_M` on 8-12 GB+) paired with `wav2vec2_large_english_fp16`, driven directly by Kokoro-82M voiceover or uploaded dialogue tracks.
  - **1-Prompt Prompt-to-Film Director (`10s`, `30s`, `1 min`, `3 min`, up to 36 shots):** Plans editable storyboards combining PuLID/FaceID character cuts and CIELAB-anchored continuations with full wiring for voiceover, music, 3D LUTs, subtitles, delivery aspect, SQLite crash-restart resume, and SeedVR2 `1080p` / `2K` temporal upscaling.
- **73 Verified Ungated Models, 17 Workflows, and Strict License Hygiene:**
  - Every entry in [registry/models.json](registry/models.json) is publicly downloadable from Hugging Face (`requires_auth: false`) in safe `.safetensors`, `.gguf`, or `.onnx` format with pinned 64-char SHA-256 checksums (pickle/ckpt formats strictly blocked).
  - All 17 workflow templates under `engine/workflows/` run with zero new custom nodes beyond the 5 pinned external packs in [engine/nodes_manifest.json](engine/nodes_manifest.json). All RigSlate code is MIT-licensed with zero GPL Python imports and strict out-of-process ComfyUI/FFmpeg isolation.
- **Multi-Engine Video Synthesis and 5 Visual Style Modes:**
  - **Wan 2.2 Dual-Expert MoE (HighNoise + LowNoise):** Native `1280x720` FP8 on 16-24 GB+ GPUs and `832x480` GGUF Q5_K_M on 12 GB GPUs via `ModelSamplingSD3(shift=5.0)` and chained `KSamplerAdvanced`, plus single-backbone Wan 2.2 TI2V 5B Q4_K_M on 8 GB GPUs.
  - **Official LTX-2.3 2-Stage HD Native Joint Audio+Video + Camera Control LoRA:** `640x352 -> 1280x704` (16-24 GB+) or `416x224 -> 832x448` (8-12 GB) with directional `zoom`, `pan`, and `tilt` control (`camera-controls-ltx-2.3.safetensors`).
  - **Wan 2.1 I2V 14B**, **Uni3C 3D Camera Paths** (`Three.js` 6-DoF spline editor), **ReCamMaster V2V**, 5 opt-in visual styles (`Live-Action Realism` via `RealVisXL V5.0`, `Anime / 2D`, `3D Animation / CGI`, `Cartoon / Stylized`, `Custom / Raw`), and universal 24 fps `MMAudio 44k v2` Foley.

See [CHANGELOG.md](CHANGELOG.md) for the complete release history.

## 4-Tier GPU VRAM Support

| Tier Profile | Effective VRAM | Video Backbone | Base Resolution | SeedVR2 Upscale | Starter Pack |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tier_low_8g` | 8-10 GB | Wan 2.2 TI2V 5B (GGUF Q4_K_M, 20-block swap) | `832x480` (480p) | `1080p` (`SeedVR2 3B FP8`) | ~10.14 GB |
| `tier_mid_12g` | 11-15 GB | Wan 2.2 I2V 14B Dual-Expert MoE (GGUF Q5_K_M, 12-block swap) | `832x480` (480p) | `1080p` (`SeedVR2 3B FP8`) | ~29.21 GB |
| `tier_std_16g` | 16-20 GB | Wan 2.2 I2V 14B Dual-Expert MoE (FP8) + LTX-2.3 HD | `1280x720` / `1280x704` | `1080p` / `2K` (`3B` / `7B Sharp FP8`) | ~39.30 GB |
| `tier_pro_24g` | 24 GB+ | Wan 2.2 I2V 14B Dual-Expert MoE (FP8) + LTX-2.3 HD + Uni3C | `1280x720` / `1280x704` | `1080p` / `2K` (`3B` / `7B Sharp FP8`) | ~41.38 GB |

**Under 8 GB VRAM or No Local NVIDIA GPU?** RigSlate launches cleanly in zero-GPU Preview Mode (with full local CPU Kokoro-82M voiceover, storyboard planning, and FFmpeg cinema finishing). Power users with a separate LAN or remote GPU workstation can optionally configure a remote ComfyUI URL under Studio Advanced Settings. See [docs/HARDWARE_TUNING.md](docs/HARDWARE_TUNING.md) for WDDM headroom rules, unified block-swap settings, SeedVR2 / RIFE / S2V sizing, and CPU voiceover tuning.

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

End users do not need Node.js or pnpm installed locally when running RigSlate from the All-in-One Windows Release ZIP (`rigslate-v0.3.0-windows-all-in-one.zip`) or any prebuilt `v0.3.0` web bundle (`apps/web/dist`). FastAPI serves the Studio UI, REST API, media streams, and WebSocket events from a single loopback port at `http://127.0.0.1:8420`.

### One-Click Local PC Launch (Recommended)

Both root launchers run first-time setup automatically if needed (`git`, `uv`, `ffmpeg`, optional Node.js/pnpm when building from source), detect local 8 GB+ NVIDIA GPUs automatically, work safely in directories containing spaces or parentheses, and open `http://127.0.0.1:8420` once healthy:

**Windows (All-in-One Release ZIP or git clone - double-click or run in terminal):**

```cmd
Start-RigSlate.bat
```

Create a Windows Desktop shortcut without launching the server:

```cmd
Start-RigSlate.bat --create-shortcut
```

**Linux / macOS:**

```bash
./start-rigslate.sh
```

**Launcher options (both platforms):**

```bash
# Explore without a local GPU (Preview Mode)
./start-rigslate.sh --mock

# Force local ComfyUI engine or custom local port
./start-rigslate.sh --comfyui --port 8420 --no-browser

# Advanced: attach to an external LAN or remote ComfyUI endpoint
./start-rigslate.sh --remote-url http://192.168.1.50:8188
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
uv run --directory apps/server python ..\..\scripts\rigslate.py start --engine comfyui --managed-engine
```

Open `http://127.0.0.1:8420` in your browser.

## Docker Compose (NVIDIA GPU and Zero-GPU Mock)

### NVIDIA GPU Stack

Requires Docker Engine with the NVIDIA Container Toolkit. Runs the isolated GPL-3.0 ComfyUI `engine` container alongside the MIT RigSlate `server` control plane defined in [docker/docker-compose.yml](docker/docker-compose.yml) on `http://127.0.0.1:8420`:

```bash
docker compose -f docker/docker-compose.yml up
```

### Zero-GPU Mock Profile

Explore the full Studio UI, Prompt-to-Film Director, SQLite project management, workflow compiler, Kokoro-82M voiceover, and FFmpeg cinema finishing exporter without a GPU:

```bash
docker compose -f docker/docker-compose.yml --profile mock up server-mock
```

## CLI Diagnostics

Generate a redacted local diagnostic report via [scripts/rigslate.py](scripts/rigslate.py) covering OS, NVIDIA GPU/VRAM detection, active tier, FFmpeg/FFprobe availability, disk space, installed catalog count (73 models), and ComfyUI `/object_info` custom node status:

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
  Start-RigSlate.bat  One-click Windows launcher with auto-setup and desktop shortcut flag
  start-rigslate.sh   One-click Linux/macOS launcher with auto-setup and local GPU detection
  CHANGELOG.md        Release history (v0.3.0, v0.2.0, and v0.1.0)
  apps/
    web/              React 19 + TypeScript + Vite + Tailwind CSS v4 Studio frontend
    server/           Python 3.11+ FastAPI control plane, Film Director, Kokoro TTS, SQLite WAL, compiler
  assets/
    luts/             5 calibrated 17x17x17 .cube 3D Film LUTs (MIT)
  engine/             17 parameterized ComfyUI API workflow templates and pinned node manifest
  registry/           73-model ungated Hugging Face lockfile and 24 camera preset manifests
  scripts/            Platform installers, rigslate CLI, Windows ZIP release packager, and Pinokio recipe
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
| [CHANGELOG.md](CHANGELOG.md) | Release notes for v0.3.0, v0.2.0, and v0.1.0 |
| [docs/LOCAL_DEVELOPMENT.md](docs/LOCAL_DEVELOPMENT.md) | One-click launchers, Windows All-in-One ZIP builds, prebuilt bundle mode, mock harness, SQLite recovery, and Alembic migrations |
| [docs/HARDWARE_TUNING.md](docs/HARDWARE_TUNING.md) | 8 GB / 12 GB / 16 GB / 24 GB+ VRAM profiles, CPU Kokoro-82M voiceover, ACE-Step 1.5 music, Practical-RIFE v4.26, SeedVR2 1080p/2K, FLF2V, Wan 2.2 S2V, and WDDM tuning |
| [docs/CUSTOM_LORAS.md](docs/CUSTOM_LORAS.md) | Authoring, trigger phrases, SHA-256 verification, and importing `.rigpreset.json` packs |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | `rigslate doctor`, launcher setup, first-run onboarding, Model Disk Manager, SQLite crash resume, error codes, offline checks, and Docker GPU |
| [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md) | MIT process boundary, zero-GPL Python verification, 73 upstream open-weight model licenses, and external ComfyUI/FFmpeg notices |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution workflow, quality gates, Conventional Commits, and security rules |

## License

RigSlate application code, server control plane, 17 workflow templates, 5 bundled 3D Film LUTs, registry manifests, and scripts are released under the [MIT License](LICENSE). See [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md) for upstream open-weight model licenses, bundled Apache-2.0 IPA lexicon notices, and out-of-process runtime dependency notices (ComfyUI and FFmpeg).
