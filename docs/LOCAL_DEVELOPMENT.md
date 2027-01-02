<p>
  <a href="../README.md"><img src="assets/btn-back-readme.svg" alt="Back to README" height="32" /></a>&nbsp;
  <a href="HARDWARE_TUNING.md"><img src="assets/btn-hardware-tiers.svg" alt="Hardware Tiers" height="32" /></a>&nbsp;
  <a href="CUSTOM_LORAS.md"><img src="assets/btn-custom-loras.svg" alt="Custom LoRAs" height="32" /></a>&nbsp;
  <a href="TROUBLESHOOTING.md"><img src="assets/btn-troubleshooting.svg" alt="Troubleshooting" height="32" /></a>
</p>

# Local Development Guide

This guide covers prerequisites, one-click launchers, building the All-in-One Windows Release ZIP (`rigslate-v0.3.0-windows-all-in-one.zip`), running RigSlate locally in zero-GPU mock mode or against a local/LAN ComfyUI runtime, executing backend and frontend verification checks, managing SQLite crash-restart recovery and Alembic migrations, and maintaining licensing boundaries during development.

## Prerequisites

Install the following tools before developing from source:

- **Python 3.11+** (3.12 is used in CI; required by `apps/server/pyproject.toml`).
- **uv** for Python virtual environment and lockfile management (`apps/server/uv.lock`).
- **Node.js 22+** for the React and Vite frontend toolchain (not required for end users running the All-in-One Windows Release ZIP or a prebuilt `apps/web/dist` bundle).
- **pnpm** (v10 recommended) for workspace package management (`pnpm-workspace.yaml`).
- **ffmpeg** and **ffprobe** available on `PATH` for media probing, aspect-ratio cropping, H.264 MP4 muxing with `+faststart`, poster thumbnail extraction, 3-stem `sidechaincompress` mixing, LUT grading, `xfade` transitions, and loudness-normalized timeline exports.

Verify tool availability:

```bash
uv --version
python --version
node --version
pnpm --version
ffmpeg -version
ffprobe -version
```

## One-Click Launchers, Desktop Shortcut, and Release ZIP Builds

RigSlate ships two root launchers that automate setup, environment detection, and single-port browser startup on `http://127.0.0.1:8420`:

- **Windows:** `Start-RigSlate.bat` (auto-installs missing `uv`, Python 3.12, `git`, `ffmpeg`/`ffprobe`, and Node.js/pnpm when building from source via `winget` and the official `uv` installer, refreshing `PATH` automatically; supports `--create-shortcut` to generate a Windows Desktop shortcut).
- **Linux / macOS:** `./start-rigslate.sh` (runs `scripts/install.sh -y` automatically on first launch and prints exact OS package commands when `git` or `ffmpeg` are absent).

Both launchers support safe quoted path handling for directories containing spaces or parentheses:

| Flag | Behavior |
| :--- | :--- |
| `--mock` | Start RigSlate in zero-GPU Preview / Mock mode. |
| `--comfyui` | Start with local ComfyUI (managed if installed at `~/.rigslate/engine/ComfyUI`, otherwise attaches to `http://127.0.0.1:8188`). |
| `--remote-url <url>` | Advanced: connect to an external LAN or remote ComfyUI endpoint (`--engine comfyui --engine-url <url> --allow-lan`, with `managed_engine=false`). |
| `--port <port>` | Bind the local RigSlate server to a custom loopback port (default: `8420`). |
| `--no-browser` | Start the server without auto-opening a browser tab. |
| `--create-shortcut` | Windows (`Start-RigSlate.bat` only): create a Windows Desktop shortcut for RigSlate Studio and exit. |
| `-h`, `--help` | Print usage help and exit. |

### Prebuilt `apps/web/dist` Bundle and All-in-One Windows Release ZIP

When `apps/web/dist/index.html` is already present (as in `rigslate-v0.3.0-windows-all-in-one.zip` or after running `pnpm --dir apps/web build`), `scripts/install.bat`, `scripts/install.sh`, `Start-RigSlate.bat`, and `./start-rigslate.sh` detect the prebuilt frontend and **skip Node.js and pnpm installation and builds completely**. FastAPI serves the static assets directly on port `8420`.

To build the deterministic All-in-One Windows Release ZIP locally from a clean Git checkout:

```bash
# 1. Build the static Studio UI bundle
pnpm --dir apps/web build

# 2. Package rigslate-v0.3.0-windows-all-in-one.zip into dist-release/
python scripts/build_release_bundle.py
```

`scripts/build_release_bundle.py` reads the version from `apps/server/pyproject.toml`, collects tracked files via `git ls-files` plus `apps/web/dist/`, strips any private or runtime artifacts (`.git`, `.env*`, `*.db*`, `*.sqlite*`, `.venv`, `node_modules`), stamps a deterministic archive timestamp, and emits JSON metadata including the archive path and SHA-256 digest.

## Installing Dependencies (From Source)

From the repository root, install backend runtime and development dependencies into `apps/server/.venv`:

```bash
uv sync --directory apps/server --dev
```

Install frontend workspace dependencies (pass `--config.minimum-release-age=0` on pnpm 10 to prevent registry cooldown blocks on newly published packages or lockfile refreshes, matching `scripts/install.*` and `.github/workflows/ci.yml`):

```bash
pnpm install --config.minimum-release-age=0
```

## Running the Zero-GPU Mock Harness

Mock mode runs the FastAPI control plane against `MockEngineAdapter`, simulating step progress, preview frames, sample MP4 outputs, Prompt-to-Film Director runs, SeedVR2 upscaling, Practical-RIFE v4.26 interpolation, FLF2V, Wan 2.2 S2V, ACE-Step 1.5 scores, and configurable failure paths without a CUDA GPU or a ComfyUI installation. Local CPU Kokoro-82M voiceover and FFmpeg cinema finishing run natively in both mock and ComfyUI modes.

Start the backend control plane in terminal 1:

Linux / macOS (POSIX shell):

```bash
RIGSLATE_ENGINE=mock uv run --directory apps/server uvicorn rigslate_server.main:app --host 127.0.0.1 --port 8420
```

Windows (PowerShell):

```powershell
$env:RIGSLATE_ENGINE = "mock"
uv run --directory apps/server uvicorn rigslate_server.main:app --host 127.0.0.1 --port 8420
```

Start the frontend development server in terminal 2:

```bash
pnpm --dir apps/web dev
```

Open `http://127.0.0.1:3000` in a browser.

### Local Ports, Proxy Routing, and Key v0.3.0 Endpoints

- **Studio UI (dev server):** `http://127.0.0.1:3000` (`strictPort: true` in `apps/web/vite.config.ts`).
- **Control plane API and WebSockets:** `http://127.0.0.1:8420`.
- **Vite dev proxy:** Requests to `/api`, `/media`, and `/ws` on port `3000` are proxied to `127.0.0.1:8420`.
- **Production static bundle:** Running `pnpm --dir apps/web build` outputs static assets to `apps/web/dist`, which FastAPI serves directly on port `8420`.
- **Audio and Disk Management APIs added in v0.3.0:**
  - `GET /api/v1/audio/voices` (list 6 Kokoro-82M `.safetensors` voice profiles and local install readiness)
  - `POST /api/v1/projects/{project_id}/voiceover/synthesize` (local CPU Kokoro-82M ONNX narration WAV + per-sentence timings)
  - `POST /api/v1/projects/{project_id}/music/generate` (ACE-Step 1.5 Turbo AIO instrumental score generation)
  - `POST /api/v1/models/cleanup-unused` (Model Disk Manager dry-run preview and safe cleanup of unused weights)

### Runtime Environment Variables

Server configuration is loaded from environment variables prefixed with `RIGSLATE_` (defined in `apps/server/rigslate_server/config.py`):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `RIGSLATE_ENGINE` | `mock` | Inference adapter mode: `mock` or `comfyui`. |
| `RIGSLATE_HOST` | `127.0.0.1` | Bind address for the FastAPI server. |
| `RIGSLATE_PORT` | `8420` | TCP port for the FastAPI server. |
| `RIGSLATE_ENGINE_URL` | `http://127.0.0.1:8188` | ComfyUI loopback (or Advanced Settings remote) URL when `RIGSLATE_ENGINE=comfyui`. |
| `RIGSLATE_HOME_DIR` | `~/.rigslate` | Root directory for local database, config, logs, projects, and model cache. |
| `RIGSLATE_DB_PATH` | `~/.rigslate/rigslate.db` | Explicit SQLite database file path override. |
| `RIGSLATE_PROJECTS_ROOT` | `~/.rigslate/projects` | Root directory for project media and take sidecars. |
| `RIGSLATE_MODELS_DIR` | `~/.rigslate/models` | Shared directory for local `.safetensors`, `.gguf`, and `.onnx` weights. |
| `RIGSLATE_MANAGED_ENGINE` | `false` | When `true`, starts and manages a local ComfyUI child process on loopback. |
| `RIGSLATE_HARDWARE_TIER_OVERRIDE` | unset | Forces a hardware profile (`tier_low_8g`, `tier_mid_12g`, `tier_std_16g`, `tier_pro_24g`). |
| `RIGSLATE_ALLOW_LAN_HOST` | `false` | Must be `true` to opt in to non-loopback FastAPI host binding. |
| `RIGSLATE_ALLOW_LAN_ENGINE` | `false` | Must be `true` (or pass `--remote-url` / `--allow-lan`) to connect to an external LAN or remote ComfyUI URL. |
| `RIGSLATE_MOCK_STEP_DELAY_SEC` | `0.05` | Delay in seconds per simulated sampling step in mock mode. |

## Verification Checks

Run all backend and frontend checks before opening a pull request. These match the checks enforced in `.github/workflows/ci.yml` (which runs on Node 24-ready GitHub Actions runtimes: `actions/checkout@v7`, `actions/setup-node@v7`, `pnpm/action-setup@v6`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`, and `astral-sh/setup-uv@v7`).

### Backend (`apps/server`)

```bash
# Lint (ruff, line length 100) across server, tests, and scripts
uv run --directory apps/server ruff check . ../../tests ../../scripts/rigslate.py ../../scripts/generate_preset_previews.py ../../scripts/build_release_bundle.py

# Format verification (use without --check to apply formatting)
uv run --directory apps/server ruff format --check .

# Strict static type checking (mypy)
uv run --directory apps/server mypy rigslate_server ../../tests/gpu_smoke/gpu_smoke_runner.py

# Unit and mock-engine integration test suite across tests/unit and tests/integration
uv run --directory apps/server pytest
```

If you modify any of the 17 workflow templates under `engine/workflows/*.json` or registry manifests under `registry/*.json`, run `uv run --directory apps/server pytest` to validate schema checks and compiler snapshots.

### Frontend (`apps/web`)

```bash
# Strict TypeScript check (tsc --noEmit)
pnpm --dir apps/web typecheck

# ESLint check on apps/web/src
pnpm --dir apps/web lint

# Vitest component, store, and API test suite
pnpm --dir apps/web test

# Production bundle build (tsc --noEmit && vite build)
pnpm --dir apps/web build
```

### Installer and Launcher Syntax Checks (Linux / macOS)

```bash
bash -n start-rigslate.sh && bash -n scripts/install.sh && bash scripts/install.sh --dry-run
```

## SQLite Database, Crash-Restart Resume, and Alembic Migrations

### Storage Location and Mode

By default, RigSlate stores its SQLite database at `~/.rigslate/rigslate.db`. Connections run with:

- `PRAGMA journal_mode = WAL;` for concurrent reads during background queue writes.
- `PRAGMA foreign_keys = ON;` to enforce cascade and reference integrity across `projects`, `assets`, `shots`, `takes`, `film_jobs`, and `installed_models`.

Alongside `rigslate.db`, the server maintains the following directories under `~/.rigslate/` (or `RIGSLATE_HOME_DIR`):

```text
~/.rigslate/
  config.json       Persisted local user settings
  rigslate.db       SQLite database (with rigslate.db-wal and rigslate.db-shm in WAL mode)
  logs/             Server and engine log files
  projects/         Per-project inputs, rendered takes, audio tracks, thumbnails, sidecars, and exports
  models/           Local weight cache (checkpoints, diffusion_models, loras, vae, text_encoders, clip_vision, upscale_models, latent_upscale_models, mmaudio, frame_interpolation, audio_encoders, tts, .downloads)
```

### SQLite Crash-Restart Resume Behavior

`RenderQueueWorker` reconciles interrupted work automatically during server startup (`_reconcile_and_start_loop` in `apps/server/rigslate_server/queue/worker.py`):

1. **`reconcile_interrupted_takes()`:** Finds any take stuck in `preparing`, `running`, or `postprocessing` after an abrupt process exit, resets it to `queued`, clears `started_at`, stamps `crash_recovered: true` in `resolved_params_json`, and emits `job.state_changed`.
2. **`reconcile_interrupted_film_jobs()`:** Finds any active Prompt-to-Film job interrupted mid-sequence, resets it cleanly to `queued`, and emits `film.recovered`.
3. **Zero-duplication resume:** When the worker resumes a film job, it skips beats that already have a completed take and reuses valid start-frame assets already generated on disk before rendering remaining shots and exporting the final mastered film MP4.

### Alembic Migration Workflow

Schema changes are tracked with Alembic inside `apps/server`. Run Alembic commands via `uv run --directory apps/server alembic`:

```bash
# Inspect the current applied revision and migration history
uv run --directory apps/server alembic current
uv run --directory apps/server alembic history

# Apply all pending migrations to the configured database
uv run --directory apps/server alembic upgrade head

# Generate a new revision after editing schema models
uv run --directory apps/server alembic revision --autogenerate -m "short_change_summary"

# Create an empty revision for manual SQL or batch table migrations
uv run --directory apps/server alembic revision -m "short_change_summary"

# Roll back the most recent migration during local testing
uv run --directory apps/server alembic downgrade -1
```

Notes for SQLite migrations:

- SQLite has limited native `ALTER TABLE` support. Review generated migrations and use Alembic batch operations (`op.batch_alter_table(...)`) when altering column types, nullability, or constraints on existing tables.
- To test migrations against a disposable database without modifying `~/.rigslate/rigslate.db`, set `RIGSLATE_DB_PATH` (or `RIGSLATE_HOME_DIR`) to a temporary path before running `alembic upgrade head`.
- To reset a corrupted or stale local development database, stop the server, delete `~/.rigslate/rigslate.db`, `~/.rigslate/rigslate.db-wal`, and `~/.rigslate/rigslate.db-shm`, then re-run `alembic upgrade head`.

## Licensing Boundary Notes

- **MIT application code:** All source files in this repository (`apps/web`, `apps/server`, `assets/luts`, `engine/workflows`, `registry`, and `scripts`) are licensed under the MIT License (`LICENSE`).
- **Zero GPL Python imports in `apps/server`:** Local Kokoro-82M voiceover uses MIT `onnxruntime` plus bundled Apache-2.0 US/UK IPA lexicons (`hexgrad/misaki`, zero GPL `espeak-ng`). Opening titles, end credits, and burned-in subtitles use Pillow (`PIL`) overlays composited via out-of-process FFmpeg (zero `libfreetype` requirement).
- **Out-of-process ComfyUI boundary (GPL-3.0):** ComfyUI is licensed under GPL-3.0. Do not copy, vendor, or statically import ComfyUI source files into this repository. Install ComfyUI in a separate runtime directory (such as `~/.rigslate/engine/ComfyUI` or an isolated container). RigSlate communicates with ComfyUI exclusively over loopback or opt-in remote HTTP and WebSocket APIs (`http://127.0.0.1:8188` by default) and shares cached model paths via `--extra-model-paths-config`.
- **Model weight hygiene:** Never commit model binaries or LoRAs to Git. Only `.safetensors`, `.gguf`, and `.onnx` weights are permitted (pickle-based `.ckpt`, `.pt`, `.pth`, `.bin`, and `.pkl` formats are rejected). Every entry added to `registry/models.json` must include its upstream license identifier, source URL, and SHA-256 checksum.
