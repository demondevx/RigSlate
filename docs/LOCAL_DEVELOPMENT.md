<p>
  <a href="../README.md"><img src="assets/btn-back-readme.svg" alt="Back to README" height="32" /></a>&nbsp;
  <a href="HARDWARE_TUNING.md"><img src="assets/btn-hardware-tiers.svg" alt="Hardware Tiers" height="32" /></a>&nbsp;
  <a href="CUSTOM_LORAS.md"><img src="assets/btn-custom-loras.svg" alt="Custom LoRAs" height="32" /></a>&nbsp;
  <a href="TROUBLESHOOTING.md"><img src="assets/btn-troubleshooting.svg" alt="Troubleshooting" height="32" /></a>
</p>

# Local Development Guide

This guide covers prerequisites, running RigSlate locally in zero-GPU mock mode, executing backend and frontend verification checks, managing the SQLite database with Alembic, and maintaining licensing boundaries during development.

## Prerequisites

Install the following tools before setting up the repository:

- **Python 3.11+** (3.12 is used in CI; required by `apps/server/pyproject.toml`).
- **uv** for Python virtual environment and lockfile management (`apps/server/uv.lock`).
- **Node.js 22+** for the React and Vite frontend toolchain.
- **pnpm** (v10 recommended) for workspace package management (`pnpm-workspace.yaml`).
- **ffmpeg** and **ffprobe** available on `PATH` for media probing, aspect-ratio cropping, H.264 MP4 muxing with `+faststart`, poster thumbnail extraction, and timeline concatenation.

Verify tool availability:

```bash
uv --version
python --version
node --version
pnpm --version
ffmpeg -version
ffprobe -version
```

## Installing Dependencies

From the repository root, install backend runtime and development dependencies into `apps/server/.venv`:

```bash
uv sync --directory apps/server --dev
```

Install frontend workspace dependencies:

```bash
pnpm install
```

## Running the Zero-GPU Mock Harness

Mock mode runs the FastAPI control plane against `MockEngineAdapter`, simulating step progress, preview frames, sample MP4 outputs, and configurable failure paths without a CUDA GPU or a ComfyUI installation.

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

### Local Ports and Proxy Routing

- **Studio UI (dev server):** `http://127.0.0.1:3000` (`strictPort: true` in `apps/web/vite.config.ts`).
- **Control plane API and WebSockets:** `http://127.0.0.1:8420`.
- **Vite dev proxy:** Requests to `/api`, `/media`, and `/ws` on port `3000` are proxied to `127.0.0.1:8420`.
- **Production static bundle:** Running `pnpm --dir apps/web build` outputs static assets to `apps/web/dist`, which FastAPI serves directly on port `8420`.

### Runtime Environment Variables

Server configuration is loaded from environment variables prefixed with `RIGSLATE_` (defined in `apps/server/rigslate_server/config.py`):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `RIGSLATE_ENGINE` | `mock` | Inference adapter mode: `mock` or `comfyui`. |
| `RIGSLATE_HOST` | `127.0.0.1` | Bind address for the FastAPI server. |
| `RIGSLATE_PORT` | `8420` | TCP port for the FastAPI server. |
| `RIGSLATE_ENGINE_URL` | `http://127.0.0.1:8188` | ComfyUI loopback URL when `RIGSLATE_ENGINE=comfyui`. |
| `RIGSLATE_HOME_DIR` | `~/.rigslate` | Root directory for local database, config, logs, projects, and model cache. |
| `RIGSLATE_DB_PATH` | `~/.rigslate/rigslate.db` | Explicit SQLite database file path override. |
| `RIGSLATE_PROJECTS_ROOT` | `~/.rigslate/projects` | Root directory for project media and take sidecars. |
| `RIGSLATE_MODELS_DIR` | `~/.rigslate/models` | Shared directory for local `.safetensors` and `.gguf` weights. |
| `RIGSLATE_MANAGED_ENGINE` | `false` | When `true`, starts and manages a local ComfyUI child process. |
| `RIGSLATE_HARDWARE_TIER_OVERRIDE` | unset | Forces a hardware profile (`tier_low_8g`, `tier_mid_12g`, `tier_std_16g`, `tier_pro_24g`). |
| `RIGSLATE_ALLOW_LAN_HOST` | `false` | Must be `true` to opt in to non-loopback host binding. |
| `RIGSLATE_MOCK_STEP_DELAY_SEC` | `0.05` | Delay in seconds per simulated sampling step in mock mode. |

## Verification Checks

Run all backend and frontend checks before opening a pull request. These match the checks enforced in `.github/workflows/ci.yml`.

### Backend (`apps/server`)

```bash
# Lint (ruff, line length 100)
uv run --directory apps/server ruff check .

# Format verification (use without --check to apply formatting)
uv run --directory apps/server ruff format --check .

# Strict static type checking (mypy --strict)
uv run --directory apps/server mypy --strict rigslate_server

# Unit and mock-engine integration tests (366 tests across tests/unit and tests/integration)
uv run --directory apps/server pytest
```

If you modify workflow templates under `engine/workflows/*.json` or registry manifests under `registry/*.json`, run `uv run --directory apps/server pytest` to validate schema checks and compiler snapshots.

### Frontend (`apps/web`)

```bash
# Strict TypeScript check (tsc --noEmit)
pnpm --dir apps/web typecheck

# ESLint check on apps/web/src
pnpm --dir apps/web lint

# Vitest suite (74 tests across 7 test files)
pnpm --dir apps/web test

# Production bundle build (tsc --noEmit && vite build)
pnpm --dir apps/web build
```

## SQLite Database and Alembic Migrations

### Storage Location and Mode

By default, RigSlate stores its SQLite database at `~/.rigslate/rigslate.db`. Connections run with:

- `PRAGMA journal_mode = WAL;` for concurrent reads during background queue writes.
- `PRAGMA foreign_keys = ON;` to enforce cascade and reference integrity across `projects`, `assets`, `shots`, `takes`, and `installed_models`.

Alongside `rigslate.db`, the server maintains the following directories under `~/.rigslate/` (or `RIGSLATE_HOME_DIR`):

```text
~/.rigslate/
  config.json       Persisted local user settings
  rigslate.db       SQLite database (with rigslate.db-wal and rigslate.db-shm in WAL mode)
  logs/             Server and engine log files
  projects/         Per-project inputs, rendered takes, thumbnails, sidecars, and exports
  models/           Local weight cache (checkpoints, diffusion_models, loras, vae, text_encoders, clip_vision, upscale_models, latent_upscale_models, mmaudio, .downloads)
```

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

- **MIT application code:** All source files in this repository (`apps/web`, `apps/server`, `engine/workflows`, `registry`, and `scripts`) are licensed under the MIT License (`LICENSE`).
- **Out-of-process ComfyUI boundary (GPL-3.0):** ComfyUI is licensed under GPL-3.0. Do not copy, vendor, or statically import ComfyUI source files into this repository. Install ComfyUI in a separate runtime directory (such as `~/.rigslate/engine/ComfyUI` or an isolated container). RigSlate communicates with ComfyUI exclusively over loopback HTTP and WebSocket APIs (`http://127.0.0.1:8188` by default) and shares cached model paths via `--extra-model-paths-config`.
- **Model weight hygiene:** Never commit model binaries or LoRAs to Git. Only `.safetensors` and `.gguf` weights are permitted (pickle-based `.ckpt`, `.pt`, and `.bin` formats are rejected). Every entry added to `registry/models.json` must include its upstream license identifier, source URL, and SHA-256 checksum.
