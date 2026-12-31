<p>
  <a href="README.md"><img src="docs/assets/btn-back-readme.svg" alt="Back to README" height="32" /></a>&nbsp;
  <a href="docs/LOCAL_DEVELOPMENT.md"><img src="docs/assets/btn-local-dev.svg" alt="Local Dev Guide" height="32" /></a>&nbsp;
  <a href="docs/HARDWARE_TUNING.md"><img src="docs/assets/btn-hardware-tiers.svg" alt="Hardware Tiers" height="32" /></a>&nbsp;
  <a href="docs/TROUBLESHOOTING.md"><img src="docs/assets/btn-troubleshooting.svg" alt="Troubleshooting" height="32" /></a>
</p>

# Contributing to RigSlate

RigSlate is an MIT-licensed, local-first camera-controlled video synthesis workstation. Contributions that keep the control plane deterministic, the Studio UI responsive, and the licensing and security boundaries intact are welcome.

For detailed environment variables, Alembic migration commands, and runtime directory layouts, see [docs/LOCAL_DEVELOPMENT.md](docs/LOCAL_DEVELOPMENT.md).

## Prerequisites

Install the following tools locally before developing or running checks:

- **Python 3.11+** (CI runs Python 3.12)
- **uv** for Python environment and lockfile management (`apps/server/uv.lock`)
- **Node.js 22+** for the React and Vite frontend toolchain
- **pnpm** (v10 recommended) for workspace dependency management
- **FFmpeg** (`ffmpeg` and `ffprobe` on `PATH`) for media probing, H.264 MP4 muxing, thumbnails, and timeline stitching

Install repository dependencies from the project root:

```bash
uv sync --directory apps/server --dev
pnpm install
```

## Zero-GPU Local Development Workflow

You do not need a CUDA GPU or a local ComfyUI installation to develop and test RigSlate. Setting `RIGSLATE_ENGINE=mock` runs the FastAPI control plane against `MockEngineAdapter`, simulating sampling steps, preview frames, MP4 outputs, and deterministic error paths on loopback `127.0.0.1`.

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

Start the web studio in terminal 2:

```bash
pnpm --dir apps/web dev
```

Open `http://127.0.0.1:3000`. Vite proxies `/api`, `/media`, and `/ws` to `http://127.0.0.1:8420`.

## Quality Gates Before Opening a PR

Run all backend, CLI, installer, and frontend checks locally before opening or updating a pull request. These commands match `.github/workflows/ci.yml`.

### Backend, Tests, and Scripts

```bash
uv run --directory apps/server ruff check . ../../tests ../../scripts/rigslate.py ../../scripts/generate_preset_previews.py
uv run --directory apps/server ruff format --check .
uv run --directory apps/server mypy --strict rigslate_server
uv run --directory apps/server pytest
uv run --directory apps/server python ../../scripts/rigslate.py doctor --mock --json
uv run --directory apps/server python ../../scripts/rigslate.py download --tier tier_mid_12g --dry-run
bash -n scripts/install.sh && bash scripts/install.sh --dry-run
```

### Frontend (`apps/web`)

```bash
pnpm --dir apps/web typecheck
pnpm --dir apps/web lint
pnpm --dir apps/web test
pnpm --dir apps/web build
```

Keep pull requests scoped to a single vertical change. Avoid mixing formatting-only sweeps with behavioral changes, and never ship commented-out code, skipped tests, or placeholder handlers.

## Conventional Commits

Use [Conventional Commits](https://www.conventionalcommits.org/) with a concise imperative subject line of at most 72 characters:

```text
<type>(<scope>): <imperative summary>
```

Common examples:

- `feat(compiler): add Wan 2.2 GGUF workflow template`
- `fix(queue): flush ComfyUI VRAM cache after CUDA OOM`
- `test(models): verify range resume after truncated download`
- `docs(contributing): document zero-GPU mock workflow`
- `ci(server): add CLI doctor and installer dry-run checks`

Supported types include `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `build`, `ci`, and `perf`.

## MIT vs GPL-3.0 Process Isolation

All code in this repository (`apps/web`, `apps/server`, `engine/workflows`, `registry`, `scripts`, `docker`, and `tests`) is licensed under the **MIT License**.

ComfyUI and several community custom node packages are licensed under **GPL-3.0**. Maintain strict out-of-process isolation at all times:

- **NEVER** copy, vendor, or statically import ComfyUI source files or GPL-licensed custom node source code inside `rigslate`.
- Install ComfyUI and pinned custom nodes only in an external runtime directory (such as `~/.rigslate/engine/ComfyUI` or a separate container).
- Communicate with the inference engine strictly over the loopback HTTP and WebSocket API boundary (`http://127.0.0.1:8188` by default) and share cached weights via `--extra-model-paths-config`.
- Do not add GPL-licensed Python or JavaScript dependencies to `apps/server/pyproject.toml` or `apps/web/package.json`.

## Weight and Preset Security Rules

All catalog entries in `registry/models.json`, `registry/presets.json`, and `engine/workflows/*.json` must follow these security and provenance rules:

- **Ungated open weights only:** Every model and camera LoRA in `registry/models.json` must be publicly downloadable without accounts, API tokens, or gated access approvals. Record the exact upstream license identifier and repository URL for each entry.
- **Safe tensor formats only:** Only `.safetensors` and `.gguf` weights are permitted. Pickle-based checkpoint formats (`.ckpt`, `.pt`, `.pth`, `.bin`) are rejected to prevent arbitrary code execution on load.
- **Mandatory SHA-256 verification:** Every downloadable artifact in `registry/models.json` must carry an exact lowercase 64-character SHA-256 digest verified before installation and loading. Never ship unverified downloads or bypass checksum checks.
- **Never commit binary weights:** Do not commit model checkpoints, LoRAs, or large video binaries to Git.
- **Preset and workflow validation:** When adding or updating presets or workflow templates, run `uv run --directory apps/server pytest` to verify manifest schemas, compiler snapshots, and deterministic workflow hashes.

## Reporting Bugs

Use the [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.yml) when opening an issue, and include the redacted output of `rigslate doctor` (or `python scripts/rigslate.py doctor`) along with exact reproduction steps.
