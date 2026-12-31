#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MANIFEST_PATH="$REPO_ROOT/engine/nodes_manifest.json"
WEB_DIST_INDEX="$REPO_ROOT/apps/web/dist/index.html"

DRY_RUN=0
MOCK_ONLY=0
SKIP_WEB_BUILD=0
AUTO_YES=0
ENGINE_DIR_OVERRIDE=""
MODELS_DIR_OVERRIDE=""

usage() {
  cat <<'EOF'
RigSlate Installer (Linux / macOS)

Usage:
  bash scripts/install.sh [options]

Options:
  --dry-run             Validate engine/nodes_manifest.json, check prerequisites,
                        print all planned steps, and exit without modifying files.
  --mock-only           Install only the server Python environment (uv sync) and
                        skip external ComfyUI and CUDA setup for zero-GPU development.
  --models-dir <path>   Override the shared model cache directory
                        (default: ${RIGSLATE_HOME:-$HOME/.rigslate}/models).
  --engine-dir <path>   Override the isolated ComfyUI runtime directory
                        (default: ${RIGSLATE_HOME:-$HOME/.rigslate}/engine/ComfyUI).
  --skip-web-build      Skip building apps/web/dist even if prebuilt files are absent.
  -y, --yes             Confirm automatic uv installation without prompting.
  -h, --help            Show this help text and exit.

Environment:
  RIGSLATE_HOME             Base data directory (default: $HOME/.rigslate)
  RIGSLATE_MODELS_DIR       Shared model cache directory (default: $RIGSLATE_HOME/models)
  RIGSLATE_TORCH_INDEX_URL  Override PyTorch wheel index URL for the ComfyUI venv
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --mock-only)
      MOCK_ONLY=1
      shift
      ;;
    --skip-web-build)
      SKIP_WEB_BUILD=1
      shift
      ;;
    --models-dir)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "ERROR: --models-dir requires a directory path." >&2
        exit 1
      fi
      MODELS_DIR_OVERRIDE="$2"
      shift 2
      ;;
    --models-dir=*)
      MODELS_DIR_OVERRIDE="${1#--models-dir=}"
      if [[ -z "$MODELS_DIR_OVERRIDE" ]]; then
        echo "ERROR: --models-dir requires a non-empty directory path." >&2
        exit 1
      fi
      shift
      ;;
    --engine-dir)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "ERROR: --engine-dir requires a directory path." >&2
        exit 1
      fi
      ENGINE_DIR_OVERRIDE="$2"
      shift 2
      ;;
    --engine-dir=*)
      ENGINE_DIR_OVERRIDE="${1#--engine-dir=}"
      if [[ -z "$ENGINE_DIR_OVERRIDE" ]]; then
        echo "ERROR: --engine-dir requires a non-empty directory path." >&2
        exit 1
      fi
      shift
      ;;
    -y|--yes)
      AUTO_YES=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      echo "Run 'bash scripts/install.sh --help' for usage." >&2
      exit 1
      ;;
  esac
done

RIGSLATE_HOME="${RIGSLATE_HOME:-$HOME/.rigslate}"
if [[ -n "$MODELS_DIR_OVERRIDE" ]]; then
  MODELS_DIR="$MODELS_DIR_OVERRIDE"
else
  MODELS_DIR="${RIGSLATE_MODELS_DIR:-$RIGSLATE_HOME/models}"
fi
if [[ -n "$ENGINE_DIR_OVERRIDE" ]]; then
  ENGINE_DIR="$ENGINE_DIR_OVERRIDE"
else
  ENGINE_DIR="$RIGSLATE_HOME/engine/ComfyUI"
fi
EXTRA_MODEL_PATHS_FILE="$RIGSLATE_HOME/extra_model_paths.yaml"

HAS_WEB_DIST=0
if [[ -f "$WEB_DIST_INDEX" ]]; then
  HAS_WEB_DIST=1
fi

OS_NAME="$(uname -s 2>/dev/null || echo Unknown)"
ARCH_NAME="$(uname -m 2>/dev/null || echo Unknown)"

pkg_install_hint() {
  local pkg="$1"
  if [[ "$OS_NAME" == "Darwin" ]]; then
    echo "brew install $pkg"
  elif command -v apt-get >/dev/null 2>&1; then
    echo "sudo apt-get update && sudo apt-get install -y $pkg"
  elif command -v dnf >/dev/null 2>&1; then
    echo "sudo dnf install -y $pkg"
  elif command -v pacman >/dev/null 2>&1; then
    echo "sudo pacman -S --needed $pkg"
  else
    echo "Install '$pkg' using your OS package manager."
  fi
}

find_python_for_manifest() {
  local candidates=(
    "$REPO_ROOT/apps/server/.venv/bin/python"
    "$REPO_ROOT/apps/server/.venv/Scripts/python.exe"
  )
  local cmd_path=""
  if cmd_path="$(command -v python3 2>/dev/null)"; then
    candidates+=("$cmd_path")
  fi
  if cmd_path="$(command -v python 2>/dev/null)"; then
    candidates+=("$cmd_path")
  fi
  if command -v uv >/dev/null 2>&1; then
    local uv_py=""
    uv_py="$(uv python find --no-project --no-python-downloads 2>/dev/null || true)"
    if [[ -n "$uv_py" ]]; then
      candidates+=("$uv_py")
    fi
  fi

  local cand
  for cand in "${candidates[@]}"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      if "$cand" -c "import json, pathlib" >/dev/null 2>&1; then
        printf '%s\n' "$cand"
        return 0
      fi
    fi
  done
  return 1
}

ensure_uv() {
  if command -v uv >/dev/null 2>&1; then
    return 0
  fi

  echo "uv is required to manage isolated RigSlate Python environments."
  echo "Official install command:"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 1
  fi

  local proceed=0
  if [[ "$AUTO_YES" -eq 1 ]]; then
    proceed=1
  elif [[ -t 0 ]]; then
    local reply=""
    read -r -p "Install uv now using https://astral.sh/uv/install.sh? [y/N] " reply
    case "$reply" in
      y|Y|yes|YES)
        proceed=1
        ;;
    esac
  fi

  if [[ "$proceed" -ne 1 ]]; then
    echo "ERROR: uv is not installed. Install uv and re-run this script." >&2
    exit 1
  fi

  if ! command -v curl >/dev/null 2>&1; then
    echo "ERROR: curl is required to download the uv installer." >&2
    echo "Install curl first: $(pkg_install_hint curl)" >&2
    exit 1
  fi

  echo "[uv] Downloading and installing uv from https://astral.sh/uv/install.sh"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

  if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv installation completed but 'uv' was not found on PATH." >&2
    echo "Open a new shell or add \$HOME/.local/bin to PATH, then re-run." >&2
    exit 1
  fi
}

sync_git_repo() {
  local repo_url="$1"
  local target_dir="$2"
  local pinned_commit="$3"
  local label="$4"

  if [[ -d "$target_dir/.git" ]]; then
    echo "[git] Updating $label in $target_dir"
    git -C "$target_dir" remote set-url origin "$repo_url"
    git -C "$target_dir" fetch --tags origin
  elif [[ -e "$target_dir" ]]; then
    echo "ERROR: $target_dir already exists and is not a git repository." >&2
    echo "Remove it or pass --engine-dir to select a clean external path." >&2
    exit 1
  else
    mkdir -p "$(dirname "$target_dir")"
    echo "[git] Cloning $label from $repo_url into $target_dir"
    git clone "$repo_url" "$target_dir"
  fi

  if ! git -C "$target_dir" cat-file -e "${pinned_commit}^{commit}" 2>/dev/null; then
    git -C "$target_dir" fetch origin "$pinned_commit"
  fi

  git -C "$target_dir" checkout --detach "$pinned_commit"
  local actual_commit
  actual_commit="$(git -C "$target_dir" rev-parse HEAD)"
  if [[ "$actual_commit" != "$pinned_commit" ]]; then
    echo "ERROR: Commit verification failed for $label (expected $pinned_commit, got $actual_commit)." >&2
    exit 1
  fi
  echo "[git] Verified $label at commit $actual_commit"
}

echo "RigSlate Installer"
echo "  OS / Arch       : $OS_NAME / $ARCH_NAME"
echo "  Repository Root : $REPO_ROOT"
echo "  RigSlate Home   : $RIGSLATE_HOME"
echo "  Models Dir      : $MODELS_DIR"
echo "  Engine Dir      : $ENGINE_DIR"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  Mode            : dry-run (no files modified, no downloads)"
elif [[ "$MOCK_ONLY" -eq 1 ]]; then
  echo "  Mode            : mock-only (server venv only, skips ComfyUI/CUDA)"
else
  echo "  Mode            : full (server venv + isolated ComfyUI engine)"
fi
echo ""

echo "Prerequisite Checks:"
HAS_GIT=0
HAS_UV=0
HAS_FFMPEG=0
HAS_FFPROBE=0
HAS_NVIDIA=0
HAS_PNPM=0
GPU_VRAM_MIB=0
MIN_LOCAL_VRAM_MIB=7680
NVIDIA_SUMMARY=""

if command -v git >/dev/null 2>&1; then
  HAS_GIT=1
  echo "  [ok]      git        : $(git --version)"
else
  echo "  [missing] git        : install via: $(pkg_install_hint git)"
fi

if command -v uv >/dev/null 2>&1; then
  HAS_UV=1
  echo "  [ok]      uv         : $(uv --version)"
else
  echo "  [missing] uv         : install via: curl -LsSf https://astral.sh/uv/install.sh | sh"
fi

if command -v ffmpeg >/dev/null 2>&1; then
  HAS_FFMPEG=1
  echo "  [ok]      ffmpeg     : $(ffmpeg -version 2>/dev/null | head -n 1)"
else
  echo "  [missing] ffmpeg     : install via: $(pkg_install_hint ffmpeg)"
fi

if command -v ffprobe >/dev/null 2>&1; then
  HAS_FFPROBE=1
  echo "  [ok]      ffprobe    : $(ffprobe -version 2>/dev/null | head -n 1)"
else
  echo "  [missing] ffprobe    : install via: $(pkg_install_hint ffmpeg)"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  NVIDIA_SUMMARY="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  while IFS= read -r vram_line; do
    vram_clean="${vram_line//$'\r'/}"
    vram_clean="${vram_clean// /}"
    vram_int="${vram_clean%%.*}"
    if [[ "$vram_int" =~ ^[0-9]+$ ]] && (( vram_int > GPU_VRAM_MIB )); then
      GPU_VRAM_MIB="$vram_int"
    fi
  done < <(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || true)
  if [[ -n "$NVIDIA_SUMMARY" ]]; then
    HAS_NVIDIA=1
    echo "  [ok]      nvidia-smi : $NVIDIA_SUMMARY"
  else
    echo "  [warn]    nvidia-smi : binary found but no NVIDIA GPU reported"
  fi
else
  if [[ "$OS_NAME" == "Darwin" && "$ARCH_NAME" == "arm64" ]]; then
    echo "  [info]    nvidia-smi : not applicable on Apple Silicon (MPS backend)"
  else
    echo "  [missing] nvidia-smi : no NVIDIA GPU driver detected"
  fi
fi

if [[ "$HAS_WEB_DIST" -eq 1 ]]; then
  echo "  [info]    node/pnpm  : skipped (prebuilt apps/web/dist/index.html is already present)"
elif [[ "$SKIP_WEB_BUILD" -eq 1 ]]; then
  echo "  [info]    node/pnpm  : skipped (--skip-web-build)"
elif command -v pnpm >/dev/null 2>&1; then
  HAS_PNPM=1
  echo "  [ok]      pnpm       : $(pnpm --version) (optional)"
else
  echo "  [info]    pnpm       : not installed (optional when prebuilt apps/web/dist is present)"
fi
echo ""

if [[ "$OS_NAME" != "Darwin" || "$ARCH_NAME" != "arm64" ]]; then
  if [[ "$HAS_NVIDIA" -eq 0 ]]; then
    echo "Advisory: No CUDA-capable NVIDIA GPU was detected."
    echo "          Local video rendering recommends 8 GB (8192 MiB) or more of NVIDIA VRAM."
    echo "          Use Mock Mode (./start-rigslate.sh --mock) or Remote/Colab GPU Connect (./start-rigslate.sh --remote-url <url>)."
    echo ""
  elif (( GPU_VRAM_MIB < MIN_LOCAL_VRAM_MIB )); then
    echo "Advisory: Detected NVIDIA GPU has ${GPU_VRAM_MIB} MiB VRAM."
    echo "          Local video rendering recommends 8 GB (8192 MiB) or more of NVIDIA VRAM."
    echo "          Use Mock Mode (./start-rigslate.sh --mock) or Remote/Colab GPU Connect (./start-rigslate.sh --remote-url <url>)."
    echo ""
  fi
fi

if [[ ! -f "$MANIFEST_PATH" ]]; then
  echo "ERROR: Missing engine manifest at $MANIFEST_PATH" >&2
  exit 1
fi

PYTHON_FOR_MANIFEST=""
if ! PYTHON_FOR_MANIFEST="$(find_python_for_manifest)"; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "ERROR: No local Python interpreter found to validate engine/nodes_manifest.json." >&2
    echo "Install Python 3.11+ or uv, then re-run --dry-run." >&2
    exit 1
  fi
  ensure_uv
  HAS_UV=1
  echo "[server] Bootstrapping server venv with uv to parse manifest..."
  uv sync --directory "$REPO_ROOT/apps/server"
  PYTHON_FOR_MANIFEST="$(find_python_for_manifest)"
fi

# Enforce MIT vs GPL-3.0 isolation and extract pinned commit metadata from engine/nodes_manifest.json.
MANIFEST_ROWS="$("$PYTHON_FOR_MANIFEST" - "$MANIFEST_PATH" "$REPO_ROOT" "$ENGINE_DIR" "$MOCK_ONLY" <<'PY'
import json
from pathlib import Path
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(newline="\n")

manifest_path = Path(sys.argv[1])
repo_root = Path(sys.argv[2]).expanduser().resolve(strict=False)
engine_dir = Path(sys.argv[3]).expanduser().resolve(strict=False)
mock_only = sys.argv[4] == "1"

sha_re = re.compile(r"^[0-9a-f]{40}$")

if not mock_only:
    if engine_dir == repo_root or repo_root in engine_dir.parents:
        sys.stderr.write(
            f"ERROR: Engine directory ({engine_dir}) must remain outside the RigSlate repository "
            f"({repo_root}) to preserve MIT vs GPL-3.0 isolation.\n"
        )
        sys.exit(1)

data = json.loads(manifest_path.read_text(encoding="utf-8"))
if not isinstance(data, dict):
    sys.stderr.write("ERROR: engine/nodes_manifest.json must contain a JSON object.\n")
    sys.exit(1)

comfy = data.get("comfyui")
if not isinstance(comfy, dict):
    sys.stderr.write("ERROR: Missing 'comfyui' section in engine/nodes_manifest.json.\n")
    sys.exit(1)

comfy_repo = str(comfy.get("repo_url", "")).strip()
comfy_commit = str(comfy.get("commit", "")).strip()
comfy_min_py = str(comfy.get("min_python", "3.11")).strip()
comfy_license = str(comfy.get("license", "GPL-3.0")).strip()

if not comfy_repo or not sha_re.match(comfy_commit):
    sys.stderr.write("ERROR: Invalid comfyui.repo_url or pinned 40-char comfyui.commit.\n")
    sys.exit(1)

nodes = data.get("custom_nodes")
if not isinstance(nodes, list) or not nodes:
    sys.stderr.write("ERROR: 'custom_nodes' must be a non-empty list in engine/nodes_manifest.json.\n")
    sys.exit(1)

print(f"ENGINE_DIR\t{engine_dir}")
print(f"COMFYUI\t{comfy_repo}\t{comfy_commit}\t{comfy_min_py}\t{comfy_license}")

for entry in nodes:
    if not isinstance(entry, dict):
        sys.stderr.write("ERROR: Each custom_nodes entry must be a JSON object.\n")
        sys.exit(1)
    node_id = str(entry.get("id", "")).strip()
    name = str(entry.get("name", "")).strip()
    repo_url = str(entry.get("repo_url", "")).strip()
    commit = str(entry.get("commit", "")).strip()
    subdir = str(entry.get("install_subdir") or f"custom_nodes/{name}").strip()
    req_file = str(entry.get("requirements_file") or "").strip()
    node_license = str(entry.get("license", "unknown")).strip()

    if not node_id or not name or not repo_url or not sha_re.match(commit):
        sys.stderr.write(f"ERROR: Invalid custom node entry: {entry}\n")
        sys.exit(1)

    sub_path = Path(subdir)
    if sub_path.is_absolute() or ".." in sub_path.parts:
        sys.stderr.write(f"ERROR: Unsafe install_subdir '{subdir}' for node '{name}'.\n")
        sys.exit(1)

    if req_file:
        req_path = Path(req_file)
        if req_path.is_absolute() or ".." in req_path.parts:
            sys.stderr.write(f"ERROR: Unsafe requirements_file '{req_file}' for node '{name}'.\n")
            sys.exit(1)

    print(f"NODE\t{node_id}\t{name}\t{repo_url}\t{commit}\t{subdir}\t{req_file}\t{node_license}")
PY
)"

MANIFEST_ROWS="${MANIFEST_ROWS//$'\r'/}"

COMFY_REPO=""
COMFY_COMMIT=""
COMFY_MIN_PYTHON=""
COMFY_LICENSE=""
NODE_IDS=()
NODE_NAMES=()
NODE_REPOS=()
NODE_COMMITS=()
NODE_SUBDIRS=()
NODE_REQS=()
NODE_LICENSES=()

while IFS=$'\t' read -r kind col1 col2 col3 col4 col5 col6 col7; do
  case "$kind" in
    ENGINE_DIR)
      ENGINE_DIR="$col1"
      ;;
    COMFYUI)
      COMFY_REPO="$col1"
      COMFY_COMMIT="$col2"
      COMFY_MIN_PYTHON="$col3"
      COMFY_LICENSE="$col4"
      ;;
    NODE)
      NODE_IDS+=("$col1")
      NODE_NAMES+=("$col2")
      NODE_REPOS+=("$col3")
      NODE_COMMITS+=("$col4")
      NODE_SUBDIRS+=("$col5")
      NODE_REQS+=("$col6")
      NODE_LICENSES+=("$col7")
      ;;
  esac
done <<< "$MANIFEST_ROWS"

if [[ -n "${RIGSLATE_TORCH_INDEX_URL:-}" ]]; then
  TORCH_INDEX_URL="$RIGSLATE_TORCH_INDEX_URL"
  TORCH_PLAN_DESC="custom index ($TORCH_INDEX_URL)"
elif [[ "$HAS_NVIDIA" -eq 1 && "$OS_NAME" != "Darwin" ]]; then
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124"
  TORCH_PLAN_DESC="CUDA 12.4 wheel ($TORCH_INDEX_URL)"
elif [[ "$OS_NAME" == "Darwin" ]]; then
  TORCH_INDEX_URL=""
  TORCH_PLAN_DESC="macOS PyTorch wheel (default PyPI / MPS)"
else
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
  TORCH_PLAN_DESC="CPU wheel ($TORCH_INDEX_URL; no NVIDIA GPU detected)"
fi

echo "Validated Engine Manifest ($MANIFEST_PATH):"
echo "  ComfyUI      : $COMFY_REPO @ $COMFY_COMMIT (Python >= $COMFY_MIN_PYTHON, $COMFY_LICENSE)"
echo "  Custom Nodes : ${#NODE_IDS[@]} pinned entries"
for ((i = 0; i < ${#NODE_IDS[@]}; i++)); do
  echo "    - ${NODE_NAMES[$i]} (${NODE_LICENSES[$i]}): ${NODE_REPOS[$i]} @ ${NODE_COMMITS[$i]} -> ${NODE_SUBDIRS[$i]}"
done
echo ""

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Planned Installation Steps:"
  echo "  1. Server Python venv : uv sync --directory \"$REPO_ROOT/apps/server\""
  if [[ "$MOCK_ONLY" -eq 1 ]]; then
    echo "  2. ComfyUI engine     : skipped (--mock-only)"
    echo "  3. Custom nodes       : skipped (--mock-only)"
    echo "  4. CUDA PyTorch check : skipped (--mock-only)"
    echo "  5. extra_model_paths  : skipped (--mock-only)"
  else
    echo "  2. ComfyUI checkout   : clone/checkout $COMFY_REPO @ $COMFY_COMMIT into $ENGINE_DIR"
    echo "  3. ComfyUI venv       : uv venv --python $COMFY_MIN_PYTHON \"$ENGINE_DIR/.venv\""
    echo "  4. PyTorch & deps     : install $TORCH_PLAN_DESC, verify torch.cuda.is_available(), install $ENGINE_DIR/requirements.txt"
    echo "  5. Custom nodes (${#NODE_IDS[@]})  :"
    for ((i = 0; i < ${#NODE_IDS[@]}; i++)); do
      echo "       - ${NODE_NAMES[$i]} -> $ENGINE_DIR/${NODE_SUBDIRS[$i]} @ ${NODE_COMMITS[$i]} (req: ${NODE_REQS[$i]:-none})"
    done
    echo "  6. extra_model_paths  : write $EXTRA_MODEL_PATHS_FILE pointing to $MODELS_DIR via write_extra_model_paths_yaml"
  fi
  if [[ "$SKIP_WEB_BUILD" -eq 1 ]]; then
    echo "  7. Static frontend    : skipped (--skip-web-build)"
  elif [[ "$HAS_WEB_DIST" -eq 1 ]]; then
    echo "  7. Static frontend    : prebuilt bundle already present at apps/web/dist (Node.js and pnpm not required)"
  elif [[ "$HAS_PNPM" -eq 1 ]]; then
    echo "  7. Static frontend    : apps/web/dist missing; would run pnpm install --config.minimum-release-age=0 and pnpm --dir apps/web build"
  else
    echo "  7. Static frontend    : apps/web/dist missing and pnpm not found (install Node.js + pnpm or use a release bundle)"
  fi
  echo ""
  echo "Dry-run complete. No files were modified and nothing was downloaded."
  exit 0
fi

ensure_uv

if [[ "$MOCK_ONLY" -eq 0 && "$HAS_GIT" -eq 0 ]]; then
  echo "ERROR: git is required to install ComfyUI and pinned custom nodes." >&2
  echo "Install git: $(pkg_install_hint git)" >&2
  exit 1
fi

if [[ "$HAS_FFMPEG" -eq 0 || "$HAS_FFPROBE" -eq 0 ]]; then
  echo "WARNING: ffmpeg and/or ffprobe were not found on PATH."
  echo "RigSlate requires ffmpeg and ffprobe for MP4 muxing, poster extraction, and timeline export."
  echo "Install them via: $(pkg_install_hint ffmpeg)"
  echo ""
fi

echo "[1/7] Syncing isolated server Python environment..."
uv sync --directory "$REPO_ROOT/apps/server"

if [[ "$MOCK_ONLY" -eq 0 ]]; then
  echo "[2/7] Setting up isolated ComfyUI runtime in $ENGINE_DIR..."
  sync_git_repo "$COMFY_REPO" "$ENGINE_DIR" "$COMFY_COMMIT" "ComfyUI"

  COMFY_VENV="$ENGINE_DIR/.venv"
  COMFY_PYTHON="$COMFY_VENV/bin/python"
  if [[ ! -x "$COMFY_PYTHON" ]]; then
    echo "[3/7] Creating isolated ComfyUI Python environment ($COMFY_MIN_PYTHON)..."
    uv venv --python "$COMFY_MIN_PYTHON" "$COMFY_VENV"
  else
    echo "[3/7] Reusing existing ComfyUI Python environment at $COMFY_VENV"
  fi

  echo "[4/7] Installing PyTorch ($TORCH_PLAN_DESC) and ComfyUI requirements..."
  if [[ -n "$TORCH_INDEX_URL" ]]; then
    uv pip install --python "$COMFY_PYTHON" --index-url "$TORCH_INDEX_URL" torch torchvision torchaudio
  else
    uv pip install --python "$COMFY_PYTHON" torch torchvision torchaudio
  fi

  "$COMFY_PYTHON" - "$HAS_NVIDIA" "$OS_NAME" <<'PY'
import sys
import torch

has_nvidia = sys.argv[1] == "1"
os_name = sys.argv[2]
cuda_ok = torch.cuda.is_available()
print(
    f"[torch] PyTorch {torch.__version__} | CUDA build: {torch.version.cuda} | "
    f"CUDA available: {cuda_ok}"
)
if cuda_ok:
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        vram_mib = props.total_memory // (1024 * 1024)
        print(f"[torch] GPU {idx}: {props.name} ({vram_mib} MiB)")
elif has_nvidia and os_name != "Darwin":
    print(
        "WARNING: nvidia-smi detected a GPU, but torch.cuda.is_available() returned False. "
        "Verify NVIDIA driver compatibility or override RIGSLATE_TORCH_INDEX_URL."
    )
PY

  if [[ -f "$ENGINE_DIR/requirements.txt" ]]; then
    uv pip install --python "$COMFY_PYTHON" -r "$ENGINE_DIR/requirements.txt"
  fi

  echo "[5/7] Installing ${#NODE_IDS[@]} pinned custom nodes..."
  for ((i = 0; i < ${#NODE_IDS[@]}; i++)); do
    NODE_DIR="$ENGINE_DIR/${NODE_SUBDIRS[$i]}"
    sync_git_repo "${NODE_REPOS[$i]}" "$NODE_DIR" "${NODE_COMMITS[$i]}" "${NODE_NAMES[$i]}"
    if [[ -n "${NODE_REQS[$i]}" && -f "$NODE_DIR/${NODE_REQS[$i]}" ]]; then
      echo "[pip] Installing requirements for ${NODE_NAMES[$i]}..."
      uv pip install --python "$COMFY_PYTHON" -r "$NODE_DIR/${NODE_REQS[$i]}"
    fi
  done

  echo "[6/7] Generating $EXTRA_MODEL_PATHS_FILE..."
  uv run --project "$REPO_ROOT/apps/server" --no-sync python - "$RIGSLATE_HOME" "$MODELS_DIR" "$EXTRA_MODEL_PATHS_FILE" <<'PY'
from pathlib import Path
import sys

from rigslate_server.config import AppConfig
from rigslate_server.supervisor.comfyui_supervisor import write_extra_model_paths_yaml

home_dir = Path(sys.argv[1]).expanduser()
models_dir = Path(sys.argv[2]).expanduser()
dest_path = Path(sys.argv[3]).expanduser()

cfg = AppConfig(home_dir=home_dir, models_dir=models_dir)
cfg.ensure_directories()
written = write_extra_model_paths_yaml(models_dir, dest_path)
print(f"[config] Wrote {written} -> {models_dir}")
PY
else
  echo "[2/7-6/7] Skipping external ComfyUI and CUDA setup (--mock-only)."
fi

echo "[7/7] Checking static Studio web bundle..."
if [[ "$SKIP_WEB_BUILD" -eq 1 ]]; then
  if [[ -f "$WEB_DIST_INDEX" ]]; then
    echo "[web] Skipped build (--skip-web-build); prebuilt apps/web/dist/index.html is present."
  else
    echo "[web] Skipped build (--skip-web-build); apps/web/dist/index.html is not present."
  fi
elif [[ -f "$WEB_DIST_INDEX" ]]; then
  echo "[web] Prebuilt static bundle already present at apps/web/dist (Node.js and pnpm not required)."
elif command -v pnpm >/dev/null 2>&1; then
  pnpm --dir "$REPO_ROOT" install --config.minimum-release-age=0 --frozen-lockfile || \
    pnpm --dir "$REPO_ROOT" install --config.minimum-release-age=0
  pnpm --dir "$REPO_ROOT/apps/web" build
else
  echo "[web] apps/web/dist/index.html not found and pnpm is not installed."
  echo "[web] Either unpack a prebuilt release bundle or install Node.js 20+ and pnpm, then run:"
  echo "        pnpm install --config.minimum-release-age=0 && pnpm --dir apps/web build"
fi

echo ""
echo "RigSlate installation complete."
echo ""
if [[ "$MOCK_ONLY" -eq 1 ]]; then
  echo "Start RigSlate in zero-GPU mock mode:"
  echo "  ./start-rigslate.sh --mock"
else
  echo "Start RigSlate Studio:"
  echo "  ./start-rigslate.sh"
fi
echo "Run environment diagnostics:"
echo "  uv run --project apps/server python scripts/rigslate.py doctor"
echo "Open Studio in your browser:"
echo "  http://127.0.0.1:8420"
