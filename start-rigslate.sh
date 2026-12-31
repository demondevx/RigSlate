#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"
SERVER_VENV_DIR="$REPO_ROOT/apps/server/.venv"
WEB_DIST_INDEX="$REPO_ROOT/apps/web/dist/index.html"

FORCE_MOCK=0
FORCE_COMFYUI=0
REMOTE_URL=""
PORT="8420"
NO_BROWSER=0

usage() {
  cat <<'EOF'
RigSlate One-Click Launcher (Linux / macOS)

Usage:
  ./start-rigslate.sh [options]

Options:
  --mock               Start RigSlate in zero-GPU mock mode.
  --comfyui            Start RigSlate with local ComfyUI inference engine.
  --remote-url <url>   Connect to a remote or Colab ComfyUI endpoint URL.
  --port <port>        Local RigSlate port (default: 8420).
  --no-browser         Do not open the RigSlate Studio URL in your browser.
  -h, --help           Show this help text and exit.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mock)
      FORCE_MOCK=1
      shift
      ;;
    --comfyui)
      FORCE_COMFYUI=1
      shift
      ;;
    --remote-url)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "ERROR: --remote-url requires a URL argument." >&2
        exit 1
      fi
      REMOTE_URL="$2"
      shift 2
      ;;
    --remote-url=*)
      REMOTE_URL="${1#--remote-url=}"
      if [[ -z "$REMOTE_URL" ]]; then
        echo "ERROR: --remote-url requires a non-empty URL argument." >&2
        exit 1
      fi
      shift
      ;;
    --port)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "ERROR: --port requires a port number between 1 and 65535." >&2
        exit 1
      fi
      PORT="$2"
      shift 2
      ;;
    --port=*)
      PORT="${1#--port=}"
      if [[ -z "$PORT" ]]; then
        echo "ERROR: --port requires a port number between 1 and 65535." >&2
        exit 1
      fi
      shift
      ;;
    --no-browser)
      NO_BROWSER=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      echo "Run './start-rigslate.sh --help' for usage." >&2
      exit 1
      ;;
  esac
done

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "ERROR: Invalid port '$PORT'. Expected an integer between 1 and 65535." >&2
  exit 1
fi

if [[ "$FORCE_MOCK" -eq 1 && "$FORCE_COMFYUI" -eq 1 ]]; then
  echo "ERROR: --mock and --comfyui cannot be combined." >&2
  exit 1
fi

if [[ "$FORCE_MOCK" -eq 1 && -n "$REMOTE_URL" ]]; then
  echo "ERROR: --mock and --remote-url cannot be combined." >&2
  exit 1
fi

refresh_path() {
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
}

RIGSLATE_HOME="${RIGSLATE_HOME:-$HOME/.rigslate}"
ENGINE_DIR="${RIGSLATE_ENGINE_DIR:-$RIGSLATE_HOME/engine/ComfyUI}"

HAS_NVIDIA=0
GPU_VRAM_MIB=0
HAS_8GB_GPU=0
HAS_COMFYUI_RUNTIME=0
# 8 GB class GPUs report 8151 to 8192 MiB on nvidia-smi; 7680 MiB distinguishes 8 GB+ from 6 GB (6144 MiB) and lower.
MIN_LOCAL_VRAM_MIB=7680

detect_gpu_and_runtime() {
  HAS_NVIDIA=0
  GPU_VRAM_MIB=0
  HAS_8GB_GPU=0
  HAS_COMFYUI_RUNTIME=0

  if command -v nvidia-smi >/dev/null 2>&1; then
    while IFS= read -r vram_line; do
      local vram_clean="${vram_line//$'\r'/}"
      vram_clean="${vram_clean// /}"
      local vram_int="${vram_clean%%.*}"
      if [[ "$vram_int" =~ ^[0-9]+$ ]]; then
        HAS_NVIDIA=1
        if (( vram_int > GPU_VRAM_MIB )); then
          GPU_VRAM_MIB="$vram_int"
        fi
      fi
    done < <(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || true)
  fi

  if (( GPU_VRAM_MIB >= MIN_LOCAL_VRAM_MIB )); then
    HAS_8GB_GPU=1
  fi

  if [[ -f "$ENGINE_DIR/main.py" ]] && { [[ -x "$ENGINE_DIR/.venv/bin/python" ]] || [[ -x "$ENGINE_DIR/venv/bin/python" ]]; }; then
    HAS_COMFYUI_RUNTIME=1
  fi
}

refresh_path
detect_gpu_and_runtime

if [[ ! -d "$SERVER_VENV_DIR" || ! -f "$WEB_DIST_INDEX" ]]; then
  echo "First-time setup detected. Running scripts/install.sh automatically..."
  if [[ "$FORCE_MOCK" -eq 1 || -n "$REMOTE_URL" ]]; then
    bash "$REPO_ROOT/scripts/install.sh" --mock-only -y
  elif [[ "$FORCE_COMFYUI" -eq 1 || "$HAS_8GB_GPU" -eq 1 ]]; then
    bash "$REPO_ROOT/scripts/install.sh" -y
  else
    bash "$REPO_ROOT/scripts/install.sh" --mock-only -y
  fi
  refresh_path
  detect_gpu_and_runtime
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv was not found on PATH. Run 'bash scripts/install.sh' first." >&2
  exit 1
fi

LAUNCH_MODE="mock"
ENGINE_ARGS=(--engine mock)

if [[ -n "$REMOTE_URL" ]]; then
  LAUNCH_MODE="remote"
  ENGINE_ARGS=(--engine comfyui --engine-url "$REMOTE_URL" --allow-lan)
elif [[ "$FORCE_MOCK" -eq 1 ]]; then
  LAUNCH_MODE="mock"
  ENGINE_ARGS=(--engine mock)
elif [[ "$FORCE_COMFYUI" -eq 1 ]]; then
  if [[ "$HAS_COMFYUI_RUNTIME" -eq 1 ]]; then
    LAUNCH_MODE="comfyui_managed"
    ENGINE_ARGS=(--engine comfyui --managed-engine)
  else
    LAUNCH_MODE="comfyui_attach"
    ENGINE_ARGS=(--engine comfyui)
    echo "Note: Local ComfyUI runtime was not found at '$ENGINE_DIR'."
    echo "      Attaching to an external ComfyUI server on http://127.0.0.1:8188."
    echo "      Run 'bash scripts/install.sh' to install a managed local ComfyUI runtime."
  fi
elif [[ "$HAS_8GB_GPU" -eq 1 && "$HAS_COMFYUI_RUNTIME" -eq 1 ]]; then
  LAUNCH_MODE="comfyui_managed"
  ENGINE_ARGS=(--engine comfyui --managed-engine)
else
  LAUNCH_MODE="mock"
  ENGINE_ARGS=(--engine mock)
  if [[ "$HAS_8GB_GPU" -eq 1 ]]; then
    echo "Note: Local ComfyUI runtime was not found at '$ENGINE_DIR'. Starting in Mock Mode."
    echo "      Run 'bash scripts/install.sh' for local GPU rendering, or pass --remote-url <url>."
  elif [[ "$HAS_NVIDIA" -eq 1 ]]; then
    echo "Note: Detected NVIDIA GPU has ${GPU_VRAM_MIB} MiB VRAM (8 GB+ recommended for local rendering)."
    echo "      Starting RigSlate in Mock Mode. Pass --remote-url <url> for Remote/Colab GPU Connect."
  else
    echo "Note: No CUDA-capable NVIDIA GPU detected (8 GB+ VRAM recommended for local rendering)."
    echo "      Starting RigSlate in Mock Mode. Pass --remote-url <url> for Remote/Colab GPU Connect."
  fi
fi

open_browser_url() {
  local target_url="$1"
  if command -v open >/dev/null 2>&1; then
    open "$target_url" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$target_url" >/dev/null 2>&1 || true
  else
    echo "Open RigSlate Studio in your browser: $target_url"
  fi
}

check_health_endpoint() {
  local health_url="$1"
  if command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 "$health_url" >/dev/null 2>&1
    return $?
  fi
  if command -v python3 >/dev/null 2>&1; then
    python3 -c "import sys, urllib.request; r = urllib.request.urlopen(sys.argv[1], timeout=2); sys.exit(0 if r.status == 200 else 1)" "$health_url" >/dev/null 2>&1
    return $?
  fi
  return 1
}

BROWSER_WATCHER_PID=""
cleanup_watcher() {
  if [[ -n "$BROWSER_WATCHER_PID" ]]; then
    kill "$BROWSER_WATCHER_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup_watcher EXIT

if [[ "$NO_BROWSER" -eq 0 ]]; then
  HEALTH_URL="http://127.0.0.1:${PORT}/api/v1/health"
  STUDIO_URL="http://127.0.0.1:${PORT}"
  (
    attempts=0
    while (( attempts < 90 )); do
      if check_health_endpoint "$HEALTH_URL"; then
        open_browser_url "$STUDIO_URL"
        exit 0
      fi
      sleep 0.5
      attempts=$((attempts + 1))
    done
  ) &
  BROWSER_WATCHER_PID=$!
fi

echo ""
echo "Launching RigSlate Studio on http://127.0.0.1:${PORT} (mode: ${LAUNCH_MODE})..."
uv run --directory "$REPO_ROOT/apps/server" python "$REPO_ROOT/scripts/rigslate.py" start \
  --host 127.0.0.1 \
  --port "$PORT" \
  "${ENGINE_ARGS[@]}" \
  --no-browser
