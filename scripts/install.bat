@echo off
setlocal enabledelayedexpansion

for %%I in ("%~dp0..") do set "REPO_ROOT=%%~fI"
set "MANIFEST_PATH=!REPO_ROOT!\engine\nodes_manifest.json"
set "WEB_DIST_INDEX=!REPO_ROOT!\apps\web\dist\index.html"

set "DRY_RUN=0"
set "MOCK_ONLY=0"
set "SKIP_WEB_BUILD=0"
set "AUTO_YES=0"
set "ENGINE_DIR_OVERRIDE="
set "MODELS_DIR_OVERRIDE="
set "PRINTED_WINGET_NOTICE=0"
set "RIGSLATE_ORIG_PATH=!PATH!"

:parse_args
if "%~1"=="" goto args_done
set "ARG1=%~1"
set "ARG2=%~2"
if /i "!ARG1!"=="--dry-run" (
    set "DRY_RUN=1"
    shift
    goto parse_args
)
if /i "!ARG1!"=="--mock-only" (
    set "MOCK_ONLY=1"
    shift
    goto parse_args
)
if /i "!ARG1!"=="--skip-web-build" (
    set "SKIP_WEB_BUILD=1"
    shift
    goto parse_args
)
if /i "!ARG1!"=="--models-dir" (
    if "!ARG2!"=="" (
        echo ERROR: --models-dir requires a directory path. 1>&2
        exit /b 1
    )
    set "MODELS_DIR_OVERRIDE=!ARG2!"
    shift
    shift
    goto parse_args
)
if /i "!ARG1!"=="--engine-dir" (
    if "!ARG2!"=="" (
        echo ERROR: --engine-dir requires a directory path. 1>&2
        exit /b 1
    )
    set "ENGINE_DIR_OVERRIDE=!ARG2!"
    shift
    shift
    goto parse_args
)
if /i "!ARG1!"=="-y" (
    set "AUTO_YES=1"
    shift
    goto parse_args
)
if /i "!ARG1!"=="--yes" (
    set "AUTO_YES=1"
    shift
    goto parse_args
)
if /i "!ARG1!"=="-h" goto show_help
if /i "!ARG1!"=="--help" goto show_help
if "!ARG1!"=="/?" goto show_help

echo ERROR: Unknown option: !ARG1! 1>&2
echo Run "scripts\install.bat --help" for usage. 1>&2
exit /b 1

:show_help
echo RigSlate Installer (Windows 10/11)
echo.
echo Usage:
echo   scripts\install.bat [options]
echo.
echo Options:
echo   --dry-run             Validate engine\nodes_manifest.json, check prerequisites,
echo                         print all planned steps, and exit without modifying files.
echo   --mock-only           Install only the server Python environment (uv sync) and
echo                         skip external ComfyUI and CUDA setup for zero-GPU development.
echo   --models-dir ^<path^>   Override the shared model cache directory
echo                         (default: %%RIGSLATE_HOME%%\models).
echo   --engine-dir ^<path^>   Override the isolated ComfyUI runtime directory
echo                         (default: %%USERPROFILE%%\.rigslate\engine\ComfyUI).
echo   --skip-web-build      Skip building apps\web\dist even if prebuilt files are absent.
echo   -y, --yes             Run non-interactively without confirmation prompts.
echo   -h, --help            Show this help text and exit.
echo.
echo Environment:
echo   RIGSLATE_HOME             Base data directory (default: %%USERPROFILE%%\.rigslate)
echo   RIGSLATE_MODELS_DIR       Shared model cache directory (default: %%RIGSLATE_HOME%%\models)
echo   RIGSLATE_TORCH_INDEX_URL  Override PyTorch wheel index URL for the ComfyUI venv
exit /b 0

:args_done
if not defined RIGSLATE_HOME set "RIGSLATE_HOME=!USERPROFILE!\.rigslate"
if defined MODELS_DIR_OVERRIDE (
    set "MODELS_DIR=!MODELS_DIR_OVERRIDE!"
) else if defined RIGSLATE_MODELS_DIR (
    set "MODELS_DIR=!RIGSLATE_MODELS_DIR!"
) else (
    set "MODELS_DIR=!RIGSLATE_HOME!\models"
)
if defined ENGINE_DIR_OVERRIDE (
    set "ENGINE_DIR=!ENGINE_DIR_OVERRIDE!"
) else (
    set "ENGINE_DIR=!RIGSLATE_HOME!\engine\ComfyUI"
)
set "EXTRA_MODEL_PATHS_FILE=!RIGSLATE_HOME!\extra_model_paths.yaml"

set "HAS_WEB_DIST=0"
if exist "!WEB_DIST_INDEX!" set "HAS_WEB_DIST=1"

echo RigSlate Installer (Windows)
echo   Repository Root : !REPO_ROOT!
echo   RigSlate Home   : !RIGSLATE_HOME!
echo   Models Dir      : !MODELS_DIR!
echo   Engine Dir      : !ENGINE_DIR!
if "!DRY_RUN!"=="1" (
    echo   Mode            : dry-run (no files modified, no downloads^)
) else if "!MOCK_ONLY!"=="1" (
    echo   Mode            : mock-only (server venv only, skips ComfyUI/CUDA^)
) else (
    echo   Mode            : full (server venv + isolated ComfyUI engine^)
)
echo.

echo Prerequisite Checks:
set "HAS_WINGET=0"
set "HAS_GIT=0"
set "HAS_UV=0"
set "HAS_FFMPEG=0"
set "HAS_FFPROBE=0"
set "HAS_NVIDIA=0"
set "HAS_NODE=0"
set "HAS_NPM=0"
set "HAS_PNPM=0"
set "GPU_VRAM_MIB=0"
rem 8 GB class GPUs report 8151 to 8192 MiB on nvidia-smi; 7680 MiB distinguishes 8 GB+ from 6 GB (6144 MiB) and lower.
set "MIN_LOCAL_VRAM_MIB=7680"
set "NVIDIA_SUMMARY="

where winget >nul 2>&1
if not errorlevel 1 (
    set "HAS_WINGET=1"
    set "WINGET_VER="
    for /f "delims=" %%V in ('winget --version 2^>nul') do (
        if not defined WINGET_VER set "WINGET_VER=%%V"
    )
    echo   [ok]      winget     : !WINGET_VER!
) else (
    echo   [info]    winget     : not found (manual install fallback will be shown if tools are missing^)
)

where git >nul 2>&1
if not errorlevel 1 (
    set "HAS_GIT=1"
    set "GIT_VER="
    for /f "delims=" %%V in ('git --version 2^>nul') do (
        if not defined GIT_VER set "GIT_VER=%%V"
    )
    echo   [ok]      git        : !GIT_VER!
) else (
    echo   [missing] git        : auto-install via winget (Git.Git^) or https://git-scm.com/download/win
)

where uv >nul 2>&1
if not errorlevel 1 (
    set "HAS_UV=1"
    set "UV_VER="
    for /f "delims=" %%V in ('uv --version 2^>nul') do (
        if not defined UV_VER set "UV_VER=%%V"
    )
    echo   [ok]      uv         : !UV_VER!
) else (
    echo   [missing] uv         : auto-install via https://astral.sh/uv/install.ps1
)

where ffmpeg >nul 2>&1
if not errorlevel 1 (
    set "HAS_FFMPEG=1"
    set "FFMPEG_VER="
    for /f "delims=" %%V in ('ffmpeg -version 2^>nul') do (
        if not defined FFMPEG_VER set "FFMPEG_VER=%%V"
    )
    echo   [ok]      ffmpeg     : !FFMPEG_VER!
) else (
    echo   [missing] ffmpeg     : auto-install via winget (Gyan.FFmpeg^) or https://www.gyan.dev/ffmpeg/builds/
)

where ffprobe >nul 2>&1
if not errorlevel 1 (
    set "HAS_FFPROBE=1"
    set "FFPROBE_VER="
    for /f "delims=" %%V in ('ffprobe -version 2^>nul') do (
        if not defined FFPROBE_VER set "FFPROBE_VER=%%V"
    )
    echo   [ok]      ffprobe    : !FFPROBE_VER!
) else (
    echo   [missing] ffprobe    : auto-install via winget (Gyan.FFmpeg^) or https://www.gyan.dev/ffmpeg/builds/
)

call :detect_nvidia_gpu

if "!HAS_WEB_DIST!"=="1" (
    echo   [info]    node/pnpm  : skipped (prebuilt apps\web\dist\index.html is already present^)
) else if "!SKIP_WEB_BUILD!"=="1" (
    echo   [info]    node/pnpm  : skipped (--skip-web-build^)
) else (
    where node >nul 2>&1
    if not errorlevel 1 (
        set "HAS_NODE=1"
        set "NODE_VER="
        for /f "delims=" %%V in ('node --version 2^>nul') do (
            if not defined NODE_VER set "NODE_VER=%%V"
        )
        echo   [ok]      node       : !NODE_VER!
    ) else (
        echo   [missing] node       : auto-install via winget (OpenJS.NodeJS.LTS^) or https://nodejs.org/
    )
    where npm >nul 2>&1
    if not errorlevel 1 set "HAS_NPM=1"
    where pnpm >nul 2>&1
    if not errorlevel 1 (
        set "HAS_PNPM=1"
        set "PNPM_VER="
        for /f "delims=" %%V in ('call pnpm --version 2^>nul') do (
            if not defined PNPM_VER set "PNPM_VER=%%V"
        )
        echo   [ok]      pnpm       : !PNPM_VER!
    ) else (
        echo   [missing] pnpm       : auto-install via npm install -g pnpm
    )
)
echo.

if "!HAS_NVIDIA!"=="0" (
    echo Advisory: No CUDA-capable NVIDIA GPU was detected.
    echo           Local video rendering recommends 8 GB (8192 MiB^) or more of NVIDIA VRAM.
    echo           You can run RigSlate smoothly in Mock Mode (Start-RigSlate.bat --mock^)
    echo           or connect to a cloud GPU using Remote/Colab GPU Connect (Start-RigSlate.bat --remote-url ^<url^>^).
    echo.
) else if !GPU_VRAM_MIB! LSS !MIN_LOCAL_VRAM_MIB! (
    echo Advisory: Detected NVIDIA GPU has !GPU_VRAM_MIB! MiB VRAM.
    echo           Local video rendering recommends 8 GB (8192 MiB^) or more of NVIDIA VRAM.
    echo           You can run RigSlate smoothly in Mock Mode (Start-RigSlate.bat --mock^)
    echo           or connect to a cloud GPU using Remote/Colab GPU Connect (Start-RigSlate.bat --remote-url ^<url^>^).
    echo.
)

if not exist "!MANIFEST_PATH!" (
    echo ERROR: Missing engine manifest at "!MANIFEST_PATH!" 1>&2
    exit /b 1
)

call :find_python
if not defined PYTHON_EXE (
    if "!DRY_RUN!"=="1" (
        echo ERROR: No local Python interpreter found to validate engine\nodes_manifest.json. 1>&2
        echo Install Python 3.12+ or uv, then re-run --dry-run. 1>&2
        exit /b 1
    )
    call :ensure_uv
    if errorlevel 1 exit /b 1
    call :ensure_python
    if errorlevel 1 exit /b 1
)

set "RIGSLATE_INSTALL_MANIFEST=!MANIFEST_PATH!"
set "RIGSLATE_INSTALL_REPO=!REPO_ROOT!"
set "RIGSLATE_INSTALL_ENGINE=!ENGINE_DIR!"
set "RIGSLATE_INSTALL_MOCK=!MOCK_ONLY!"

"!PYTHON_EXE!" -c "import json, os, pathlib, re, sys; mp=pathlib.Path(os.environ['RIGSLATE_INSTALL_MANIFEST']); rr=pathlib.Path(os.environ['RIGSLATE_INSTALL_REPO']).expanduser().resolve(strict=False); ed=pathlib.Path(os.environ['RIGSLATE_INSTALL_ENGINE']).expanduser().resolve(strict=False); mo=os.environ['RIGSLATE_INSTALL_MOCK']=='1'; sha=re.compile(r'^[0-9a-f]{40}$'); (not mo and (ed==rr or rr in ed.parents)) and sys.exit('ERROR: Engine directory (' + str(ed) + ') must remain outside the RigSlate repository (' + str(rr) + ') to preserve MIT vs GPL-3.0 isolation.'); d=json.loads(mp.read_text(encoding='utf-8')); c=d.get('comfyui'); ns=d.get('custom_nodes'); (not isinstance(c,dict) or not c.get('repo_url') or not sha.match(str(c.get('commit','')))) and sys.exit('ERROR: Invalid comfyui entry in engine/nodes_manifest.json.'); (not isinstance(ns,list) or not ns) and sys.exit('ERROR: custom_nodes must be a non-empty list in engine/nodes_manifest.json.'); sub=lambda n: str(n.get('install_subdir') or ('custom_nodes/' + str(n.get('name','')))).strip(); req=lambda n: str(n.get('requirements_file') or '').strip(); [sys.exit('ERROR: Invalid custom node entry: ' + str(n)) for n in ns if not isinstance(n,dict) or not n.get('id') or not n.get('name') or not n.get('repo_url') or not sha.match(str(n.get('commit',''))) or pathlib.Path(sub(n)).is_absolute() or '..' in pathlib.Path(sub(n)).parts or (req(n) and (pathlib.Path(req(n)).is_absolute() or '..' in pathlib.Path(req(n)).parts))]; print('Validated Engine Manifest (' + str(mp) + '):'); print('  ComfyUI      : ' + str(c['repo_url']) + ' @ ' + str(c['commit']) + ' (Python >= ' + str(c.get('min_python','3.11')) + ', ' + str(c.get('license','GPL-3.0')) + ')'); print('  Custom Nodes : ' + str(len(ns)) + ' pinned entries'); [print('    - ' + str(n['name']) + ' (' + str(n.get('license','unknown')) + '): ' + str(n['repo_url']) + ' @ ' + str(n['commit']) + ' -> ' + sub(n)) for n in ns]"
if errorlevel 1 exit /b 1
echo.

set "COMFY_REPO="
set "COMFY_COMMIT="
set "COMFY_MIN_PYTHON="
set "NODE_COUNT=0"

for /f "usebackq tokens=1-6 delims=|" %%A in (`call "!PYTHON_EXE!" -c "import json, os, pathlib; d=json.loads(pathlib.Path(os.environ['RIGSLATE_INSTALL_MANIFEST']).read_text(encoding='utf-8')); c=d['comfyui']; ed=pathlib.Path(os.environ['RIGSLATE_INSTALL_ENGINE']).expanduser().resolve(strict=False); sep=chr(124); print(sep.join(['COMFYUI', str(ed), str(c['repo_url']).strip(), str(c['commit']).strip(), str(c.get('min_python','3.11')).strip(), ''])); [print(sep.join(['NODE', str(n['name']).strip(), str(n['repo_url']).strip(), str(n['commit']).strip(), str(n.get('install_subdir') or ('custom_nodes/' + str(n['name']))).strip(), str(n.get('requirements_file') or '').strip()])) for n in d['custom_nodes']]"`) do (
    if "%%A"=="COMFYUI" (
        set "ENGINE_DIR=%%B"
        set "COMFY_REPO=%%C"
        set "COMFY_COMMIT=%%D"
        set "COMFY_MIN_PYTHON=%%E"
    ) else if "%%A"=="NODE" (
        set /a NODE_COUNT+=1
        set "NODE_NAME_!NODE_COUNT!=%%B"
        set "NODE_REPO_!NODE_COUNT!=%%C"
        set "NODE_COMMIT_!NODE_COUNT!=%%D"
        set "NODE_SUBDIR_!NODE_COUNT!=%%E"
        set "NODE_REQ_!NODE_COUNT!=%%F"
    )
)

if defined RIGSLATE_TORCH_INDEX_URL (
    set "TORCH_INDEX_URL=!RIGSLATE_TORCH_INDEX_URL!"
    set "TORCH_PLAN_DESC=custom index (!RIGSLATE_TORCH_INDEX_URL!)"
) else if "!HAS_NVIDIA!"=="1" (
    set "TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124"
    set "TORCH_PLAN_DESC=CUDA 12.4 wheel (https://download.pytorch.org/whl/cu124)"
) else (
    set "TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu"
    set "TORCH_PLAN_DESC=CPU wheel (https://download.pytorch.org/whl/cpu; no NVIDIA GPU detected)"
)

if "!DRY_RUN!"=="1" (
    echo Planned Installation Steps:
    set "PLAN_PREREQ=all present"
    if "!MOCK_ONLY!"=="0" if "!HAS_GIT!"=="0" set "PLAN_PREREQ=would install missing tools (git/uv/ffmpeg/node as needed; winget may prompt for admin approval)"
    if "!HAS_UV!"=="0" set "PLAN_PREREQ=would install missing tools (uv/ffmpeg/node as needed; winget may prompt for admin approval)"
    if "!HAS_FFMPEG!"=="0" set "PLAN_PREREQ=would install missing tools (ffmpeg/ffprobe via winget Gyan.FFmpeg; winget may prompt for admin approval)"
    if "!HAS_FFPROBE!"=="0" set "PLAN_PREREQ=would install missing tools (ffmpeg/ffprobe via winget Gyan.FFmpeg; winget may prompt for admin approval)"
    if "!HAS_WEB_DIST!"=="0" if "!SKIP_WEB_BUILD!"=="0" if "!HAS_PNPM!"=="0" set "PLAN_PREREQ=would install missing tools (Node.js LTS via winget + pnpm via npm; winget may prompt for admin approval)"
    echo   0. Prerequisites      : !PLAN_PREREQ!
    echo   1. Server Python venv : uv sync --directory "!REPO_ROOT!\apps\server"
    if "!MOCK_ONLY!"=="1" (
        echo   2. ComfyUI engine     : skipped (--mock-only^)
        echo   3. Custom nodes       : skipped (--mock-only^)
        echo   4. CUDA PyTorch check : skipped (--mock-only^)
        echo   5. extra_model_paths  : skipped (--mock-only^)
    ) else (
        echo   2. ComfyUI checkout   : clone/checkout !COMFY_REPO! @ !COMFY_COMMIT! into !ENGINE_DIR!
        echo   3. ComfyUI venv       : uv venv --python !COMFY_MIN_PYTHON! "!ENGINE_DIR!\.venv"
        echo   4. PyTorch ^& deps     : install !TORCH_PLAN_DESC!, verify torch.cuda.is_available(^), install !ENGINE_DIR!\requirements.txt
        echo   5. Custom nodes (!NODE_COUNT!^)  :
        for /l %%I in (1,1,!NODE_COUNT!) do (
            set "REQ_LABEL=!NODE_REQ_%%I!"
            if not defined REQ_LABEL set "REQ_LABEL=none"
            set "PLAN_SUBDIR=!NODE_SUBDIR_%%I:/=\!"
            echo        - !NODE_NAME_%%I! -^> !ENGINE_DIR!\!PLAN_SUBDIR! @ !NODE_COMMIT_%%I! (req: !REQ_LABEL!^)
        )
        echo   6. extra_model_paths  : write !EXTRA_MODEL_PATHS_FILE! pointing to !MODELS_DIR! via write_extra_model_paths_yaml
    )
    if "!SKIP_WEB_BUILD!"=="1" (
        echo   7. Static frontend    : skipped (--skip-web-build^)
    ) else if "!HAS_WEB_DIST!"=="1" (
        echo   7. Static frontend    : prebuilt bundle already present at apps\web\dist (Node.js and pnpm not required^)
    ) else (
        echo   7. Static frontend    : apps\web\dist missing; would run pnpm install --config.minimum-release-age=0 and pnpm --dir apps\web build
    )
    echo.
    echo Dry-run complete. No files were modified and nothing was downloaded.
    exit /b 0
)

call :ensure_uv
if errorlevel 1 exit /b 1

call :ensure_python
if errorlevel 1 exit /b 1

if "!MOCK_ONLY!"=="0" (
    call :ensure_git
    if errorlevel 1 exit /b 1
)

call :ensure_ffmpeg

echo [1/7] Syncing isolated server Python environment...
uv sync --directory "!REPO_ROOT!\apps\server"
if errorlevel 1 exit /b 1

if "!MOCK_ONLY!"=="0" (
    echo [2/7] Setting up isolated ComfyUI runtime in !ENGINE_DIR!...
    call :sync_git_repo "!COMFY_REPO!" "!ENGINE_DIR!" "!COMFY_COMMIT!" "ComfyUI"
    if errorlevel 1 exit /b 1

    set "COMFY_VENV=!ENGINE_DIR!\.venv"
    set "COMFY_PYTHON=!COMFY_VENV!\Scripts\python.exe"
    if not exist "!COMFY_PYTHON!" (
        echo [3/7] Creating isolated ComfyUI Python environment (!COMFY_MIN_PYTHON!^)...
        uv venv --python "!COMFY_MIN_PYTHON!" "!COMFY_VENV!"
        if errorlevel 1 exit /b 1
    ) else (
        echo [3/7] Reusing existing ComfyUI Python environment at !COMFY_VENV!
    )

    echo [4/7] Installing PyTorch (!TORCH_PLAN_DESC!^) and ComfyUI requirements...
    uv pip install --python "!COMFY_PYTHON!" --index-url "!TORCH_INDEX_URL!" torch torchvision torchaudio
    if errorlevel 1 exit /b 1

    "!COMFY_PYTHON!" -c "import os, torch; cuda_ok=torch.cuda.is_available(); print(f'[torch] PyTorch {torch.__version__} | CUDA build: {torch.version.cuda} | CUDA available: {cuda_ok}'); [print(f'[torch] GPU {i}: {torch.cuda.get_device_properties(i).name} ({torch.cuda.get_device_properties(i).total_memory // (1024 * 1024)} MiB)') for i in range(torch.cuda.device_count())] if cuda_ok else (print('WARNING: nvidia-smi detected a GPU, but torch.cuda.is_available() returned False. Verify NVIDIA driver compatibility or override RIGSLATE_TORCH_INDEX_URL.') if os.environ.get('HAS_NVIDIA')=='1' else None)"
    if errorlevel 1 exit /b 1

    if exist "!ENGINE_DIR!\requirements.txt" (
        uv pip install --python "!COMFY_PYTHON!" -r "!ENGINE_DIR!\requirements.txt"
        if errorlevel 1 exit /b 1
    )

    echo [5/7] Installing !NODE_COUNT! pinned custom nodes...
    for /l %%I in (1,1,!NODE_COUNT!) do (
        set "CUR_SUBDIR=!NODE_SUBDIR_%%I:/=\!"
        set "CUR_NODE_DIR=!ENGINE_DIR!\!CUR_SUBDIR!"
        call :sync_git_repo "!NODE_REPO_%%I!" "!CUR_NODE_DIR!" "!NODE_COMMIT_%%I!" "!NODE_NAME_%%I!"
        if errorlevel 1 exit /b 1
        if defined NODE_REQ_%%I (
            set "CUR_REQ=!CUR_NODE_DIR!\!NODE_REQ_%%I!"
            if exist "!CUR_REQ!" (
                echo [pip] Installing requirements for !NODE_NAME_%%I!...
                uv pip install --python "!COMFY_PYTHON!" -r "!CUR_REQ!"
                if errorlevel 1 exit /b 1
            )
        )
    )

    echo [6/7] Generating !EXTRA_MODEL_PATHS_FILE!...
    set "RIGSLATE_CFG_HOME=!RIGSLATE_HOME!"
    set "RIGSLATE_CFG_MODELS=!MODELS_DIR!"
    set "RIGSLATE_CFG_DEST=!EXTRA_MODEL_PATHS_FILE!"
    uv run --project "!REPO_ROOT!\apps\server" --no-sync python -c "import os; from pathlib import Path; from rigslate_server.config import AppConfig; from rigslate_server.supervisor.comfyui_supervisor import write_extra_model_paths_yaml; h=Path(os.environ['RIGSLATE_CFG_HOME']).expanduser(); m=Path(os.environ['RIGSLATE_CFG_MODELS']).expanduser(); d=Path(os.environ['RIGSLATE_CFG_DEST']).expanduser(); AppConfig(home_dir=h, models_dir=m).ensure_directories(); w=write_extra_model_paths_yaml(m, d); print(f'[config] Wrote {w} -> {m}')"
    if errorlevel 1 exit /b 1
) else (
    echo [2/7-6/7] Skipping external ComfyUI and CUDA setup (--mock-only^).
)

echo [7/7] Checking static Studio web bundle...
if "!SKIP_WEB_BUILD!"=="1" (
    if exist "!WEB_DIST_INDEX!" (
        echo [web] Skipped build (--skip-web-build^); prebuilt apps\web\dist\index.html is present.
    ) else (
        echo [web] Skipped build (--skip-web-build^); apps\web\dist\index.html is not present.
    )
) else if exist "!WEB_DIST_INDEX!" (
    echo [web] Prebuilt static bundle already present at apps\web\dist (Node.js and pnpm not required^).
) else (
    call :ensure_web_toolchain
    if "!HAS_PNPM!"=="1" (
        echo [web] Installing frontend dependencies...
        call pnpm --dir "!REPO_ROOT!" install --config.minimum-release-age=0 --frozen-lockfile
        if errorlevel 1 (
            call pnpm --dir "!REPO_ROOT!" install --config.minimum-release-age=0
            if errorlevel 1 exit /b 1
        )
        echo [web] Building static Studio frontend bundle...
        call pnpm --dir "!REPO_ROOT!\apps\web" build
        if errorlevel 1 exit /b 1
    ) else (
        echo ERROR: apps\web\dist\index.html is missing and pnpm is unavailable. 1>&2
        echo Manual fallback: unpack a prebuilt RigSlate release archive, or install Node.js LTS from https://nodejs.org/, run "npm install -g pnpm", then run: 1>&2
        echo   pnpm install --config.minimum-release-age=0 1>&2
        echo   pnpm --dir apps\web build 1>&2
        exit /b 1
    )
)

echo.
echo RigSlate installation complete.
echo.
if "!MOCK_ONLY!"=="1" (
    echo Start RigSlate in zero-GPU mock mode:
    echo   Start-RigSlate.bat --mock
) else (
    echo Start RigSlate Studio:
    echo   Start-RigSlate.bat
)
echo Run environment diagnostics:
echo   uv run --project apps/server python scripts/rigslate.py doctor
echo Open Studio in your browser:
echo   http://127.0.0.1:8420
exit /b 0

:detect_nvidia_gpu
where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo   [missing] nvidia-smi : no NVIDIA GPU driver detected
    exit /b 0
)
for /f "delims=" %%V in ('nvidia-smi "--query-gpu=name,memory.total,driver_version" "--format=csv,noheader" 2^>nul') do (
    if not defined NVIDIA_SUMMARY set "NVIDIA_SUMMARY=%%V"
)
for /f "delims=" %%V in ('nvidia-smi "--query-gpu=memory.total" "--format=csv,noheader,nounits" 2^>nul') do (
    set "VRAM_RAW=%%V"
    set "VRAM_RAW=!VRAM_RAW: =!"
    for /f "tokens=1 delims=." %%M in ("!VRAM_RAW!") do set "VRAM_INT=%%M"
    set "VRAM_BAD="
    for /f "delims=0123456789" %%X in ("!VRAM_INT!") do set "VRAM_BAD=1"
    if not defined VRAM_BAD if defined VRAM_INT (
        if !VRAM_INT! GTR !GPU_VRAM_MIB! set "GPU_VRAM_MIB=!VRAM_INT!"
    )
)
if defined NVIDIA_SUMMARY (
    set "HAS_NVIDIA=1"
    echo   [ok]      nvidia-smi : !NVIDIA_SUMMARY!
) else (
    echo   [warn]    nvidia-smi : binary found but no NVIDIA GPU reported
)
exit /b 0

:refresh_path
set "REG_SYS_PATH="
set "REG_USR_PATH="
for /f "tokens=2,*" %%A in ('reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" /v Path 2^>nul ^| find /i "Path"') do (
    set "REG_SYS_PATH=%%B"
)
for /f "tokens=2,*" %%A in ('reg query "HKCU\Environment" /v Path 2^>nul ^| find /i "Path"') do (
    set "REG_USR_PATH=%%B"
)
if defined REG_SYS_PATH call set "REG_SYS_PATH=!REG_SYS_PATH!"
if defined REG_USR_PATH call set "REG_USR_PATH=!REG_USR_PATH!"

set "PY_EXTRA_PATHS=!LOCALAPPDATA!\Programs\Python"
if exist "!LOCALAPPDATA!\Programs\Python" (
    for /d %%D in ("!LOCALAPPDATA!\Programs\Python\Python*") do (
        set "PY_EXTRA_PATHS=!PY_EXTRA_PATHS!;%%~fD;%%~fD\Scripts"
    )
)
set "PREPEND_PATH=!USERPROFILE!\.local\bin;!USERPROFILE!\.cargo\bin;!LOCALAPPDATA!\Microsoft\WinGet\Links;!PY_EXTRA_PATHS!;!ProgramFiles!\Git\cmd;!ProgramFiles!\nodejs;!APPDATA!\npm"
set "COMBINED_PATH=!PREPEND_PATH!"
if defined REG_USR_PATH set "COMBINED_PATH=!COMBINED_PATH!;!REG_USR_PATH!"
if defined REG_SYS_PATH set "COMBINED_PATH=!COMBINED_PATH!;!REG_SYS_PATH!"
if defined RIGSLATE_ORIG_PATH (
    if "!COMBINED_PATH:~4000,1!"=="" set "COMBINED_PATH=!COMBINED_PATH!;!RIGSLATE_ORIG_PATH!"
)
set "PATH=!COMBINED_PATH!"
exit /b 0

:ensure_winget_notice
if "!PRINTED_WINGET_NOTICE!"=="0" (
    echo Note: Installing missing prerequisites with winget may prompt Windows for administrator approval.
    set "PRINTED_WINGET_NOTICE=1"
)
exit /b 0

:find_python
set "PYTHON_EXE="
if exist "!REPO_ROOT!\apps\server\.venv\Scripts\python.exe" (
    "!REPO_ROOT!\apps\server\.venv\Scripts\python.exe" -c "import json, pathlib" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=!REPO_ROOT!\apps\server\.venv\Scripts\python.exe"
        exit /b 0
    )
)
where python >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        if not defined PYTHON_EXE (
            "%%P" -c "import json, pathlib" >nul 2>&1
            if not errorlevel 1 set "PYTHON_EXE=%%P"
        )
    )
)
if defined PYTHON_EXE exit /b 0
where uv >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%P in ('uv python find --no-project --no-python-downloads 2^>nul') do (
        if not defined PYTHON_EXE (
            "%%P" -c "import json, pathlib" >nul 2>&1
            if not errorlevel 1 set "PYTHON_EXE=%%P"
        )
    )
)
exit /b 0

:ensure_uv
where uv >nul 2>&1
if not errorlevel 1 (
    set "HAS_UV=1"
    exit /b 0
)

echo [prereq] Installing uv from https://astral.sh/uv/install.ps1 ...
powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
if errorlevel 1 (
    echo ERROR: Failed to install uv automatically. 1>&2
    echo Manual fallback: run "winget install --id astral-sh.uv -e" or visit https://docs.astral.sh/uv/ 1>&2
    exit /b 1
)
call :refresh_path
where uv >nul 2>&1
if errorlevel 1 (
    echo ERROR: uv installed but could not be located on PATH. 1>&2
    echo Manual fallback: add "!USERPROFILE!\.local\bin" to PATH and re-run scripts\install.bat. 1>&2
    exit /b 1
)
set "HAS_UV=1"
exit /b 0

:ensure_python
call :find_python
if defined PYTHON_EXE exit /b 0

echo [prereq] No Python interpreter detected. Installing Python 3.12 via uv...
uv python install 3.12
call :refresh_path
call :find_python
if defined PYTHON_EXE exit /b 0

if "!HAS_WINGET!"=="1" (
    call :ensure_winget_notice
    echo [prereq] Installing Python 3.12 via winget (Python.Python.3.12^)...
    winget install --id Python.Python.3.12 -e --source winget --accept-package-agreements --accept-source-agreements
    call :refresh_path
    call :find_python
    if defined PYTHON_EXE exit /b 0
)

echo ERROR: Unable to locate or install Python 3.12 automatically. 1>&2
echo Manual fallback: install Python 3.12 from https://www.python.org/downloads/windows/ or run: 1>&2
echo   winget install --id Python.Python.3.12 -e 1>&2
exit /b 1

:ensure_git
where git >nul 2>&1
if not errorlevel 1 (
    set "HAS_GIT=1"
    exit /b 0
)

if "!HAS_WINGET!"=="1" (
    call :ensure_winget_notice
    echo [prereq] Installing Git via winget (Git.Git^)...
    winget install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements
    call :refresh_path
    where git >nul 2>&1
    if not errorlevel 1 (
        set "HAS_GIT=1"
        exit /b 0
    )
)

echo ERROR: git is required to install ComfyUI and pinned custom nodes. 1>&2
echo Manual fallback: install Git for Windows from https://git-scm.com/download/win or run: 1>&2
echo   winget install --id Git.Git -e 1>&2
exit /b 1

:ensure_ffmpeg
where ffmpeg >nul 2>&1
if not errorlevel 1 set "HAS_FFMPEG=1"
where ffprobe >nul 2>&1
if not errorlevel 1 set "HAS_FFPROBE=1"
if "!HAS_FFMPEG!"=="1" if "!HAS_FFPROBE!"=="1" exit /b 0

if "!HAS_WINGET!"=="1" (
    call :ensure_winget_notice
    echo [prereq] Installing FFmpeg and FFprobe via winget (Gyan.FFmpeg^)...
    winget install --id Gyan.FFmpeg -e --source winget --accept-package-agreements --accept-source-agreements
    call :refresh_path
    where ffmpeg >nul 2>&1
    if not errorlevel 1 set "HAS_FFMPEG=1"
    where ffprobe >nul 2>&1
    if not errorlevel 1 set "HAS_FFPROBE=1"
    if "!HAS_FFMPEG!"=="1" if "!HAS_FFPROBE!"=="1" exit /b 0
)

echo WARNING: ffmpeg and/or ffprobe were not found on PATH.
echo RigSlate requires ffmpeg and ffprobe for MP4 muxing, poster extraction, and timeline export.
echo Manual fallback: download FFmpeg from https://www.gyan.dev/ffmpeg/builds/ or run:
echo   winget install --id Gyan.FFmpeg -e
echo.
exit /b 0

:ensure_web_toolchain
where pnpm >nul 2>&1
if not errorlevel 1 (
    set "HAS_PNPM=1"
    exit /b 0
)

where node >nul 2>&1
if not errorlevel 1 set "HAS_NODE=1"
where npm >nul 2>&1
if not errorlevel 1 set "HAS_NPM=1"

if "!HAS_NODE!"=="0" (
    if "!HAS_WINGET!"=="1" (
        call :ensure_winget_notice
        echo [prereq] Installing Node.js LTS via winget (OpenJS.NodeJS.LTS^)...
        winget install --id OpenJS.NodeJS.LTS -e --source winget --accept-package-agreements --accept-source-agreements
        call :refresh_path
        where node >nul 2>&1
        if not errorlevel 1 set "HAS_NODE=1"
        where npm >nul 2>&1
        if not errorlevel 1 set "HAS_NPM=1"
    ) else (
        echo WARNING: winget is not available to install Node.js LTS automatically.
        echo Manual fallback: install Node.js LTS from https://nodejs.org/ and run "npm install -g pnpm".
    )
)

if "!HAS_NPM!"=="1" (
    where pnpm >nul 2>&1
    if errorlevel 1 (
        echo [prereq] Installing pnpm globally via npm...
        call npm install -g pnpm
        call :refresh_path
        where pnpm >nul 2>&1
        if not errorlevel 1 set "HAS_PNPM=1"
    ) else (
        set "HAS_PNPM=1"
    )
)
exit /b 0

:sync_git_repo
set "SGR_REPO=%~1"
set "SGR_DIR=%~2"
set "SGR_COMMIT=%~3"
set "SGR_LABEL=%~4"

if exist "!SGR_DIR!\.git" (
    echo [git] Updating !SGR_LABEL! in !SGR_DIR!
    git -C "!SGR_DIR!" remote set-url origin "!SGR_REPO!"
    if errorlevel 1 exit /b 1
    git -C "!SGR_DIR!" fetch --tags origin
    if errorlevel 1 exit /b 1
) else if exist "!SGR_DIR!" (
    echo ERROR: !SGR_DIR! already exists and is not a git repository. 1>&2
    echo Remove it or pass --engine-dir to select a clean external path. 1>&2
    exit /b 1
) else (
    for %%D in ("!SGR_DIR!") do (
        if not exist "%%~dpD" mkdir "%%~dpD"
    )
    echo [git] Cloning !SGR_LABEL! from !SGR_REPO! into !SGR_DIR!
    git clone "!SGR_REPO!" "!SGR_DIR!"
    if errorlevel 1 exit /b 1
)

git -C "!SGR_DIR!" cat-file -e "!SGR_COMMIT!^{commit}" >nul 2>&1
if errorlevel 1 (
    git -C "!SGR_DIR!" fetch origin "!SGR_COMMIT!"
    if errorlevel 1 exit /b 1
)

git -C "!SGR_DIR!" checkout --detach "!SGR_COMMIT!"
if errorlevel 1 exit /b 1

set "SGR_ACTUAL="
for /f "delims=" %%H in ('git -C "!SGR_DIR!" rev-parse HEAD 2^>nul') do set "SGR_ACTUAL=%%H"
if /i not "!SGR_ACTUAL!"=="!SGR_COMMIT!" (
    echo ERROR: Commit verification failed for !SGR_LABEL! (expected !SGR_COMMIT!, got !SGR_ACTUAL!^). 1>&2
    exit /b 1
)
echo [git] Verified !SGR_LABEL! at commit !SGR_ACTUAL!
exit /b 0
