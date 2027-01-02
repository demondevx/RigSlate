@echo off
setlocal enabledelayedexpansion

for %%I in ("%~dp0.") do set "REPO_ROOT=%%~fI"
set "SERVER_VENV_DIR=!REPO_ROOT!\apps\server\.venv"
set "WEB_DIST_INDEX=!REPO_ROOT!\apps\web\dist\index.html"
set "RIGSLATE_ORIG_PATH=!PATH!"

set "FORCE_MOCK=0"
set "FORCE_COMFYUI=0"
set "REMOTE_URL="
set "PORT=8420"
set "NO_BROWSER=0"
set "CREATE_SHORTCUT=0"

:parse_args
if "%~1"=="" goto args_done
set "ARG1=%~1"
set "ARG2=%~2"
if /i "!ARG1!"=="--mock" (
    set "FORCE_MOCK=1"
    shift
    goto parse_args
)
if /i "!ARG1!"=="--comfyui" (
    set "FORCE_COMFYUI=1"
    shift
    goto parse_args
)
if /i "!ARG1!"=="--remote-url" (
    if "!ARG2!"=="" (
        echo ERROR: --remote-url requires a URL argument. 1>&2
        exit /b 1
    )
    set "REMOTE_URL=!ARG2!"
    shift
    shift
    goto parse_args
)
if /i "!ARG1!"=="--port" (
    if "!ARG2!"=="" (
        echo ERROR: --port requires a port number between 1 and 65535. 1>&2
        exit /b 1
    )
    set "PORT=!ARG2!"
    shift
    shift
    goto parse_args
)
if /i "!ARG1!"=="--no-browser" (
    set "NO_BROWSER=1"
    shift
    goto parse_args
)
if /i "!ARG1!"=="--create-shortcut" (
    set "CREATE_SHORTCUT=1"
    shift
    goto parse_args
)
if /i "!ARG1!"=="-h" goto show_help
if /i "!ARG1!"=="--help" goto show_help
if "!ARG1!"=="/?" goto show_help

echo ERROR: Unknown option: !ARG1! 1>&2
echo Run "Start-RigSlate.bat --help" for usage. 1>&2
exit /b 1

:show_help
echo RigSlate One-Click Launcher (Windows)
echo.
echo Usage:
echo   Start-RigSlate.bat [options]
echo.
echo Options:
echo   --mock               Start RigSlate in zero-GPU mock mode.
echo   --comfyui            Start RigSlate with local ComfyUI inference engine.
echo   --remote-url ^<url^>   Advanced: connect to a remote ComfyUI endpoint URL.
echo   --port ^<port^>        Local RigSlate port (default: 8420).
echo   --no-browser         Do not open the RigSlate Studio URL in your browser.
echo   --create-shortcut    Create a Windows Desktop shortcut for RigSlate Studio and exit.
echo   -h, --help           Show this help text and exit.
exit /b 0

:args_done
if "!CREATE_SHORTCUT!"=="1" goto create_shortcut
set "PORT_BAD="
for /f "delims=0123456789" %%X in ("!PORT!") do set "PORT_BAD=1"
if defined PORT_BAD (
    echo ERROR: Invalid port "!PORT!". Expected an integer between 1 and 65535. 1>&2
    exit /b 1
)
if !PORT! LSS 1 (
    echo ERROR: Port must be between 1 and 65535. 1>&2
    exit /b 1
)
if !PORT! GTR 65535 (
    echo ERROR: Port must be between 1 and 65535. 1>&2
    exit /b 1
)

if "!FORCE_MOCK!"=="1" if "!FORCE_COMFYUI!"=="1" (
    echo ERROR: --mock and --comfyui cannot be combined. 1>&2
    exit /b 1
)
if "!FORCE_MOCK!"=="1" if defined REMOTE_URL (
    echo ERROR: --mock and --remote-url cannot be combined. 1>&2
    exit /b 1
)

if not defined RIGSLATE_HOME set "RIGSLATE_HOME=!USERPROFILE!\.rigslate"
if defined RIGSLATE_ENGINE_DIR (
    set "ENGINE_DIR=!RIGSLATE_ENGINE_DIR!"
) else (
    set "ENGINE_DIR=!RIGSLATE_HOME!\engine\ComfyUI"
)

call :refresh_path
call :detect_gpu_and_runtime

set "NEEDS_INSTALL=0"
if not exist "!SERVER_VENV_DIR!" set "NEEDS_INSTALL=1"
if not exist "!WEB_DIST_INDEX!" set "NEEDS_INSTALL=1"

if "!NEEDS_INSTALL!"=="1" (
    echo First-time setup detected. Running scripts\install.bat automatically...
    if "!FORCE_MOCK!"=="1" (
        call "!REPO_ROOT!\scripts\install.bat" --mock-only
    ) else if defined REMOTE_URL (
        call "!REPO_ROOT!\scripts\install.bat" --mock-only
    ) else if "!FORCE_COMFYUI!"=="1" (
        call "!REPO_ROOT!\scripts\install.bat"
    ) else if "!HAS_8GB_GPU!"=="1" (
        call "!REPO_ROOT!\scripts\install.bat"
    ) else (
        call "!REPO_ROOT!\scripts\install.bat" --mock-only
    )
    if errorlevel 1 (
        echo ERROR: RigSlate first-time setup failed. See messages above. 1>&2
        exit /b 1
    )
    call :refresh_path
    call :detect_gpu_and_runtime
)

where uv >nul 2>&1
if errorlevel 1 (
    echo ERROR: uv was not found on PATH. Run scripts\install.bat first. 1>&2
    exit /b 1
)

set "LAUNCH_MODE=mock"
if defined REMOTE_URL (
    set "LAUNCH_MODE=remote"
) else if "!FORCE_MOCK!"=="1" (
    set "LAUNCH_MODE=mock"
) else if "!FORCE_COMFYUI!"=="1" (
    if "!HAS_COMFYUI_RUNTIME!"=="1" (
        set "LAUNCH_MODE=comfyui_managed"
    ) else (
        set "LAUNCH_MODE=comfyui_attach"
        echo Note: Local ComfyUI runtime was not found at "!ENGINE_DIR!".
        echo       Attaching to an external ComfyUI server on http://127.0.0.1:8188.
        echo       Run scripts\install.bat to install a managed local ComfyUI runtime.
    )
) else if "!HAS_8GB_GPU!"=="1" (
    if "!HAS_COMFYUI_RUNTIME!"=="1" (
        set "LAUNCH_MODE=comfyui_managed"
    ) else (
        set "LAUNCH_MODE=mock"
        echo Note: Local ComfyUI runtime was not found at "!ENGINE_DIR!". Starting in Mock Mode.
        echo       Run scripts\install.bat for local GPU rendering, or pass --remote-url ^<url^>.
    )
) else (
    set "LAUNCH_MODE=mock"
    if "!HAS_NVIDIA!"=="1" (
        echo Note: Detected NVIDIA GPU has !GPU_VRAM_MIB! MiB VRAM (8 GB+ recommended for local rendering^).
    ) else (
        echo Note: No CUDA-capable NVIDIA GPU detected (8 GB+ VRAM recommended for local rendering^).
    )
    echo       Starting RigSlate in Mock Mode. Pass --remote-url ^<url^> for an advanced remote ComfyUI endpoint.
)

echo.
echo Launching RigSlate Studio on http://127.0.0.1:!PORT! (mode: !LAUNCH_MODE!)...
if "!NO_BROWSER!"=="0" call :launch_browser_helper

if "!LAUNCH_MODE!"=="remote" (
    uv run --directory "!REPO_ROOT!\apps\server" python "!REPO_ROOT!\scripts\rigslate.py" start --host 127.0.0.1 --port !PORT! --engine comfyui --engine-url "!REMOTE_URL!" --allow-lan --no-browser
) else if "!LAUNCH_MODE!"=="comfyui_managed" (
    uv run --directory "!REPO_ROOT!\apps\server" python "!REPO_ROOT!\scripts\rigslate.py" start --host 127.0.0.1 --port !PORT! --engine comfyui --managed-engine --no-browser
) else if "!LAUNCH_MODE!"=="comfyui_attach" (
    uv run --directory "!REPO_ROOT!\apps\server" python "!REPO_ROOT!\scripts\rigslate.py" start --host 127.0.0.1 --port !PORT! --engine comfyui --no-browser
) else (
    uv run --directory "!REPO_ROOT!\apps\server" python "!REPO_ROOT!\scripts\rigslate.py" start --host 127.0.0.1 --port !PORT! --engine mock --no-browser
)
exit /b !errorlevel!

:detect_gpu_and_runtime
set "HAS_NVIDIA=0"
set "GPU_VRAM_MIB=0"
set "HAS_8GB_GPU=0"
set "HAS_COMFYUI_RUNTIME=0"
rem 8 GB class GPUs report 8151 to 8192 MiB on nvidia-smi; 7680 MiB distinguishes 8 GB+ from 6 GB (6144 MiB) and lower.
set "MIN_LOCAL_VRAM_MIB=7680"

where nvidia-smi >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%V in ('nvidia-smi "--query-gpu=memory.total" "--format=csv,noheader,nounits" 2^>nul') do (
        set "VRAM_RAW=%%V"
        set "VRAM_RAW=!VRAM_RAW: =!"
        for /f "tokens=1 delims=." %%M in ("!VRAM_RAW!") do set "VRAM_INT=%%M"
        set "VRAM_BAD="
        for /f "delims=0123456789" %%X in ("!VRAM_INT!") do set "VRAM_BAD=1"
        if not defined VRAM_BAD if defined VRAM_INT (
            set "HAS_NVIDIA=1"
            if !VRAM_INT! GTR !GPU_VRAM_MIB! set "GPU_VRAM_MIB=!VRAM_INT!"
        )
    )
)
if !GPU_VRAM_MIB! GEQ !MIN_LOCAL_VRAM_MIB! set "HAS_8GB_GPU=1"

if exist "!ENGINE_DIR!\main.py" (
    if exist "!ENGINE_DIR!\.venv\Scripts\python.exe" set "HAS_COMFYUI_RUNTIME=1"
    if exist "!ENGINE_DIR!\venv\Scripts\python.exe" set "HAS_COMFYUI_RUNTIME=1"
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

:launch_browser_helper
set "RIGSLATE_HEALTH_URL=http://127.0.0.1:!PORT!/api/v1/health"
set "RIGSLATE_STUDIO_URL=http://127.0.0.1:!PORT!"
start "" /b powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy ByPass -Command "$health=$env:RIGSLATE_HEALTH_URL; $studio=$env:RIGSLATE_STUDIO_URL; $deadline=(Get-Date).AddSeconds(45); while((Get-Date) -lt $deadline){ try { $r=Invoke-WebRequest -UseBasicParsing -Uri $health -TimeoutSec 2 -ErrorAction Stop; if($r.StatusCode -eq 200){ Start-Process $studio; break } } catch {}; Start-Sleep -Milliseconds 500 }" >nul 2>&1
exit /b 0

:create_shortcut
set "RIGSLATE_SHORTCUT_TARGET=!REPO_ROOT!\Start-RigSlate.bat"
set "RIGSLATE_SHORTCUT_WORKDIR=!REPO_ROOT!"
set "RIGSLATE_SHORTCUT_DESC=RigSlate Local Cinema Studio"
set "RIGSLATE_SHORTCUT_NAME=RigSlate Studio.lnk"
set "PS_EXE=powershell"
where powershell >nul 2>&1
if errorlevel 1 (
    if exist "!SystemRoot!\System32\WindowsPowerShell\v1.0\powershell.exe" (
        set "PS_EXE=!SystemRoot!\System32\WindowsPowerShell\v1.0\powershell.exe"
    )
)
"!PS_EXE!" -NoProfile -ExecutionPolicy ByPass -Command "$ErrorActionPreference='Stop'; $ws=New-Object -ComObject WScript.Shell; $desktop=$ws.SpecialFolders('Desktop'); if([string]::IsNullOrWhiteSpace($desktop)){ $desktop=[Environment]::GetFolderPath('Desktop') }; if([string]::IsNullOrWhiteSpace($desktop)){ $desktop=Join-Path $env:USERPROFILE 'Desktop' }; if(-not (Test-Path -LiteralPath $desktop)){ New-Item -ItemType Directory -Path $desktop -Force | Out-Null }; $lnkPath=Join-Path $desktop $env:RIGSLATE_SHORTCUT_NAME; $sc=$ws.CreateShortcut($lnkPath); $sc.TargetPath=$env:RIGSLATE_SHORTCUT_TARGET; $sc.WorkingDirectory=$env:RIGSLATE_SHORTCUT_WORKDIR; $sc.Description=$env:RIGSLATE_SHORTCUT_DESC; $sc.Save(); Write-Output ('Created Desktop shortcut: ' + $lnkPath)"
if errorlevel 1 (
    echo ERROR: Failed to create Windows Desktop shortcut for RigSlate Studio. 1>&2
    exit /b 1
)
exit /b 0
