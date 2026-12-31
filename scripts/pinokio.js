const path = require("path");

const STUDIO_URL = "http://127.0.0.1:8420";
const REPO_REL_PATH = path.basename(__dirname) === "scripts" ? ".." : ".";

function getPlatform(kernel) {
  if (kernel && typeof kernel.platform === "string" && kernel.platform.length > 0) {
    return kernel.platform;
  }
  return process.platform;
}

function getInstallCommand(platform) {
  return platform === "win32" ? "scripts\\install.bat" : "bash scripts/install.sh";
}

function hasExistingPath(info, candidates) {
  if (!info || typeof info.exists !== "function") {
    return false;
  }
  for (const candidate of candidates) {
    if (info.exists(candidate)) {
      return true;
    }
  }
  return false;
}

function isScriptRunning(info, target) {
  if (!info || typeof info.running !== "function") {
    return false;
  }
  return Boolean(info.running(target));
}

function readLocalUrl(info, target) {
  if (!info || typeof info.local !== "function") {
    return STUDIO_URL;
  }
  const locals = info.local(target);
  if (locals && typeof locals.url === "string" && locals.url.length > 0) {
    return locals.url;
  }
  return STUDIO_URL;
}

function buildActionSteps(action, platform) {
  switch (action) {
    case "install":
      return [
        {
          method: "shell.run",
          params: {
            path: REPO_REL_PATH,
            message: getInstallCommand(platform)
          }
        }
      ];
    case "start":
      return [
        {
          method: "shell.run",
          params: {
            path: REPO_REL_PATH,
            message: "uv run --project apps/server python scripts/rigslate.py start --no-browser",
            on: [
              {
                event: "/http:\\/\\/127\\.0\\.0\\.1:8420/",
                done: true
              }
            ]
          }
        },
        {
          method: "local.set",
          params: {
            url: STUDIO_URL
          }
        }
      ];
    case "start_mock":
      return [
        {
          method: "shell.run",
          params: {
            path: REPO_REL_PATH,
            message: "uv run --project apps/server python scripts/rigslate.py start --engine mock --no-browser",
            on: [
              {
                event: "/http:\\/\\/127\\.0\\.0\\.1:8420/",
                done: true
              }
            ]
          }
        },
        {
          method: "local.set",
          params: {
            url: STUDIO_URL
          }
        }
      ];
    case "doctor":
      return [
        {
          method: "shell.run",
          params: {
            path: REPO_REL_PATH,
            message: "uv run --project apps/server python scripts/rigslate.py doctor"
          }
        }
      ];
    case "reset":
      return [
        {
          method: "shell.run",
          params: {
            path: REPO_REL_PATH,
            message: "uv run --project apps/server python scripts/rigslate.py reset --force"
          }
        }
      ];
    default:
      return [];
  }
}

module.exports = {
  version: "2.0",
  title: "RigSlate",
  description:
    "Local-first camera-controlled video synthesis workstation using an isolated local ComfyUI inference engine on 127.0.0.1:8420.",
  run: [
    {
      when: "{{input.action === 'install'}}",
      method: "shell.run",
      params: {
        path: REPO_REL_PATH,
        message: "{{platform === 'win32' ? 'scripts\\\\install.bat' : 'bash scripts/install.sh'}}"
      }
    },
    {
      when: "{{input.action === 'start'}}",
      method: "shell.run",
      params: {
        path: REPO_REL_PATH,
        message: "uv run --project apps/server python scripts/rigslate.py start --no-browser",
        on: [
          {
            event: "/http:\\/\\/127\\.0\\.0\\.1:8420/",
            done: true
          }
        ]
      }
    },
    {
      when: "{{input.action === 'start'}}",
      method: "local.set",
      params: {
        url: STUDIO_URL
      }
    },
    {
      when: "{{input.action === 'start_mock'}}",
      method: "shell.run",
      params: {
        path: REPO_REL_PATH,
        message: "uv run --project apps/server python scripts/rigslate.py start --engine mock --no-browser",
        on: [
          {
            event: "/http:\\/\\/127\\.0\\.0\\.1:8420/",
            done: true
          }
        ]
      }
    },
    {
      when: "{{input.action === 'start_mock'}}",
      method: "local.set",
      params: {
        url: STUDIO_URL
      }
    },
    {
      when: "{{input.action === 'doctor'}}",
      method: "shell.run",
      params: {
        path: REPO_REL_PATH,
        message: "uv run --project apps/server python scripts/rigslate.py doctor"
      }
    },
    {
      when: "{{input.action === 'reset'}}",
      method: "shell.run",
      params: {
        path: REPO_REL_PATH,
        message: "uv run --project apps/server python scripts/rigslate.py reset --force"
      }
    }
  ],
  menu: async (kernel, info) => {
    const platform = getPlatform(kernel);
    const installed = hasExistingPath(info, [
      "apps/server/.venv",
      "../apps/server/.venv"
    ]);
    const running = isScriptRunning(info, "pinokio.js");
    const studioUrl = readLocalUrl(info, "pinokio.js");

    const installItem = {
      default: !installed,
      icon: "fa-solid fa-plug",
      text: "Install",
      href: "pinokio.js",
      params: { action: "install" },
      run: buildActionSteps("install", platform)
    };

    const startStudioItem = {
      default: installed && !running,
      icon: "fa-solid fa-power-off",
      text: "Start RigSlate Studio",
      href: "pinokio.js",
      params: { action: "start" },
      run: buildActionSteps("start", platform)
    };

    const openWebUiItem = {
      default: running,
      icon: "fa-solid fa-rocket",
      text: "Open Web UI",
      href: studioUrl,
      popout: true
    };

    const startMockItem = {
      icon: "fa-solid fa-flask",
      text: "Start Zero-GPU Mock Mode",
      href: "pinokio.js",
      params: { action: "start_mock" },
      run: buildActionSteps("start_mock", platform)
    };

    const doctorItem = {
      icon: "fa-solid fa-stethoscope",
      text: "Run Diagnostics (Doctor)",
      href: "pinokio.js",
      params: { action: "doctor" },
      run: buildActionSteps("doctor", platform)
    };

    const resetItem = {
      icon: "fa-solid fa-rotate-left",
      text: "Reset Settings",
      href: "pinokio.js",
      params: { action: "reset" },
      run: buildActionSteps("reset", platform)
    };

    if (!installed) {
      return [
        installItem,
        startStudioItem,
        startMockItem,
        doctorItem,
        resetItem
      ];
    }

    if (running) {
      return [
        openWebUiItem,
        startStudioItem,
        startMockItem,
        doctorItem,
        resetItem,
        installItem
      ];
    }

    return [
      startStudioItem,
      openWebUiItem,
      startMockItem,
      doctorItem,
      resetItem,
      installItem
    ];
  }
};
