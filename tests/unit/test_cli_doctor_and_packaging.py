"""Unit tests for the RigSlate CLI, doctor diagnostics, packaging, and release hygiene."""

from __future__ import annotations

import json
import platform
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from rigslate_server import __version__, cli
from rigslate_server.config import AppConfig, PersistedSettings
from rigslate_server.errors import PathSecurityError
from rigslate_server.models.registry import ModelRegistry

EXPECTED_STARTER_PACK_TIERS = frozenset(
    {
        "tier_low_8g",
        "tier_mid_12g",
        "tier_std_16g",
        "tier_pro_24g",
    }
)

REQUIRED_PACKAGING_AND_DOC_FILES: tuple[str, ...] = (
    "scripts/install.sh",
    "scripts/install.bat",
    "scripts/pinokio.js",
    "scripts/rigslate.py",
    "CONTRIBUTING.md",
    "LICENSE",
    "docs/HARDWARE_TUNING.md",
    "docs/CUSTOM_LORAS.md",
    "docs/TROUBLESHOOTING.md",
    "docs/THIRD_PARTY_LICENSES.md",
)

_FENCED_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")


def _clear_rigslate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var_name in (
        "RIGSLATE_HOME",
        "RIGSLATE_HOME_DIR",
        "RIGSLATE_PROJECTS_ROOT",
        "RIGSLATE_MODELS_DIR",
        "RIGSLATE_DB_PATH",
        "RIGSLATE_ENGINE",
        "RIGSLATE_ENGINE_URL",
        "RIGSLATE_HARDWARE_TIER_OVERRIDE",
        "RIGSLATE_MANAGED_ENGINE",
        "RIGSLATE_ALLOW_LAN_HOST",
    ):
        monkeypatch.delenv(var_name, raising=False)


def _assert_home_privacy_redacted(serialized: str, home_dir: Path) -> None:
    home_variants = {
        str(home_dir),
        home_dir.as_posix(),
        str(home_dir.resolve(strict=False)),
        home_dir.resolve(strict=False).as_posix(),
    }
    for raw_home in home_variants:
        assert raw_home not in serialized, f"Raw home path leaked into diagnostics: {raw_home}"
    home_name = home_dir.name
    assert home_name, "Path.home().name must be non-empty for privacy redaction checks"
    assert home_name not in serialized, (
        f"Home directory username '{home_name}' leaked into diagnostics"
    )


def _extract_relative_markdown_links(markdown_text: str) -> list[str]:
    without_fences = _FENCED_CODE_BLOCK_RE.sub("", markdown_text)
    without_inline = _INLINE_CODE_RE.sub("", without_fences)
    links: list[str] = []
    for match in _MARKDOWN_LINK_RE.finditer(without_inline):
        raw_target = match.group(1).strip()
        if raw_target.startswith("<") and raw_target.endswith(">"):
            raw_target = raw_target[1:-1].strip()
        lower_target = raw_target.lower()
        if (
            not raw_target
            or raw_target.startswith("#")
            or lower_target.startswith(("http://", "https://", "mailto:"))
        ):
            continue
        clean_target = raw_target.split("#", 1)[0].split("?", 1)[0].strip()
        if clean_target:
            links.append(clean_target)
    return links


def test_build_doctor_report_and_markdown_redact_home_paths(repo_root: Path) -> None:
    user_home = Path.home()
    # Use a synthetic subdir under Path.home() so redaction exercises the real home prefix
    # without reading host ~/.rigslate/config.json or pytest's tmp_path username segment.
    probe_home = user_home / ".rigslate-doctor-unit-probe"
    config = AppConfig(
        engine="mock",
        home_dir=probe_home,
        projects_root=probe_home / "projects",
        models_dir=probe_home / "models",
        db_path=probe_home / "rigslate.db",
        repo_root=repo_root,
    )

    report = cli.build_doctor_report(config=config, mock_mode=True, check_engine=False)

    assert report["rigslate_version"] == __version__
    assert isinstance(report["os"], dict)
    assert report["os"]["system"] == platform.system()
    assert report["os"]["machine"] == platform.machine()
    assert report["python_version"] == platform.python_version()

    hardware = report["hardware"]
    assert isinstance(hardware, dict)
    assert hardware["detected_tier"] == "tier_mid_12g"
    assert hardware["active_tier"] == "tier_mid_12g"
    assert hardware["vram_total_mb"] == 12288
    assert hardware["vram_free_mb"] == 10240
    assert hardware["ram_total_gb"] > 0
    assert hardware["disk_free_gb"] > 0

    registry = report["registry"]
    assert isinstance(registry, dict)
    assert registry["presets_count"] == 24
    assert registry["models_count"] == 61
    assert "errors" not in registry
    starter_packs = registry["starter_packs"]
    assert isinstance(starter_packs, list)
    assert len(starter_packs) == 4
    assert {pack["tier_id"] for pack in starter_packs} == EXPECTED_STARTER_PACK_TIERS
    for pack in starter_packs:
        assert pack["model_count"] > 0
        assert pack["total_size_gb"] > 0
        assert pack["recommended_free_disk_gb"] > 0

    expected_ui_built = (repo_root / "apps" / "web" / "dist" / "index.html").is_file()
    assert isinstance(report["static_ui_built"], bool)
    assert report["static_ui_built"] is expected_ui_built

    engine_info = report["engine"]
    assert engine_info["mode"] == "mock"
    assert engine_info["probed"] is False
    assert engine_info["connected"] is False

    paths_info = report["paths"]
    for key in ("home_dir", "config_file", "projects_root", "models_dir", "logs_dir", "db_path"):
        assert paths_info[key].startswith("~/"), f"Expected redacted path for {key}: {paths_info}"

    markdown = cli.format_doctor_markdown(report)
    assert "## RigSlate Environment Report" in markdown
    assert "### Hardware" in markdown
    assert "### Inference Engine" in markdown
    assert "### Registry" in markdown
    assert "### Paths (Redacted)" in markdown
    assert f"- **RigSlate Version:** {__version__}" in markdown
    assert "- **Models:** 61" in markdown
    assert "`tier_mid_12g`" in markdown

    serialized_json = json.dumps(report)
    _assert_home_privacy_redacted(serialized_json, user_home)
    _assert_home_privacy_redacted(markdown, user_home)


def test_redact_path_and_text_helpers_strip_home_prefix() -> None:
    synthetic_home = Path.home()
    nested = synthetic_home / "projects" / "reel_one" / "take.mp4"
    assert cli.redact_path(synthetic_home, home_dir=synthetic_home) == "~"
    assert cli.redact_path(nested, home_dir=synthetic_home) == "~/projects/reel_one/take.mp4"

    embedded = f"Failed reading '{nested}' in {synthetic_home}"
    redacted_text = cli.redact_home_in_text(embedded, home_dir=synthetic_home)
    assert str(synthetic_home) not in redacted_text
    assert synthetic_home.name not in redacted_text
    assert "~" in redacted_text


def test_cli_doctor_json_and_markdown_exit_zero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _clear_rigslate_env(monkeypatch)
    user_home = Path.home()
    probe_home = user_home / ".rigslate-doctor-cli-probe"
    monkeypatch.setenv("RIGSLATE_HOME_DIR", str(probe_home))

    exit_code = cli.main(["doctor", "--mock", "--json"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""

    payload = json.loads(captured.out)
    assert isinstance(payload, dict)
    assert payload["rigslate_version"] == __version__
    assert payload["registry"]["models_count"] == 61
    assert len(payload["registry"]["starter_packs"]) == 4
    assert payload["hardware"]["active_tier"] == "tier_mid_12g"
    assert payload["engine"]["mode"] == "mock"
    assert payload["engine"]["probed"] is False
    _assert_home_privacy_redacted(captured.out, user_home)

    md_exit_code = cli.main(["doctor", "--mock"])
    md_captured = capsys.readouterr()
    assert md_exit_code == 0
    assert "## RigSlate Environment Report" in md_captured.out
    _assert_home_privacy_redacted(md_captured.out, user_home)


def test_cli_download_list_and_dry_run_validate_without_network(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    repo_root: Path,
) -> None:
    _clear_rigslate_env(monkeypatch)
    isolated_home = tmp_path / "rigslate_home"
    monkeypatch.setenv("RIGSLATE_HOME_DIR", str(isolated_home))
    monkeypatch.setenv("RIGSLATE_HOME", str(isolated_home))

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("CLI download --list / --dry-run must never touch the network")

    monkeypatch.setattr(httpx.Client, "request", _forbid_network)
    monkeypatch.setattr(httpx.AsyncClient, "request", _forbid_network)

    list_code = cli.main(["download", "--list"])
    list_out = capsys.readouterr()
    assert list_code == 0
    assert list_out.err == ""
    assert "RigSlate Ungated Model Catalog" in list_out.out
    assert "Total Registered Models: 61" in list_out.out
    for tier_id in EXPECTED_STARTER_PACK_TIERS:
        assert tier_id in list_out.out

    dry_code = cli.main(["download", "--tier", "tier_mid_12g", "--dry-run"])
    dry_out = capsys.readouterr()
    assert dry_code == 0
    assert dry_out.err == ""
    assert "RigSlate Model Download Plan (Dry Run)" in dry_out.out
    assert "Target Tier: tier_mid_12g" in dry_out.out
    assert "Policy Verification: OK" in dry_out.out
    assert "requires_auth=false" in dry_out.out
    assert "https://huggingface.co/" in dry_out.out
    assert "No network requests were made" in dry_out.out

    registry = ModelRegistry(repo_root / "registry" / "models.json")
    mid_pack = registry.get_starter_pack("tier_mid_12g")
    plan = cli.build_download_plan(
        registry=registry,
        models_dir=isolated_home / "models",
        tier="tier_mid_12g",
    )
    assert len(plan.items) == len(mid_pack.model_ids) == 7
    assert "wan22_i2v_14b_low_noise_gguf_q5_k_m" in mid_pack.model_ids
    assert "wan_lightx2v_lightning_low_noise_lora" in mid_pack.model_ids
    for item in plan.items:
        assert item.model_id in dry_out.out
        assert item.requires_auth is False
        assert item.download_url.startswith("https://")
        assert Path(item.filename).suffix.lower() in {".safetensors", ".gguf"}
    assert not (isolated_home / "models").exists()


def test_cli_start_refuses_non_loopback_host_without_allow_lan(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _clear_rigslate_env(monkeypatch)

    def _forbid_uvicorn(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("uvicorn.run must not be called when host binding is rejected")

    monkeypatch.setattr(cli.uvicorn, "run", _forbid_uvicorn)

    exit_code = cli.main(["start", "--host", "0.0.0.0"])
    captured = capsys.readouterr()

    assert exit_code != 0
    assert "--allow-lan" in captured.err
    assert "0.0.0.0" in captured.err

    for loopback in ("127.0.0.1", "localhost", "::1"):
        assert cli.is_loopback_host(loopback) is True
        assert cli.validate_bind_host(loopback, allow_lan=False) == loopback

    for non_loopback in ("0.0.0.0", "::", "192.168.1.42"):
        assert cli.is_loopback_host(non_loopback) is False
        with pytest.raises(PathSecurityError):
            cli.validate_bind_host(non_loopback, allow_lan=False)
        assert cli.validate_bind_host(non_loopback, allow_lan=True) == non_loopback


def test_cli_reset_force_restores_defaults_and_preserves_projects_and_models(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _clear_rigslate_env(monkeypatch)
    temp_home = tmp_path / "isolated_rigslate_home"
    projects_file = temp_home / "projects" / "scene_01" / "notes.txt"
    model_file = temp_home / "models" / "loras" / "cam_push.safetensors"
    projects_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    projects_file.write_text("director-cut-metadata", encoding="utf-8")
    model_file.write_bytes(b"mock-safetensors-payload")

    custom_settings = PersistedSettings(
        projects_root=str(temp_home / "custom_projects"),
        models_dir=str(temp_home / "custom_models"),
        engine_url="http://127.0.0.1:9199",
        managed_engine=False,
        hardware_tier_override="tier_pro_24g",
        setup_completed=True,
        allow_lan_engine=True,
    )
    config_file = temp_home / "config.json"
    config_file.write_text(custom_settings.model_dump_json(indent=2) + "\n", encoding="utf-8")

    monkeypatch.setenv("RIGSLATE_HOME", str(temp_home))
    monkeypatch.setenv("RIGSLATE_HOME_DIR", str(temp_home))

    preview_code = cli.main(["reset"])
    preview_out = capsys.readouterr()
    assert preview_code == 0
    assert "Dry-Run Preview" in preview_out.out
    before_force = PersistedSettings.model_validate(
        json.loads(config_file.read_text(encoding="utf-8"))
    )
    assert before_force.engine_url == "http://127.0.0.1:9199"
    assert before_force.setup_completed is True

    reset_code = cli.main(["reset", "--force"])
    reset_out = capsys.readouterr()
    assert reset_code == 0
    assert reset_out.err == ""
    assert "Reset Complete" in reset_out.out

    restored = PersistedSettings.model_validate(json.loads(config_file.read_text(encoding="utf-8")))
    assert restored.projects_root == str(temp_home / "projects")
    assert restored.models_dir == str(temp_home / "models")
    assert restored.engine_url == "http://127.0.0.1:8188"
    assert restored.managed_engine is True
    assert restored.hardware_tier_override is None
    assert restored.setup_completed is False
    assert restored.allow_lan_engine is False

    assert projects_file.is_file()
    assert projects_file.read_text(encoding="utf-8") == "director-cut-metadata"
    assert model_file.is_file()
    assert model_file.read_bytes() == b"mock-safetensors-payload"


def test_docker_compose_security_and_gpu_reservation(repo_root: Path) -> None:
    compose_path = repo_root / "docker" / "docker-compose.yml"
    assert compose_path.is_file()

    compose_data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert isinstance(compose_data, dict)

    services = compose_data.get("services")
    assert isinstance(services, dict)
    assert {"engine", "server", "server-mock"}.issubset(services.keys())

    engine_service = services["engine"]
    assert isinstance(engine_service, dict)
    assert "ports" not in engine_service or not engine_service["ports"], (
        "ComfyUI engine service must remain internal and must not publish host ports"
    )
    exposed = [str(port) for port in engine_service.get("expose", [])]
    assert "8188" in exposed

    devices = (
        engine_service.get("deploy", {})
        .get("resources", {})
        .get("reservations", {})
        .get("devices", [])
    )
    assert isinstance(devices, list) and len(devices) >= 1
    assert any(
        isinstance(dev, dict)
        and dev.get("driver") == "nvidia"
        and "gpu" in (dev.get("capabilities") or [])
        for dev in devices
    ), "Engine service must configure an NVIDIA GPU device reservation"

    server_service = services["server"]
    assert isinstance(server_service, dict)
    server_ports = [str(port) for port in server_service.get("ports", [])]
    assert server_ports == ["127.0.0.1:8420:8420"]

    mock_service = services["server-mock"]
    assert isinstance(mock_service, dict)
    mock_ports = [str(port) for port in mock_service.get("ports", [])]
    assert mock_ports == ["127.0.0.1:8420:8420"]


def test_github_bug_report_template_references_rigslate_doctor(repo_root: Path) -> None:
    template_path = repo_root / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml"
    assert template_path.is_file()

    raw_text = template_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    assert isinstance(parsed, dict)
    assert isinstance(parsed.get("name"), str) and parsed["name"].strip()

    body = parsed.get("body")
    assert isinstance(body, list) and len(body) > 0
    assert "rigslate doctor" in raw_text

    doctor_fields = [
        item
        for item in body
        if isinstance(item, dict)
        and item.get("type") == "textarea"
        and "rigslate doctor" in json.dumps(item)
    ]
    assert len(doctor_fields) >= 1


def test_packaging_scripts_and_release_docs_exist_and_are_non_empty(repo_root: Path) -> None:
    for rel_path in REQUIRED_PACKAGING_AND_DOC_FILES:
        file_path = repo_root / rel_path
        assert file_path.is_file(), f"Required release artifact missing: {rel_path}"
        content = file_path.read_text(encoding="utf-8")
        assert content.strip(), f"Required release artifact is empty: {rel_path}"


def test_readme_relative_markdown_links_resolve_to_existing_files(repo_root: Path) -> None:
    readme_path = repo_root / "README.md"
    assert readme_path.is_file()

    relative_links = _extract_relative_markdown_links(readme_path.read_text(encoding="utf-8"))
    assert len(relative_links) >= 10, "Expected README.md to contain relative documentation links"

    resolved_root = repo_root.resolve()
    for rel_link in relative_links:
        target = (repo_root / rel_link).resolve()
        assert target.is_relative_to(resolved_root), f"README link escapes repo root: {rel_link}"
        assert target.is_file(), f"Broken relative link in README.md: {rel_link}"


def test_models_registry_is_fully_ungated_and_listed_in_third_party_licenses(
    repo_root: Path,
) -> None:
    models_data = json.loads((repo_root / "registry" / "models.json").read_text(encoding="utf-8"))
    models = models_data["models"]
    assert isinstance(models, list)
    assert len(models) == 61
    models_by_id = {entry["model_id"]: entry for entry in models}
    assert {
        "wan_lightx2v_lightning_low_noise_lora",
        "ltx23_spatial_upscaler_x2",
        "realvisxl_v5_fp16",
        "seedvr2_3b_fp8",
        "seedvr2_7b_sharp_fp8",
        "seedvr2_ema_vae_fp16",
        "ltx23_camera_controls_lora",
    }.issubset(models_by_id.keys())
    expected_c5_sizes = {
        "seedvr2_3b_fp8": 3392794232,
        "seedvr2_7b_sharp_fp8": 8240979248,
        "seedvr2_ema_vae_fp16": 501324814,
        "ltx23_camera_controls_lora": 337361064,
    }
    sha256_re = re.compile(r"^[0-9a-f]{64}$")
    for model_id, expected_size in expected_c5_sizes.items():
        entry = models_by_id[model_id]
        assert entry["requires_auth"] is False
        assert sha256_re.fullmatch(str(entry["sha256"])) is not None
        assert entry["size_bytes"] == expected_size

    gated_models = [
        entry["model_id"] for entry in models if entry.get("requires_auth") is not False
    ]
    assert gated_models == [], f"All catalog models must be ungated; found gated: {gated_models}"

    licenses_text = (repo_root / "docs" / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    missing_from_licenses = [
        entry["model_id"] for entry in models if f"`{entry['model_id']}`" not in licenses_text
    ]
    assert missing_from_licenses == [], (
        f"Models missing from docs/THIRD_PARTY_LICENSES.md: {missing_from_licenses}"
    )
