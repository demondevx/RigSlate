"""Unit tests for SQLite WAL database initialization, ownership checks, and security helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
from rigslate_server.db.database import Database
from rigslate_server.db.repositories import Repository
from rigslate_server.errors import (
    ModelIntegrityError,
    PathSecurityError,
    ResourceNotFoundError,
    ResourceOwnershipError,
)
from rigslate_server.security import (
    assert_within_root,
    is_allowed_loopback_origin,
    sanitize_filename,
    validate_download_url,
    validate_engine_url,
    validate_weight_filename,
)

EXPECTED_TABLES = frozenset({"projects", "assets", "shots", "takes", "installed_models"})


async def test_database_initialize_enables_wal_foreign_keys_and_creates_all_tables(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "nested" / "rigslate.db"
    database = Database(db_path)
    await database.initialize()

    assert await database.check_wal_mode() == "wal"

    async with database.read_conn() as conn:
        journal_row = await (await conn.execute("PRAGMA journal_mode;")).fetchone()
        fk_row = await (await conn.execute("PRAGMA foreign_keys;")).fetchone()
        table_rows = await (
            await conn.execute("SELECT name FROM sqlite_master WHERE type = 'table';")
        ).fetchall()

    assert journal_row is not None
    assert str(journal_row[0]).lower() == "wal"
    assert fk_row is not None
    assert int(fk_row[0]) == 1

    table_names = {str(row[0]) for row in table_rows}
    assert EXPECTED_TABLES.issubset(table_names)
    assert "alembic_version" in table_names

    async with database.write_conn() as conn:
        write_fk_row = await (await conn.execute("PRAGMA foreign_keys;")).fetchone()
    assert write_fk_row is not None
    assert int(write_fk_row[0]) == 1

    await database.initialize()
    assert await database.check_wal_mode() == "wal"


async def test_cascading_deletes_remove_child_shots_takes_and_assets(
    db: Database,
    repo: Repository,
    tmp_path: Path,
) -> None:
    project = await repo.create_project(
        project_id="proj_cascade",
        name="Cascade Test",
        slug="cascade-test",
        root_dir=str(tmp_path / "cascade-test"),
    )
    start_asset = await repo.create_asset(
        asset_id="asset_start_1",
        project_id=project["id"],
        kind="start_frame",
        rel_path="inputs/frames/start_1.png",
        sha256="a" * 64,
        width=832,
        height=480,
        file_size_bytes=2048,
    )
    rendered_asset = await repo.create_asset(
        asset_id="asset_take_1",
        project_id=project["id"],
        kind="rendered_take",
        rel_path="takes/take_1.mp4",
        sha256="b" * 64,
        width=832,
        height=480,
        duration_ms=1500,
        fps=16.0,
        file_size_bytes=65536,
    )
    shot_one = await repo.create_shot(
        shot_id="shot_1",
        project_id=project["id"],
        title="Opening Push",
        start_frame_asset_id=start_asset["id"],
        preset_id="dolly_push_in",
    )
    shot_two = await repo.create_shot(
        shot_id="shot_2",
        project_id=project["id"],
        title="Second Angle",
        start_frame_asset_id=start_asset["id"],
        preset_id="orbit_cw_180",
    )
    take_one = await repo.create_take(
        take_id="take_1",
        shot_id=shot_one["id"],
        tier_profile="tier_mid_12g",
        engine_id="mock",
        seed=101,
        workflow_hash="c" * 64,
        resolved_params_json="{}",
        status="completed",
    )
    take_two = await repo.create_take(
        take_id="take_2",
        shot_id=shot_two["id"],
        tier_profile="tier_mid_12g",
        engine_id="mock",
        seed=202,
        workflow_hash="d" * 64,
        resolved_params_json="{}",
        status="queued",
    )
    await repo.update_take(take_one["id"], {"asset_id": rendered_asset["id"]})
    await repo.update_shot(shot_one["id"], {"hero_take_id": take_one["id"]})

    await repo.delete_shot(shot_two["id"])
    with pytest.raises(ResourceNotFoundError):
        await repo.get_shot(shot_two["id"])
    with pytest.raises(ResourceNotFoundError):
        await repo.get_take(take_two["id"])
    assert (await repo.get_asset(start_asset["id"]))["id"] == start_asset["id"]

    async with db.write_conn() as conn:
        await conn.execute("DELETE FROM assets WHERE id = ?;", (start_asset["id"],))
    refreshed_shot = await repo.get_shot(shot_one["id"])
    assert refreshed_shot["start_frame_asset_id"] is None

    await repo.delete_project(project["id"])
    for lookup in (
        repo.get_project(project["id"]),
        repo.get_asset(rendered_asset["id"]),
        repo.get_shot(shot_one["id"]),
        repo.get_take(take_one["id"]),
    ):
        with pytest.raises(ResourceNotFoundError):
            await lookup

    async with db.read_conn() as conn:
        for table in ("projects", "assets", "shots", "takes"):
            row = await (await conn.execute(f"SELECT COUNT(*) FROM {table};")).fetchone()
            assert row is not None
            assert int(row[0]) == 0


async def test_relational_ownership_checks_fail_closed(
    repo: Repository,
    tmp_path: Path,
) -> None:
    proj_a = await repo.create_project(
        project_id="proj_a",
        name="Project A",
        slug="project-a",
        root_dir=str(tmp_path / "project-a"),
    )
    proj_b = await repo.create_project(
        project_id="proj_b",
        name="Project B",
        slug="project-b",
        root_dir=str(tmp_path / "project-b"),
    )
    asset_a = await repo.create_asset(
        asset_id="asset_a",
        project_id=proj_a["id"],
        kind="start_frame",
        rel_path="inputs/frames/a.png",
        sha256="1" * 64,
        file_size_bytes=1024,
    )
    asset_b = await repo.create_asset(
        asset_id="asset_b",
        project_id=proj_b["id"],
        kind="start_frame",
        rel_path="inputs/frames/b.png",
        sha256="2" * 64,
        file_size_bytes=1024,
    )

    with pytest.raises(ResourceOwnershipError) as cross_create_exc:
        await repo.create_shot(
            shot_id="shot_bad_link",
            project_id=proj_b["id"],
            title="Illegal Cross-Project Link",
            start_frame_asset_id=asset_a["id"],
        )
    assert cross_create_exc.value.status_code == 403
    assert cross_create_exc.value.error_code == "OWNERSHIP_MISMATCH"

    shot_a = await repo.create_shot(
        shot_id="shot_a",
        project_id=proj_a["id"],
        title="Shot A",
        start_frame_asset_id=asset_a["id"],
    )
    shot_b = await repo.create_shot(
        shot_id="shot_b",
        project_id=proj_b["id"],
        title="Shot B",
        start_frame_asset_id=asset_b["id"],
    )
    take_a = await repo.create_take(
        take_id="take_a",
        shot_id=shot_a["id"],
        tier_profile="tier_mid_12g",
        engine_id="mock",
        seed=11,
        workflow_hash="e" * 64,
        resolved_params_json="{}",
    )
    take_b = await repo.create_take(
        take_id="take_b",
        shot_id=shot_b["id"],
        tier_profile="tier_mid_12g",
        engine_id="mock",
        seed=22,
        workflow_hash="f" * 64,
        resolved_params_json="{}",
    )

    with pytest.raises(ResourceOwnershipError):
        await repo.update_shot(shot_b["id"], {"start_frame_asset_id": asset_a["id"]})

    with pytest.raises(ResourceOwnershipError):
        await repo.update_shot(shot_b["id"], {"hero_take_id": take_a["id"]})

    with pytest.raises(ResourceOwnershipError):
        await repo.update_take(take_b["id"], {"asset_id": asset_a["id"]})

    with pytest.raises(ResourceOwnershipError):
        await repo.get_asset(asset_a["id"], project_id=proj_b["id"])

    with pytest.raises(ResourceOwnershipError):
        await repo.get_shot(shot_a["id"], project_id=proj_b["id"])

    with pytest.raises(ResourceOwnershipError):
        await repo.get_take(take_a["id"], project_id=proj_b["id"])

    updated_shot_a = await repo.update_shot(shot_a["id"], {"hero_take_id": take_a["id"]})
    assert updated_shot_a["hero_take_id"] == take_a["id"]


async def test_installed_models_upsert_and_delete(repo: Repository) -> None:
    record = {
        "model_id": "wan22_vae_fp16",
        "kind": "vae",
        "filename": "wan2.2_vae.safetensors",
        "local_rel_path": "vae/wan2.2_vae.safetensors",
        "sha256": "a" * 64,
        "size_bytes": 1409400960,
        "license": "Apache-2.0",
        "source_url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
    }
    inserted = await repo.upsert_installed_model(record)
    assert inserted["model_id"] == "wan22_vae_fp16"

    fetched = await repo.get_installed_model("wan22_vae_fp16")
    assert fetched is not None
    assert fetched["filename"] == "wan2.2_vae.safetensors"

    listed = await repo.list_installed_models()
    assert len(listed) == 1

    assert await repo.delete_installed_model("wan22_vae_fp16") is True
    assert await repo.delete_installed_model("wan22_vae_fp16") is False
    assert await repo.get_installed_model("wan22_vae_fp16") is None


def test_assert_within_root_allows_nested_and_blocks_escape(tmp_path: Path) -> None:
    root = tmp_path / "project_root"
    root.mkdir()
    sibling_prefix = tmp_path / "project_root_evil"
    sibling_prefix.mkdir()

    allowed = assert_within_root(root / "inputs" / "frames" / "frame.png", root)
    assert allowed == (root / "inputs" / "frames" / "frame.png").resolve()

    assert assert_within_root(root, root) == root.resolve()

    escaped_candidates = [
        root / ".." / "escape.txt",
        root / "inputs" / ".." / ".." / "secret.txt",
        sibling_prefix / "file.txt",
        tmp_path / "outside.txt",
        Path(f"{root}/bad\x00name.png"),
    ]
    for candidate in escaped_candidates:
        with pytest.raises(PathSecurityError):
            assert_within_root(candidate, root)


def test_sanitize_filename_allows_clean_names_and_blocks_unsafe_inputs() -> None:
    assert sanitize_filename("frame_01.png") == "frame_01.png"
    assert sanitize_filename("my start frame.png") == "my_start_frame.png"
    assert sanitize_filename("take-v1.2.mp4") == "take-v1.2.mp4"

    bad_names = [
        "",
        "   ",
        ".",
        "..",
        ".hidden",
        "trailing.",
        "../secret.png",
        "a..b.png",
        "nested/file.png",
        "nested\\file.png",
        "frame\x00.png",
        "CON.png",
        "NUL.txt",
        "AUX.mp4",
        "COM1.png",
        "LPT1.jpg",
    ]
    for name in bad_names:
        with pytest.raises(PathSecurityError):
            sanitize_filename(name)


def test_validate_weight_filename_enforces_safetensors_gguf_and_onnx_only() -> None:
    assert validate_weight_filename("wan_model.safetensors") == "wan_model.safetensors"
    assert validate_weight_filename("Wan2.2-5B-Q4_K_M.gguf") == "Wan2.2-5B-Q4_K_M.gguf"
    assert validate_weight_filename("kokoro_82m_v1.onnx") == "kokoro_82m_v1.onnx"
    assert validate_weight_filename("  UPPER.SAFETENSORS  ") == "UPPER.SAFETENSORS"
    assert validate_weight_filename("quant.GGUF") == "quant.GGUF"
    assert validate_weight_filename("voice_engine.ONNX") == "voice_engine.ONNX"

    forbidden_extensions = [
        "legacy.ckpt",
        "weights.pt",
        "weights.pth",
        "pytorch_model.bin",
        "unsafe.pkl",
        "unsafe.pickle",
        "no_extension",
    ]
    for filename in forbidden_extensions:
        with pytest.raises(ModelIntegrityError) as exc_info:
            validate_weight_filename(filename)
        assert exc_info.value.error_code == "UNSAFE_WEIGHT_FORMAT"

    bad_paths = [
        "",
        "   ",
        "../model.safetensors",
        "dir/model.safetensors",
        "dir\\model.gguf",
        "model\x00.safetensors",
        "model with space.safetensors",
        ".hidden.safetensors",
    ]
    for filename in bad_paths:
        with pytest.raises(PathSecurityError):
            validate_weight_filename(filename)


def test_validate_download_url_allows_https_huggingface_and_blocks_http_and_private_ips() -> None:
    allowed_urls = [
        "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/m.safetensors",
        "https://hf.co/QuantStack/Wan2.2-TI2V-5B-GGUF/resolve/main/m.gguf",
        "https://cdn-lfs.huggingface.co/repos/abc/def",
        "https://huggingface.co:443/owner/repo/resolve/main/m.safetensors",
    ]
    for url in allowed_urls:
        assert validate_download_url(url) == url

    blocked_urls = [
        "",
        "http://huggingface.co/owner/repo/resolve/main/model.safetensors",
        "ftp://huggingface.co/owner/repo/model.safetensors",
        "https://127.0.0.1/model.safetensors",
        "https://10.0.0.5/model.safetensors",
        "https://172.16.0.10/model.safetensors",
        "https://192.168.1.25/model.safetensors",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/model.safetensors",
        "https://evil.example/model.safetensors",
        "https://huggingface.co:8443/owner/repo/model.safetensors",
        "https://user:pass@huggingface.co/owner/repo/model.safetensors",
    ]
    for url in blocked_urls:
        with pytest.raises(PathSecurityError):
            validate_download_url(url)


def test_validate_engine_url_enforces_loopback_by_default() -> None:
    assert validate_engine_url("http://127.0.0.1:8188") == "http://127.0.0.1:8188"
    assert validate_engine_url("http://localhost:8188/") == "http://localhost:8188"
    assert validate_engine_url("http://[::1]:8188") == "http://[::1]:8188"
    assert validate_engine_url("https://127.0.0.1:8188") == "https://127.0.0.1:8188"

    blocked_default = [
        "",
        "http://192.168.1.50:8188",
        "https://remote.example:8188",
        "ftp://127.0.0.1:8188",
        "http://user:pass@127.0.0.1:8188",
        "http://127.0.0.1:8188?token=abc",
        "http://127.0.0.1:8188#frag",
        "http://127.0.0.1:0",
    ]
    for url in blocked_default:
        with pytest.raises(PathSecurityError):
            validate_engine_url(url)

    assert validate_engine_url("http://192.168.1.50:8188/", allow_lan=True) == (
        "http://192.168.1.50:8188"
    )
    assert validate_engine_url("http://render-node.local:8188", allow_lan=True) == (
        "http://render-node.local:8188"
    )
    for unsafe_lan_url in (
        "http://0.0.0.0:8188",
        "http://169.254.10.20:8188",
        "http://224.0.0.1:8188",
    ):
        with pytest.raises(PathSecurityError):
            validate_engine_url(unsafe_lan_url, allow_lan=True)


def test_is_allowed_loopback_origin_accepts_loopback_and_rejects_external() -> None:
    allowed_origins = [
        "http://127.0.0.1",
        "http://127.0.0.1:8420",
        "http://localhost",
        "http://localhost:5173",
        "http://[::1]",
        "http://[::1]:8420",
    ]
    for origin in allowed_origins:
        assert is_allowed_loopback_origin(origin) is True

    rejected_origins = [
        "",
        "null",
        "https://evil.example",
        "http://evil.example",
        "https://127.0.0.1:8420",
        "http://127.0.0.1.evil.example",
        "http://127.0.0.1:70000",
        "http://127.0.0.1:8420/path",
    ]
    for origin in rejected_origins:
        assert is_allowed_loopback_origin(origin) is False
