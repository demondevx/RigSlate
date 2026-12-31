"""Integration tests for FastAPI static web UI serving, SPA routing, and containment."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import httpx
import pytest
from rigslate_server import __version__
from rigslate_server.config import AppConfig
from rigslate_server.main import create_app

_MOCK_INDEX_HTML = (
    "<!doctype html>\n"
    '<html lang="en">\n'
    "  <head><title>Mock RigSlate UI</title></head>\n"
    '  <body><div id="root">mock-spa-shell</div></body>\n'
    "</html>\n"
)
_MOCK_APP_JS = 'console.log("rigslate-mock-app-bundle");\n'
_MOCK_STYLE_CSS = "body { background-color: #0e0f12; color: #eceef2; }\n"
_MOCK_FAVICON_BYTES = b"\x00\x00\x01\x00\x01\x00\x01\x01\x00\x00\x01\x00\x18\x00\x00\x00"

_SENTINEL_WEB_SECRET = "TOP_SECRET_OUTSIDE_DIST_WEB_LEVEL"
_SENTINEL_APPS_SECRET = "TOP_SECRET_OUTSIDE_DIST_APPS_LEVEL"

_ASSET_HREF_RE = re.compile(r'(?:src|href)="(/assets/[^"]+)"')


def _build_isolated_repo_config(
    *,
    tmp_path: Path,
    real_repo_root: Path,
    create_mock_dist: bool,
) -> tuple[AppConfig, Path]:
    temp_repo = tmp_path / "repo"
    registry_dst = temp_repo / "registry"
    registry_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(real_repo_root / "registry" / "models.json", registry_dst / "models.json")
    shutil.copy2(real_repo_root / "registry" / "presets.json", registry_dst / "presets.json")
    shutil.copytree(real_repo_root / "engine", temp_repo / "engine")

    if create_mock_dist:
        dist_dir = temp_repo / "apps" / "web" / "dist"
        assets_dir = dist_dir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "index.html").write_text(_MOCK_INDEX_HTML, encoding="utf-8", newline="\n")
        (assets_dir / "app.js").write_text(_MOCK_APP_JS, encoding="utf-8", newline="\n")
        (assets_dir / "style.css").write_text(_MOCK_STYLE_CSS, encoding="utf-8", newline="\n")
        (dist_dir / "favicon.ico").write_bytes(_MOCK_FAVICON_BYTES)

        (temp_repo / "apps" / "web" / "secret.txt").write_text(
            _SENTINEL_WEB_SECRET,
            encoding="utf-8",
        )
        (temp_repo / "apps" / "secret.txt").write_text(
            _SENTINEL_APPS_SECRET,
            encoding="utf-8",
        )

    home_dir = tmp_path / "rigslate_home"
    config = AppConfig(
        engine="mock",
        home_dir=home_dir,
        projects_root=tmp_path / "projects",
        models_dir=tmp_path / "models",
        db_path=home_dir / "rigslate.db",
        repo_root=temp_repo,
        mock_step_delay_sec=0.01,
    )
    return config, temp_repo


async def test_mock_static_dist_serves_index_assets_favicon_and_spa_fallback(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    config, _ = _build_isolated_repo_config(
        tmp_path=tmp_path,
        real_repo_root=repo_root,
        create_mock_dist=True,
    )
    app = create_app(config=config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        root_resp = await client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers["content-type"].lower()
        assert root_resp.headers.get("cache-control") == "no-cache"
        assert root_resp.text == _MOCK_INDEX_HTML
        assert root_resp.headers["x-content-type-options"] == "nosniff"
        assert root_resp.headers["x-frame-options"] == "DENY"
        assert root_resp.headers["referrer-policy"] == "no-referrer"

        js_resp = await client.get("/assets/app.js")
        assert js_resp.status_code == 200
        assert "javascript" in js_resp.headers["content-type"].lower()
        assert js_resp.text == _MOCK_APP_JS

        css_resp = await client.get("/assets/style.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"].lower()
        assert css_resp.text == _MOCK_STYLE_CSS

        favicon_resp = await client.get("/favicon.ico")
        assert favicon_resp.status_code == 200
        assert favicon_resp.content == _MOCK_FAVICON_BYTES

        for spa_route in ("/timeline", "/projects/demo/timeline"):
            spa_resp = await client.get(spa_route)
            assert spa_resp.status_code == 200
            assert "text/html" in spa_resp.headers["content-type"].lower()
            assert spa_resp.headers.get("cache-control") == "no-cache"
            assert spa_resp.text == _MOCK_INDEX_HTML


@pytest.mark.parametrize(
    "missing_path",
    [
        "/api/v1/does-not-exist",
        "/media/nonexistent/asset",
        "/ws/nonexistent",
        "/assets/missing.js",
        "/missing-root-bundle.js",
    ],
)
async def test_reserved_prefixes_and_missing_assets_return_json_404_never_index_html(
    missing_path: str,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    config, _ = _build_isolated_repo_config(
        tmp_path=tmp_path,
        real_repo_root=repo_root,
        create_mock_dist=True,
    )
    app = create_app(config=config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        resp = await client.get(missing_path)
        assert resp.status_code == 404
        assert "application/json" in resp.headers["content-type"].lower()
        payload = resp.json()
        assert isinstance(payload, dict)
        assert payload.get("error_code") == "NOT_FOUND"
        assert "Mock RigSlate UI" not in resp.text
        assert "<!doctype html>" not in resp.text.lower()


@pytest.mark.parametrize(
    "traversal_path",
    [
        "/..%2Fsecret.txt",
        "/..%2F..%2Fsecret.txt",
        "/assets/..%2Fsecret.txt",
        "/assets/..%2F..%2Fsecret.txt",
        "/assets/..%2Findex.html",
        "/..%5C..%5Csecret.txt",
    ],
)
async def test_static_path_traversal_attempts_fail_closed(
    traversal_path: str,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    config, _ = _build_isolated_repo_config(
        tmp_path=tmp_path,
        real_repo_root=repo_root,
        create_mock_dist=True,
    )
    app = create_app(config=config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        resp = await client.get(traversal_path)
        assert resp.status_code in {400, 404}
        assert _SENTINEL_WEB_SECRET not in resp.text
        assert _SENTINEL_APPS_SECRET not in resp.text
        assert "Mock RigSlate UI" not in resp.text


async def test_missing_dist_index_returns_json_status_with_ui_built_false(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    config, _ = _build_isolated_repo_config(
        tmp_path=tmp_path,
        real_repo_root=repo_root,
        create_mock_dist=False,
    )
    app = create_app(config=config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        root_resp = await client.get("/")
        assert root_resp.status_code == 200
        assert "application/json" in root_resp.headers["content-type"].lower()
        payload = root_resp.json()
        assert payload["service"] == "rigslate"
        assert payload["version"] == __version__
        assert payload["ui_built"] is False
        assert isinstance(payload.get("hint"), str) and payload["hint"].strip()

        health_resp = await client.get("/api/v1/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}


async def test_real_built_web_dist_serves_rigslate_studio_and_health(
    isolated_config: AppConfig,
) -> None:
    app = create_app(config=isolated_config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        root_resp = await client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers["content-type"].lower()
        assert root_resp.headers.get("cache-control") == "no-cache"
        assert "<title>RigSlate Studio</title>" in root_resp.text

        asset_urls = _ASSET_HREF_RE.findall(root_resp.text)
        assert any(url.endswith(".js") for url in asset_urls)
        assert any(url.endswith(".css") for url in asset_urls)

        for asset_url in asset_urls:
            asset_resp = await client.get(asset_url)
            assert asset_resp.status_code == 200
            if asset_url.endswith(".js"):
                assert "javascript" in asset_resp.headers["content-type"].lower()
            elif asset_url.endswith(".css"):
                assert "text/css" in asset_resp.headers["content-type"].lower()

        spa_resp = await client.get("/timeline")
        assert spa_resp.status_code == 200
        assert "<title>RigSlate Studio</title>" in spa_resp.text

        health_resp = await client.get("/api/v1/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}

        missing_api_resp = await client.get("/api/v1/does-not-exist")
        assert missing_api_resp.status_code == 404
        assert "application/json" in missing_api_resp.headers["content-type"].lower()
