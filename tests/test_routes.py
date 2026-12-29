import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from fakes import Fake

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def routes():
    # routes.py imports its sibling relatively, so give it a package without running __init__.py (needs ComfyUI).
    package = importlib.util.module_from_spec(importlib.util.spec_from_loader("ea_llm_pack", None))
    package.__path__ = [str(ROOT)]
    sys.modules["ea_llm_pack"] = package
    return importlib.import_module("ea_llm_pack.routes")


def call(routes, path, body, tmp_path, headers=None, fake=None):
    async def go():
        table = web.RouteTableDef()
        file = tmp_path / "servers.json"
        routes.register(table, str(file))
        app = web.Application()
        app.add_routes(table)
        async with TestClient(TestServer(app)) as client:
            if fake:
                async with fake:
                    file.write_text('{"servers": [{"name": "fake", "url": "%s"}]}' % fake.config["url"])
                    r = await client.post(path, json=body, headers=headers)
                    return r.status, await r.json()
            r = await client.post(path, json=body, headers=headers)
            return r.status, await r.json()
    return asyncio.run(go())


def test_models_lists_names_but_never_the_address(routes, tmp_path):
    status, data = call(routes, "/ea_llm/models", {"server": "fake"}, tmp_path, fake=Fake("ollama", loaded=["beta"]))
    assert status == 200 and data["api"] == "Ollama" and data["can_unload"]
    assert data["models"] == [{"id": "alpha", "loaded": False}, {"id": "beta", "loaded": True}]
    assert "127.0.0.1" not in str(data)


def test_detect_gives_kinds_but_never_the_address(routes, tmp_path):
    status, data = call(routes, "/ea_llm/detect", {}, tmp_path, fake=Fake("infernix"))
    assert (status, data) == (200, {"kinds": {"fake": "Infernix"}})


def test_load_and_unload(routes, tmp_path):
    fake = Fake("llamacpp", loaded=["alpha"])
    assert call(routes, "/ea_llm/unload", {"server": "fake", "model": "alpha"}, tmp_path, fake=fake)[0] == 200
    assert not fake.loaded


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"},
    {"Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Site": "same-site"},
    {"Content-Type": "text/plain"},
])
@pytest.mark.parametrize("path", ["models", "detect", "load", "unload", "servers"])
def test_other_pages_are_refused(routes, tmp_path, path, headers):
    status, _ = call(routes, f"/ea_llm/{path}", {"url": "nas:1", "name": "x"}, tmp_path, headers)
    assert status == 403
    assert not (tmp_path / "servers.json").exists()


def test_add_server_only_from_this_computer(routes, tmp_path, monkeypatch):
    body = {"url": "nas:8080", "name": "NAS"}
    status, data = call(routes, "/ea_llm/servers", body, tmp_path)
    assert status == 200 and data["servers"][-1] == "NAS"
    monkeypatch.setattr(routes, "_is_this_computer", lambda request: False)
    status, data = call(routes, "/ea_llm/servers", {**body, "name": "B"}, tmp_path)
    assert status == 400 and "only be added" in data["error"]


@pytest.mark.parametrize("headers", [
    {"X-Forwarded-For": "203.0.113.5"},  # a tunnel or reverse proxy on this computer
    {"Forwarded": "for=203.0.113.5"},
    {"Host": "evil.example:8188", "Origin": "http://evil.example:8188", "Sec-Fetch-Site": "same-origin"},  # DNS rebinding
])
def test_visitors_that_only_look_local_cannot_add_a_server(routes, tmp_path, headers):
    status, data = call(routes, "/ea_llm/servers", {"url": "nas:1", "name": "x"}, tmp_path, headers)
    assert status == 400 and "only be added" in data["error"]
    assert not (tmp_path / "servers.json").exists()


def test_errors_are_readable(routes, tmp_path):
    status, data = call(routes, "/ea_llm/models", {"server": "nope"}, tmp_path)
    assert status == 400 and "not set up" in data["error"]
