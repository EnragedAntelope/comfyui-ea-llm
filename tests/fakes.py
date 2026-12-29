"""Small stand-ins for each server. Shapes were copied on 2026-12-28 from live LM Studio and Infernix launchers,
and from the Ollama docs and the llama.cpp, llama-swap, Strata and Basalt sources."""

import asyncio
import json

from aiohttp import web
from aiohttp.test_utils import TestServer


class Fake:
    def __init__(self, api, models=("alpha", "beta"), loaded=(), **options):
        self.api, self.models, self.loaded, self.options = api, list(models), set(loaded), options
        self.requests = []  # (path, body, headers)
        self.unload_ignored = False
        self.busy = options.get("busy", 0)  # how many unloads to refuse first

    async def __aenter__(self):
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self.handle)
        self.server = TestServer(app)
        await self.server.start_server()
        self.config = {"name": "fake", "url": f"http://127.0.0.1:{self.server.port}/v1"}
        return self

    async def __aexit__(self, *_):
        await self.server.close()

    def sent(self, path):
        return [body for p, body, _ in self.requests if p == path]

    def drop(self, model):
        if not self.unload_ignored:
            self.loaded.discard(model)

    async def handle(self, request):
        raw = await request.read()
        body = json.loads(raw) if raw else None
        self.requests.append((request.path, body, request.headers))
        if self.options.get("key") and request.headers.get("Authorization") != f"Bearer {self.options['key']}":
            return web.json_response({"error": {"message": "Incorrect API key provided"}}, status=401)
        if request.path == "/v1/models":
            return web.json_response({"object": "list", "data": [
                *map(self.entry, self.models), *self.options.get("more_entries", [])]})
        if request.path == "/v1/chat/completions":
            return await self.chat(request, body)
        answer = getattr(self, self.api)(request, body)
        if answer is not None:
            return answer
        if self.api == "lmstudio":  # yes, HTTP 200
            return web.json_response({"error": f"Unexpected endpoint or method. ({request.method} {request.path})"})
        return web.Response(status=404)

    def entry(self, model):
        entry = {"id": model, "object": "model"}
        if self.api in ("infernix", "llamacpp", "llamaswap", "strata", "basalt"):
            entry["status"] = {"value": "loaded" if model in self.loaded else "unloaded"}
        return entry

    # Each method returns None for a route that product does not have.
    def generic(self, request, body):
        return None

    def infernix(self, request, body):
        model = next(iter(self.loaded), None)
        if request.path == "/health":
            return web.json_response({"status": "ok", "state": "ready" if model else "idle", "model": model})
        if request.path == "/launcher/api/unload" and "Content-Length" in request.headers:
            self.drop(model)
            return web.json_response({"state": "stopping"})
        if request.path == "/models/unload" and self.options.get("llamacpp_api"):
            self.drop(body["model"])
            return web.json_response({"success": True})

    def lmstudio(self, request, body):
        if request.path == "/api/v1/models":
            instances = self.options.get("instances", {})
            return web.json_response({"models": [
                {"type": "llm", "key": m,
                 "loaded_instances": [{"id": i} for i in instances.get(m, [m]) if i in self.loaded]}
                for m in self.models]})
        if request.path == "/api/v1/models/unload":
            if body["instance_id"] not in self.loaded:
                return web.json_response({"error": {"type": "model_not_found", "message": "not loaded"}}, status=404)
            self.drop(body["instance_id"])
            return web.json_response(body)

    def ollama(self, request, body):
        if request.path == "/api/version":
            return web.json_response({"version": "0.99.0"})
        if request.path == "/api/ps":
            return web.json_response({"models": [{"name": m, "model": m} for m in self.loaded]})
        if request.path == "/api/generate" and body.get("keep_alive") == 0:
            self.drop(body["model"])
            return web.json_response({"done": True, "done_reason": "unload"})

    def llamacpp(self, request, body):
        if request.path == "/health":
            return web.json_response({"status": "ok"})
        if request.path == "/models/unload":
            self.drop(body["model"])
            return web.json_response({"success": True})

    def llamaswap(self, request, body):
        if request.path == "/running":
            return web.json_response({"running": [{"model": m, "state": "ready"} for m in self.loaded]})
        if request.path.startswith("/api/models/unload/"):
            self.drop(request.path.removeprefix("/api/models/unload/"))
            return web.Response(text="OK")

    def strata(self, request, body, route="/unload"):
        if request.path == "/health":
            return web.json_response({"status": "ok", "model": self.models[0], "loaded": bool(self.loaded),
                                      "service": self.api})
        if request.path == route:
            if self.busy:
                self.busy -= 1
                return web.json_response({"status": "busy"}, status=409)
            for model in [body["model"]] if "model" in body else list(self.loaded):
                self.drop(model)
            return web.json_response({"status": "unloaded"})

    def basalt(self, request, body):
        return self.strata(request, body, "/models/unload")

    async def chat(self, request, body):
        if self.options.get("no_effort_none") and body.get("reasoning_effort") == "none":
            return web.json_response({"error": {"message": "reasoning cannot be disabled"}}, status=400)
        if self.options.get("redirect"):
            return web.Response(status=307, headers={"Location": self.options["redirect"]})
        if self.api in ("infernix", "strata"):
            self.loaded.clear()  # holds one model at a time
        self.loaded.add(body["model"])
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b": loading alpha\n\n")
        for event in self.options.get("events", [{"content": "a red "}, {"content": "fox"}, "stop"]):
            if event == "hang":
                await asyncio.sleep(30)
            elif event == "garbage":
                await response.write(b"data: {oops\n\n")
            elif event == "drop":
                return response
            elif isinstance(event, str):
                event = {"choices": [{"delta": {}, "finish_reason": event}], "usage": {"completion_tokens": 7}}
                await response.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            else:
                event = event if "error" in event else {"choices": [{"delta": event, "finish_reason": None}]}
                await response.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        await response.write(b"data: [DONE]\n\n")
        return response
