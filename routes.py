"""Routes behind the node's buttons. They name servers only: no address or key ever goes to the browser."""

import asyncio
import ipaddress
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from . import llm_client as llm


def refuse_reason(request):
    """Why a request must not change anything, or None. Keeps other web pages away from the user's servers."""
    origin = request.headers.get("Origin")
    if origin and urlsplit(origin).netloc.lower() != request.headers.get("Host", "").lower():
        return "Request from another page refused."
    if request.headers.get("Sec-Fetch-Site") not in (None, "same-origin"):
        return "Request from another page refused."
    if request.content_type != "application/json":  # a plain web form cannot send this
        return "Send JSON."
    return None


def _is_this_computer(request):
    # Behind a proxy or tunnel on this computer, every visitor seems to be local.
    if any(h in request.headers for h in ("Forwarded", "X-Forwarded-For", "X-Real-IP")):
        return False
    try:
        # A web page can point its own domain name at this computer, so the name in the address bar counts too.
        host = urlsplit("//" + request.headers.get("Host", "")).hostname or ""
        if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
            return False
        return ipaddress.ip_address(request.remote or "").is_loopback
    except ValueError:
        return False


def register(routes, servers_file):
    async def answer(work):
        try:
            return web.json_response(await work)
        except llm.LLMError as e:
            return web.json_response({"error": str(e)}, status=400)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            return web.json_response({"error": f"The server did not answer ({type(e).__name__})."}, status=502)

    def post(path, handler):
        @routes.post(path)
        async def route(request):
            reason = refuse_reason(request)
            if reason:
                return web.json_response({"error": reason}, status=403)
            try:
                body = await request.json()
            except ValueError:
                body = None
            if not isinstance(body, dict):
                return web.json_response({"error": "Send a JSON object."}, status=400)
            return await answer(handler(request, body))

    async def models(request, body):
        status = await llm.fetch_status(llm.get_server(servers_file, body.get("server")))
        return {
            "api": llm.API_LABELS[status.api],
            "can_unload": status.can_unload,
            "models": [{"id": m, "loaded": status.is_loaded(m)} for m in status.models],
        }

    async def detect(request, body):
        return {"kinds": await llm.detect(llm.load_servers(servers_file))}

    async def load(request, body):
        await llm.load_now(llm.get_server(servers_file, body.get("server")), str(body.get("model")))
        return {}

    async def unload(request, body):
        await llm.unload_now(llm.get_server(servers_file, body.get("server")), str(body.get("model")))
        return {}

    async def add(request, body):
        # Otherwise anyone who can open a shared ComfyUI could point it at other machines on this network.
        if not _is_this_computer(request):
            raise llm.LLMError(
                "Servers can only be added from the computer ComfyUI runs on, at http://localhost or http://127.0.0.1. "
                "Or edit ComfyUI/user/__ea_llm/servers.json there; see docs/guide.md.")
        llm.add_server(servers_file, body.get("name", ""), body.get("url", ""))
        return {"servers": list(llm.load_servers(servers_file))}

    # POST even for the read-only ones: they make this computer contact a server, so they get the same checks.
    post("/ea_llm/models", models)
    post("/ea_llm/detect", detect)
    post("/ea_llm/load", load)
    post("/ea_llm/unload", unload)
    post("/ea_llm/servers", add)
