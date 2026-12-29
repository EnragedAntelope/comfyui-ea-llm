"""Talks to OpenAI-compatible servers, and to each server's own unload API.

No ComfyUI imports, so this file is unit-tested on its own (tests/).
"""

import asyncio
import ipaddress
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import quote, urlsplit

import aiohttp

API_LABELS = {
    "infernix": "Infernix",
    "lmstudio": "LM Studio",
    "ollama": "Ollama",
    "llamacpp": "llama.cpp",
    "llamaswap": "llama-swap",
    "strata": "Strata",
    "basalt": "Basalt",
    "generic": "OpenAI-compatible",
}
DEFAULT_SERVERS = [
    {"name": "localhost:1234", "url": "http://127.0.0.1:1234/v1"},
    {"name": "localhost:1235", "url": "http://127.0.0.1:1235/v1"},
    {"name": "localhost:11434", "url": "http://127.0.0.1:11434/v1"},
    {"name": "localhost:8080", "url": "http://127.0.0.1:8080/v1"},
]
PROTECTED_FIELDS = {"model", "messages", "stream"}
# Accepted with HTTP 200 and then ignored, so the node has to say it. Every other server here has them all.
IGNORED_FIELDS = {"infernix": {"repeat_penalty"}, "ollama": {"repeat_penalty", "top_k", "min_p"}}
UNLOAD_WAIT_S = 30
DETECT_WAIT_S = 3
# Long enough for a big model to load from a slow disk; the user can cancel at any time.
READ_TIMEOUT_S = 600


class LLMError(RuntimeError):
    """A problem the user can act on; the message is shown on the node."""


class ServerOffline(LLMError):
    """Nothing answers at the server's address."""


class Cancelled(Exception):
    """The user pressed cancel in ComfyUI."""


# --- Server list ---------------------------------------------------------------------


def normalize_url(url):
    """Return a clean base URL, or raise LLMError. Plain http is only allowed on private networks."""
    url = str(url).strip()
    if "://" not in url:
        url = "http://" + url
    try:
        parts = urlsplit(url)
        host, _ = parts.hostname, parts.port
    except ValueError:
        raise LLMError("That is not a valid server address.") from None
    if parts.scheme not in ("http", "https") or not host:
        raise LLMError("The server address must start with http:// or https://.")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise LLMError("Leave passwords and keys out of the server address. See 'API keys' in docs/guide.md.")
    if parts.scheme == "http" and not _is_private(host):
        raise LLMError("Use https:// for a server on the internet, so prompts and keys are encrypted.")
    return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/') or '/v1'}"


def _is_private(host):
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host or host.endswith((".local", ".lan", ".home", ".internal", ".localhost", ".home.arpa", ".ts.net"))
    return not ip.is_global  # also covers Tailscale addresses (100.64.0.0/10)


def load_servers(path):
    """Read servers.json fresh each time, so edits apply without a restart."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            entries = json.load(f)["servers"]
        return {str(e["name"]): {**e, "url": normalize_url(e["url"])} for e in entries}
    except FileNotFoundError:
        return {e["name"]: dict(e) for e in DEFAULT_SERVERS}
    except (ValueError, KeyError, TypeError) as e:
        raise LLMError(f"servers.json could not be read ({type(e).__name__}). Fix or delete {path}") from None


def add_server(path, name, url):
    servers = load_servers(path)
    url = normalize_url(url)
    name = str(name).strip()[:60]
    if not name:
        raise LLMError("Give the server a name.")
    if name in servers:
        raise LLMError(f"There is already a server named '{name}'.")
    servers[name] = {"name": name, "url": url}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"servers": list(servers.values())}, f, indent=2)
    os.replace(tmp, path)


def get_server(path, name):
    server = load_servers(path).get(name)
    if server is None:
        raise LLMError(f"Server '{name}' is not set up on this computer. Pick another, or add it with '+ Server'.")
    return server


# --- HTTP ----------------------------------------------------------------------------


def _session(server):
    headers = {}
    env_name = server.get("api_key_env")
    if env_name:
        key = os.environ.get(env_name)
        if not key:
            raise LLMError(
                f"Server '{server['name']}' needs an API key, but the environment variable {env_name} is not set."
            )
        headers["Authorization"] = f"Bearer {key}"
    return aiohttp.ClientSession(
        headers=headers,
        read_bufsize=2**20,
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=READ_TIMEOUT_S),
    )


async def _call(session, method, url, body=None, timeout=5):
    """Return (status, json or None). Redirects are never followed: they could carry a prompt or key elsewhere."""
    async with session.request(
        method, url, json=body, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=timeout)
    ) as r:
        try:
            return r.status, json.loads(await r.read())
        except ValueError:
            return r.status, None


def _error_text(status, raw):
    try:
        err = json.loads(raw)
        err = err.get("error", err) if isinstance(err, dict) else err
        err = err.get("message", err) if isinstance(err, dict) else err
    except ValueError:
        err = raw
    return f"HTTP {status}: {str(err).strip()[:400] or 'no details given'}"


# --- What is this server, and what has it loaded? ----------------------------------------


@dataclass
class Status:
    api: str = "generic"
    models: list = field(default_factory=list)
    loaded: list = field(default_factory=list)  # names as the models list spells them
    instances: dict = field(default_factory=dict)  # LM Studio: model key -> instance ids

    @property
    def can_unload(self):
        return self.api != "generic"

    def is_loaded(self, model):
        return _key(model) in {_key(m) for m in self.loaded}


def _key(model):
    return str(model).lower().removesuffix(":latest")


async def get_status(session, server):
    """Ask the standard model list and each product's own status route, all at once."""
    base = server["url"]
    root = "{0.scheme}://{0.netloc}".format(urlsplit(base))
    urls = [base + "/models", root + "/health", root + "/api/version", root + "/api/v1/models", root + "/running"]
    listing, *probes = await asyncio.gather(*(_call(session, "GET", u) for u in urls), return_exceptions=True)
    if isinstance(listing, (aiohttp.ClientError, asyncio.TimeoutError, OSError)):
        raise ServerOffline(f"No answer from server '{server['name']}'. Is it running?")
    if isinstance(listing, BaseException):
        raise listing
    code, data = listing
    if code in (401, 403):
        raise LLMError(f"Server '{server['name']}' refused access (HTTP {code}). See 'API keys' in docs/guide.md.")
    entries = data.get("data") if isinstance(data, dict) else None
    if code != 200 or not isinstance(entries, list):
        raise LLMError(f"'{server['name']}' answered, but not with a model list (HTTP {code}). Check its address.")
    entries = [e for e in entries if isinstance(e, dict) and e.get("id") and isinstance(e["id"], str)]
    # Image generators in the list cannot chat, and Strata reports its own as loaded for ever.
    entries = [e for e in entries if not isinstance(e.get("architecture"), dict)
               or "text" in (e["architecture"].get("output_modalities") or ["text"])]
    states = {e["id"]: e["status"].get("value") for e in entries if isinstance(e.get("status"), dict)}
    busy = [m for m, state in states.items() if state in ("loaded", "loading", "sleeping")]
    status = Status(models=[e["id"] for e in entries if "embed" not in e["id"].lower()])

    # LM Studio answers 200 with an error body on unknown routes, so look at the content, not the code.
    health, version, lms, running = (p[1] if isinstance(p, tuple) and isinstance(p[1], dict) else {} for p in probes)
    if "state" in health and "model" in health:
        status.api = "infernix"
        # "stopping" still holds the memory, so it counts as loaded.
        gone = not health["model"] or health["state"] in ("idle", "failed")
        status.loaded = [] if gone else [health["model"]]
    elif health.get("service") in ("strata", "basalt"):  # PolyStrata and Caldera are forks and say the same
        status.api = health["service"]
        status.loaded = busy
    elif isinstance(version.get("version"), str):
        status.api = "ollama"
        _, ps = await _call(session, "GET", root + "/api/ps")
        status.loaded = [m["name"] for m in (ps or {}).get("models") or []]
    elif isinstance(lms.get("models"), list):
        status.api = "lmstudio"
        for m in lms["models"]:
            ids = [i["id"] for i in m.get("loaded_instances") or []]
            if ids:
                status.instances[m["key"]] = ids
                status.loaded += [m["key"], *(i for i in ids if i != m["key"])]
    elif isinstance(running.get("running"), list):
        status.api = "llamaswap"
        status.loaded = [m["model"] for m in running["running"] if m.get("state") != "stopped"]
    elif any(states.values()):
        status.api = "llamacpp"
        status.loaded = busy
    return status


# --- Unload --------------------------------------------------------------------------


async def unload(session, server, model=None):
    """Unload `model` (or everything) now, wait until the server confirms, and return what was freed."""
    status = await get_status(session, server)
    if not status.can_unload:
        raise LLMError(f"Server '{server['name']}' has no unload command this node knows, so the model stays loaded.")
    targets = [m for m in status.loaded if model is None or _key(m) == _key(model)]
    if not targets:
        return []
    deadline = time.monotonic() + UNLOAD_WAIT_S
    for target in targets:
        # False: Strata and Basalt refuse while a request, such as the one just cancelled, is still winding down.
        while not await _send_unload(session, server, status, target):
            if time.monotonic() > deadline:
                raise LLMError(f"'{server['name']}' is still busy with a request, so the model stays loaded.")
            await asyncio.sleep(0.25)
    deadline = time.monotonic() + UNLOAD_WAIT_S
    while time.monotonic() < deadline:
        status = await get_status(session, server)
        if not any(status.is_loaded(t) for t in targets):
            return targets
        await asyncio.sleep(0.25)
    raise LLMError(f"'{server['name']}' accepted the unload, but still lists the model after {UNLOAD_WAIT_S} seconds.")


async def _send_unload(session, server, status, model):
    """Return whether the server took the command; False means it is busy and worth asking again."""
    root = "{0.scheme}://{0.netloc}".format(urlsplit(server["url"]))
    wait = UNLOAD_WAIT_S
    if status.api == "lmstudio":
        # Asking for a model key frees only its oldest instance, so name each instance.
        ids = status.instances.get(model, [model])
        results = [
            await _call(session, "POST", root + "/api/v1/models/unload", {"instance_id": i}, wait) for i in ids
        ]
        # 404: already gone, for example because it was listed under two names.
        code, data = next((r for r in results if r[0] not in (200, 404)), (200, None))
    elif status.api == "ollama":
        code, data = await _call(session, "POST", root + "/api/generate", {"model": model, "keep_alive": 0}, wait)
    elif status.api == "llamaswap":
        code, data = await _call(session, "POST", f"{root}/api/models/unload/{quote(model)}", {}, wait)
    elif status.api == "strata":  # holds one model, which get_status just named
        code, data = await _call(session, "POST", root + "/unload", {}, wait)
    else:  # Infernix and Basalt speak llama.cpp's route; wait=1 makes llama.cpp answer once the memory is free
        code, data = await _call(session, "POST", root + "/models/unload?wait=1", {"model": model}, wait)
        if status.api == "infernix" and code == 404:
            # Off by default in Infernix. Its launcher's own route always answers this computer, but it unloads
            # whatever is loaded: safe because it holds one model, which get_status just named.
            code, data = await _call(session, "POST", root + "/launcher/api/unload", {}, wait)
            if code in (401, 403, 404):
                raise LLMError(
                    "Infernix refused the unload. In its launcher, turn on Settings > Launcher server > llama.cpp endpoints."
                )
    if code not in (200, 409):
        raise LLMError(f"'{server['name']}' could not unload the model. {_error_text(code, json.dumps(data))}")
    return code == 200


# --- Chat ----------------------------------------------------------------------------


def build_body(model, prompt, instructions="", images=(), thinking="off", temperature=0.7, max_tokens=4096,
               seed=0, top_p=-1, top_k=-1, min_p=-1, presence_penalty=0, frequency_penalty=0, repeat_penalty=0,
               output_format="text", json_schema="", extra_params=""):
    if output_format == "JSON":
        response_format, rule = _json_format(json_schema)
        instructions = "\n\n".join(filter(None, [instructions, rule]))
    content = prompt
    if images:
        content = [{"type": "image_url", "image_url": {"url": u}} for u in images]
        content.insert(0, {"type": "text", "text": prompt or "Describe this."})
    messages = [{"role": "system", "content": instructions}] if instructions else []
    body = {
        "model": model,
        "messages": [*messages, {"role": "user", "content": content}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "seed": seed,
    }
    # Sent only when set: the server's own default is often tuned to the model, and strict APIs refuse extra fields.
    options = {"temperature": temperature, "top_p": top_p, "top_k": top_k, "min_p": min_p}
    body.update({k: v for k, v in options.items() if v >= 0})
    penalties = {"presence_penalty": presence_penalty, "frequency_penalty": frequency_penalty,
                 "repeat_penalty": repeat_penalty}
    body.update({k: v for k, v in penalties.items() if v})
    if output_format == "JSON":
        body["response_format"] = response_format
    if thinking != "model default":
        body["reasoning_effort"] = "none" if thinking == "off" else thinking
    if extra_params.strip():
        try:
            extra = json.loads(extra_params)
        except ValueError as e:
            raise LLMError(f"extra_params is not valid JSON: {e}") from None
        if not isinstance(extra, dict):
            raise LLMError('extra_params must be a JSON object, for example {"top_p": 0.9}')
        if clash := PROTECTED_FIELDS & extra.keys():
            raise LLMError(f"extra_params cannot set {', '.join(sorted(clash))}.")
        # null removes a field the node sends, for servers that refuse it.
        body = {k: v for k, v in {**body, **extra}.items() if v is not None}
    return body


def _json_format(schema_text):
    """The response_format field, and the same demand in words: OpenAI insists on that, and it helps every model."""
    rule = "Output format: reply with one valid JSON object and nothing else, even where plain text is asked for above."
    if not schema_text.strip():
        return {"type": "json_object"}, rule
    try:
        schema = json.loads(schema_text)
    except ValueError as e:
        raise LLMError(f"json_schema is not valid JSON: {e}") from None
    if not isinstance(schema, dict):
        raise LLMError('json_schema must be a JSON object, for example {"type": "object", "properties": {...}}')
    rule += " It must match this JSON schema: " + json.dumps(schema, ensure_ascii=False)
    return {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}, rule


def _wants_json(body):
    wanted = body.get("response_format")
    return isinstance(wanted, dict) and wanted.get("type") in ("json_object", "json_schema")


def _check_json(text):
    """Return the text without a Markdown fence around it, and whether it is JSON."""
    fenced = re.fullmatch(r"```\w*\s*(.*?)\s*```", text, re.S)
    text = fenced[1] if fenced else text
    try:
        json.loads(text)
    except ValueError:
        return text, False
    return text, True


def fit_body(body, api):
    """Return the body as this kind of server understands it, and the names of the settings it does not have."""
    missing = sorted(IGNORED_FIELDS.get(api, set()) & body.keys())
    body = {k: v for k, v in body.items() if k not in missing}
    if api in ("generic", "basalt") and "repeat_penalty" in body:  # vLLM, OpenRouter and Basalt call it repetition_penalty
        body = {"repetition_penalty": body["repeat_penalty"], **body}
    if api == "lmstudio" and body.get("response_format") == {"type": "json_object"}:  # refused with HTTP 400
        any_object = {"name": "answer", "schema": {"type": "object"}}
        body["response_format"] = {"type": "json_schema", "json_schema": any_object}
    return body, missing


@dataclass
class Reply:
    text: str = ""
    thinking: str = ""
    finish: str = ""
    tokens: int = 0
    prompt_tokens: int = 0
    first_token_at: float = 0
    thinking_refused: bool = False


async def chat(session, server, body):
    """Send one request and collect the streamed answer."""
    if urlsplit(server["url"]).hostname == "api.openai.com" and "max_tokens" in body:
        body = {**body, "max_completion_tokens": body["max_tokens"]}  # newer OpenAI models refuse max_tokens
        del body["max_tokens"]
    try:
        async with session.post(server["url"] + "/chat/completions", json=body, allow_redirects=False) as r:
            if r.status != 200:
                message = _error_text(r.status, await r.text())
            elif "event-stream" in r.headers.get("Content-Type", ""):
                return _finish(await _read_stream(r))
            else:
                return _finish(_read_whole(await r.json(content_type=None)))
    except asyncio.TimeoutError:
        raise LLMError(f"'{server['name']}' sent nothing for {READ_TIMEOUT_S // 60} minutes.") from None
    except (aiohttp.ClientError, OSError) as e:
        raise LLMError(f"Lost the connection to '{server['name']}' ({type(e).__name__}).") from None
    except ValueError:
        raise LLMError(f"'{server['name']}' sent an answer that is not valid JSON.") from None
    except (AttributeError, KeyError, TypeError):
        raise LLMError(f"'{server['name']}' sent an answer in a form this node does not know.") from None
    if r.status == 400 and body.get("reasoning_effort") == "none" and re.search("reason|think", message, re.I):
        # Some models cannot switch thinking off. Let them think rather than fail the workflow.
        reply = await chat(session, server, {k: v for k, v in body.items() if k != "reasoning_effort"})
        reply.thinking_refused = True
        return reply
    if key := session.headers.get("Authorization", "").removeprefix("Bearer "):
        message = message.replace(key, "(key)")  # some servers quote the key they refuse
    raise LLMError(f"'{server['name']}' refused the request. {message}")


async def _read_stream(response):
    reply, done = Reply(), False
    async for raw in response.content:
        line = raw.strip()
        if not line.startswith(b"data:"):
            continue  # blank lines, and ': loading' keep-alives while a model loads
        payload = line[5:].strip()
        if payload == b"[DONE]":
            done = True
            break
        event = json.loads(payload)
        if event.get("error"):
            raise LLMError("The server reported an error. " + _error_text(200, payload).removeprefix("HTTP 200: "))
        _absorb(reply, event, "delta")
    if not (done or reply.finish):
        raise LLMError("The server stopped in the middle of its answer.")
    return reply


def _read_whole(data):
    reply = Reply()
    if not isinstance(data, dict) or not data.get("choices"):
        raise LLMError("The server's answer was not a chat completion.")
    _absorb(reply, data, "message")
    return reply


def _absorb(reply, event, part):
    for choice in event.get("choices") or []:
        message = choice.get(part) or {}
        text, thought = message.get("content") or "", message.get("reasoning_content") or message.get("reasoning")
        if isinstance(text, list):  # Mistral's own API sends typed parts
            thought = "".join(_part_text(p.get("thinking")) for p in text)
            text = _part_text(text)
        reply.text += text
        reply.thinking += thought if isinstance(thought, str) else ""
        reply.finish = choice.get("finish_reason") or reply.finish
        if not reply.first_token_at and (reply.text or reply.thinking):
            reply.first_token_at = time.monotonic()
    usage = event.get("usage") or {}
    reply.tokens = usage.get("completion_tokens") or reply.tokens
    reply.prompt_tokens = usage.get("prompt_tokens") or reply.prompt_tokens


def _part_text(parts):
    if isinstance(parts, str):
        return parts
    return "".join(p.get("text") or "" for p in parts or [])


# Most servers move thoughts to their own field. When one does not know the model, they arrive inside the answer.
# Formats checked on 2026-12-28 against the reasoning parsers of vLLM and llama.cpp.
_THINK = r"(?:seed:|mm:|ifm\|)?think(?:ing|_fast|_faster)?(?::[^\s<>]+)?"  # Seed, MiniMax, K2 and Hunyuan variants
_FORMATS = [[re.compile(p, re.I | re.S) for p in (a, a.removeprefix(r"\A"), b, f"(?:{a})(.*?)(?:{b})")] for a, b in [
    (rf"<{_THINK}>", rf"</{_THINK}>"),  # DeepSeek, Qwen, GLM, Nemotron and most others
    (r"\[THINK\]", r"\[/THINK\]"),  # Mistral
    (r"<\|channel>(?:thought\b)?", r"<channel\|>"),  # Gemma 4
    (r"<\|START_THINKING\|>", r"<\|END_THINKING\|>"),  # Cohere
    (r"<\|begin_of_thought\|>", r"<\|end_of_thought\|>"),  # OpenThinker, Sky-T1
    ("\u25c1think\u25b7", "\u25c1/think\u25b7"),  # Kimi VL
    (r"<\|open\|>\s*think\s*<\|sep\|>", r"<\|close\|>\s*think\s*<\|sep\|>"),  # Kimi K3
    (r"<\|channel\|>(?:analysis|commentary)<\|message\|>", r"<\|end\|>"),  # gpt-oss with its headers lost
    (r"(?!)", r"\[BEGIN FINAL RESPONSE\]"),  # Apriel: its opening line is ordinary English, so only the end counts
    # Ordinary words, which an answer in XML may use too, so these count only at the very start.
    (r"\A<(?:thought|reasoning|reason)>", r"</(?:thought|reasoning|reason)>"),
]]
# Both sentences are needed: an answer may start with the first one.
_GRANITE = re.compile(r"Here(?:'s| is) my thought process:(.*?)Here(?:'s| is) my response:(.*)", re.S)
# gpt-oss writes <|channel|>analysis<|message|>..., Muse writes to=self<|message|>...
# The \b after the channel name keeps a very long name from taking quadratic time.
_MESSAGE = re.compile(
    r"(?:<\|channel\|>\s*(\w+)\b[^<]*(?:<\|constrain\|>[^<]*)?|\b(to=\w+)\s*)?<\|message\|>(.*?)"
    r"(?=<\|(?:end|eom|eot|return|call|start|channel)\|>|\bto=\w+\s*<\|message\|>|\Z)", re.S)
_ANSWER_CHANNELS = {"final", "to=user", "to=commentary", ""}
_END_TOKEN = re.compile(r"(?:<\|(?:end|eom|eot|eot_id|return|call|im_end|endoftext)\|>|<turn\|>|<eos>)\s*\Z")
_ANSWER_MARKERS = re.compile(
    r"<\|(?:START_RESPONSE|END_RESPONSE|begin_of_box|end_of_box|begin_of_solution|end_of_solution)\|>"
    r"|<\|(?:open|close)\|>\s*(?:response|message)\s*<\|sep\|>|\[END FINAL RESPONSE\]")


def split_thinking(text, already_split=False):
    """Return (answer, thoughts). The answer is empty when the model never got past thinking.

    already_split: the server took thoughts out itself, so only leftovers can be in the text.
    """
    text = text.strip()
    end = len(text)
    while token := _END_TOKEN.search(text, max(0, end - 20), end):
        end = token.start()
    text = text[:end].rstrip()
    thoughts, found = [], False
    if messages := list(_MESSAGE.finditer(text)):
        thoughts = [re.sub(r"<\|\w+\|>(?:assistant)?", "", text[:messages[0].start()])]
        answer = ""
        for m in messages:
            if (m[1] or m[2] or "") in _ANSWER_CHANNELS:
                answer += m[3]
            else:
                thoughts.append(m[3])
        text = answer.strip()
    elif lost := re.fullmatch(r"analysis(.*?)assistantfinal(.*)", text, re.S):  # gpt-oss, markers removed
        thoughts, text = [lost[1]], lost[2].strip()
    elif granite := _GRANITE.fullmatch(text):
        thoughts, text = [granite[1]], granite[2].strip()
    already_split = already_split or bool(thoughts)
    for opening, opening_anywhere, closing, block in _FORMATS:
        if already_split and opening.pattern.startswith(r"\A"):
            continue  # the thinking is out already, so these ordinary words are the answer's own
        blocks, ends = [], list(closing.finditer(text))
        if ends:
            # Search only up to the last closing tag: every opening tag after it would be a slow search for nothing.
            head, tail = text[:ends[-1].end()], text[ends[-1].end():]
            if blocks := block.findall(head):
                thoughts += blocks
                text = (block.sub("", head) + tail).strip()
                already_split, ends = True, list(closing.finditer(text))
                found = True
        if ends and (still_open := opening_anywhere.search(text)):
            ends = [e for e in ends if e.end() <= still_open.start()]  # the later ones belong to the answer
        if ends:
            # Closing tags on their own: the chat template had already opened the block, or the model nested or
            # repeated its tags. Those after the answer mean nothing; everything before the last other one is thinking.
            stop = len(text)
            while ends and not text[ends[-1].end():stop].strip():
                stop = ends.pop().start()
            cut = ends[-1].end() if ends else 0 if already_split else stop
            thoughts.append(closing.sub("\n", text[:cut]))
            text = text[cut:stop].strip()
            already_split = found = True
        if (start := opening.match(text)) and not closing.search(text, start.end()):  # cut off while thinking
            thoughts.append(text[start.end():])
            text = ""
    text = _ANSWER_MARKERS.sub("", text).strip()
    if found and (wrapped := re.fullmatch(r"<(answer|response)>(.*?)(?:</\1>)?", text, re.S)):  # Hunyuan, Ernie
        text = wrapped[2]
    return text.removeprefix("thought\n").strip(), "\n\n".join(t.strip() for t in thoughts if t.strip())


_TAG = re.compile(r"(?:\\.|\([^()\n]*\)|[^,\n])+")  # commas inside parentheses do not split
MAX_TAGS = 60


def tidy_tags(text):
    """Fix what small models get wrong in a tag list: repeats, endless lists, and parentheses, which ComfyUI reads."""
    tags = {}
    for tag in _TAG.findall(text):
        tag = tag.strip().rstrip(".")
        if re.fullmatch(r"[^():]*[^\W\d]:\d\.\d+", tag):  # a weight that lost its parentheses
            tag = f"({tag})"
        tag = re.sub(r"(?<=\w) \(([^():]+)\)\Z", r" \\(\1\\)", tag)  # saber (fate) is a name, not a weight
        if tag:
            tags.setdefault(tag.lower(), tag)
    return ", ".join(list(tags.values())[:MAX_TAGS])


def _finish(reply):
    reply.text, leaked = split_thinking(reply.text, already_split=bool(reply.thinking.strip()))
    reply.thinking += leaked
    if not reply.text:
        if reply.finish == "length":
            raise LLMError("The model used all of max_tokens before it answered. Raise max_tokens or turn thinking off.")
        raise LLMError("The model returned an empty answer.")
    return reply


# --- Entry points for the nodes and routes ----------------------------------------------


async def run_chat(server, body, unload_after, interrupted=lambda: False, before_load=lambda: None, free_memory=dict):
    """One full turn: check the model, ask, and unload even when the request failed or was cancelled.

    Returns the reply and a report. The report's first line is a summary; it never holds the prompt or the answer.
    """
    model = body["model"]
    memory = {}
    if _is_this_computer(server):  # the memory of another computer cannot be measured from here
        def measure(when):
            memory[when] = free_memory()
    else:
        def measure(when):
            pass
    async with _session(server) as session:
        status = await get_status(session, server)
        if status.models and _key(model) not in {_key(m) for m in [*status.models, *status.loaded]}:
            raise LLMError(f"'{server['name']}' has no model named '{model}'. Pick one from the list.")
        was_loaded = status.is_loaded(model)
        if not was_loaded and _is_private(urlsplit(server["url"]).hostname):  # a cloud server needs no room here
            before_load()
        if status.api == "lmstudio" and unload_after:
            # Backstop: a load that is cancelled halfway finishes later, when nobody is left to unload it.
            body = {"ttl": 60, **body}
        body, missing = fit_body(body, status.api)
        measure("before")
        started = time.monotonic()
        notes, failure, reply = [], None, None
        if missing:
            notes.append(f"not sent, {API_LABELS[status.api]} has no {', '.join(missing)}")
        try:
            reply = await _until_cancelled(chat(session, server, body), interrupted)
        except LLMError as e:
            failure = e
        finally:
            seconds = time.monotonic() - started
            measure("with the model")
            if unload_after and status.can_unload:
                try:
                    await unload(session, server, model)
                    notes.append("unloaded")
                except (LLMError, aiohttp.ClientError, asyncio.TimeoutError) as e:
                    notes.append(f"NOT unloaded: {str(e) or type(e).__name__}")
            measure("at the end")
    if unload_after and not status.can_unload:
        notes.append("not unloaded: this server has no unload command")
    details = _details(server, status, body, was_loaded, reply, started, seconds, memory)
    if failure:
        raise LLMError("\n".join([" | ".join([str(failure), *notes]), "", *details]))
    if _wants_json(body):
        reply.text, valid = _check_json(reply.text)
        if not valid:
            notes.insert(0, "NOT valid JSON")
    if reply.finish == "length":
        notes.insert(0, "CUT OFF at max_tokens")
    # Some models refuse "none"; others, such as Muse Glimmer on Infernix, quietly think a little anyway.
    if reply.thinking_refused or (body.get("reasoning_effort") == "none" and reply.thinking):
        notes.insert(0, "this model cannot turn thinking off")
    summary = " | ".join([API_LABELS[status.api], model, f"{reply.tokens} tokens in {seconds:.1f} s", *notes])
    return reply, "\n".join([summary, *details])


def _is_this_computer(server):
    host = urlsplit(server["url"]).hostname
    return host in ("localhost", "::1") or host.startswith("127.")


def _details(server, status, body, was_loaded, reply, started, seconds, memory):
    """What a bug report needs, without the address, the key, the prompt or the answer."""
    lines = [f"Server: {server['name']} ({API_LABELS[status.api]})", f"Model: {body['model']}"]
    if status.can_unload:
        lines[-1] += " (was already loaded)" if was_loaded else " (loaded for this run)"
    if reply and reply.first_token_at:
        wait = reply.first_token_at - started
        writing = max(seconds - wait, 0.001)
        loading = "" if was_loaded else ", model loading included"
        lines.append(f"Time: {seconds:.1f} s = {wait:.1f} s to the first token{loading} + {writing:.1f} s writing")
        if reply.tokens and writing > 0.1:
            lines[-1] += f" ({reply.tokens / writing:.0f} tokens/s)"
    else:
        lines.append(f"Time: {seconds:.1f} s")
    if reply:
        lines.append(f"Tokens: {reply.prompt_tokens} in, {reply.tokens} out, stopped by: {reply.finish or 'unknown'}")
    for kind in memory.get("before", {}):
        free = {when: values[kind] / 2**30 for when, values in memory.items()}
        line = f"Free {kind}: " + ", ".join(f"{gb:.1f} GB {when}" for when, gb in free.items())
        used = free["before"] - free["with the model"]
        if not was_loaded and used > 0.1:
            line += f" (about {used:.1f} GB used)"
        lines.append(line)
    *system, user = (m["content"] for m in body["messages"])
    parts = [{"type": "text", "text": user}] if isinstance(user, str) else user
    images = sum(p["type"] == "image_url" for p in parts)
    lines.append(f"Sent: {sum(map(len, system))} characters of instructions, "
                 f"{sum(len(p.get('text', '')) for p in parts)} of prompt, {images} image(s)")
    settings = {k: v for k, v in body.items() if k not in PROTECTED_FIELDS | {"stream_options"}}
    # Text and lists can be the user's own words (a schema, stop words, anything from extra_params), so only name them.
    settings = {k: v if isinstance(v, (int, float)) or k == "reasoning_effort" else "(set)" for k, v in settings.items()}
    if _wants_json(body):
        settings["response_format"] = body["response_format"]["type"]
    lines.append(f"Settings sent: {json.dumps(settings)}")
    return lines


async def _until_cancelled(coro, interrupted):
    task = asyncio.ensure_future(coro)
    try:
        while not (await asyncio.wait({task}, timeout=0.2))[0]:
            if interrupted():
                raise Cancelled
        return task.result()
    finally:
        if not task.done():
            task.cancel()  # closes the connection, which tells the server to stop
            await asyncio.wait({task})


async def fetch_status(server):
    async with _session(server) as session:
        return await get_status(session, server)


async def detect(servers):
    """Name -> kind, for the server list. Internet servers and servers with a key wait until the user picks them."""
    async def kind(server):
        try:
            return API_LABELS[(await asyncio.wait_for(fetch_status(server), DETECT_WAIT_S)).api]
        except (ServerOffline, asyncio.TimeoutError):
            return "no answer"
        except Exception:  # one odd program on a port must not hide the others; picking it shows the reason
            return ""
    near = [s for s in servers.values() if _is_private(urlsplit(s["url"]).hostname) and not s.get("api_key_env")]
    return dict(zip([s["name"] for s in near], await asyncio.gather(*map(kind, near)), strict=True))


async def unload_now(server, model=None):
    async with _session(server) as session:
        return await unload(session, server, model)


async def load_now(server, model):
    """Every server here loads a model when a request names it, so ask for a single token."""
    body = {"model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1}
    async with _session(server) as session:
        code, data = await _call(session, "POST", server["url"] + "/chat/completions", body, READ_TIMEOUT_S)
    if code != 200:
        raise LLMError(f"'{server['name']}' could not load the model. {_error_text(code, json.dumps(data))}")


def run_sync(coro):
    """Run a coroutine from a node. ComfyUI's executor already runs a loop in this thread, so use another one.

    Blocking here is deliberate: an async node would let ComfyUI start a sampler while the LLM holds the VRAM.
    """
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coro).result()
