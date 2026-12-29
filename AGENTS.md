# AGENTS.md - comfyui-ea-llm

ComfyUI nodes that call OpenAI-compatible LLM servers, mainly for prompt enhancement, and unload the model right after.
Users read `README.md` and `docs/guide.md`; this file is for whoever changes the code.

## Current state

_Last verified: 2026-12-28_

- **Status:** main is v0.2.0. Registry state: `https://api.comfy.org/nodes/comfyui-ea-llm`.
- **Works:** both nodes, the panel buttons, server types in the list, JSON output, detection and unload. Checked in a browser with Nodes 2.0 on and off, and
  against real Infernix (Muse Glimmer NVFP4: text, image, JSON, unload, cancel during a load), real LM Studio (text, image, JSON,
  repeat_penalty, cancel) and real Ollama 0.40.26 (text, image, JSON, cancel, both unload paths).
- **In progress:** nothing.
- **Known gaps:** llama.cpp and llama-swap are tested only against `tests/fakes.py`, not the real programs. Strata and Basalt
  passed with their real servers and built-in mock engine (chat, unload, cancel, reload), but not with a real model.
  No live text streaming on the node. KoboldCpp, text-generation-webui, TabbyAPI, vLLM, NInfer and RustingStrata have no
  unload support here (RustingStrata has a route, but its status after an unload is unclear). Context length is not offered: only LM Studio takes it over its API.
- **Deep docs:** `docs/guide.md` (for users).

## Commands

```
pip install aiohttp pytest ruff
pytest tests
ruff check .
```

Run `pytest tests`, not bare `pytest`: the root `__init__.py` needs ComfyUI, and `tests/pytest.ini` keeps pytest away from it.

## Layout

- `llm_client.py`: everything that talks to servers. No ComfyUI imports.
- `nodes.py`: the two V3 nodes. `routes.py`: what the panel buttons call. `web/ea_llm.js`: the panel.
- `README.md` is the pitch and stays short; details for users go in `docs/guide.md`.
- `web/docs/`: in-app help, one file per node ID. `tests/fakes.py`: a stand-in for each server.

## Decisions to keep

- **`execute` blocks on purpose.** An async node lets ComfyUI start a sampler while the LLM still holds the VRAM.
- **Unload means confirmed.** Send the command, then poll until the server stops listing the model.
- **Unload runs in `finally`**, so failure and cancel free the memory too. For LM Studio a short `ttl` covers a load that
  is cancelled halfway and finishes later.
- **LM Studio answers unknown routes with HTTP 200 and an error body.** Detect servers by content, never by status code.
- **Infernix has two unload routes.** `/models/unload` names the model but is off by default (404). `/launcher/api/unload`
  always answers this computer but unloads whatever is loaded, so it is used only after checking which model that is.
- **Strata and Basalt copy llama.cpp's model list**, so they are told apart by `service` in `/health`; PolyStrata and
  Caldera send the same names. Strata has only `/unload`, Basalt has `/models/unload`. Both answer 409 while a request,
  also one just cancelled, is winding down, so `unload` asks again until the time limit.
- **"Thinking off" is a request, not a guarantee.** Some models refuse `reasoning_effort: "none"` (HTTP 400, retried
  without it) and Muse Glimmer on Infernix thinks at "low" anyway. The info line reports both.
- **Sampling options are sent only when changed.** Servers tune their own defaults per model, and OpenAI refuses unknown
  fields such as `top_k`. `presence_penalty` is the only repetition control that all of them accept.
- **Servers drop settings silently.** Infernix answers 200 to `repeat_penalty` and ignores it (it refuses `repetition_penalty`
  with 400); Ollama's `/v1` ignores `repeat_penalty`, `top_k` and `min_p`; LM Studio obeys only the name `repeat_penalty`.
  `fit_body` leaves out what a server lacks, and the info line names it. An HTTP 200 does not prove a setting works: compare
  answers at temperature 0.
- **LM Studio refuses `json_object`** (HTTP 400), so "JSON" without a schema is sent there as a schema that allows any object.
- **Thinking is split again here** even when the server did it: servers miss formats they do not know. The list in
  `llm_client.py` follows vLLM's `vllm/reasoning` parsers; look there first for a new model. Tags that are ordinary words
  (`<reason>`) count only at the start, so XML answers survive. Keep the looping-model speed test: a lazy regex without a
  closing tag took 17 s, and so did opening tags after the last closing one. A stray closing tag makes everything before
  it thinking, unless only the end of the answer follows: a leaked thought in a prompt is worse than losing an answer that
  quotes `</think>`. Once the thinking is out, by the server or here, the ordinary-word tags belong to the answer. Thoughts without any marker cannot be told from an answer and are left in.
- **Server types are display labels** (`options.getOptionLabel` on the widget), never part of the saved value. `detect`
  contacts only private-network servers without an API key, so opening a workflow does not send keys around to fill a list.
- **A node picks a server or model by itself only while nothing is chosen:** the model still says "(pick a model)", or an
  Unload node is brand new. It never changes a choice, and never picks an internet server or one with a key.
- **Publishing is skipped while the repo is private.** The registry would list a repo that nobody can open.
- **Tag answers are cleaned in code (`tidy_tags`).** Small models repeat tags, never stop, and drop or misplace parentheses,
  whatever the instructions say. Never put an example weight in the instructions: it shows up in answers.
- **Free VRAM comes from the NVIDIA driver (NVML).** On Windows `torch.cuda.mem_get_info` ignores other programs, such as
  the LLM server. VRAM and RAM are reported only when the server runs on this computer.
- **The run report must not hold the prompt, the answer, an address or a key.** Users paste it into issues; a test checks it.
  Settings that are text or lists are only named, because `extra_params` can hold anything.
- **EA LLM Unload lets the workflow go on if the server is off** (nothing to free) and stops it if an unload really fails.
- **LoRA, context and memory settings stay out of the node.** Servers fix them at load time. On Infernix a named launcher
  configuration has its own model ID, so it is picked like any model. The node never writes to a server's settings.
- **Security rules:** server addresses come only from `servers.json`, never from a workflow; adding one needs a request
  from this computer, with a local address in `Host` and no proxy header (DNS rebinding and tunnels look local); no redirects; keys only by environment variable name; routes return names, never addresses.
- **Answers are never saved in the workflow.** The panel widget needs `serialize: false` in its options (queued prompt) and
  `serialize = false` on the widget (saved file).

## Testing against real servers

Check free VRAM and the ComfyUI queue right before loading a model, and unload it after. Infernix sized with `auto` takes
nearly all free VRAM while loaded. An answer that takes about 1 ms (a fake server) can reach the browser before it knows
the job, so the panel stays blank: give fakes a delay in browser tests.
