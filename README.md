# EA LLM for ComfyUI

Turn a short idea into a full prompt with your own LLM server, then get your VRAM back before the sampler starts.

![EA LLM Chat turning "a red fox in fresh snow" into a full prompt](docs/ea-llm-chat.png)

- **One node does it.** Pick a server, pick a model, run. The model loads by itself.
- **Unloads at once, and checks.** The next node starts only after the server confirms the model is gone. This also happens when a run fails or you cancel it.
- **Private.** No telemetry and no extra Python packages. Prompts go only to the server you pick, and answers are not saved in the workflow.

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/EnragedAntelope/comfyui-infernix
```

Restart ComfyUI. The nodes are under **EA/LLM**. Open **Workflow > Browse Templates** for an example, or load
[enhance_prompt.json](example_workflows/enhance_prompt.json).

## Servers

| Server | Usual address | Unload |
|---|---|---|
| LM Studio | `localhost:1234` | yes |
| Infernix launcher | `localhost:1235` | yes |
| Ollama | `localhost:11434` | yes |
| llama.cpp (router mode) | `localhost:8080` | yes |
| llama-swap | `localhost:8080` | yes |
| Any other OpenAI-compatible API | add it | no, the node tells you |

The kind of server is detected for you. Press **+ Server** on the node to add one, for example `192.168.1.20:1234`.
Plain `http://` is accepted only for your own network; servers on the internet need `https://`.

**Infernix on another computer:** in its launcher, turn on **Settings > Launcher server > llama.cpp endpoints**, or it
refuses the unload.

## Nodes

**EA LLM Chat** enhances an image or video prompt, describes an image as a prompt, or follows your own instructions.

- **Load**, **Unload** and **Refresh** act right away, without running the workflow.
- **unload_after** is on by default. For several LLM nodes in a row, set them to *keep loaded* and end with EA LLM Unload.
- **seed** on *fixed* reuses the last answer without calling the model again. *Randomize* gives a new one every run.
- To skip the node with Bypass, connect the prompt from a text node. It then passes through unchanged.
- **info** is a run report: time, tokens per second, free VRAM and RAM, settings sent. Hover over the status line to read
  it. Errors from the model include it too. Your prompt, the answer, the server's address and your key are left out.
- **Show advanced inputs** has top_p, top_k, min_p, presence_penalty and the image size limit. Untouched, they are left
  to the server.
- **extra_params** takes any other request field as JSON: `{"stop": ["###"], "response_format": {"type": "json_object"}}`.
- **Context length** is set in the server, not here. A smaller one needs less VRAM.

**EA LLM Unload** passes any value through and unloads everything on the chosen server.

## API keys

Local servers usually need none. If yours does, put the key in an environment variable, then name that variable in
`ComfyUI/user/__ea_llm/servers.json`:

```json
{
  "servers": [
    { "name": "My cloud", "url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY" }
  ]
}
```

The list replaces the built-in one, so keep the servers you use. Restart ComfyUI after setting the variable. The key is
never shown, logged, saved in a workflow or sent to the browser, and ComfyUI does not serve that folder.

## Good to know

- Some models always think a little, even with thinking off. The node says so. If an answer is cut off, raise **max_tokens**.
- **free_comfy_vram** (advanced) clears ComfyUI's own models first so the LLM fits. ComfyUI reloads them afterwards.
- Anyone who can open your ComfyUI can use the servers you added. Only the computer it runs on can add new ones.

MIT license. Bugs and ideas: [issues](https://github.com/EnragedAntelope/comfyui-infernix/issues).
