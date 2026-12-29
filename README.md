# EA LLM for ComfyUI

Turn a short idea into a full prompt with your own LLM server, then get your VRAM back before the sampler starts.

![EA LLM Chat turning "a red fox in fresh snow" into a full prompt](docs/ea-llm-chat.png)

- **One node does it.** Pick a server, pick a model, run. The model loads by itself.
- **Unloads at once, and checks.** The next node starts only after the server confirms the model is gone. This also happens when a run fails or you cancel it.
- **Private.** No telemetry and no extra Python packages. Prompts go only to the server you pick, and answers are not saved in the workflow.

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/EnragedAntelope/comfyui-ea-llm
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

The server list shows what answers at each address, for example `localhost:1234 - LM Studio`. Only the name is saved in the
workflow. To find out, the node sends a few small requests, without any prompt, to the servers on your list that are on your
own network. A server on the internet, or one with an API key, is contacted only when you pick it.

Press **+ Server** on the node to add one, for example `192.168.1.20:1234`.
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
- **Thinking is kept out of the answer** and goes to its own output, also when the server does not recognise the model's
  format. DeepSeek, Qwen, GLM, Mistral, Gemma, gpt-oss, Muse, Cohere, Kimi, Granite, Seed, Hunyuan and MiniMax styles are known.
- **JSON answers:** under *Show advanced inputs*, set **output_format** to *JSON*, and describe the fields in
  **json_schema** if you need exact ones. The status line tells you if the answer is not valid JSON.
- **Show advanced inputs** also has top_p, top_k, min_p, three repetition penalties and the image size limit. Untouched,
  they are left to the server. Infernix has no repeat_penalty, and Ollama has no repeat_penalty, top_k or min_p here. If
  you set one anyway, the status line tells you it was not sent.
- **extra_params** takes any other request field as JSON: `{"stop": ["###"]}`.
- **LoRA and context length** are set in the server, not here. See below.

**EA LLM Unload** passes any value through and unloads everything on the chosen server.

## LoRA, context length and memory settings

Servers fix these when a model loads, so a request cannot change them. Save them once in the server under their own model
name, then pick that name in the node's **model** list.

- **Infernix:** in the launcher, add a configuration to the model, give it an alias, and set the LoRA and context there.
  Press **Refresh** on the node and the alias is in the list. A small context needs much less VRAM than the default.
- **LM Studio:** set the context length in the model's default load settings.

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

MIT license. Bugs and ideas: [issues](https://github.com/EnragedAntelope/comfyui-ea-llm/issues).
