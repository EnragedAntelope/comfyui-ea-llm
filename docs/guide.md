# EA LLM guide

Everything beyond the [README](../README.md). For a table of common problems, open the help of the EA LLM Chat node in ComfyUI, or
[read it here](../web/docs/EA_LLMChat.md).

## Using the nodes

**EA LLM Chat**

- **task** says what comes out. *Prose* is one paragraph, for models that read sentences: Flux, Qwen-Image, Krea and video
  models. *Tags* is a comma-separated list, for models trained on tags: Illustrious, NoobAI, Pony and other anime SDXL
  models. Quality and score tags differ per model, so ask for yours in **instructions**, for example
  `Start with: masterpiece, best quality`. The node removes repeated tags, stops at 60, and escapes parentheses in names
  such as `saber \(fate\)`, which ComfyUI would otherwise read as a weight.
- **Load**, **Unload** and **Refresh** act right away, without running the workflow.
- **seed** on *fixed* reuses the last answer without calling the model again. *Randomize* gives a new one every run.
- To skip the node with Bypass, connect the prompt from a text node. It then passes through unchanged.
- **free_comfy_vram** (advanced) clears ComfyUI's own models first so the LLM fits. ComfyUI reloads them afterwards.
  It is skipped for servers on the internet.
- **info** is a run report: time, tokens per second, free VRAM and RAM, settings sent. Hover over the status line to read
  it. Your prompt, the answer, the server's address and your key are left out. A failed run also shows the server's own
  error message, which can quote your request, so read it before you share it.

**EA LLM Unload** passes any value through and unloads everything on the chosen server.

## Adding servers

Press **+ Server** on the node, for example with `192.168.1.20:1234`. Plain `http://` is accepted only for your own
network; servers on the internet need `https://`.

**Infernix on another computer:** in its launcher, turn on **Settings > Launcher server > llama.cpp endpoints**, or it
refuses the unload.

### API keys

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

## LoRA, context length and memory settings

Servers fix these when a model loads, so a request cannot change them. Save them once in the server, then pick that model
in the node.

- **Infernix:** in the launcher, add a configuration to the model, give it an alias, and set the LoRA and context there.
  Press **Refresh** on the node and the alias is in the list. A small context needs much less VRAM than the default.
- **LM Studio:** set the context length in the model's default load settings.

## Thinking models

Thinking is kept out of the answer and goes to its own output, also when the server does not recognise the model's format.
DeepSeek, Qwen, GLM, Mistral, Gemma, gpt-oss, Muse, Cohere, Kimi, Granite, Seed, Hunyuan, MiniMax and Apriel styles are
known.

Some models always think a little, even with thinking off. The node says so. If an answer is cut off, raise **max_tokens**.

## JSON output

Under *Show advanced inputs*, set **output_format** to *JSON*, and describe the fields in **json_schema** if you need
exact ones. The status line tells you if the answer is not valid JSON.

## Sampling settings

*Show advanced inputs* also has top_p, top_k, min_p, three repetition penalties and the image size limit. Untouched, they
are left to the server. Infernix has no repeat_penalty, and Ollama has no repeat_penalty, top_k or min_p here. If you set
one anyway, the status line tells you it was not sent.

**extra_params** takes any other request field as JSON: `{"stop": ["###"]}`.

## Privacy and security

- Only a server's name is saved in the workflow, never its address or key.
- To show server types in the list, the node sends a few small requests, without any prompt, to the servers on your list
  that are on your own network. A server on the internet, or one with an API key, is contacted only when you pick it.
- Images are shrunk and sent without metadata.
- Anyone who can open your ComfyUI can use the servers you added. Only the computer it runs on can add new ones, opened as
  `http://localhost` or `http://127.0.0.1` and not through a proxy. Elsewhere, such as in Docker, edit `servers.json`.
