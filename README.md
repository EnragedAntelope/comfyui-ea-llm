# EA LLM for ComfyUI

**One GPU? Let your LLM and your image model take turns.** Type a short idea, your own local LLM turns it into a full
prompt, and its VRAM is free again before the sampler starts.

Works with **LM Studio, Ollama, llama.cpp, llama-swap, Strata, Basalt, Infernix** and any OpenAI-compatible API.

![EA LLM Chat turning "a red fox in fresh snow" into a full prompt](docs/ea-llm-chat.png)

- **All your VRAM for each step.** The node clears ComfyUI's models, runs the LLM, unloads it, and waits until the server
  confirms it is gone. Failed and cancelled runs clean up too.
- **Or keep it loaded.** Enough VRAM for both, or the LLM runs on another computer? One switch turns unloading off.
- **One node, no setup.** It finds the LLM server on its usual local port by itself. Pick a model and run.
- **Prose or tags.** Full sentences for Flux, Qwen-Image and video models, or Danbooru-style tags for Illustrious, Pony
  and other anime SDXL models. Start from an idea or an image, or write your own instructions.
- **Clean answers out.** The model's thinking is split off, and JSON output is there when another node needs exact fields.
- **Private.** No telemetry, no extra Python packages. Prompts go only to the server you pick, and answers are not saved
  in the workflow.

## Install

In ComfyUI Manager, search for **EA LLM**. Or:

```
cd ComfyUI/custom_nodes
git clone https://github.com/EnragedAntelope/comfyui-ea-llm
```

Restart ComfyUI.

## Your first prompt

1. Start your LLM server and add **EA LLM Chat** (under **EA/LLM**).
2. Pick a **model**. The node has already chosen a server that is running, such as `localhost:1234 - LM Studio`.
3. Type an idea, connect **text** to your text encoder, and run.

Or start from the example in **Workflow > Browse Templates**.

## Unload or keep loaded?

| Your setup | Set **unload_after** to |
|---|---|
| One GPU for everything | *unload model* (the default) |
| Several LLM nodes in a row | *keep loaded*, then one **EA LLM Unload** node before the sampler |
| Plenty of VRAM, or the LLM is on another computer | *keep loaded*, and set **free_comfy_vram** (advanced) to *no* |

## Servers

| Server | Usual address | Can unload |
|---|---|---|
| LM Studio | `localhost:1234` | yes |
| Infernix launcher | `localhost:1235` | yes |
| Ollama | `localhost:11434` | yes |
| llama.cpp (router mode) | `localhost:8080` | yes |
| llama-swap | `localhost:8080` | yes |
| [Strata](https://github.com/Niko1221/Strata), PolyStrata | `localhost:8080` | yes |
| [Basalt](https://github.com/jesdga95/basalt), Caldera | `localhost:8080` | yes |
| Any other OpenAI-compatible API, such as vLLM, KoboldCpp or NInfer | press **+ Server** | no, and the node says so |

LM Studio, Infernix and Ollama are tested with the real programs. Strata and Basalt are tested with their real servers, but
not yet with a real model. llama.cpp and llama-swap are so far tested only against simulated servers, so [reports](https://github.com/EnragedAntelope/comfyui-ea-llm/issues) are very welcome.

## More

The **[guide](docs/guide.md)** covers API keys and cloud servers, LoRA and context length, JSON output, sampling settings,
privacy details and troubleshooting.

MIT license. Bugs and ideas: [issues](https://github.com/EnragedAntelope/comfyui-ea-llm/issues).
