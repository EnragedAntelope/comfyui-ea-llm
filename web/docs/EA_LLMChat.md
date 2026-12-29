# EA LLM Chat

Sends your prompt to an LLM server and returns the answer. The model loads when needed and is unloaded afterwards.

1. Check the **server**. A new node picks one that answers. The list shows its type, or "no answer" if it is off. If yours is missing, press **+ Server**.
2. Pick a **model**. If only one is offered or loaded, it is chosen already. If the list is empty, start the server and press **Refresh**.
3. Pick a **task**: *prose* for Flux, Qwen-Image, Krea and video models, *tags* for Illustrious, Pony and other anime
   SDXL models. Then type an idea in **prompt**, or connect an image for a *Describe image* task.
4. Connect **text** to your text encoder and run.

The **info** output is a run report for troubleshooting: time, tokens per second, free VRAM and RAM, and settings.
Hover over the status line to read it.

| Problem | Fix |
|---|---|
| "No answer from server" | Start the server, or check its address |
| "has no model named" | Press **Refresh** and pick a model from the list |
| "used all of max_tokens" | Raise **max_tokens** |
| The answer repeats itself | Raise **repeat_penalty** to 1.1, or **presence_penalty** to 1 on Infernix and Ollama |
| Another node must read the answer | Set **output_format** to JSON, and list the fields in **json_schema** |
| "NOT valid JSON" in the status line | Raise **max_tokens**, or try another model |
| The answer never changes | Set **seed** to *randomize* |
| The server refuses a field | Remove it in **extra_params**: `{"seed": null}` |
| "NOT unloaded" in the status line | The reason follows it. Press **Unload** to try again |
