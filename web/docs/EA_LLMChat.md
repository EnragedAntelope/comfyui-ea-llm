# EA LLM Chat

Sends your prompt to an LLM server and returns the answer. The model loads when needed and is unloaded afterwards.

1. Pick a **server**. If yours is missing, press **+ Server**.
2. Pick a **model**. If the list is empty, start the server and press **Refresh**.
3. Type an idea in **prompt**, or connect an image and choose *Describe image as prompt*.
4. Connect **text** to your text encoder and run.

| Problem | Fix |
|---|---|
| "No answer from server" | Start the server, or check its address |
| "used all of max_tokens" | Raise **max_tokens** |
| The answer never changes | Set **seed** to *randomize* |
| The server refuses a field | Remove it in **extra_params**: `{"seed": null}` |
| "NOT unloaded" in the status line | The reason follows it. Press **Unload** to try again |
