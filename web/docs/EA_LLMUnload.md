# EA LLM Unload

Passes any value through unchanged, and unloads every model on the chosen LLM server before the next node runs.

Use it after several EA LLM Chat nodes set to *keep loaded*. Put it on the wire that leads to the sampler, for example
between the last answer and the text encoder.

It unloads models that other programs loaded on that server too.
