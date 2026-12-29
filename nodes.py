import base64
import ctypes
import io as bytes_io
import json
import logging
import os

import comfy.model_management as mm
import folder_paths
import numpy as np
import psutil
import torch
from comfy_api.latest import io
from PIL import Image

from . import llm_client as llm

SERVERS_FILE = os.path.join(folder_paths.get_system_user_directory("ea_llm"), "servers.json")
PICK_MODEL = "(pick a model)"
MAX_IMAGES = 16
CATEGORY = "EA/LLM"

_PROMPT_RULES = (
    "Describe only what is visible, in concrete words: name things exactly, and say how light and colour behave "
    "instead of naming moods. State what is there, never what is absent. "
    "Reply with the prompt text only: no title, no notes, no quotation marks, no markdown."
)
_TAG_RULES = (
    "Write 20 to 40 short Danbooru-style tags in lowercase: no sentences and no repeats. Use spaces inside a tag, not "
    "underscores, and put a comma after every tag. Order: number of people or main subject, named characters, appearance, clothing, pose "
    "and expression, setting, light, framing, medium. Add no quality, score or rating tags unless the user gave them. "
    "Reply with the tags only, on one line, in the form: tag one, tag two, tag three. "
    "No title, no notes, no quotation marks, no markdown."
)
TASKS = {
    "Enhance image prompt (prose)": (
        "You write prompts for text-to-image models. Rewrite the user's idea as one flowing paragraph of 80 to 180 "
        "words. Keep every subject, count, name, colour and quoted text the user gave, and put the main subject first. "
        "Add what they left open: pose and expression, clothing or surface detail, setting, light direction and "
        "quality, framing and viewpoint, and the medium if they named one. " + _PROMPT_RULES
    ),
    "Enhance image prompt (tags)": (
        "You write prompts for text-to-image models that were trained on tags. Turn the user's idea into tags. Keep "
        "every subject, count, name and colour the user gave. Copy a tag the user put in parentheses with a number "
        "exactly as written, parentheses included, and never add such numbers yourself. "
        "Add fitting tags for what they left open. " + _TAG_RULES
    ),
    "Enhance video prompt (prose)": (
        "You write prompts for text-to-video models. Rewrite the user's idea as one paragraph of 80 to 180 words "
        "covering a single continuous shot. Keep everything the user gave. Say what moves, in what order and how "
        "fast, then the camera movement, then the setting and light. " + _PROMPT_RULES
    ),
    "Describe image (prose)": (
        "Look at the image and write one paragraph of 80 to 180 words that a text-to-image model could use to "
        "recreate it: subject, pose, clothing, setting, light, colours, framing and medium. If the user adds a "
        "request, apply it. " + _PROMPT_RULES
    ),
    "Describe image (tags)": (
        "Look at the image and list the tags a text-to-image model could use to recreate it. Tag only what is "
        "visible. If the user adds a request, apply it. " + _TAG_RULES
    ),
    "Custom (instructions only)": "",
}


def _server_names():
    try:
        return list(llm.load_servers(SERVERS_FILE))
    except llm.LLMError as e:
        logging.warning("[EA LLM] %s", e)
        return ["(servers.json has an error)"]


def _image_urls(images, max_side):
    """Re-encode in memory: smaller, and no file, path or metadata reaches the server."""
    if images is None:
        return []
    if len(images) > MAX_IMAGES:
        raise llm.LLMError(f"{len(images)} images is too many for one request. The limit is {MAX_IMAGES}.")
    urls = []
    for image in images:
        pixels = (image.cpu().numpy()[..., :3] * 255).clip(0, 255).astype(np.uint8)
        picture = Image.fromarray(pixels)
        picture.thumbnail((max_side, max_side))
        buffer = bytes_io.BytesIO()
        picture.save(buffer, "JPEG", quality=92)
        urls.append("data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode())
    return urls


def _free_comfy_vram():
    mm.unload_all_models()
    mm.soft_empty_cache()


def _free_memory():
    """Free bytes on this computer, counting every program and not only ComfyUI."""
    free = {}
    try:
        free["VRAM"] = _free_vram()
    except Exception as e:  # not an NVIDIA GPU, or an unusual driver: the report goes without it
        logging.debug("[EA LLM] VRAM not measured: %s", e)
    free["RAM"] = psutil.virtual_memory().available
    return free


def _free_vram():
    """Ask the NVIDIA driver. On Windows, torch.cuda.mem_get_info ignores what other programs use."""
    class Memory(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    uuid = f"GPU-{torch.cuda.get_device_properties(mm.get_torch_device()).uuid}".encode()
    nvml = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
    gpu, memory = ctypes.c_void_p(), Memory()
    for code in (nvml.nvmlInit_v2(), nvml.nvmlDeviceGetHandleByUUID(uuid, ctypes.byref(gpu)),
                 nvml.nvmlDeviceGetMemoryInfo(gpu, ctypes.byref(memory))):
        if code:
            raise OSError(f"NVML error {code}")
    return memory.free


def _server_input():
    names = _server_names()
    return io.Combo.Input("server", options=names, default=names[0],
                          tooltip="Which LLM server to use. Add one with '+ Server' on the EA LLM Chat node. "
                                  "Only this name is saved in the workflow, never the address or a key.")


class EALLMChat(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="EA_LLMChat",
            display_name="EA LLM Chat",
            category=CATEGORY,
            description="Improve a prompt, describe an image or ask anything, using your own LLM server. "
                        "Loads the model when needed and can unload it as soon as the answer is in.",
            search_aliases=["prompt enhancer", "image to prompt", "caption", "danbooru tags", "vlm", "local llm", "infernix", "lm studio",
                            "ollama", "llama.cpp", "llama-swap", "strata", "basalt", "openai", "openrouter"],
            has_intermediate_output=True,
            inputs=[
                # prompt stays the first text input, so a bypassed node passes it through.
                io.String.Input("prompt", multiline=True, default="", placeholder="Your idea or question",
                                dynamic_prompts=True, tooltip="What to send to the model."),
                io.Combo.Input("task", options=list(TASKS), default=next(iter(TASKS)),
                               tooltip="Prose suits models that read sentences, such as Flux, Qwen-Image, Krea and video "
                                       "models. Tags suit models trained on tags, such as Illustrious, NoobAI, Pony and "
                                       "other anime SDXL models. Custom uses only your own instructions."),
                io.String.Input("instructions", multiline=True, default="",
                                placeholder="Extra instructions (optional)",
                                tooltip="Added after the task's instructions, or used alone with the Custom task."),
                _server_input(),
                io.Combo.Input("model", options=[PICK_MODEL], default=PICK_MODEL,
                               tooltip="Models the selected server offers. The server loads it when the node runs."),
                io.Combo.Input("thinking", options=["off", "model default", "low", "medium", "high"], default="off",
                               tooltip="How much the model reasons first. Off is fastest and is enough for prompts. "
                                       "Some models always think a little."),
                io.Float.Input("temperature", default=0.7, min=-1.0, max=2.0, step=0.05,
                               tooltip="Higher is more varied. -1 leaves it to the server."),
                io.Int.Input("max_tokens", default=4096, min=1, max=131072,
                             tooltip="Longest answer allowed, thinking included."),
                io.Int.Input("seed", default=0, min=0, max=2**31 - 1, control_after_generate=True,
                             tooltip="Same seed and settings: ComfyUI reuses the last answer. "
                                     "Set to randomize for a new answer on every run."),
                io.Boolean.Input("unload_after", default=True, label_on="unload model", label_off="keep loaded",
                                 tooltip="Unload the model and wait until its memory is free before the next node runs. "
                                         "Also happens if the run fails or you cancel it."),
                io.Boolean.Input("free_comfy_vram", default=True, label_on="yes", label_off="no", advanced=True,
                                 tooltip="Clear ComfyUI's own models from VRAM first, so the LLM fits. "
                                         "Skipped when the LLM is already loaded."),
                io.Float.Input("top_p", default=-1.0, min=-1.0, max=1.0, step=0.05, advanced=True,
                               tooltip="Pick only from the likeliest words that add up to this share. "
                                       "Lower is safer. -1 leaves it to the server."),
                io.Int.Input("top_k", default=-1, min=-1, max=1000, advanced=True,
                             tooltip="Pick only from this many likeliest words. -1 leaves it to the server. "
                                     "OpenAI refuses this field."),
                io.Float.Input("min_p", default=-1.0, min=-1.0, max=1.0, step=0.01, advanced=True,
                               tooltip="Drop words less likely than this share of the best one. 0.05 suits a high "
                                       "temperature. -1 leaves it to the server. OpenAI refuses this field."),
                io.Float.Input("presence_penalty", default=0.0, min=-2.0, max=2.0, step=0.1, advanced=True,
                               tooltip="Above 0 discourages repetition. Try 0.5 to 1.5 if an answer loops."),
                io.Float.Input("frequency_penalty", default=0.0, min=-2.0, max=2.0, step=0.1, advanced=True,
                               tooltip="Like presence_penalty, but grows each time a word is used again. High values "
                                       "break up normal sentences; try 0.2 to 0.6."),
                io.Float.Input("repeat_penalty", default=0.0, min=0.0, max=2.0, step=0.05, advanced=True,
                               tooltip="Above 1 discourages repetition; 1.05 to 1.2 is usual and 1 is none. "
                                       "0 leaves it to the server. Infernix and Ollama do not have it: use "
                                       "presence_penalty there. OpenAI refuses this field."),
                io.Combo.Input("output_format", options=["text", "JSON"], default="text", advanced=True,
                               tooltip="JSON makes the answer one JSON object that other nodes can read. The status "
                                       "line says so if the model fails at it. Works with every task."),
                io.String.Input("json_schema", multiline=True, default="", advanced=True,
                                placeholder="JSON schema (optional, used when output_format is JSON)",
                                tooltip="Which fields the JSON must have. Example: "
                                        '{"type": "object", "properties": {"title": {"type": "string"}}, '
                                        '"required": ["title"]}'),
                io.Int.Input("max_image_side", default=1536, min=256, max=4096, step=64, advanced=True,
                             tooltip="Images are shrunk to this many pixels on the long side before sending. "
                                     "Smaller is faster and needs less memory; larger shows fine detail."),
                io.String.Input("extra_params", multiline=True, default="", advanced=True,
                                placeholder='{"stop": ["###"]}',
                                tooltip="Any other request field as JSON: stop, logit_bias, top_a... "
                                        "Use null to remove a field your server refuses."),
                io.Image.Input("images", optional=True,
                               tooltip="One image or a batch, for models that can see. Sent without metadata."),
            ],
            outputs=[
                io.String.Output("text", tooltip="The answer, ready for a text encoder."),
                io.String.Output("thinking_text", display_name="thinking", tooltip="The model's reasoning, if any."),
                io.String.Output("info", tooltip="Run report for troubleshooting: server, model, time, tokens per second, "
                                         "free VRAM and RAM, and the settings sent. Connect Preview as Text to read "
                                         "it, or hover over the status line on the node."),
            ],
        )

    @classmethod
    def validate_inputs(cls, server=None, model=None):
        # Naming both here also stops ComfyUI from comparing them with its startup lists. Linked inputs arrive as None.
        if model == PICK_MODEL or model == "":
            return "Pick a model on the EA LLM Chat node."
        return True

    @classmethod
    def execute(cls, prompt, task, instructions, server, model, thinking, temperature, max_tokens, seed,
                unload_after, free_comfy_vram, top_p, top_k, min_p, presence_penalty, frequency_penalty,
                repeat_penalty, output_format, json_schema, max_image_side, extra_params, images=None):
        urls = _image_urls(images, max_image_side)
        if not prompt.strip() and not urls:
            raise llm.LLMError("The prompt is empty.")
        if task.startswith("Describe") and not urls:  # the model would make an image up
            raise llm.LLMError("Connect an image to describe, or pick another task.")
        body = llm.build_body(
            model, prompt, "\n\n".join(filter(None, [TASKS[task], instructions.strip()])), urls,
            thinking, temperature, max_tokens, seed, top_p, top_k, min_p, presence_penalty, frequency_penalty,
            repeat_penalty, output_format, json_schema, extra_params,
        )
        try:
            reply, info = llm.run_sync(llm.run_chat(
                llm.get_server(SERVERS_FILE, server), body, unload_after,
                interrupted=mm.processing_interrupted,
                before_load=_free_comfy_vram if free_comfy_vram else lambda: None,
                free_memory=_free_memory,
            ))
        except llm.Cancelled:
            mm.throw_exception_if_processing_interrupted()
            raise
        if task.endswith("(tags)") and output_format == "text":
            reply.text = llm.tidy_tags(reply.text)
        # A JSON string, because ComfyUI's job list counts every dict here as an output file.
        shown = json.dumps({"text": reply.text, "info": info})
        return io.NodeOutput(reply.text, reply.thinking, info, ui={"ea_llm": [shown]})


class EALLMUnload(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        kind = io.MatchType.Template("value")
        return io.Schema(
            node_id="EA_LLMUnload",
            display_name="EA LLM Unload",
            category=CATEGORY,
            description="Unloads every model on an LLM server when the value passes through. Place it after several "
                        "EA LLM Chat nodes set to 'keep loaded', and before the sampler.",
            search_aliases=["free vram", "unload model", "infernix", "lm studio", "ollama", "strata", "basalt"],
            inputs=[
                io.MatchType.Input("value", template=kind, tooltip="Anything. It comes out unchanged."),
                _server_input(),
            ],
            outputs=[io.MatchType.Output(template=kind, id="passed", display_name="value", tooltip="The same value.")],
        )

    @classmethod
    def validate_inputs(cls, server=None):
        return True

    @classmethod
    def execute(cls, value, server):
        try:
            llm.run_sync(llm.unload_now(llm.get_server(SERVERS_FILE, server)))
        except llm.ServerOffline as e:  # a stopped server holds no memory, so the workflow can go on
            logging.warning("[EA LLM] Nothing to unload. %s", e)
        return io.NodeOutput(value)
