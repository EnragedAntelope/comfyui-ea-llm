import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const CHAT = "EA_LLMChat";
const NODES = [CHAT, "EA_LLMUnload"];
const PICK_MODEL = "(pick a model)"; // same text as PICK_MODEL in nodes.py
const PREVIEW_HEIGHT = 150;

async function post(path, body) {
    const response = await api.fetchApi(`/ea_llm/${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error ?? `ComfyUI answered HTTP ${response.status}`);
    return data;
}

// A workflow with many nodes asks each server once, not once per node.
const recent = new Map();
function fetchModels(server, fresh) {
    if (fresh || !recent.has(server)) {
        recent.set(server, post("models", { server }));
        setTimeout(() => recent.delete(server), 3000);
    }
    return recent.get(server);
}

const widget = (node, name) => node.widgets?.find((w) => w.name === name);

function toast(severity, detail) {
    app.extensionManager.toast.add({ severity, summary: "EA LLM", detail, life: 6000 });
}

function allNodes() {
    const graphs = [app.graph, ...(app.graph.subgraphs?.values() ?? [])];
    return graphs.flatMap((g) => g.nodes ?? []).filter((n) => NODES.includes(n.comfyClass));
}

async function refresh(node, fresh = false) {
    const ui = node.eaLLM;
    const server = widget(node, "server").value;
    const model = widget(node, "model");
    ui.status.textContent = "Checking server...";
    let data;
    try {
        data = await fetchModels(server, fresh);
    } catch (error) {
        if (server !== widget(node, "server").value) return;
        ui.status.textContent = error.message;
        model.options.values = [model.value]; // not the previous server's list
        return;
    }
    if (server !== widget(node, "server").value) return; // switched while waiting
    const ids = data.models.map((m) => m.id);
    const known = model.value === PICK_MODEL || ids.includes(model.value);
    // A new array per node: the original is shared, and two nodes can use different servers.
    model.options.values = [...(known ? [] : [model.value]), ...(ids.length ? ids : [PICK_MODEL])];
    const loaded = data.models.filter((m) => m.loaded).map((m) => m.id);
    let text = loaded.length ? `loaded: ${loaded.join(", ")}` : "no model loaded";
    if (!data.can_unload) text = "ready (this server has no unload)";
    if (!known) text = `"${model.value}" is not on this server`;
    ui.status.textContent = `${data.api}: ${text}`;
    ui.status.title = "State of the selected server";
    ui.unload.disabled = !data.can_unload;
}

async function act(node, action, busyText) {
    const ui = node.eaLLM;
    const model = widget(node, "model").value;
    if (model === PICK_MODEL) return toast("warn", "Pick a model first.");
    ui.load.disabled = ui.unload.disabled = true;
    ui.status.textContent = busyText;
    try {
        await post(action, { server: widget(node, "server").value, model });
    } catch (error) {
        toast("error", error.message);
    }
    ui.load.disabled = ui.unload.disabled = false;
    await refresh(node, true);
}

async function addServer(node) {
    const { dialog } = app.extensionManager;
    const url = await dialog.prompt({
        title: "Add an LLM server",
        message: "Address, for example 192.168.1.20:1234 or https://example.com/v1. Do not put a key in it.",
    });
    if (!url) return;
    const name = await dialog.prompt({
        title: "Name this server",
        message: "Workflows save this name, not the address.",
        defaultValue: "My LLM server",
    });
    if (!name) return;
    try {
        const { servers } = await post("servers", { url, name });
        for (const n of allNodes()) widget(n, "server").options.values = [...servers];
        const server = widget(node, "server");
        server.value = servers.at(-1); // as stored: trimmed and shortened
        server.callback?.(server.value);
    } catch (error) {
        toast("error", error.message);
    }
}

function button(label, title, onClick) {
    const element = document.createElement("button");
    element.type = "button";
    element.textContent = label;
    element.title = title;
    element.style.cssText =
        "padding:3px 8px;border-radius:4px;border:1px solid var(--border-color);cursor:pointer;" +
        "background:var(--comfy-input-bg);color:var(--input-text);font:inherit";
    element.addEventListener("click", onClick);
    return element;
}

function buildPanel(node) {
    const panel = document.createElement("div");
    panel.style.cssText = "display:flex;flex-direction:column;gap:4px;font:12px sans-serif;color:var(--input-text)";
    const row = document.createElement("div");
    row.style.cssText = "display:flex;gap:4px;flex-wrap:wrap";
    const status = document.createElement("div");
    status.setAttribute("role", "status");
    status.style.cssText = "overflow-wrap:anywhere;flex:none;min-height:15px";
    const output = document.createElement("textarea");
    output.readOnly = true;
    output.setAttribute("aria-label", "Last answer");
    output.title = "The last answer. Not saved in the workflow";
    output.placeholder = "The answer appears here after a run";
    output.style.cssText =
        "flex:1;min-height:60px;resize:none;border:none;border-radius:4px;padding:6px;font:inherit;" +
        "background:var(--comfy-input-bg);color:var(--input-text)";
    const load = button("Load", "Load the selected model now. Does not clear ComfyUI models from VRAM first", () => act(node, "load", "Loading the model..."));
    const unload = button("Unload", "Free the selected model's memory now", () => act(node, "unload", "Unloading..."));
    row.append(
        load,
        unload,
        button("Refresh", "Read the server's model list again", () => refresh(node, true)),
        button("+ Server", "Add another LLM server", () => addServer(node))
    );
    panel.append(row, status, output);
    node.eaLLM = { status, output, load, unload };
    const dom = node.addDOMWidget("ea_llm_panel", "ea_llm_panel", panel, {
        serialize: false, // not in the queued prompt
        getMinHeight: () => PREVIEW_HEIGHT,
    });
    dom.serialize = false; // and not in the saved workflow, so answers are never shared by accident
}

app.registerExtension({
    name: "EA.LLM",
    nodeCreated(node) {
        if (node.comfyClass !== CHAT) return;
        buildPanel(node);

        const server = widget(node, "server");
        const callback = server.callback;
        server.callback = function () {
            callback?.apply(this, arguments);
            refresh(node);
        };

        const onExecuted = node.onExecuted;
        node.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const last = message?.ea_llm?.at(-1);
            if (!last) return;
            const { text, info } = JSON.parse(last);
            node.eaLLM.output.value = text;
            node.eaLLM.status.textContent = info.split("\n")[0];
            node.eaLLM.status.title = info; // hover for the full report
        };

        // After this turn, so a node from a saved workflow has its own server and model by now.
        setTimeout(() => refresh(node), 0);
        node.setSize([Math.max(node.size[0], 400), Math.max(node.size[1], node.computeSize()[1])]);
    },
});
