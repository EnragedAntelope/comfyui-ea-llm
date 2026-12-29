import asyncio
import json
import time

import llm_client as llm
import pytest
from fakes import Fake

UNLOADERS = ["infernix", "lmstudio", "ollama", "llamacpp", "llamaswap", "strata", "basalt"]


def body(model="alpha", **kw):
    return llm.build_body(model, "a fox", **kw)


def run(fake, request=None, unload_after=True, **kw):
    async def go():
        async with fake:
            return await llm.run_chat(fake.config, request or body(), unload_after, **kw)
    return asyncio.run(go())


@pytest.mark.parametrize("api", UNLOADERS)
def test_each_server_is_recognised_and_only_our_model_is_unloaded(api):
    # Infernix and Strata hold one model at a time; the others may hold someone else's as well.
    others = set() if api in ("infernix", "strata") else {"beta"}
    fake = Fake(api, loaded=others)
    reply, info = run(fake)
    assert (reply.text, reply.tokens) == ("a red fox", 7)
    assert fake.loaded == others
    summary = info.splitlines()[0]
    assert summary.startswith(llm.API_LABELS[api]) and summary.endswith("| unloaded")


@pytest.mark.parametrize("api", UNLOADERS)
def test_keep_loaded_leaves_the_model(api):
    fake = Fake(api)
    run(fake, unload_after=False)
    assert fake.loaded == {"alpha"}


def test_infernix_uses_the_exact_route_when_it_is_on():
    fake = Fake("infernix", llamacpp_api=True)
    run(fake)
    assert fake.sent("/models/unload") == [{"model": "alpha"}]
    assert not fake.sent("/launcher/api/unload")


def test_infernix_never_unloads_a_model_that_replaced_ours():
    fake = Fake("infernix", loaded=["beta"])

    async def go():
        async with fake:
            return await llm.unload_now(fake.config, "alpha")
    assert asyncio.run(go()) == []
    assert fake.loaded == {"beta"}


def test_lmstudio_unloads_every_instance_of_the_model():
    fake = Fake("lmstudio", loaded=["my-alias", "alpha"], instances={"alpha": ["my-alias", "alpha"]})
    run(fake)
    assert not fake.loaded


def test_ollama_latest_suffix_is_the_same_model():
    fake = Fake("ollama", models=["alpha:latest"])
    fake.loaded = {"alpha:latest"}

    async def go():
        async with fake:
            return await llm.unload_now(fake.config, "alpha")
    assert asyncio.run(go()) == ["alpha:latest"]


@pytest.mark.parametrize("api", ["strata", "basalt"])
def test_unload_waits_for_a_request_that_is_still_winding_down(api):
    fake = Fake(api, busy=2)
    _, info = run(fake)
    assert info.splitlines()[0].endswith("| unloaded") and not fake.loaded


def test_server_that_stays_busy_is_reported(monkeypatch):
    monkeypatch.setattr(llm, "UNLOAD_WAIT_S", 0.5)
    reply, info = run(Fake("basalt", busy=99))
    assert reply.text == "a red fox" and "NOT unloaded" in info and "busy" in info


def test_strata_image_generator_is_not_a_chat_model():
    painter = {"id": "painter", "status": {"value": "loaded"}, "architecture": {"output_modalities": ["image"]}}
    plain = {"id": "gamma", "architecture": "llama"}
    fake = Fake("strata", loaded=["alpha"], more_entries=[painter, plain])

    async def go():
        async with fake:
            return (await llm.fetch_status(fake.config)).models, await llm.unload_now(fake.config)
    assert asyncio.run(go()) == (["alpha", "beta", "gamma"], ["alpha"])


def test_unload_all():
    fake = Fake("ollama", loaded=["alpha", "beta"])

    async def go():
        async with fake:
            await llm.unload_now(fake.config)
    asyncio.run(go())
    assert not fake.loaded


def test_generic_server_says_it_cannot_unload():
    _, info = run(Fake("generic"))
    assert "no unload command" in info


def test_ignored_unload_is_reported_and_the_answer_kept(monkeypatch):
    monkeypatch.setattr(llm, "UNLOAD_WAIT_S", 0.5)
    fake = Fake("llamacpp")
    fake.unload_ignored = True
    reply, info = run(fake)
    assert reply.text == "a red fox" and "NOT unloaded" in info


def test_cancel_stops_quickly_and_still_unloads():
    fake = Fake("lmstudio", events=[{"content": "a"}, "hang"])
    started = time.monotonic()
    with pytest.raises(llm.Cancelled):
        run(fake, interrupted=lambda: time.monotonic() - started > 0.5)
    assert time.monotonic() - started < 5
    assert not fake.loaded


@pytest.mark.parametrize("events, words", [
    ([{"content": "half"}, "drop"], "middle"),
    ([{"error": {"message": "out of memory"}}], "out of memory"),
    ([{"reasoning_content": "hmm"}, "length"], "Raise max_tokens"),
    ([{"content": "<think>never closed"}, "length"], "Raise max_tokens"),
    (["stop"], "empty answer"),
    (["garbage"], "not valid JSON"),
])
def test_bad_answers_fail_clearly_and_still_unload(events, words):
    fake = Fake("infernix", events=events)
    with pytest.raises(llm.LLMError, match=words):
        run(fake)
    assert not fake.loaded


@pytest.mark.parametrize("events", [
    [{"reasoning_content": "hmm"}, {"content": "fox"}, "stop"],
    [{"reasoning": "hmm"}, {"content": "fox"}, "stop"],
    [{"content": "<think>hmm</think>\n\nfox"}, "stop"],
    [{"content": "hmm</think>fox"}, "stop"],
])
def test_thinking_never_reaches_the_answer(events):
    reply, _ = run(Fake("generic", events=events))
    assert (reply.thinking, reply.text) == ("hmm", "fox")


@pytest.mark.parametrize("options", [
    {"no_effort_none": True}, {"events": [{"reasoning_content": "hmm"}, {"content": "a red fox"}, "stop"]},
])
def test_model_that_cannot_stop_thinking_still_answers(options):
    reply, info = run(Fake("infernix", **options), body(thinking="off"))
    assert reply.text == "a red fox" and "cannot turn thinking off" in info


@pytest.mark.parametrize("api, sent, missing", [
    ("lmstudio", {"repeat_penalty": 1.1, "top_k": 5}, None),
    ("llamacpp", {"repeat_penalty": 1.1, "top_k": 5}, None),
    ("llamaswap", {"repeat_penalty": 1.1, "top_k": 5}, None),
    ("generic", {"repeat_penalty": 1.1, "repetition_penalty": 1.1, "top_k": 5}, None),
    ("infernix", {"top_k": 5}, "Infernix has no repeat_penalty"),
    ("ollama", {}, "Ollama has no repeat_penalty, top_k"),
])
def test_each_server_gets_the_settings_it_has_and_the_user_hears_about_the_rest(api, sent, missing):
    fake = Fake(api)
    _, info = run(fake, body(repeat_penalty=1.1, top_k=5))
    request = fake.sent("/v1/chat/completions")[0]
    assert {k: v for k, v in request.items() if k in ("repeat_penalty", "repetition_penalty", "top_k")} == sent
    assert (missing in info.splitlines()[0]) if missing else ("not sent" not in info)


def test_detect_names_each_kind_and_leaves_internet_servers_and_keys_alone(monkeypatch):
    monkeypatch.setattr(llm, "DETECT_WAIT_S", 1)
    asked = []
    fetch = llm.fetch_status

    async def watched(server):
        asked.append(server["name"])
        if server["name"] == "odd":
            raise KeyError("nonsense")
        if server["name"] == "slow":
            await asyncio.sleep(30)
        return await fetch(server)
    monkeypatch.setattr(llm, "fetch_status", watched)

    async def go():
        async with Fake("lmstudio") as a, Fake("infernix") as b:
            near = "http://127.0.0.1:9/v1"
            return await llm.detect({s["name"]: s for s in [
                {**a.config, "name": "a"}, {**b.config, "name": "b"}, {"name": "off", "url": near},
                {"name": "odd", "url": near}, {"name": "slow", "url": near},
                {"name": "cloud", "url": "https://example.com/v1"}, {"name": "keyed", "url": near, "api_key_env": "K"},
            ]})
    assert asyncio.run(go()) == {"a": "LM Studio", "b": "Infernix", "off": "no answer", "odd": "", "slow": "no answer"}
    assert not {"cloud", "keyed"} & set(asked)


HARMONY = "<|channel|>analysis<|message|>hmm<|end|><|start|>assistant<|channel|>final<|message|>fox"


@pytest.mark.parametrize("text", [
    "<think>hmm</think>fox", "hmm</think>\n\nfox", "<thinking>hmm</thinking>fox", "<THINK>hmm</THINK>fox",
    "<reasoning>hmm</reasoning>fox", "hmm</reasoning>fox", "<reason>hmm</reason>fox", "<thought>hmm</thought>fox",
    "<seed:think>hmm</seed:think>fox", "<mm:think>hmm</mm:think>fox", "<ifm|think_fast>hmm</ifm|think_fast>fox",
    "<think:x1>hmm</think:x1>fox", "[THINK]hmm[/THINK]fox", "hmm[/THINK]fox",
    "<|channel>thought\nhmm<channel|>fox<turn|>", "thought\nhmm<channel|>fox",
    "<|START_THINKING|>hmm<|END_THINKING|><|START_RESPONSE|>fox<|END_RESPONSE|>",
    "\u25c1think\u25b7hmm\u25c1/think\u25b7fox",
    "<|open|>think<|sep|>hmm<|close|>think<|sep|><|open|>response<|sep|>fox<|close|>response<|sep|>",
    "<think>\nhmm\n</think>\n<answer>\nfox\n</answer>", "<think>hmm</think><response>fox</response>",
    "<think>hmm</think><|begin_of_box|>fox<|end_of_box|>",
    "Here's my thought process: hmm Here is my response: fox",
    HARMONY, HARMONY + "<|return|>", "<|start|>assistant" + HARMONY, HARMONY.replace("<|end|>", ""),
    "hmm<|end|><|start|>assistant<|channel|>final<|message|>fox", "hmm<|end|>fox<|return|>",
    "analysishmmassistantfinalfox",
    "to=self<|message|>hmm<|eom|><|start|>assistant to=user<|message|>fox<|eot|>",
    " to=self<|message|>hmm to=user<|message|>fox",
    "<|begin_of_thought|>hmm<|end_of_thought|>\n<|begin_of_solution|>fox<|end_of_solution|>",
    "hmm\n[BEGIN FINAL RESPONSE]\nfox\n[END FINAL RESPONSE]",
    # Closing tags the model repeated.
    "<think>hmm</think>\n</think>\nfox", "hmm</think></think>fox", "hmm</think>fox</think>",
    "<think>hmm</think>fox</think></think>", "hmm</think>fox</think>\n</think><|im_end|>",
])
def test_every_known_thinking_format_is_split(text):
    answer, thoughts = llm.split_thinking(text)
    assert (answer, thoughts.removeprefix("thought\n")) == ("fox", "hmm")


@pytest.mark.parametrize("text", [
    "<think>a<think>b</think>c</think>fox", "a</think>c</think>fox", "<think>a</think>c</think>fox</think>",
])
def test_nested_thinking_does_not_leak(text):
    answer, thoughts = llm.split_thinking(text)
    assert answer == "fox" and "c" in thoughts


XML = "<reason>red</reason><score>5</score>"


@pytest.mark.parametrize("text", ["<think>hmm</think>" + XML, "<reasoning>hmm</reasoning>" + XML,
                                  HARMONY.replace("fox", XML), "hmm</reasoning>" + XML])
def test_xml_answer_after_thinking_keeps_its_own_tags(text):
    assert llm.split_thinking(text) == (XML, "hmm")


@pytest.mark.parametrize("content, answer", [(XML, XML), ("fox</think>", "fox"), ("<answer>fox</answer>",) * 2])
def test_answer_survives_when_the_server_split_the_thinking(content, answer):
    reply, _ = run(Fake("generic", events=[{"reasoning_content": "hmm"}, {"content": content}, "stop"]))
    assert (reply.thinking, reply.text) == ("hmm", answer)


def test_several_thinking_blocks():
    assert llm.split_thinking("<think>a</think>X <think>b</think>Y") == ("X Y", "a\n\nb")


@pytest.mark.parametrize("text", [
    "a red fox", "Use the <think> tag to mark thoughts.", '{"reason": "it is a fox"}', "A final analysis of the fox",
    "<answer>fox</answer>", "<item><reason>red</reason></item>", "Here is my response: a fox", "I thought\nof a fox", "Here's my thought process: a fox is red",
    "<response><thought>x</thought></response>", "Write to=self in the header", "1 < 2 and [THINK] big",
])
def test_ordinary_answers_are_left_alone(text):
    assert llm.split_thinking(text) == (text, "")


@pytest.mark.parametrize("text", [
    "<think>hmm", "[THINK]hmm", "<|channel>thought\nhmm", "<|channel|>analysis<|message|>hmm", "<reasoning>hmm",
    "to=self<|message|>hmm", "hmm</think>",
])
def test_cut_off_thoughts_are_never_the_answer(text):
    assert llm.split_thinking(text) == ("", "hmm")


@pytest.mark.parametrize("text", ["<think>a</think>" + "<think>" * 20000, "[THINK]a[/THINK]b" + "[THINK]" * 20000,
                                  "<think>" * 20000, "<|end|>" * 20000 + "x", "x" + "<|end|>" * 20000, "to=self " * 20000,
                                  "x" + "</think>" * 20000, "<|message|><|channel|>" + "a" * 20000,
                                  "</think:" * 20000])
def test_a_model_stuck_in_a_loop_cannot_hang_comfyui(text):
    started = time.monotonic()
    llm.split_thinking(text)
    assert time.monotonic() - started < 2


def test_typed_parts_from_mistral():
    events = [{"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]}]},
              {"content": [{"type": "text", "text": "fox"}]}, "stop"]
    reply, _ = run(Fake("generic", events=events))
    assert (reply.thinking, reply.text) == ("hmm", "fox")


SCHEMA = '{"type": "object", "properties": {"title": {"type": "string"}}}'


@pytest.mark.parametrize("api, schema, kind", [
    ("generic", "", "json_object"), ("lmstudio", "", "json_schema"), ("ollama", SCHEMA, "json_schema"),
])
@pytest.mark.parametrize("answer, valid", [
    ('{"title": "fox"}', True), ('```json\n{"title": "fox"}\n```', True), ('{"title": "fo', False),
])
def test_json_output(api, schema, kind, answer, valid):
    fake = Fake(api, events=[{"content": answer}, "stop"])
    reply, info = run(fake, body(output_format="JSON", json_schema=schema, instructions="Be brief"))
    sent = fake.sent("/v1/chat/completions")[0]
    assert sent["response_format"]["type"] == kind
    if schema:
        assert sent["response_format"]["json_schema"]["schema"] == json.loads(schema)
    system = sent["messages"][0]["content"]
    assert system.startswith("Be brief") and "JSON" in system
    assert ("NOT valid JSON" in info) is not valid
    if valid:
        assert json.loads(reply.text) == {"title": "fox"}


def test_text_output_ignores_the_schema_and_never_mentions_json():
    b = body(json_schema=SCHEMA)
    assert "response_format" not in b and len(b["messages"]) == 1


def test_bad_schema_is_refused():
    for bad in ("{", "[1]"):
        with pytest.raises(llm.LLMError, match="json_schema"):
            body(output_format="JSON", json_schema=bad)


def test_cut_off_answer_is_flagged():
    _, info = run(Fake("generic", events=[{"content": "a red"}, "length"]))
    assert "CUT OFF" in info


def test_report_has_the_facts_but_no_private_text():
    free = iter([20, 8, 20])
    request = body(top_p=0.9, extra_params='{"response_format": {"type": "json_schema", "json_schema": {"x": "secret"}}}',
                   instructions="Be brief")
    _, info = run(Fake("ollama"), request, free_memory=lambda: {"VRAM": next(free) * 2**30})
    for words in ("Server: fake (Ollama)", "Model: alpha (loaded for this run)", "to the first token", "7 out",
                  "20.0 GB before, 8.0 GB with the model, 20.0 GB at the end (about 12.0 GB used)",
                  "8 characters of instructions, 5 of prompt, 0 image(s)", '"top_p": 0.9'):
        assert words in info
    for private in ("a fox", "Be brief", "a red fox", "127.0.0.1", "secret"):
        assert private not in info


def test_a_failure_carries_the_report_too():
    with pytest.raises(llm.LLMError, match="out of memory") as e:
        run(Fake("infernix", events=[{"error": {"message": "out of memory"}}]))
    assert "Settings sent:" in str(e.value) and "a fox" not in str(e.value)


def test_unknown_model_is_refused_before_anything_loads():
    fake = Fake("infernix")
    with pytest.raises(llm.LLMError, match="no model named"):
        run(fake, request=body("gone"))
    assert not fake.sent("/v1/chat/completions")


def test_comfy_vram_is_freed_only_when_the_model_must_load():
    freed = []
    run(Fake("ollama", loaded=["alpha"]), before_load=lambda: freed.append(1))
    assert not freed
    run(Fake("ollama"), before_load=lambda: freed.append(1))
    assert freed == [1]


def test_redirects_are_not_followed():
    fake = Fake("generic", redirect="http://127.0.0.1:9/steal")
    with pytest.raises(llm.LLMError, match="HTTP 307"):
        run(fake)


def test_api_key_comes_from_the_environment_and_stays_out_of_errors(monkeypatch):
    monkeypatch.setenv("FAKE_LLM_KEY", "s3cret")
    fake = Fake("generic", key="s3cret")

    async def go(**extra):
        async with fake:
            return await llm.run_chat({**fake.config, **extra}, body(), True)
    assert asyncio.run(go(api_key_env="FAKE_LLM_KEY"))[0].text == "a red fox"
    with pytest.raises(llm.LLMError, match="refused access"):
        asyncio.run(go())
    monkeypatch.delenv("FAKE_LLM_KEY")
    with pytest.raises(llm.LLMError, match="FAKE_LLM_KEY is not set"):
        asyncio.run(go(api_key_env="FAKE_LLM_KEY"))


def test_server_not_running():
    with pytest.raises(llm.ServerOffline, match="Is it running"):
        asyncio.run(llm.fetch_status({"name": "x", "url": "http://127.0.0.1:9/v1"}))


def test_build_body():
    b = body(instructions="Be brief", images=["data:x"], thinking="off", temperature=-1,
             top_k=0, presence_penalty=0.5, extra_params='{"top_p": 0.9, "seed": null}')
    assert [m["role"] for m in b["messages"]] == ["system", "user"]
    assert [p["type"] for p in b["messages"][1]["content"]] == ["text", "image_url"]
    assert b["reasoning_effort"] == "none" and b["top_p"] == 0.9
    assert b["top_k"] == 0 and b["presence_penalty"] == 0.5
    assert not {"temperature", "seed", "min_p"} & b.keys()
    assert not {"top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty",
                "response_format"} & body().keys()  # untouched options are not sent
    for bad in ("{", "[1]", '{"messages": []}'):
        with pytest.raises(llm.LLMError):
            body(extra_params=bad)


@pytest.mark.parametrize("given, url", [
    ("192.168.1.20:1234", "http://192.168.1.20:1234/v1"),
    ("http://127.0.0.1:1234/v1/", "http://127.0.0.1:1234/v1"),
    ("nas:8080", "http://nas:8080/v1"),
    ("100.101.102.103:1234", "http://100.101.102.103:1234/v1"),
    ("https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1"),
])
def test_addresses(given, url):
    assert llm.normalize_url(given) == url


@pytest.mark.parametrize("given", [
    "http://example.com/v1", "8.8.8.8:80", "file:///etc/passwd", "https://user:pw@example.com",
    "https://example.com/v1?key=abc", "", "http://x:notaport",
])
def test_unsafe_addresses_are_refused(given):
    with pytest.raises(llm.LLMError):
        llm.normalize_url(given)


def test_servers_file(tmp_path):
    path = str(tmp_path / "sub" / "servers.json")
    assert "localhost:1234" in llm.load_servers(path)
    llm.add_server(path, " NAS ", "nas:8080")
    saved = json.loads((tmp_path / "sub" / "servers.json").read_text())["servers"]
    assert saved[-1] == {"name": "NAS", "url": "http://nas:8080/v1"}
    with pytest.raises(llm.LLMError, match="already"):
        llm.add_server(path, "NAS", "nas:9")
    with pytest.raises(llm.LLMError, match="not set up"):
        llm.get_server(path, "someone else's server")
    (tmp_path / "sub" / "servers.json").write_text("{broken")
    with pytest.raises(llm.LLMError, match="could not be read"):
        llm.load_servers(path)


def test_run_sync_works_inside_a_running_loop():
    async def outer():
        return llm.run_sync(asyncio.sleep(0, "ok"))
    assert asyncio.run(outer()) == "ok"


@pytest.mark.parametrize("events", [[["x"]], [{"content": 5}, "stop"], [{"content": ["a"]}, "stop"]])
def test_answers_in_an_unknown_form_fail_clearly_and_still_unload(events):
    async def go():
        async with Fake("lmstudio", events=events) as fake:
            with pytest.raises(llm.LLMError, match="does not know"):
                await llm.run_chat(fake.config, llm.build_body("alpha", "hi"), True)
            assert not fake.loaded
    asyncio.run(go())


def test_report_only_names_text_from_extra_params():
    async def go():
        async with Fake("lmstudio") as fake:
            body = llm.build_body("alpha", "hi", extra_params='{"stop": ["secret"], "user": "secret", "top_a": 0.2}')
            return (await llm.run_chat(fake.config, body, True))[1]
    info = asyncio.run(go())
    assert "secret" not in info and '"stop": "(set)"' in info and '"top_a": 0.2' in info


def test_comfy_vram_is_left_alone_for_a_cloud_server(monkeypatch):
    async def status(session, server):
        return llm.Status(models=["alpha"])

    async def chat(session, server, body):
        return llm.Reply(text="ok")
    monkeypatch.setattr(llm, "get_status", status)
    monkeypatch.setattr(llm, "chat", chat)
    freed = []
    for url in ("https://example.com/v1", "http://192.168.1.20:1234/v1"):
        server = {"name": "s", "url": url}
        asyncio.run(llm.run_chat(server, llm.build_body("alpha", "hi"), True, before_load=lambda u=url: freed.append(u)))
    assert freed == ["http://192.168.1.20:1234/v1"]


@pytest.mark.parametrize("given, tidy", [
    ("a cat, A cat, hat,\nhat, , sky.", "a cat, hat, sky"),
    ("saber (fate), red scarf:1.2, (tea, cup:1.3), (cat)", r"saber \(fate\), (red scarf:1.2), (tea, cup:1.3), (cat)"),
    (r"saber \(fate\), 16:9, ratio 1:1.5, :), sky (blue", r"saber \(fate\), 16:9, ratio 1:1.5, :), sky (blue"),
    (", ".join(f"t{i}" for i in range(500)), ", ".join(f"t{i}" for i in range(llm.MAX_TAGS))),
])
def test_tidy_tags(given, tidy):
    assert llm.tidy_tags(given) == tidy
    assert llm.tidy_tags(tidy) == tidy


@pytest.mark.parametrize("text", ["(" * 50000, "(a" * 50000, "\\" * 50001, "a:1." * 50000, " (" * 50000, "a " * 50000 + "("])
def test_tidy_tags_is_fast_on_nonsense(text):
    started = time.monotonic()
    llm.tidy_tags(text)
    assert time.monotonic() - started < 2
