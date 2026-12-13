from __future__ import annotations

import json
from pathlib import Path

import httpx
from covas_inference import InferenceEngine, _native
from covas_inference.api import create_app
from covas_inference.cli import _build_parser, _settings_from_args
from covas_inference.config import ServerSettings
from covas_inference.prompt import DefaultPromptPipeline

from tests.helpers.tiny_gguf import write_tiny_llama_gguf

# Compact Qwen3-style Jinja template supporting tools, <tool_call>, <think>, and enable_thinking.
_QWEN3_TEST_TEMPLATE = """\
{%- if tools %}
    {{- '<|im_start|>system\\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\\n\\n' }}
    {%- endif %}
    {{- "# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\n" }}
    {{- "You are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}
    {%- for tool in tools %}
        {{- "\\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and " }}
    {{- "arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n" }}
    {{- '{"name": <function-name>, "arguments": <args-json-object>}\\n</tool_call><|im_end|>\\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set is_tr = message.content.startswith('<tool_response>') %}
        {%- if not(is_tr and message.content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}
    {%- elif message.role == "assistant" %}
        {%- set content = message.content or '' %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is defined and message.reasoning_content %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set p0 = content.split('</think>')[0].rstrip('\\n') %}
                {%- set reasoning_content = p0.split('<think>')[-1].lstrip('\\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}
            {%- endif %}
        {%- endif %}
        {%- if loop.index0 > ns.last_query_index %}
            {%- if loop.last or reasoning_content %}
                {%- set r_str = reasoning_content.strip('\\n') %}
                {{- '<|im_start|>' + message.role + '\\n<think>\\n' }}
                {{- r_str + '\\n</think>\\n\\n' + content.lstrip('\\n') }}
            {%- else %}
                {{- '<|im_start|>' + message.role + '\\n' + content }}
            {%- endif %}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '\\n<tool_call>\\n{"name": "' + tool_call.name + '", "arguments": ' }}
                {%- if tool_call.arguments is string %}
                    {{- tool_call.arguments }}
                {%- else %}
                    {{- tool_call.arguments | tojson }}
                {%- endif %}
                {{- '}\\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\\n<tool_response>\\n' + message.content + '\\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- endif %}
{%- endif %}
"""

# Minimal template using explicit reasoning_effort levels to verify native effort caps + rejection.
_EFFORT_TEST_TEMPLATE = """\
{%- for message in messages %}
    {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {%- if reasoning_effort is defined and reasoning_effort == 'max' %}
        {{- raise_exception('max is not supported') }}
    {%- elif reasoning_effort is defined and reasoning_effort == 'low' %}
        {{- '<|im_start|>assistant\\n<think>low\\n' }}
    {%- elif reasoning_effort is defined and reasoning_effort == 'high' %}
        {{- '<|im_start|>assistant\\n<think>high\\n' }}
    {%- else %}
        {{- '<|im_start|>assistant\\n' }}
    {%- endif %}
{%- endif %}
"""

_QWEN3_EXTRA_TOKENS = [
    ("<think>", 4),
    ("</think>", 4),
    ("<tool_call>", 4),
    ("</tool_call>", 4),
]


def test_chat_template_caps_and_qwen3_segmentation(tmp_path: Path) -> None:
    chatml_path = write_tiny_llama_gguf(tmp_path / "tiny-chatml.gguf")
    chatml_model = _native.Model.load(
        _native.ModelConfig(model_path=str(chatml_path), vocab_only=True, n_gpu_layers=0)
    )
    chatml_caps = chatml_model.chat_template_caps()
    assert chatml_caps.supports_string_content is True
    assert chatml_caps.supports_thinking is False
    assert chatml_caps.supports_enable_thinking is False

    qwen_path = write_tiny_llama_gguf(
        tmp_path / "tiny-qwen3.gguf",
        n_ctx=512,
        chat_template=_QWEN3_TEST_TEMPLATE,
        extra_tokens=_QWEN3_EXTRA_TOKENS,
    )
    qwen_model = _native.Model.load(
        _native.ModelConfig(model_path=str(qwen_path), vocab_only=True, n_gpu_layers=0)
    )
    caps = qwen_model.chat_template_caps()
    assert caps.supports_tools is True
    assert caps.supports_tool_calls is True
    assert caps.supports_system_role is True
    assert caps.supports_thinking is True
    assert caps.supports_enable_thinking is True
    assert caps.supports_reasoning_effort is False

    pipeline = DefaultPromptPipeline(qwen_model)
    msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "First user turn"},
        {"role": "assistant", "content": "<think>\nold thought\n</think>\n\nFirst reply"},
        {"role": "user", "content": "Follow up turn"},
    ]
    c_off = pipeline.compile_chat(msgs, enable_thinking=False)
    c_on = pipeline.compile_chat(msgs, enable_thinking=True)

    # Generation prompt toggles <think>\n\n</think>\n\n, while cached history remains identical!
    assert "<think>\n\n</think>" in c_off.segments[-1].text
    assert c_off.segments[-1].cacheable is False
    assert c_on.segments[-1].cacheable is False
    assert [s.content_hash for s in c_off.segments[:-1]] == [
        s.content_hash for s in c_on.segments[:-1]
    ]
    assert [s.tokens for s in c_off.segments[:-1]] == [s.tokens for s in c_on.segments[:-1]]
    assert len(c_off.segments) == 5  # sys, u1, a1, u2, generation_prompt


def test_chat_session_streaming_reasoning_and_tool_calls(tmp_path: Path) -> None:
    qwen_path = write_tiny_llama_gguf(
        tmp_path / "tiny-qwen3-parse.gguf",
        n_ctx=512,
        chat_template=_QWEN3_TEST_TEMPLATE,
        extra_tokens=_QWEN3_EXTRA_TOKENS,
    )
    model = _native.Model.load(
        _native.ModelConfig(model_path=str(qwen_path), vocab_only=True, n_gpu_layers=0)
    )

    tools = [
        _native.ChatTool(
            name="get_weather",
            description="Get current weather",
            parameters_json=json.dumps(
                {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                }
            ),
        )
    ]

    # 1. Thinking + content split
    sess_think = _native.ChatSession(
        model,
        _native.ChatSessionConfig(
            messages=[
                _native.ChatMessage(role="system", content="Helpful"),
                _native.ChatMessage(role="user", content="Hi"),
            ],
            enable_thinking=True,
        ),
    )
    assert "<think>" in sess_think.thinking_start_tag()
    assert "</think>" in sess_think.thinking_end_tags()

    reasoning_out: list[str] = []
    content_out: list[str] = []
    stream_text = "<think>\ncheck facts\n</think>\n\nAnswer is 42."
    for i in range(0, len(stream_text), 3):
        chunk = stream_text[i : i + 3]
        for d in sess_think.feed_text(chunk):
            reasoning_out.append(d.reasoning_content_delta)
            content_out.append(d.content_delta)
    for d in sess_think.finish():
        reasoning_out.append(d.reasoning_content_delta)
        content_out.append(d.content_delta)

    assert "".join(reasoning_out).strip() == "check facts"
    assert "".join(content_out).strip() == "Answer is 42."
    final_msg = sess_think.current_message()
    assert final_msg.reasoning_content.strip() == "check facts"
    assert final_msg.content.strip() == "Answer is 42."
    assert final_msg.tool_calls == []

    # 2. Tool call incremental buffering (name must never be split across deltas)
    sess_tool = _native.ChatSession(
        model,
        _native.ChatSessionConfig(
            messages=[_native.ChatMessage(role="user", content="Weather in Berlin?")],
            tools=tools,
            tool_choice="auto",
            enable_thinking=False,
        ),
    )
    assert sess_tool.grammar() != ""
    assert sess_tool.grammar_lazy() is True

    emitted_names: list[str] = []
    emitted_ids: list[str] = []
    emitted_args: list[str] = []
    tool_stream = (
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Berlin"}}\n</tool_call>'
    )
    for i in range(0, len(tool_stream), 2):
        for d in sess_tool.feed_text(tool_stream[i : i + 2]):
            if d.tool_call_index == 0:
                if d.tool_call_delta.name:
                    emitted_names.append(d.tool_call_delta.name)
                if d.tool_call_delta.id:
                    emitted_ids.append(d.tool_call_delta.id)
                if d.tool_call_delta.arguments:
                    emitted_args.append(d.tool_call_delta.arguments)
    for d in sess_tool.finish():
        if d.tool_call_index == 0:
            if d.tool_call_delta.name:
                emitted_names.append(d.tool_call_delta.name)
            if d.tool_call_delta.id:
                emitted_ids.append(d.tool_call_delta.id)
            if d.tool_call_delta.arguments:
                emitted_args.append(d.tool_call_delta.arguments)

    assert emitted_names == ["get_weather"]
    assert len(emitted_ids) == 1 and emitted_ids[0].startswith("call_")
    assert json.loads("".join(emitted_args)) == {"city": "Berlin"}

    parsed_tool_msg = sess_tool.current_message()
    assert len(parsed_tool_msg.tool_calls) == 1
    assert parsed_tool_msg.tool_calls[0].name == "get_weather"
    assert json.loads(parsed_tool_msg.tool_calls[0].arguments) == {"city": "Berlin"}


def test_sampler_reasoning_budget_forces_end_tag(tmp_path: Path) -> None:
    qwen_path = write_tiny_llama_gguf(
        tmp_path / "tiny-budget.gguf",
        n_ctx=256,
        chat_template=_QWEN3_TEST_TEMPLATE,
        extra_tokens=_QWEN3_EXTRA_TOKENS,
    )
    model = _native.Model.load(_native.ModelConfig(model_path=str(qwen_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=2),
    )

    think_start_tok = model.tokenize("<think>", add_special=False, parse_special=True)[-1]
    think_end_tok = model.tokenize("</think>", add_special=False, parse_special=True)[-1]

    sess = _native.ChatSession(
        model,
        _native.ChatSessionConfig(
            messages=[_native.ChatMessage(role="user", content="Think briefly")],
            enable_thinking=True,
        ),
    )
    prompt_toks = model.tokenize(sess.prompt_text(), add_special=True, parse_special=True)
    ctx.decode_tokens(prompt_toks, 0, seq_id=0, output_last_logits=True)

    # Bias <think> extremely high only to trigger the opening thinking tag on token 0,
    # then reset the bias after feeding or rely on rbudget once entered!
    # We pre-enter <think> via budget counting by biasing <think> above all ASCII tokens:
    # Actually with logit_bias on <think> (+50) vs ASCII (+2), token 0 WILL be <think>,
    # then budget=2 forces </think> even against +50 bias because rbudget sets all other
    # logits to -INFINITY!
    smpl = _native.Sampler(
        model,
        _native.SamplerConfig(
            temperature=0.0,
            logit_bias=[(think_start_tok, 50.0)],
            reasoning_budget_tokens=2,
            reasoning_budget_message="",
        ),
        sess,
    )

    sampled: list[int] = []
    pos = len(prompt_toks)
    for _ in range(5):
        tok = smpl.sample(ctx, -1)
        sampled.append(tok)
        ctx.decode_tokens([tok], pos, seq_id=0, output_last_logits=True)
        pos += 1

    # Expected: [<think>, <think>, <think>, </think>, <think>] -> wait:
    # token 0 = <think> (transitions IDLE -> COUNTING, remaining=2)
    # token 1 = <think> (remaining -> 1)
    # token 2 = <think> (remaining -> 0 -> FORCING!)
    # token 3 = </think> (forced by rbudget despite logit_bias!)
    assert sampled[0] == think_start_tok
    assert think_end_tok in sampled[1:4]


async def test_api_reasoning_effort_tools_and_rerope(tmp_path: Path) -> None:
    qwen_path = write_tiny_llama_gguf(
        tmp_path / "tiny-qwen3-api.gguf",
        n_ctx=2048,
        chat_template=_QWEN3_TEST_TEMPLATE,
        extra_tokens=_QWEN3_EXTRA_TOKENS,
    )
    engine = InferenceEngine.from_settings(
        ServerSettings(
            model_path=str(qwen_path),
            model_alias="tiny-qwen3",
            n_ctx=2048,
            n_batch=1024,
            n_ubatch=256,
            n_seq_max=4,
            reasoning_budget_minimal=2,
            reasoning_budget_low=4,
            reasoning_budget_medium=8,
            reasoning_budget_high=16,
        )
    )
    model = engine.model
    app = create_app(engine=engine)

    think_start_tok = model.tokenize("<think>", add_special=False, parse_special=True)[-1]

    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Lookup city weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. /v1/models reports chat_template_caps
            models_res = await client.get("/v1/models")
            assert models_res.status_code == 200
            caps = models_res.json()["data"][0]["meta"]["chat_template_caps"]
            assert caps["supports_tools"] is True
            assert caps["supports_thinking"] is True
            assert caps["supports_enable_thinking"] is True

            sys_msg = {"role": "system", "content": "Short system"}
            user_msg = {"role": "user", "content": "Hello model"}

            # 2. reasoning_effort="none" -> empty/omitted reasoning_content, populates Re-RoPE cache
            r_none = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen3",
                    "messages": [sys_msg, user_msg],
                    "reasoning_effort": "none",
                    "temperature": 0.0,
                    "max_tokens": 5,
                },
            )
            assert r_none.status_code == 200
            d_none = r_none.json()
            msg_none = d_none["choices"][0]["message"]
            assert "reasoning_content" not in msg_none
            assert len(msg_none["content"]) > 0
            assert d_none["covas_cache"]["cache_misses"] == 2

            # 3. Same history with reasoning_effort="low" hits BOTH cached messages even though
            # generation_prompt changed!
            # Bias <think> on turn to exercise reasoning_budget + reasoning_content extraction!
            r_low = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen3",
                    "messages": [sys_msg, user_msg],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 10,
                    "logit_bias": {str(think_start_tok): 50.0},
                },
            )
            assert r_low.status_code == 200
            d_low = r_low.json()
            assert d_low["covas_cache"]["cache_hits"] == 2
            assert d_low["covas_cache"]["cache_misses"] == 0
            # With low budget=4, rbudget starts inside <think> after token 0, then forces </think>
            # or continues; ensure no unhandled crash and clean structure.
            assert d_low["choices"][0]["finish_reason"] in ("stop", "length")

            # 4. reasoning_format="none" leaves raw <think> tokens in content instead of splitting
            r_raw = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen3",
                    "messages": [sys_msg, user_msg],
                    "reasoning_format": "none",
                    "reasoning_budget_tokens": 2,
                    "temperature": 0.0,
                    "max_tokens": 6,
                    "logit_bias": {str(think_start_tok): 50.0},
                },
            )
            assert r_raw.status_code == 200
            d_raw = r_raw.json()
            assert "reasoning_content" not in d_raw["choices"][0]["message"]
            assert "<think>" in d_raw["choices"][0]["message"]["content"]

            # 5. SSE streaming emits reasoning_content deltas separate from content deltas
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen3",
                    "messages": [sys_msg, user_msg],
                    "reasoning_effort": "minimal",
                    "reasoning_budget_tokens": 2,
                    "temperature": 0.0,
                    "max_tokens": 12,
                    "stream": True,
                    "logit_bias": {str(think_start_tok): 50.0},
                },
            ) as sresp:
                assert sresp.status_code == 200
                events = [
                    line[len("data: ") :]
                    async for line in sresp.aiter_lines()
                    if line.startswith("data: ")
                ]
            assert events[-1] == "[DONE]"
            parsed_events = [json.loads(e) for e in events[:-1]]
            assert any(
                "reasoning_content" in ev["choices"][0]["delta"]
                for ev in parsed_events
                if ev["choices"]
            )

            # 6. Invalid reasoning_effort and invalid tool_choice return HTTP 400
            bad_effort = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen3",
                    "messages": [user_msg],
                    "reasoning_effort": "bogus_level",
                },
            )
            assert bad_effort.status_code == 400

            bad_tc = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen3",
                    "messages": [user_msg],
                    "tools": [weather_tool],
                    "tool_choice": {"type": "function", "function": {"name": "nonexistent"}},
                },
            )
            assert bad_tc.status_code == 400

            # 7. Multi-turn tool_calls + role="tool" history compiles and hits Re-RoPE cache
            tool_history = [
                sys_msg,
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_abc123",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_abc123", "content": '{"temp_c": 18}'},
            ]
            rt1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen3",
                    "messages": tool_history,
                    "tools": [weather_tool],
                    "tool_choice": "auto",
                    "reasoning_effort": "none",
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert rt1.status_code == 200, rt1.text
            dt1 = rt1.json()
            assert dt1["covas_cache"]["cache_misses"] >= 3

            # Follow-up reusing the tool response + assistant reply should hit cached turns!
            rt2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen3",
                    "messages": [
                        *tool_history,
                        {"role": "assistant", "content": "It is 18C in Paris."},
                        {"role": "user", "content": "Thanks"},
                    ],
                    "tools": [weather_tool],
                    "tool_choice": "auto",
                    "reasoning_effort": "none",
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert rt2.status_code == 200, rt2.text
            dt2 = rt2.json()
            assert dt2["covas_cache"]["cache_hits"] >= 3
            assert dt2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    finally:
        engine.close()


async def test_native_reasoning_effort_template_rejection(tmp_path: Path) -> None:
    eff_path = write_tiny_llama_gguf(
        tmp_path / "tiny-effort.gguf",
        n_ctx=256,
        chat_template=_EFFORT_TEST_TEMPLATE,
        extra_tokens=[("<think>", 1), ("</think>", 1)],
    )
    engine = InferenceEngine.from_settings(
        ServerSettings(
            model_path=str(eff_path),
            model_alias="tiny-effort",
            n_ctx=256,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=2,
            reasoning_budget_minimal=2,
            reasoning_budget_low=4,
            reasoning_budget_medium=8,
            reasoning_budget_high=16,
        )
    )
    model = engine.model
    app = create_app(engine=engine)
    try:
        caps = model.chat_template_caps()
        assert caps.supports_reasoning_effort is True
        assert "low" in caps.reasoning_effort_levels
        assert "high" in caps.reasoning_effort_levels
        assert "max" in caps.reasoning_effort_rejected

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            rejected = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-effort",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "max",
                },
            )
            assert rejected.status_code == 400
            assert "rejected" in rejected.json()["error"]["message"]

            ok = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-effort",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 3,
                },
            )
            assert ok.status_code == 200
    finally:
        engine.close()


def test_cli_reasoning_flags() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "--reasoning-format",
            "deepseek",
            "--no-enable-thinking",
            "--reasoning-effort",
            "low",
            "--reasoning-budget-minimal",
            "32",
            "--reasoning-budget-low",
            "128",
            "--reasoning-budget-medium",
            "512",
            "--reasoning-budget-high",
            "2048",
        ]
    )
    settings = _settings_from_args(args)
    assert isinstance(settings, ServerSettings)
    assert settings.default_reasoning_format == "deepseek"
    assert settings.default_enable_thinking is False
    assert settings.default_reasoning_effort == "low"
    assert settings.reasoning_budget_minimal == 32
    assert settings.reasoning_budget_low == 128
    assert settings.reasoning_budget_medium == 512
    assert settings.reasoning_budget_high == 2048


def _make_tool(name: str, desc: str) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {"arg": {"type": "string"}},
                "required": ["arg"],
            },
        },
    }


def test_find_tool_json_spans_ignores_system_example_and_handles_nesting(tmp_path: Path) -> None:
    tool_a = (
        '{"type":"function","function":{"name":"alpha","description":"ex",'
        '"parameters":{"type":"object","properties":{"nested":{"type":"string"}}}}}'
    )
    tool_b = (
        '{"type":"function","function":{"name":"beta","description":"real b",'
        '"parameters":{"type":"object"}}}'
    )
    # System text includes decoy JSON objects for both alpha and beta far apart / in body
    sample = (
        f"<|im_start|>system\nExample: {tool_a} and later {tool_b}\n"
        f"<tools>\n{tool_a}\n{tool_b}\n</tools><|im_end|>\n"
    )
    path = write_tiny_llama_gguf(tmp_path / "decoys.gguf", n_ctx=1024)
    model = _native.Model.load(_native.ModelConfig(model_path=str(path), n_gpu_layers=0))
    compiled = DefaultPromptPipeline(model).compile_chat(
        [{"role": "system", "content": sample}],
        tools=[json.loads(tool_a), json.loads(tool_b)],
        custom_template="{{ messages[0].content }}",
        add_generation_prompt=False,
    )
    tools = [seg.text.strip() for seg in compiled.segments if seg.role == "tool_def"]
    assert tools == [tool_a, tool_b]
    assert compiled.segments[0].text.endswith("<tools>\n")


async def test_dynamic_tool_list_per_tool_rerope_caching(tmp_path: Path) -> None:
    qwen_path = write_tiny_llama_gguf(
        tmp_path / "tiny-qwen3-dyntools.gguf",
        n_ctx=2048,
        chat_template=_QWEN3_TEST_TEMPLATE,
        extra_tokens=_QWEN3_EXTRA_TOKENS,
    )
    engine = InferenceEngine.from_settings(
        ServerSettings(
            model_path=str(qwen_path),
            model_alias="tiny-dyntools",
            n_ctx=2048,
            n_batch=1024,
            n_ubatch=256,
            n_seq_max=4,
            reasoning_budget_minimal=2,
            reasoning_budget_low=4,
            reasoning_budget_medium=8,
            reasoning_budget_high=16,
        )
    )
    model = engine.model
    app = create_app(engine=engine)

    tool_a = _make_tool("tool_alpha", "Read aircraft telemetry")
    tool_b = _make_tool("tool_beta", "Set cabin lighting")
    tool_c = _make_tool("tool_gamma", "Check fuel reserves")
    tool_x = _make_tool("tool_xray", "Scan nearby vessels")

    sys_msg = {
        "role": "system",
        "content": 'Static COVAS core prompt. Example: {"name":"tool_alpha","description":"fake"}',
    }
    u1 = {"role": "user", "content": "Hello COVAS"}
    a1 = {"role": "assistant", "content": "Hello Commander."}
    u2 = {"role": "user", "content": "Status update please"}

    # Verify raw segment layout first via pipeline
    c0 = DefaultPromptPipeline(model).compile_chat(
        [sys_msg, u1],
        tools=[tool_a, tool_b],
        enable_thinking=False,
    )
    assert [s.name for s in c0.segments] == [
        "message_0_system",
        "tool_0_tool_alpha",
        "tool_1_tool_beta",
        "tools_footer",
        "message_1_user",
        "generation_prompt",
    ]
    assert c0.segments[0].pinned is False
    assert all(len(s.tokens) > 0 for s in c0.segments)
    assert sum(len(s.tokens) for s in c0.segments) == len(c0.tokens)

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. Cold pass with [tool_a, tool_b] + [u1, a1, u2]
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-dyntools",
                    "messages": [sys_msg, u1, a1, u2],
                    "tools": [tool_a, tool_b],
                    "reasoning_effort": "none",
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert r1.status_code == 200, r1.text
            c1 = r1.json()["covas_cache"]
            base_task = c1["task_hash"]
            assert c1["cache_hits"] == 0
            assert c1["cache_misses"] == 7  # preamble + 2 tools + footer + u1 + a1 + u2

            # 2. Append tool_c -> task_hash stays identical; only tool_c misses!
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-dyntools",
                    "messages": [sys_msg, u1, a1, u2],
                    "tools": [tool_a, tool_b, tool_c],
                    "reasoning_effort": "none",
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert r2.status_code == 200, r2.text
            c2 = r2.json()["covas_cache"]
            assert c2["task_hash"] == base_task
            assert c2["cache_hits"] == 7
            assert c2["cache_misses"] == 1
            segs2 = {s["name"]: s for s in c2["segments"]}
            assert segs2["tool_2_tool_gamma"]["status"] == "miss"
            assert segs2["tools_footer"]["rerope_shift"] > 0
            assert segs2["message_1_user"]["status"] == "hit"
            assert segs2["message_1_user"]["rerope_shift"] > 0

            # 3. Insert tool_x into middle ([tool_a, tool_x, tool_b, tool_c]) -> only tool_x misses!
            r3 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-dyntools",
                    "messages": [sys_msg, u1, a1, u2],
                    "tools": [tool_a, tool_x, tool_b, tool_c],
                    "reasoning_effort": "none",
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert r3.status_code == 200, r3.text
            c3 = r3.json()["covas_cache"]
            assert c3["task_hash"] == base_task
            assert c3["cache_hits"] == 8
            assert c3["cache_misses"] == 1
            segs3 = {s["name"]: s for s in c3["segments"]}
            assert segs3["tool_1_tool_xray"]["status"] == "miss"
            assert segs3["tool_2_tool_beta"]["status"] == "hit"
            assert segs3["tool_2_tool_beta"]["rerope_shift"] > 0

            # 4. Remove tool_x & tool_b ([tool_a, tool_c]) -> zero misses & negative Re-RoPE shift!
            r4 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-dyntools",
                    "messages": [sys_msg, u1, a1, u2],
                    "tools": [tool_a, tool_c],
                    "reasoning_effort": "none",
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert r4.status_code == 200, r4.text
            c4 = r4.json()["covas_cache"]
            assert c4["task_hash"] == base_task
            assert c4["cache_hits"] == 7
            assert c4["cache_misses"] == 0
            segs4 = {s["name"]: s for s in c4["segments"]}
            assert segs4["tool_1_tool_gamma"]["status"] == "hit"
            assert segs4["tool_1_tool_gamma"]["rerope_shift"] < 0
            assert segs4["tools_footer"]["start_pos"] < segs3["tools_footer"]["start_pos"]

            # 5. Edit tool_a description -> only modified tool_a misses!
            tool_a_v2 = _make_tool("tool_alpha", "Read detailed aircraft telemetry v2")
            r5 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-dyntools",
                    "messages": [sys_msg, u1, a1, u2],
                    "tools": [tool_a_v2, tool_x, tool_c],
                    "reasoning_effort": "none",
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert r5.status_code == 200, r5.text
            c5 = r5.json()["covas_cache"]
            assert c5["task_hash"] == base_task
            assert c5["cache_hits"] == 7
            assert c5["cache_misses"] == 1
            segs5 = {s["name"]: s for s in c5["segments"]}
            assert segs5["tool_0_tool_alpha"]["status"] == "miss"
            assert segs5["tool_1_tool_xray"]["status"] == "hit"
            assert segs5["tool_2_tool_gamma"]["status"] == "hit"
    finally:
        engine.close()
