#!/usr/bin/env python3
"""Benchmark per-task message-level Re-RoPE KV caching via the OpenAI HTTP API.

Usage examples:
    # Self-contained benchmark using a tiny synthetic Llama GGUF on local Vulkan/CPU
    uv run python scripts/benchmark_rerope.py --synthetic

    # In-process benchmark against a real GGUF (e.g., Qwen3-4B)
    uv run python scripts/benchmark_rerope.py --model /path/to/qwen3-4b.gguf --n-ctx 8192

    # Benchmark against an already running covas-server
    uv run python scripts/benchmark_rerope.py --base-url http://127.0.0.1:8000 --clear-first
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(slots=True)
class BenchmarkStep:
    label: str
    task_label: str
    messages: list[dict[str, str]]
    cache_prompt: bool


@dataclass(slots=True)
class StepObservation:
    label: str
    task_label: str
    wall_ms: float
    client_ttft_ms: float
    prompt_tokens: int
    cached_tokens: int
    decoded_tokens: int
    completion_tokens: int
    covas_cache: dict[str, Any]
    timings: dict[str, float]
    output_text: str = ""


def _make_doc(tag: str, topic: str, repeat: int) -> str:
    base = (
        f"[{tag}] Technical reference context about {topic}. "
        "Section A defines invariants, schema contracts, boundary checks, "
        "and deterministic routing guarantees across distributed worker pools. "
        "Section B specifies retry backoff, idempotency tokens, and latency budgets."
    )
    return "\n".join(f"{i + 1}. {base}" for i in range(max(1, repeat)))


def build_benchmark_steps(repeat: int) -> list[BenchmarkStep]:
    sys_a = {
        "role": "system",
        "content": (
            "You are Task-A Code & Architecture Reviewer. "
            "Answer concisely using only the provided context documents."
        ),
    }
    sys_b = {
        "role": "system",
        "content": (
            "You are Task-B Operations Triage Assistant. "
            "Summarize incidents clearly and flag root causes."
        ),
    }
    doc_1 = {
        "role": "user",
        "content": _make_doc("DOC-1", "KV cache paging and RoPE position algebra", repeat),
    }
    doc_2 = {
        "role": "user",
        "content": _make_doc("DOC-2", "Vulkan compute shader scheduling and barriers", repeat),
    }
    q_1 = {"role": "user", "content": "Question 1: What invariants does DOC-1 enforce?"}
    q_2 = {"role": "user", "content": "Question 2: Summarize DOC-1 and DOC-2 together."}
    q_3 = {"role": "user", "content": "Question 3: Compare DOC-2 barriers with DOC-1."}
    q_4 = {"role": "user", "content": "Question 4: Give a final checklist across docs."}

    dyn_v1 = {"role": "user", "content": "Live telemetry state v1: queue_depth=3, temp=61C."}
    dyn_v2 = {"role": "user", "content": "Live telemetry state v2: queue_depth=7, temp=64C."}
    dyn_v3 = {"role": "user", "content": "Live telemetry state v3: queue_depth=1, temp=58C."}

    dyn_b = {"role": "user", "content": "Alert stream: shard-04 latency spike +42ms."}
    q_b1 = {"role": "user", "content": "Triage question 1: Any KV cache issues?"}
    q_b2 = {"role": "user", "content": "Triage question 2: Correlate spike with DOC-1."}

    return [
        BenchmarkStep(
            label="1. TaskA baseline (no-cache)",
            task_label="Task A",
            messages=[sys_a, doc_1, doc_2, q_1],
            cache_prompt=False,
        ),
        BenchmarkStep(
            label="2. TaskA cold (populate cache)",
            task_label="Task A",
            messages=[sys_a, doc_1, doc_2, q_1],
            cache_prompt=True,
        ),
        BenchmarkStep(
            label="3. TaskA warm (100% msg hit)",
            task_label="Task A",
            messages=[sys_a, doc_1, doc_2, q_1],
            cache_prompt=True,
        ),
        BenchmarkStep(
            label="4. TaskA inject mid + shift",
            task_label="Task A",
            messages=[sys_a, dyn_v1, doc_1, doc_2, q_2],
            cache_prompt=True,
        ),
        BenchmarkStep(
            label="5. TaskA reorder docs + shift",
            task_label="Task A",
            messages=[sys_a, dyn_v2, doc_2, doc_1, q_3],
            cache_prompt=True,
        ),
        BenchmarkStep(
            label="6. TaskB cold (isolated)",
            task_label="Task B",
            messages=[sys_b, doc_1, q_b1],
            cache_prompt=True,
        ),
        BenchmarkStep(
            label="7. TaskB warm shift (doc_1)",
            task_label="Task B",
            messages=[sys_b, dyn_b, doc_1, q_b2],
            cache_prompt=True,
        ),
        BenchmarkStep(
            label="8. TaskA final warm verify",
            task_label="Task A",
            messages=[sys_a, dyn_v3, doc_1, doc_2, q_4],
            cache_prompt=True,
        ),
    ]


async def _run_step(
    client: httpx.AsyncClient,
    step: BenchmarkStep,
    model_id: str,
    max_tokens: int,
    stream: bool,
) -> StepObservation:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": step.messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "cache_prompt": step.cache_prompt,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    t0 = time.perf_counter()
    client_ttft_ms: float | None = None

    if not stream:
        resp = await client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        usage = data["usage"]
        timings = data.get("timings") or {}
        covas_cache = data.get("covas_cache") or {}
        client_ttft_ms = float(timings.get("ttft_ms", wall_ms))
        output_text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    else:
        usage = {}
        timings = {}
        covas_cache = {}
        output_parts: list[str] = []
        async with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                body = line[len("data: ") :]
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        if client_ttft_ms is None:
                            client_ttft_ms = (time.perf_counter() - t0) * 1000.0
                        output_parts.append(str(piece))
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("covas_cache"):
                    covas_cache = chunk["covas_cache"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
        output_text = "".join(output_parts)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if client_ttft_ms is None:
            client_ttft_ms = wall_ms

    prompt_tokens = int(usage.get("prompt_tokens", 0))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    decoded_tokens = int(covas_cache.get("decoded_tokens", prompt_tokens - cached_tokens))

    return StepObservation(
        label=step.label,
        task_label=step.task_label,
        wall_ms=wall_ms,
        client_ttft_ms=client_ttft_ms,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        decoded_tokens=decoded_tokens,
        completion_tokens=completion_tokens,
        covas_cache=covas_cache,
        timings=timings,
        output_text=output_text,
    )


def _format_segment_trace(covas_cache: dict[str, Any]) -> str:
    segs = covas_cache.get("segments") or []
    parts: list[str] = []
    for seg in segs:
        status = seg["status"].upper()
        if status == "HIT":
            parts.append(
                f"[{seg['index']}:{seg['role']} HIT@{seg['start_pos']}..{seg['end_pos']} "
                f"shift={seg['rerope_shift']:+d} reuse=x{seg['reuse_count']} "
                f"{seg['restore_ms']:.2f}ms]"
            )
        elif status == "MISS":
            saved_flag = "->stored" if seg.get("stored") else ""
            parts.append(
                f"[{seg['index']}:{seg['role']} MISS@{seg['start_pos']}..{seg['end_pos']}"
                f"{saved_flag}]"
            )
        else:
            parts.append(
                f"[{seg['index']}:{seg['role']} UNCACHE@{seg['start_pos']}..{seg['end_pos']}]"
            )
    return " ".join(parts)


def _print_report(observations: list[StepObservation], kv_status: dict[str, Any]) -> None:
    print("\n=== Re-RoPE KV Cache Benchmark Results ===")
    header = (
        f"{'Scenario':<32} {'Task':<6} {'Tok(P/C/D)':<15} {'Hit%':>5} "
        f"{'Rest':>7} {'Rope':>7} {'Dec':>7} {'Prefill':>8} "
        f"{'TTFT':>8} {'Gen':>7} {'Store':>7} {'Wall':>8} {'EffTPS':>8} {'GenTPS':>7}"
    )
    print(header)
    print("-" * len(header))
    for obs in observations:
        t = obs.timings
        hit_pct = (100.0 * obs.cached_tokens / obs.prompt_tokens) if obs.prompt_tokens > 0 else 0.0
        tok_col = f"{obs.prompt_tokens}/{obs.cached_tokens}/{obs.decoded_tokens}"
        print(
            f"{obs.label:<32} {obs.task_label:<6} {tok_col:<15} {hit_pct:>4.1f}% "
            f"{t.get('cache_restore_ms', 0.0):>6.2f}ms "
            f"{t.get('cache_rerope_ms', 0.0):>6.2f}ms "
            f"{t.get('prefill_decode_ms', 0.0):>6.2f}ms "
            f"{t.get('prefill_total_ms', 0.0):>7.2f}ms "
            f"{t.get('ttft_ms', 0.0):>7.2f}ms "
            f"{t.get('generation_ms', 0.0):>6.2f}ms "
            f"{t.get('cache_store_ms', 0.0):>6.2f}ms "
            f"{obs.wall_ms:>7.2f}ms "
            f"{t.get('effective_prompt_tps', 0.0):>8.1f} "
            f"{t.get('generation_tps', 0.0):>7.1f}"
        )

    print("\n=== Per-Request Segment Trace (from response.covas_cache.segments) ===")
    for obs in observations:
        thash = (obs.covas_cache.get("task_hash") or "")[:12]
        stored_kb = (obs.covas_cache.get("stored_bytes") or 0) / 1024.0
        print(
            f"{obs.label:<32} task={thash} stored={obs.covas_cache.get('stored_entries', 0)} "
            f"({stored_kb:.1f} KiB) | {_format_segment_trace(obs.covas_cache)}"
        )

    baseline = observations[0]
    warm_full = observations[2]
    warm_shift = observations[3]
    base_pre = baseline.timings.get("prefill_total_ms", 0.0)
    full_pre = warm_full.timings.get("prefill_total_ms", 0.0)
    shift_pre = warm_shift.timings.get("prefill_total_ms", 0.0)
    base_ttft = baseline.timings.get("ttft_ms", 0.0)
    full_ttft = warm_full.timings.get("ttft_ms", 0.0)
    shift_ttft = warm_shift.timings.get("ttft_ms", 0.0)

    print("\n=== Speedup Summary (Task A) ===")
    if full_pre > 0 and shift_pre > 0:
        print(
            f"Prefill speedup : warm 100% hit = {base_pre / full_pre:.2f}x "
            f"({base_pre:.2f}ms -> {full_pre:.2f}ms) | "
            f"shifted middle-inject = {base_pre / shift_pre:.2f}x "
            f"({base_pre:.2f}ms -> {shift_pre:.2f}ms)"
        )
    if full_ttft > 0 and shift_ttft > 0:
        print(
            f"TTFT speedup    : warm 100% hit = {base_ttft / full_ttft:.2f}x "
            f"({base_ttft:.2f}ms -> {full_ttft:.2f}ms) | "
            f"shifted middle-inject = {base_ttft / shift_ttft:.2f}x "
            f"({base_ttft:.2f}ms -> {shift_ttft:.2f}ms)"
        )

    print("\n=== Output Fidelity (Step 1 baseline vs Step 3 warm 100% hit) ===")
    exact_match = baseline.output_text == warm_full.output_text
    print(f"Exact greedy match: {exact_match}")
    for obs in observations:
        preview = " ".join(obs.output_text.split())
        if len(preview) > 100:
            preview = preview[:97] + "..."
        print(f"  {obs.label:<32} -> {preview!r}")

    print("\n=== Final /v1/kv/status ===")
    total_mib = kv_status.get("total_bytes", 0) / (1024.0 * 1024.0)
    print(
        f"mode={kv_status.get('mode')} tasks={kv_status.get('task_count')} "
        f"entries={kv_status.get('total_entries')} size={total_mib:.3f} MiB "
        f"hit_ratio={kv_status.get('cache_hit_ratio', 0.0):.3f}"
    )
    for thash, task in (kv_status.get("tasks") or {}).items():
        task_kib = task.get("size_bytes", 0) / 1024.0
        print(
            f"  Task {thash[:12]}: requests={task['request_count']} "
            f"entries={task['entry_count']} size={task_kib:.1f} KiB "
            f"cached/prompt={task['total_cached_tokens']}/{task['total_prompt_tokens']}"
        )
        for entry in task.get("entries") or []:
            print(
                f"    - {entry['msg_hash'][:12]} role={entry['role']:<9} "
                f"tokens={entry['n_tokens']:<4} base_pos={entry.get('base_pos', 0):<5} "
                f"bytes={entry['size_bytes']:<8} reuse_count={entry['reuse_count']}"
            )


async def _warmup(
    client: httpx.AsyncClient,
    step: BenchmarkStep,
    model_id: str,
    max_tokens: int,
    stream: bool,
) -> None:
    """Warm up Vulkan/backend shader pipelines and HTTP path, then clear KV state."""
    warm_cold = BenchmarkStep(
        label="warmup-cold",
        task_label=step.task_label,
        messages=step.messages,
        cache_prompt=True,
    )
    await _run_step(client, warm_cold, model_id, max_tokens=min(max_tokens, 2), stream=stream)
    await _run_step(client, warm_cold, model_id, max_tokens=min(max_tokens, 2), stream=stream)
    clear_resp = await client.post("/v1/kv/clear", json={})
    clear_resp.raise_for_status()


async def _run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    use_synthetic = args.synthetic or (args.base_url is None and args.model is None)
    repeat = args.block_repeat if args.block_repeat is not None else (1 if use_synthetic else 6)
    steps = build_benchmark_steps(repeat=repeat)

    if args.base_url is not None:
        async with httpx.AsyncClient(base_url=args.base_url, timeout=120.0) as client:
            if args.clear_first:
                await client.post("/v1/kv/clear", json={})
            models_resp = await client.get("/v1/models")
            models_resp.raise_for_status()
            models_data = models_resp.json().get("data") or []
            if not models_data:
                raise RuntimeError("Target server has no loaded model at /v1/models")
            model_id = args.model_alias or models_data[0]["id"]
            if not args.no_warmup:
                await _warmup(client, steps[0], model_id, args.max_tokens, args.stream)
            observations = [
                await _run_step(client, step, model_id, args.max_tokens, args.stream)
                for step in steps
            ]
            kv_status = (await client.get("/v1/kv/status")).json()
    else:
        from covas_inference import _native
        from covas_inference.api import create_app
        from covas_inference.engine import InferenceEngine
        from covas_inference.kv import ReRopeKvCacheManager

        with tempfile.TemporaryDirectory() as tmpdir:
            if use_synthetic:
                from tests.helpers.tiny_gguf import write_tiny_llama_gguf

                n_ctx = max(args.n_ctx, 2048) if args.n_ctx else 2048
                model_path = write_tiny_llama_gguf(Path(tmpdir) / "tiny-rerope-bench.gguf", n_ctx)
                model_id = args.model_alias or "tiny-rerope-bench"
            else:
                model_path = Path(args.model)
                n_ctx = args.n_ctx
                model_id = args.model_alias or model_path.stem

            _native.init_backend()
            _native.set_log_level(_native.LogLevel.WARN)
            model = _native.Model.load(
                _native.ModelConfig(
                    model_path=str(model_path),
                    n_gpu_layers=args.n_gpu_layers,
                )
            )
            ctx = _native.Context(
                model,
                _native.ContextConfig(
                    n_ctx=n_ctx,
                    n_batch=args.n_batch,
                    n_ubatch=args.n_ubatch,
                    n_seq_max=max(args.n_seq_max, 2),
                    kv_unified=True,
                    type_k=args.type_k,
                    type_v=args.type_v,
                ),
            )
            kv_mgr = ReRopeKvCacheManager(ctx)
            engine = InferenceEngine(model=model, ctx=ctx, model_id=model_id, kv_manager=kv_mgr)
            app = create_app(engine=engine)
            try:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://benchmark.local",
                    timeout=120.0,
                ) as client:
                    if not args.no_warmup:
                        await _warmup(client, steps[0], model_id, args.max_tokens, args.stream)
                    observations = [
                        await _run_step(client, step, model_id, args.max_tokens, args.stream)
                        for step in steps
                    ]
                    kv_status = (await client.get("/v1/kv/status")).json()
            finally:
                engine.close()

    _print_report(observations, kv_status)
    return {
        "observations": [
            {
                "label": o.label,
                "task_label": o.task_label,
                "wall_ms": round(o.wall_ms, 3),
                "client_ttft_ms": round(o.client_ttft_ms, 3),
                "prompt_tokens": o.prompt_tokens,
                "cached_tokens": o.cached_tokens,
                "decoded_tokens": o.decoded_tokens,
                "completion_tokens": o.completion_tokens,
                "covas_cache": o.covas_cache,
                "timings": o.timings,
                "output_text": o.output_text,
            }
            for o in observations
        ],
        "kv_status": kv_status,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark per-task Re-RoPE KV caching.")
    parser.add_argument("--base-url", help="Benchmark a running covas-server URL")
    parser.add_argument("--model", help="Path to GGUF model to load in-process (e.g. Qwen3-4B)")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use a small synthetic Llama GGUF model (default if --base-url/--model are omitted)",
    )
    parser.add_argument("--model-alias", help="Override model id sent in requests")
    parser.add_argument("--max-tokens", type=int, default=16, help="Tokens to generate per request")
    parser.add_argument("--n-ctx", type=int, default=4096, help="Context size for in-process mode")
    parser.add_argument("--n-batch", type=int, default=2048, help="Batch size for in-process mode")
    parser.add_argument("--n-ubatch", type=int, default=512, help="Ubatch size for in-process mode")
    parser.add_argument("--n-seq-max", type=int, default=8, help="Max sequence slots")
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU layers (-1 = all)")
    parser.add_argument("--type-k", default="f16", help="K cache type (e.g. f16, q8_0)")
    parser.add_argument("--type-v", default="f16", help="V cache type (e.g. f16, q8_0)")
    parser.add_argument(
        "--block-repeat",
        type=int,
        default=None,
        help="Paragraph repetition multiplier for document messages (default: 1 synthetic, 6 real)",
    )
    parser.add_argument("--stream", action="store_true", help="Benchmark SSE streaming path")
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip initial shader/pipeline warmup before measuring",
    )
    parser.add_argument(
        "--clear-first",
        action="store_true",
        help="POST /v1/kv/clear before starting (--base-url mode)",
    )
    parser.add_argument("--json-out", help="Write raw JSON benchmark results to this path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = asyncio.run(_run_benchmark(args))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
