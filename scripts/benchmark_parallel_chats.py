#!/usr/bin/env python3
"""Benchmark 4 concurrent parallel chats under tight KV cache budgets and size-pressure pruning.

Runs four simultaneous async conversations against a single covas-inference engine (or
running covas-server HTTP endpoint):
  - ops-chat  (20 turns, sliding window 12): SRE/Kubernetes operational thread (task 1)
  - data-chat (20 turns, sliding window 12): database/storage architecture thread (task 2)
  - docs-rag  (20 turns): static task root + 3 rotating reference specs + fresh Qs (task 3)
  - burst-chat (16 turns, sliding window 6): 8 fast turns, pauses while ops-chat advances
    to turn 13 (creating an idle eviction window), then resumes with turns 9..16 (task 4)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_OPS_PROMPTS = [
    (
        "helios-ingest pod-7 entered CrashLoopBackOff with exit code 137; "
        "state the immediate check."
    ),
    "Memory RSS hit 7.9 GiB against the 8 GiB limit on worker-east; recommend one mitigation.",
    (
        "Should we set Kubernetes terminationGracePeriodSeconds to 45s "
        "so gRPC streams drain cleanly?"
    ),
    "HPA scaled replicas from 12 to 24 when CPU exceeded 75% during ingest bursts; note one risk.",
    "Liveness probe timed out twice after GC pauses on node-19; suggest a probe tuning change.",
    "CoreDNS NXDOMAIN rate spiked during blue-green deploy; explain how ndots:5 amplifies it.",
    "Alert fired: TimescaleDB connection pool 94% saturated on eu-central-1; state first triage.",
    "p99 gRPC stream setup latency jumped to 180 ms after mTLS cert rotation; note likely cause.",
    "We enabled PDB minAvailable=80% on helios-ingest; warn on one cluster upgrade constraint.",
    (
        "Worker queue depth climbed to 42,000 items during LZ4 frame spikes; "
        "state backpressure action."
    ),
    "Prometheus scrape intervals on admin port 9090 lagged under CPU throttling; suggest a fix.",
    (
        "NetworkPolicy blocked health traffic from ingress controller namespace; "
        "name what to whitelist."
    ),
    (
        "Rolling restart drained AZ-a cleanly and error rate stayed below 0.2%; "
        "confirm canary readiness."
    ),
    "Summarize the active memory mitigation and PDB constraint discussed in ops-chat so far.",
    (
        "WAL segment backlog reached 96 MiB after brief disk IOPS stall on pvc-04; "
        "assess recovery risk."
    ),
    "Should we raise gRPC max_concurrent_streams per HTTP/2 connection from 100 to 250?",
    (
        "Alertmanager deduped 18 duplicate OOM notifications into #helios-ops; "
        "confirm webhook hygiene."
    ),
    (
        "Spot instance interruption drained 3 stateless relay nodes cleanly; "
        "verify zero data loss path."
    ),
    (
        "Post-maintenance latency settled at 24 ms p99 across all ingest pods; "
        "log verification status."
    ),
    "Close ops-chat thread with a 1-sentence readiness signoff for tonight's shift handoff.",
]

_DATA_PROMPTS = [
    "TimescaleDB chunk_time_interval is 24h in eu-central-1; state one query benefit.",
    "Autovacuum lagged behind 30k inserts/s on telemetry_events; suggest scale factor tuning.",
    "Composite B-tree index (tenant_id, region, ts DESC) grew to 140 GiB; note one bloat risk.",
    "Compression ratio reached 9.4x after switching older chunks to columnar; summarize win.",
    "Read replica lag in eu-west-1 spiked to 4.2s during heavy analytics queries; explain why.",
    "We split hot shards onto NVMe while aging chunks sit on GP3 EBS; confirm benefit.",
    "PgBouncer transaction pooling broke prepared statements on legacy reporter; give the fix.",
    (
        "Checkpoint completion_target=0.9 smoothed disk write bursts nicely; "
        "note why WAL buffers still matter."
    ),
    "Sequential scans appeared when queries filtered by event_type without tenant_id; explain.",
    "Partition pruning eliminated 29 of 30 chunks for 6-hour dashboard windows; confirm impact.",
    "Continuous aggregate materialization ran every 5 minutes; mention one freshness tradeoff.",
    "JSONB metadata tags ballooned TOAST table size by 40%; recommend schema normalization step.",
    "Logical replication slot retained 18 GiB WAL while consumer was offline; warn on disk impact.",
    "Recap the composite index columns and replica lag cause identified earlier in data-chat.",
    "Parallel query workers=4 improved multi-day rollup speed 3.1x; note memory multiplier risk.",
    "Deadlock occurred between chunk compression job and backfill updater; suggest lock ordering.",
    "S3 cold archive export after 14 days cut primary RDS spend 38%; confirm compliance.",
    (
        "Bloat check showed 12% dead tuples on lookup_tenants; "
        "schedule non-blocking REINDEX CONCURRENTLY."
    ),
    "Connection pool warm standby reduced failover reconnect jitter under 300 ms; acknowledge.",
    "Close data-chat with a 1-sentence storage capacity summary for Q2 review.",
]

_DOC_SPECS = [
    (
        "Reference Spec Alpha (Ingestion Protocol & Framing): helios-ingest exposes TLS 1.3 gRPC "
        "streaming on TCP port 8443 using protobuf envelope v4 with deterministic idempotency key "
        "`event_uuid` deduplicated across a 600-second window. Payloads use LZ4 frame compression, "
        "flush at 120 ms intervals or 4096 events, enforce a 15,000 req/s ceiling per tenant with "
        "RESOURCE_EXHAUSTED backpressure, limit retry rings to 20,000 frames, "
        "and shed bronze tier traffic ahead of silver and gold tiers under node pressure."
    ),
    (
        "Reference Spec Beta (Storage Retention & Failover Policy): Primary TimescaleDB telemetry "
        "clusters run in us-east-2 and eu-central-1 with 128 MiB WAL buffers, 24-hour hypertable "
        "chunks compressed after 48 hours, and read replicas for regional queries. Dead-letter "
        "overflow drains into helios-dlq-v2 (7-day retention). Standby disaster recovery runs in "
        "helios-dr-east (us-east-1) behind weighted Route53 DNS health checks with automated soak "
        "gates requiring 2 hours below 0.5% error rate before restoring primary weights."
    ),
    (
        "Reference Spec Gamma (SLO, Circuit Breaker & Hardening): Production SLA requires p99 "
        "ingest latency under 50 ms and 99.95% availability. Circuit breakers trip to degraded "
        "if DB write errors exceed 5% over a 30-second sliding window, emitting synthetic "
        "retry-after headers. Containers use 8 GiB limits with mandatory 6.0 GiB process "
        "high-watermarks that halt allocation cleanly, Prometheus on port 9090, "
        "OpenTelemetry 5% normal / 100% error sampling, and Thursday chaos drills."
    ),
]

_DOC_QUESTIONS = [
    "Per Spec Alpha, what is the idempotency deduplication window and gRPC port?",
    "Per Spec Beta, which topic stores drained retry overflow and for how many days?",
    "Per Spec Gamma, at what downstream DB write error threshold does the circuit breaker trip?",
    "Per Spec Alpha, which compression codec and flush interval are active?",
    "Per Spec Beta, how long is the DNS soak check before restoring primary traffic weights?",
    "Per Spec Gamma, what memory high-watermark triggers below the 8 GiB container limit?",
    "Per Spec Alpha, which tenant tier is shed first under node memory pressure?",
    "Per Spec Beta, where is standby DR cluster helios-dr-east hosted?",
    "Per Spec Gamma, what p99 ingest latency target defines the production SLO?",
    "Per Spec Alpha, what retry frame limit caps per-shard retry buffers?",
    "Per Spec Beta, after how many hours are 24-hour hypertable chunks compressed?",
    "Per Spec Gamma, which port exports Prometheus metrics and on what day are chaos drills run?",
    "Per Spec Alpha, what per-tenant rate ceiling enforces client backpressure?",
    "Per Spec Beta, what WAL buffer size runs on primary TimescaleDB ingest nodes?",
    "Per Spec Gamma, what OpenTelemetry sampling percentages apply to normal vs error spans?",
    "Per Spec Alpha, what gRPC status error signals tenant rate-limit backpressure?",
    "Per Spec Beta, what error-rate ceiling must hold during the Route53 soak window?",
    "Per Spec Gamma, what availability percentage is required alongside <50 ms p99 latency?",
    "Per Spec Alpha, what two batch flush limits trigger ingestion flushes?",
    "Per Spec Beta and Gamma together, name the two primary DB regions mentioned.",
]

_BURST_PROMPTS = [
    (
        "Edge gateway EU-north sees 4xx spikes from invalid auth headers; "
        "identify first metric to slice."
    ),
    "JWT issuer public key cache TTL is 300s; explain why JWKS rotation caused 401 blips.",
    "Rate limiter Redis pipeline timing crept from 1 ms to 9 ms; check pipelining batch size.",
    (
        "TLS handshake timeouts appeared on mobile clients over lossy LTE; "
        "suggest session ticket check."
    ),
    "CORS preflight OPTIONS burst doubled ingress RPS; recommend Access-Control-Max-Age value.",
    "Gateway upstream pool max_idle=64 exhausted during burst; note impact on ephemeral ports.",
    "Request ID header propagation failed across Async worker hop; verify traceparent forwarding.",
    "Before pausing burst-chat, state the JWKS cache TTL and upstream pool size just noted.",
    "Burst resumed: stale idle connections hit peer reset RST on first request after quiet period.",
    "WAF rule 942100 false-positived base64 telemetry query params; state safe exception scope.",
    "Header size limit 8 KiB rejected bloated SAML bearer tokens on admin route; give fix.",
    "Keepalive timeout mismatch between ALB (60s) and Envoy (55s) caused rare 502s; align them.",
    "gRPC-web transcoding proxy stripped trailing status headers on cancel; note debugging step.",
    "Check whether the earlier JWKS TTL from before the idle pause is still in active context.",
    "Brotli level 6 on edge API JSON responses added 14 ms p95 serialization cost; tune level.",
    "Close burst-chat with 1 crisp action item for edge gateway hardening.",
]


@dataclass(slots=True)
class ParallelTurnObs:
    global_step: int
    chat_id: str
    chat_type: str
    turn: int
    seq_id: int
    t_start_s: float
    t_end_s: float
    client_latency_ms: float
    client_ttft_ms: float
    prompt_tokens: int
    cached_tokens: int
    decoded_tokens: int
    completion_tokens: int
    hit_ratio: float
    cache_hits: int
    cache_misses: int
    stored_entries: int
    stored_bytes: int
    evicted_entries: int
    evicted_bytes: int
    cache_total_entries: int
    cache_total_bytes: int
    cache_pressure: float
    task_hash: str
    timings: dict[str, float]


def _strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


async def _post_turn(
    client: httpx.AsyncClient,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    chat_id: str,
    chat_type: str,
    turn: int,
    seq_id: int,
    max_tokens: int,
    stream: bool,
    run_t0: float,
) -> tuple[ParallelTurnObs, str]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "seq_id": seq_id,
        "cache_prompt": True,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    t0 = time.perf_counter()
    client_ttft_ms: float | None = None

    if not stream:
        resp = await client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        t_end = time.perf_counter()
        wall_ms = (t_end - t0) * 1000.0
        data = resp.json()
        usage = data["usage"]
        timings = {k: float(v) for k, v in (data.get("timings") or {}).items()}
        covas_cache = data.get("covas_cache") or {}
        client_ttft_ms = float(timings.get("ttft_ms", wall_ms))
        raw_output = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    else:
        usage = {}
        timings = {}
        covas_cache = {}
        parts: list[str] = []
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
                    piece = (choices[0].get("delta") or {}).get("content")
                    if piece:
                        if client_ttft_ms is None:
                            client_ttft_ms = (time.perf_counter() - t0) * 1000.0
                        parts.append(str(piece))
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("covas_cache"):
                    covas_cache = chunk["covas_cache"]
                if chunk.get("timings"):
                    timings = {k: float(v) for k, v in chunk["timings"].items()}
        t_end = time.perf_counter()
        raw_output = "".join(parts)
        wall_ms = (t_end - t0) * 1000.0
        if client_ttft_ms is None:
            client_ttft_ms = wall_ms

    clean = _strip_think_tags(raw_output) or raw_output.strip() or f"Ack {chat_id} t{turn}."
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    decoded_tokens = int(covas_cache.get("decoded_tokens", max(0, prompt_tokens - cached_tokens)))
    hit_ratio = float(
        covas_cache.get("hit_ratio", (cached_tokens / prompt_tokens) if prompt_tokens else 0.0)
    )

    obs = ParallelTurnObs(
        global_step=0,
        chat_id=chat_id,
        chat_type=chat_type,
        turn=turn,
        seq_id=seq_id,
        t_start_s=round(t0 - run_t0, 6),
        t_end_s=round(t_end - run_t0, 6),
        client_latency_ms=round(wall_ms, 3),
        client_ttft_ms=round(client_ttft_ms, 3),
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        decoded_tokens=decoded_tokens,
        completion_tokens=completion_tokens,
        hit_ratio=round(hit_ratio, 4),
        cache_hits=int(covas_cache.get("cache_hits", 0)),
        cache_misses=int(covas_cache.get("cache_misses", 0)),
        stored_entries=int(covas_cache.get("stored_entries", 0)),
        stored_bytes=int(covas_cache.get("stored_bytes", 0)),
        evicted_entries=int(covas_cache.get("evicted_entries", 0)),
        evicted_bytes=int(covas_cache.get("evicted_bytes", 0)),
        cache_total_entries=int(covas_cache.get("cache_total_entries", 0)),
        cache_total_bytes=int(covas_cache.get("cache_total_bytes", 0)),
        cache_pressure=float(covas_cache.get("cache_pressure", 0.0)),
        task_hash=str(covas_cache.get("task_hash", "")),
        timings=timings,
    )
    return obs, clean


def _fmt_user(text: str, use_synthetic: bool, use_no_think: bool, synth_tag: str) -> str:
    if use_synthetic:
        return synth_tag
    return f"{text} /no_think" if use_no_think else text


async def _run_sliding_worker(
    *,
    client: httpx.AsyncClient,
    model_id: str,
    chat_id: str,
    chat_type: str,
    system_text: str,
    prompts: list[str],
    window_entries: int,
    seq_id: int,
    stagger_s: float,
    max_tokens: int,
    stream: bool,
    use_synthetic: bool,
    use_no_think: bool,
    run_t0: float,
    release_event_at_turn: tuple[int, asyncio.Event] | None = None,
    pause_after_turn: tuple[int, asyncio.Event] | None = None,
) -> list[ParallelTurnObs]:
    obs_list: list[ParallelTurnObs] = []
    history: list[dict[str, str]] = []
    sys_msg = {"role": "system", "content": system_text}

    try:
        if stagger_s > 0.0:
            await asyncio.sleep(stagger_s)
        for idx, raw_prompt in enumerate(prompts, start=1):
            u_text = _fmt_user(
                raw_prompt,
                use_synthetic,
                use_no_think,
                f"{chat_id} step {idx}: check pod latency, throughput, and status.",
            )
            history.append({"role": "user", "content": u_text})
            active = [sys_msg, *history[-window_entries:]]
            obs, reply = await _post_turn(
                client,
                model_id,
                active,
                chat_id=chat_id,
                chat_type=chat_type,
                turn=idx,
                seq_id=seq_id,
                max_tokens=max_tokens,
                stream=stream,
                run_t0=run_t0,
            )
            obs_list.append(obs)
            history.append({"role": "assistant", "content": reply})

            if release_event_at_turn is not None and idx == release_event_at_turn[0]:
                release_event_at_turn[1].set()
            if pause_after_turn is not None and idx == pause_after_turn[0]:
                await pause_after_turn[1].wait()
    finally:
        if release_event_at_turn is not None:
            release_event_at_turn[1].set()
    return obs_list


async def _run_docs_worker(
    *,
    client: httpx.AsyncClient,
    model_id: str,
    seq_id: int,
    stagger_s: float,
    max_tokens: int,
    stream: bool,
    use_synthetic: bool,
    use_no_think: bool,
    run_t0: float,
) -> list[ParallelTurnObs]:
    sys_msg = {
        "role": "system",
        "content": (
            "Role: DocsQA. Answer the user's question from the provided reference specification "
            "block in 1 concise plain-text sentence citing exact values."
        )
        if not use_synthetic
        else "DocsQA system root.",
    }
    if stagger_s > 0.0:
        await asyncio.sleep(stagger_s)

    obs_list: list[ParallelTurnObs] = []
    for idx, q_text in enumerate(_DOC_QUESTIONS, start=1):
        spec_idx = (idx - 1) % 3
        if use_synthetic:
            block = (
                f"Spec block {spec_idx}: port 8443 codec lz4 flush 120ms cap 15000 "
                f"watermark 6GiB shard-{spec_idx} retention 7d threshold 5pct."
            )
            q_msg = f"Docs question {idx}: summarize spec block {spec_idx} limits."
        else:
            block = _DOC_SPECS[spec_idx]
            q_msg = f"{q_text} /no_think" if use_no_think else q_text
        messages = [
            sys_msg,
            {"role": "user", "content": block},
            {"role": "user", "content": q_msg},
        ]
        obs, _ = await _post_turn(
            client,
            model_id,
            messages,
            chat_id="docs-rag",
            chat_type="rag_churn",
            turn=idx,
            seq_id=seq_id,
            max_tokens=max_tokens,
            stream=stream,
            run_t0=run_t0,
        )
        obs_list.append(obs)
    return obs_list


def _summarize_obs(obs_list: list[ParallelTurnObs]) -> dict[str, Any]:
    if not obs_list:
        return {}
    n = float(len(obs_list))
    prefills = [o.timings.get("prefill_total_ms", 0.0) for o in obs_list]
    client_ms = [o.client_latency_ms for o in obs_list]
    ttfts = [o.timings.get("ttft_ms", 0.0) for o in obs_list]
    total_prompt = sum(o.prompt_tokens for o in obs_list)
    total_cached = sum(o.cached_tokens for o in obs_list)
    peak_bytes = max(o.cache_total_bytes for o in obs_list)
    peak_entries = max(o.cache_total_entries for o in obs_list)
    final_bytes = obs_list[-1].cache_total_bytes
    final_entries = obs_list[-1].cache_total_entries
    return {
        "turns": len(obs_list),
        "prompt_tokens": total_prompt,
        "cached_tokens": total_cached,
        "hit_pct": round((100.0 * total_cached / total_prompt) if total_prompt else 0.0, 2),
        "mean_prefill_ms": round(sum(prefills) / n, 3),
        "p95_prefill_ms": round(_percentile(prefills, 0.95), 3),
        "mean_ttft_ms": round(sum(ttfts) / n, 3),
        "mean_client_ms": round(sum(client_ms) / n, 3),
        "p95_client_ms": round(_percentile(client_ms, 0.95), 3),
        "sum_prefill_ms": round(sum(prefills), 3),
        "peak_cache_bytes": peak_bytes,
        "peak_cache_entries": peak_entries,
        "final_cache_bytes": final_bytes,
        "final_cache_entries": final_entries,
        "evicted_entries": sum(o.evicted_entries for o in obs_list),
        "evicted_bytes": sum(o.evicted_bytes for o in obs_list),
        "prune_events": sum(1 for o in obs_list if o.evicted_entries > 0),
    }


async def _execute_parallel_run(
    *,
    client: httpx.AsyncClient,
    run_label: str,
    model_id: str,
    kv_mode: str,
    window_entries: int,
    max_tokens: int,
    stream: bool,
    use_synthetic: bool,
    use_no_think: bool,
    assign_distinct_seqs: bool,
) -> dict[str, Any]:
    run_t0 = time.perf_counter()
    burst_resume = asyncio.Event()

    ops_sys = (
        "Role: OpsSRE. Answer cluster & Kubernetes reliability questions concisely in 1 sentence."
        if not use_synthetic
        else "OpsSRE synthetic system prompt."
    )
    data_sys = (
        "Role: DataArch. Answer TimescaleDB storage, query & replication questions in 1 sentence."
        if not use_synthetic
        else "DataArch synthetic system prompt."
    )
    burst_sys = (
        "Role: EdgeOps. Answer edge gateway, TLS, and rate-limiter questions in 1 sentence."
        if not use_synthetic
        else "EdgeOps synthetic system prompt."
    )

    seq_ids = (0, 1, 2, 3) if assign_distinct_seqs else (0, 0, 0, 0)
    results = await asyncio.gather(
        _run_sliding_worker(
            client=client,
            model_id=model_id,
            chat_id="ops-chat",
            chat_type="sliding_ops",
            system_text=ops_sys,
            prompts=_OPS_PROMPTS,
            window_entries=window_entries,
            seq_id=seq_ids[0],
            stagger_s=0.00,
            max_tokens=max_tokens,
            stream=stream,
            use_synthetic=use_synthetic,
            use_no_think=use_no_think,
            run_t0=run_t0,
            release_event_at_turn=(13, burst_resume),
        ),
        _run_sliding_worker(
            client=client,
            model_id=model_id,
            chat_id="data-chat",
            chat_type="sliding_data",
            system_text=data_sys,
            prompts=_DATA_PROMPTS,
            window_entries=window_entries,
            seq_id=seq_ids[1],
            stagger_s=0.04,
            max_tokens=max_tokens,
            stream=stream,
            use_synthetic=use_synthetic,
            use_no_think=use_no_think,
            run_t0=run_t0,
        ),
        _run_docs_worker(
            client=client,
            model_id=model_id,
            seq_id=seq_ids[2],
            stagger_s=0.08,
            max_tokens=max_tokens,
            stream=stream,
            use_synthetic=use_synthetic,
            use_no_think=use_no_think,
            run_t0=run_t0,
        ),
        _run_sliding_worker(
            client=client,
            model_id=model_id,
            chat_id="burst-chat",
            chat_type="burst_idle",
            system_text=burst_sys,
            prompts=_BURST_PROMPTS,
            window_entries=max(4, min(window_entries, 6)),
            seq_id=seq_ids[3],
            stagger_s=0.12,
            max_tokens=max_tokens,
            stream=stream,
            use_synthetic=use_synthetic,
            use_no_think=use_no_think,
            run_t0=run_t0,
            pause_after_turn=(8, burst_resume),
        ),
    )

    wall_total_s = time.perf_counter() - run_t0
    all_obs = [item for sub in results for item in sub]
    all_obs.sort(key=lambda o: (o.t_end_s, o.t_start_s, o.chat_id, o.turn))
    for step_idx, item in enumerate(all_obs, start=1):
        item.global_step = step_idx

    burst_pause_step = next(
        (o.global_step for o in all_obs if o.chat_id == "burst-chat" and o.turn == 8), 0
    )
    burst_resume_step = next(
        (o.global_step for o in all_obs if o.chat_id == "burst-chat" and o.turn == 9), 0
    )

    kv_status = (await client.get("/v1/kv/status")).json()
    overall = _summarize_obs(all_obs)
    per_chat = {
        cid: _summarize_obs([o for o in all_obs if o.chat_id == cid])
        for cid in ("ops-chat", "data-chat", "docs-rag", "burst-chat")
    }

    _print_run_report(run_label, kv_mode, wall_total_s, overall, per_chat, kv_status)
    return {
        "label": run_label,
        "kv_mode": kv_mode,
        "wall_total_s": round(wall_total_s, 3),
        "burst_pause_step": burst_pause_step,
        "burst_resume_step": burst_resume_step,
        "overall": overall,
        "per_chat": per_chat,
        "observations": [asdict(o) for o in all_obs],
        "kv_status": kv_status,
    }


def _print_run_report(
    label: str,
    kv_mode: str,
    wall_total_s: float,
    overall: dict[str, Any],
    per_chat: dict[str, dict[str, Any]],
    kv_status: dict[str, Any],
) -> None:
    peak_mib = overall["peak_cache_bytes"] / (1024.0 * 1024.0)
    final_mib = overall["final_cache_bytes"] / (1024.0 * 1024.0)
    ev_mib = overall["evicted_bytes"] / (1024.0 * 1024.0)
    print(f"\n=== Parallel Run: {label} (mode={kv_mode}, wall={wall_total_s:.2f}s) ===")
    print(
        f"  Overall (76 reqs): hit={overall['hit_pct']:>5.1f}% | "
        f"prefill mean={overall['mean_prefill_ms']:>6.2f}ms "
        f"p95={overall['p95_prefill_ms']:>6.2f}ms | "
        f"client mean={overall['mean_client_ms']:>6.2f}ms "
        f"p95={overall['p95_client_ms']:>6.2f}ms"
    )
    if kv_mode == "rerope":
        max_b = kv_status.get("max_bytes", 0) / (1024.0 * 1024.0)
        pressure = kv_status.get("cache_pressure", 0.0)
        print(
            f"  Cache budget={max_b:.2f} MiB | peak={peak_mib:.2f} MiB "
            f"({overall['peak_cache_entries']} entries) | final={final_mib:.2f} MiB "
            f"({overall['final_cache_entries']} entries, pressure={pressure:.1%}) | "
            f"evicted={overall['evicted_entries']} "
            f"({ev_mib:.2f} MiB, {overall['prune_events']} prune steps)"
        )
    print("  Per-chat breakdown:")
    for cid, st in per_chat.items():
        print(
            f"    {cid:<10} turns={st['turns']:>2} hit={st['hit_pct']:>5.1f}% "
            f"prefill={st['mean_prefill_ms']:>6.2f}ms p95={st['p95_prefill_ms']:>6.2f}ms "
            f"client={st['mean_client_ms']:>6.2f}ms"
        )
    if kv_mode == "rerope":
        all_entries = [
            e
            for task in (kv_status.get("tasks") or {}).values()
            for e in (task.get("entries") or [])
        ]
        all_entries.sort(key=lambda e: (-int(e["reuse_count"]), -float(e["retention_score"])))
        print("  Top 6 surviving entries by reuse_count:")
        for e in all_entries[:6]:
            print(
                f"    hash={e['msg_hash'][:10]} role={e['role']:<9} tok={e['n_tokens']:>3} "
                f"reuse=x{e['reuse_count']:<2} score={e['retention_score']:.3f} "
                f"idle={e['idle_seconds']:.2f}s"
            )


async def _warmup(
    client: httpx.AsyncClient,
    model_id: str,
    use_synthetic: bool,
    use_no_think: bool,
    max_tokens: int,
    stream: bool,
) -> None:
    msg = "Warmup ping." if use_synthetic else "Reply with ok. /no_think"
    if not use_synthetic and not use_no_think:
        msg = "Reply with ok."
    await _post_turn(
        client,
        model_id,
        [{"role": "system", "content": "Warmup system."}, {"role": "user", "content": msg}],
        chat_id="warmup",
        chat_type="warmup",
        turn=0,
        seq_id=0,
        max_tokens=min(4, max_tokens),
        stream=stream,
        run_t0=time.perf_counter(),
    )
    await client.post("/v1/kv/clear", json={})


async def _run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    use_synthetic = args.synthetic or (not args.base_url and not args.model)
    max_tokens = args.max_tokens if args.max_tokens is not None else (6 if use_synthetic else 36)
    n_ctx = args.n_ctx if args.n_ctx is not None else (4096 if use_synthetic else 6144)
    use_no_think = not args.think

    raw_budgets = args.cache_budgets_mb or ("0.35,0.20" if use_synthetic else "110,64")
    budgets_mb = [float(x.strip()) for x in raw_budgets.split(",") if x.strip()]

    runs_out: dict[str, Any] = {}
    model_info_out: dict[str, Any] = {}

    if args.base_url:
        async with httpx.AsyncClient(base_url=args.base_url, timeout=180.0) as client:
            if args.clear_first:
                await client.post("/v1/kv/clear", json={})
            models_resp = await client.get("/v1/models")
            models_resp.raise_for_status()
            mdata = models_resp.json().get("data") or []
            model_id = args.model_alias or (mdata[0]["id"] if mdata else "default")
            status = (await client.get("/v1/kv/status")).json()
            mode = str(status.get("mode", "rerope"))
            runs_out["server"] = await _execute_parallel_run(
                client=client,
                run_label="server",
                model_id=model_id,
                kv_mode=mode,
                window_entries=args.window_entries,
                max_tokens=max_tokens,
                stream=args.stream,
                use_synthetic=use_synthetic,
                use_no_think=use_no_think,
                assign_distinct_seqs=(mode == "prefix"),
            )
    else:
        from covas_inference import _native
        from covas_inference.api import create_app
        from covas_inference.engine import InferenceEngine
        from covas_inference.kv import (
            CachePruningConfig,
            PrefixKvCacheManager,
            ReRopeKvCacheManager,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            if use_synthetic:
                from tests.helpers.tiny_gguf import write_tiny_llama_gguf

                model_path = write_tiny_llama_gguf(Path(tmpdir) / "tiny-parallel.gguf", n_ctx)
                model_id = args.model_alias or "tiny-parallel"
            else:
                model_path = Path(args.model)
                model_id = args.model_alias or model_path.stem

            _native.init_backend()
            _native.set_log_level(_native.LogLevel.WARN)
            model = _native.Model.load(
                _native.ModelConfig(model_path=str(model_path), n_gpu_layers=args.n_gpu_layers)
            )
            info = model.info()
            model_info_out = {
                "description": info.description,
                "n_layer": info.n_layer,
                "n_embd": info.n_embd,
                "n_head": info.n_head,
                "n_head_kv": info.n_head_kv,
                "n_ctx": n_ctx,
                "type_k": args.type_k,
                "type_v": args.type_v,
            }
            ctx = _native.Context(
                model,
                _native.ContextConfig(
                    n_ctx=n_ctx,
                    n_batch=args.n_batch,
                    n_ubatch=args.n_ubatch,
                    n_seq_max=max(args.n_seq_max, 8),
                    kv_unified=True,
                    type_k=args.type_k,
                    type_v=args.type_v,
                ),
            )

            configs_to_run: list[tuple[str, str, float]] = [
                (f"rerope_{b:g}mb", "rerope", b) for b in budgets_mb
            ]
            if args.include_prefix:
                configs_to_run.append(("prefix", "prefix", 0.0))

            for run_label, mode, budget_mb in configs_to_run:
                ctx.kv_clear(False)
                if mode == "rerope":
                    pruning_cfg = CachePruningConfig(
                        max_bytes=int(budget_mb * 1024 * 1024),
                        target_ratio=args.target_ratio,
                        recency_weight=args.recency_weight,
                        frequency_weight=args.frequency_weight,
                        recency_half_life_seconds=args.half_life_seconds,
                        recency_half_life_requests=args.half_life_requests,
                        min_age_seconds=args.min_age_seconds,
                        pin_task_root=args.pin_task_root,
                    )
                    kv_mgr: Any = ReRopeKvCacheManager(ctx, pruning=pruning_cfg)
                else:
                    kv_mgr = PrefixKvCacheManager(ctx)

                engine = InferenceEngine(model=model, ctx=ctx, model_id=model_id, kv_manager=kv_mgr)
                app = create_app(engine=engine)
                try:
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://parallel-bench.local",
                        timeout=180.0,
                    ) as client:
                        if not args.no_warmup:
                            await _warmup(
                                client,
                                model_id,
                                use_synthetic,
                                use_no_think,
                                max_tokens,
                                args.stream,
                            )
                        runs_out[run_label] = await _execute_parallel_run(
                            client=client,
                            run_label=run_label,
                            model_id=model_id,
                            kv_mode=mode,
                            window_entries=args.window_entries,
                            max_tokens=max_tokens,
                            stream=args.stream,
                            use_synthetic=use_synthetic,
                            use_no_think=use_no_think,
                            assign_distinct_seqs=(mode == "prefix"),
                        )
                finally:
                    engine.close()

    return {
        "config": {
            "use_synthetic": use_synthetic,
            "use_no_think": use_no_think,
            "window_entries": args.window_entries,
            "max_tokens": max_tokens,
            "n_ctx": n_ctx,
            "cache_budgets_mb": budgets_mb,
            "target_ratio": args.target_ratio,
            "recency_weight": args.recency_weight,
            "frequency_weight": args.frequency_weight,
            "half_life_seconds": args.half_life_seconds,
            "half_life_requests": args.half_life_requests,
            "min_age_seconds": args.min_age_seconds,
            "pin_task_root": args.pin_task_root,
            "stream": args.stream,
            "model_info": model_info_out,
        },
        "runs": runs_out,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark 4 concurrent parallel chats under size-constrained KV cache pruning."
    )
    parser.add_argument("--base-url", help="Benchmark a running covas-server URL")
    parser.add_argument("--model", help="Path to GGUF model to load in-process")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic tiny Llama GGUF")
    parser.add_argument("--model-alias", help="Override public model id sent in requests")
    parser.add_argument(
        "--cache-budgets-mb",
        help="Comma-separated Re-RoPE budgets in MiB (default: 110,64 real / 0.35,0.20 synth)",
    )
    parser.add_argument(
        "--include-prefix",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also run dedicated-seq Prefix baseline (default: True)",
    )
    parser.add_argument("--window-entries", type=int, default=12, help="Sliding window entries")
    parser.add_argument("--max-tokens", type=int, default=None, help="Max generated tokens/turn")
    parser.add_argument("--n-ctx", type=int, default=None, help="Context length")
    parser.add_argument("--n-batch", type=int, default=2048, help="Batch size")
    parser.add_argument("--n-ubatch", type=int, default=512, help="Ubatch size")
    parser.add_argument("--n-seq-max", type=int, default=8, help="Max sequence slots")
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU offload layers")
    parser.add_argument("--type-k", default="f16", help="K cache dtype")
    parser.add_argument("--type-v", default="f16", help="V cache dtype")
    parser.add_argument("--target-ratio", type=float, default=0.80, help="Low-watermark ratio")
    parser.add_argument("--recency-weight", type=float, default=1.0, help="Recency score weight")
    parser.add_argument(
        "--frequency-weight", type=float, default=0.75, help="Frequency score weight"
    )
    parser.add_argument(
        "--half-life-seconds", type=float, default=60.0, help="Time half-life in seconds"
    )
    parser.add_argument(
        "--half-life-requests", type=int, default=20, help="Request half-life for decay"
    )
    parser.add_argument(
        "--min-age-seconds", type=float, default=0.0, help="Soft protection grace window"
    )
    parser.add_argument(
        "--pin-task-root",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pin each task's system prompt against eviction (default: False)",
    )
    parser.add_argument("--think", action="store_true", help="Do not append /no_think")
    parser.add_argument("--stream", action="store_true", help="Use SSE streaming requests")
    parser.add_argument("--no-warmup", action="store_true", help="Skip warmup turn")
    parser.add_argument("--clear-first", action="store_true", help="Clear server cache first")
    parser.add_argument("--json-out", help="Write full JSON benchmark results to path")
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
