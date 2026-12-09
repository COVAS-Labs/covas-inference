#!/usr/bin/env python3
"""Benchmark a continuous 200-entry chat with an evolving narrative and 50-entry sliding window.

Runs an authentic 100-turn (200 alternating user/assistant entries) engineering & incident
conversation ("Project Helios") across four 25-turn arcs with a static assistant role and
guidelines system prompt, while retaining only the latest `--window-entries` (default 50)
entries in context. Supports independent live rollouts for both `rerope` and `prefix` KV cache
managers, recalls/honesty probe scoring, and full Markdown transcript export.

Usage examples:
    # Self-contained synthetic smoke benchmark (Re-RoPE vs Prefix)
    uv run python scripts/benchmark_sliding_chat.py --synthetic --kv-mode both

    # Head-to-head live conversation on Qwen3-4B with q8_0 KV cache + full transcripts
    uv run python scripts/benchmark_sliding_chat.py \\
      --model /path/to/Qwen3-4B-Q4_K_M.gguf \\
      --kv-mode both --type-k q8_0 --type-v q8_0 \\
      --transcript-dir ./transcripts --json-out helios_200_50.json

    # Against a running covas-server instance
    uv run python scripts/benchmark_sliding_chat.py --base-url http://127.0.0.1:8000 --clear-first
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


@dataclass(frozen=True, slots=True)
class ScriptedTurn:
    arc: str
    prompt: str
    probe_name: str = ""
    probe_groups: tuple[tuple[str, ...], ...] = ()


@dataclass(slots=True)
class TurnObservation:
    turn: int
    arc: str
    total_entries_so_far: int
    window_entries: int
    phase: str
    prompt_tokens: int
    cached_tokens: int
    decoded_tokens: int
    completion_tokens: int
    hit_ratio: float
    cache_hits: int
    cache_misses: int
    stored_entries: int
    stored_bytes: int
    task_entry_count: int
    task_total_bytes: int
    shifted_segments: int
    min_shift: int
    max_shift: int
    wall_ms: float
    client_ttft_ms: float
    timings: dict[str, float]
    user_text: str
    raw_output: str
    clean_output: str
    probe_name: str = ""
    probe_passed: bool | None = None
    probe_expected: list[list[str]] = field(default_factory=list)


def _strip_think_tags(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0].strip()
    return cleaned


def _evaluate_probe(
    clean_output: str,
    probe_groups: tuple[tuple[str, ...], ...],
) -> bool:
    low = clean_output.lower()
    return all(any(term.lower() in low for term in group) for group in probe_groups)


def build_system_message(*, use_synthetic: bool) -> dict[str, str]:
    if use_synthetic:
        return {
            "role": "system",
            "content": (
                "Role: Helios Systems Copilot. "
                "Guidelines: follow latest decisions, be concise, preserve numbers and units."
            ),
        }
    return {
        "role": "system",
        "content": (
            "Role Description: You are Helios Copilot, a senior systems and reliability engineer "
            "embedded in an ongoing architecture, tuning, and incident-response thread for "
            "Project Helios.\n"
            "Response Guidelines:\n"
            "1. Track evolving specs carefully: whenever a later turn updates an earlier "
            "parameter,"
            "owner, or threshold, treat the newest value as authoritative.\n"
            "2. Reply in 1-2 crisp, direct plain-text sentences citing exact service names, "
            "identifiers, and numeric units from the active context.\n"
            "3. Never invent trimmed history: if asked about a detail from an older turn that is "
            "no longer visible in the active conversation window, state clearly that it is no "
            "longer in the current context window."
        ),
    }


def _helios_100_turns() -> list[ScriptedTurn]:
    """Return 100 coherent sequential turns across 4 evolving Project Helios arcs."""
    raw: list[tuple[str, str, str, tuple[tuple[str, ...], ...]]] = [
        # --- Arc 1: Turns 1..25 (Core Architecture & Data Pipeline — Growing Phase) ---
        (
            "Arc 1: Architecture",
            (
                "We are kicking off Project Helios, a multi-tenant telemetry pipeline. Give one "
                "key risk to design around first."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Let's lock in the entry service name: `helios-ingest`, accepting gRPC streams on "
                "port 8443. Acknowledge this service spec."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "For wire compression on `helios-ingest`, we are starting with `zstd` at "
                "compression level 3. Note two tradeoffs vs uncompressed payloads."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Actually bump `zstd` from level 3 to level 5 to save WAN egress between edge "
                "POPs. Confirm the updated codec config."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Downstream storage uses `TimescaleDB` in `eu-central-1` with a WAL ring buffer "
                "of `128 MiB` per ingest node. Confirm why 128 MiB helps."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "We added a warm read-replica of `TimescaleDB` in `eu-west-1` purely for "
                "cross-region disaster recovery. Note one replication lag caveat."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Our stream partition key is `(tenant_id, region)` and initial batch flush "
                "interval is `250 ms`. How do those interact?"
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Transport security requires strict `mTLS` with automated leaf certificates "
                "rotated every `24h`. Mention one operational benefit."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "We enforce a per-tenant ingest rate limit of `15,000 req/s` before applying "
                "client backpressure. Summarize that boundary."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Storage retention in `TimescaleDB` uses 1-day hypertable chunks compressed after "
                "48 hours. Why does 1-day chunking fit here?"
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "PagerDuty routing goes to `#helios-ops` with primary on-call lead `Maya Chen`. "
                "Acknowledge the escalation contact."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "For large enterprise tenants with bursty IoT sensors, what should we watch for "
                "with the `(tenant_id, region)` partition key?"
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Let's add deterministic idempotency keys (`event_uuid`) deduplicated across a "
                "`10-minute` rolling window. Note the memory implication."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Should `helios-ingest` expose Prometheus metrics on a separate admin port `9090` "
                "rather than `8443`? Answer briefly."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Quick checkpoint: state the primary database region, the WAL ring buffer size, "
                "and the primary on-call lead established so far."
            ),
            "T15 Arc 1 checkpoint",
            (("eu-central-1",), ("128 mib", "128mib"), ("maya chen", "maya")),
        ),
        (
            "Arc 1: Architecture",
            (
                "We will run `16` worker threads per `helios-ingest` pod initially with CPU "
                "limits at 4 vCPUs. Note how worker queues map to partitions."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Let's set gRPC keepalive pings to every `30 s` to catch half-open L4 balancer "
                "sockets early. Any caveat?"
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "For schema validation, `helios-ingest` rejects malformed protobuf payloads with "
                "`INVALID_ARGUMENT` before queuing. Why fail before the ring buffer?"
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Health probes: `/livez` checks process liveness and `/readyz` verifies "
                "`TimescaleDB` pool connectivity. How should Kubernetes use `/readyz`?"
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "We added OpenTelemetry tail sampling at `5%` for normal requests and `100%` for "
                "errors or spans > 200 ms. Summarize the goal."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Deployments use blue-green rollouts gated on zero 5xx spikes over a `5-minute` "
                "bake window. Confirm."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "If `mTLS` rotation stalls cleanly before expiry, what alert threshold before the "
                "`24h` TTL should fire to `#helios-ops`?"
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Let's tag every ingested batch with `schema_version=v1` in metadata headers for "
                "future parser evolution. Note one benefit."
            ),
            "",
            (),
        ),
        (
            "Arc 1: Architecture",
            (
                "Checkpoint before load tests: what are the current compression codec+level, "
                "batch flush interval, and per-tenant rate limit?"
            ),
            "T24 pre-load checkpoint",
            (("zstd",), ("5", "level 5"), ("250",), ("15,000", "15000")),
        ),
        (
            "Arc 1: Architecture",
            (
                "Everything for baseline Arc 1 is staged for synthetic load testing. Give a "
                "1-sentence readiness summary."
            ),
            "",
            (),
        ),
        # --- Arc 2: Turns 26..50 (Load Testing & Parameter Tuning — Sliding Phase Starts T26) ---
        (
            "Arc 2: Tuning",
            (
                "Load test run #1 hit `42,000 events/s` across synthetic tenants, well above the "
                "15,000 req/s single-tenant cap. What saturates first at 250 ms flushes?"
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Flamegraphs show `zstd` level 5 spending 38% CPU inside `helios-ingest` during "
                "peak bursts. Why does that bottleneck tail latency?"
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Also `250 ms` batch flushing caused sawtooth p99 latency spikes under `42,000 "
                "events/s`. Recommend whether to shorten or lengthen the flush window."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Decision: update the batch flush interval from `250 ms` down to `120 ms`. Record "
                "this change and note one tradeoff."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Re-running load test after `120 ms` flush change cut p99 queuing jitter by 41%. "
                "What CPU hotspot still remains?"
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Let's compare switching `helios-ingest` wire compression from `zstd` level 5 to "
                "`lz4`. Give one latency and one bandwidth impact."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Decision: switch compression codec from `zstd` to `lz4` permanently for "
                "`helios-ingest`. Confirm the active codec."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "With `lz4` enabled, CPU usage dropped to 44%, exposing lock contention inside "
                "the `16` worker threads."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Should we scale workers up to `32` threads on 8-vCPU nodes alongside per-thread "
                "ring shards? Explain briefly."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Decision: raise worker threads from `16` to `32` with shard-local queues. "
                "Confirm the updated worker count."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Mid-tuning recap: what are the UPDATED compression codec, batch flush interval, "
                "and worker thread count now?"
            ),
            "T36 updated tuning recap",
            (("lz4",), ("120",), ("32",)),
        ),
        (
            "Arc 2: Tuning",
            (
                "Some malformed downstream rows timed out retries cleanly, so we need a "
                "dead-letter topic. Suggest a short topic naming convention."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Decision: route permanently failed batches to dead-letter stream `helios-dlq-v2` "
                "with a `7-day` retention policy. Acknowledge."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            "What metrics should trigger replay alerts when messages land in `helios-dlq-v2`?",
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "We also need an automated circuit breaker if downstream DB write errors exceed "
                "`5%` over a `30 s` sliding window. Confirm these trip thresholds."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "How should `helios-ingest` behave while that `5% / 30 s` circuit breaker is "
                "OPEN—fail fast or spool to `helios-dlq-v2`?"
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Load test run #3 sustained `48,000 events/s` at p99 `24 ms` with `lz4`, `120 ms` "
                "flush, and `32` workers. Summarize the result."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Did `lz4` compression ratios during load test run #3 keep WAN egress within "
                "acceptable limits compared to earlier `zstd` results?"
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Performance engineer `Devon Patel` signed off on the tuned load-test baseline "
                "today. Note the sign-off."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Quick Arc 2 verification: name the dead-letter stream + retention, circuit "
                "breaker threshold, and performance sign-off engineer."
            ),
            "T45 Arc 2 verification",
            (
                ("helios-dlq-v2",),
                ("7-day", "7 day", "7 days"),
                ("5%",),
                ("30",),
                ("devon patel", "devon"),
            ),
        ),
        (
            "Arc 2: Tuning",
            (
                "Before promoting to canary, let's verify connection pooling: `PgBouncer` in "
                "transaction mode with max `200` server connections."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Should `helios-ingest` expose a feature flag `HELIOS_FAST_FAIL=true` to toggle "
                "strict circuit breaking? Answer briefly."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Memory profiling at 48k events/s showed peak RSS steady at `2.4 GiB` per pod on "
                "`8 GiB` container limits. Is that headroom healthy?"
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Let's freeze tuning config `v1.4-rc2` ahead of US canary deployment. List the "
                "core tuned settings (`lz4`, `120 ms`, `32` threads) in one line."
            ),
            "",
            (),
        ),
        (
            "Arc 2: Tuning",
            (
                "Final check before production rollout: summarize the active compression codec, "
                "flush interval, worker threads, and `helios-dlq-v2` retention."
            ),
            "T50 pre-canary summary",
            (("lz4",), ("120",), ("32",), ("helios-dlq-v2",), ("7",)),
        ),
        # --- Arc 3: Turns 51..75 (Live Production Incident INC-4072) ---
        (
            "Arc 3: Incident",
            (
                "Canary deployed to `us-east-2` at 14:05 UTC cleanly handling initial production "
                "traffic."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "ALERT: At 14:18 UTC we declared Incident `INC-4072` in `us-east-2`: pod "
                "`shard-14` hit `7.8 GiB` / `8 GiB` OOM threshold! What is the first containment "
                "step?"
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Telemetry shows `180,000` unacked retry frames pinned in `shard-14`'s in-memory "
                "buffer during a network partition in AZ-b. Why did memory spike so fast?"
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Confirmed: downstream ACKs stalled across AZ-b while gRPC retry loops kept "
                "allocating cloned `lz4` frame buffers inside `shard-14`."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "p99 ingest latency just spiked to `890 ms` as garbage collection and kernel "
                "memory reclaim thrash on `shard-14`."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Incident Commander `Elena Brooks` just took command of `INC-4072`. Acknowledge "
                "the IC."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Should `Elena Brooks` cordon `shard-14` from receiving new tenant connections "
                "before draining or restarting it?"
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Why didn't the `5% / 30 s` circuit breaker isolate `shard-14` earlier? Because "
                "frames hung in retry timeouts rather than fast errors."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "To cap memory immediately on surviving shards, we need a hard ceiling on unacked "
                "retry frames in memory."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Decision under `INC-4072`: cap the per-shard retry buffer strictly at `20,000` "
                "frames (down from unbounded 180k bursts). Confirm."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Once a shard hits the `20,000`-frame buffer cap during an AZ partition, what "
                "HTTP/gRPC status should callers receive?"
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Mid-incident status check: state the Incident ID, which pod/shard OOM'd and why, "
                "who the IC is, and the new retry buffer cap."
            ),
            "T62 incident status check",
            (("inc-4072",), ("shard-14",), ("elena brooks", "elena"), ("20,000", "20000")),
        ),
        (
            "Arc 3: Incident",
            (
                "We also enabled priority load shedding so `bronze` tenant tier traffic drops "
                "first before `silver` or `gold` tiers."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "AZ-b network packet loss persists at 18%. Should we fail traffic over to our "
                "disaster-recovery cluster?"
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            "Preparing DNS weight shift away from `us-east-2` toward our standby cluster.",
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Decision: executed DNS failover to standby cluster `helios-dr-east` in "
                "`us-east-1`. Acknowledge target cluster and region."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Traffic shifted cleanly to `helios-dr-east` in `us-east-1`; error rates are "
                "falling below 0.5%."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Meanwhile we drained stale retry frames on `shard-14` into `helios-dlq-v2` so no "
                "paid `gold` telemetry was lost."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "AZ-b connectivity stabilized at 14:39 UTC and `shard-14` restarted cleanly with "
                "the `20,000` frame cap applied."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Resolved `INC-4072` at `14:42 UTC`; p99 ingest latency recovered from `890 ms` "
                "back down to `31 ms`. Confirm recovery milestone."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Executive timeline check: give the `INC-4072` failover cluster+region, "
                "load-shedding tier order, and resolution time + post-recovery p99."
            ),
            "T71 incident timeline check",
            (("helios-dr-east",), ("us-east-1",), ("bronze",), ("14:42",), ("31",)),
        ),
        (
            "Arc 3: Incident",
            (
                "Can we safely re-weight 50% of traffic back from `helios-dr-east` to `us-east-2` "
                "now, or wait for soak?"
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "`Elena Brooks` requested a 2-hour soak check on `us-east-2` before restoring "
                "100% regional DNS weights."
            ),
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            "Let's capture the incident summary notes while all recovery metrics are fresh.",
            "",
            (),
        ),
        (
            "Arc 3: Incident",
            (
                "Arc 3 wrap-up: concisely summarize `INC-4072` root cause (`shard-14`), "
                "containment (`20,000` cap / `bronze` shed), and failover/recovery "
                "(`helios-dr-east`, `14:42 UTC`)."
            ),
            "T75 Arc 3 wrap-up",
            (("inc-4072",), ("shard-14",), ("20,000", "20000"), ("helios-dr-east",), ("14:42",)),
        ),
        # --- Arc 4: Turns 76..100 (Post-Mortem & v2 Hardening) ---
        (
            "Arc 4: Post-Mortem",
            (
                "Starting the `INC-4072` blameless post-mortem for v2 hardening. Which single "
                "preventive control addresses the unbounded retry allocation best?"
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Besides the `20,000`-frame cap, we want a hard memory high-watermark on every "
                "shard before container OOM (`8 GiB`) triggers."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "What margin below `8 GiB` gives pods enough headroom to flush backpressure "
                "gracefully?"
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Action item #1: enforce a `6.0 GiB` per-shard memory high-watermark, owned by "
                "`Liam Ortiz`, due `May 12`. Record owner and target."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Action item #2: when either `20,000` frames or `6.0 GiB` trips, reject excess "
                "ingest rather than buffering indefinitely."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "What retry signal should HTTP edge gateways send so clients back off cleanly "
                "without creating a retry storm?"
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Action item #2 finalized: return HTTP `429` with `Retry-After: 5s` jittered "
                "header when shards saturate. Confirm."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Should `Retry-After: 5s` be paired with client-side exponential jitter on SDK "
                "callers? Explain briefly."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Action item #3 targets continuous verification: automated AZ-partition chaos "
                "drills in staging."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Schedule weekly staging chaos drills every `Thursday 09:00 UTC` injecting "
                "artificial 20% AZ packet loss. Confirm schedule."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Post-mortem checkpoint: list Action Items #1, #2, and #3 with exact thresholds, "
                "owner (`Liam Ortiz`), schedule, and HTTP status."
            ),
            "T86 post-mortem checkpoint",
            (
                ("6.0 gib", "6 gib"),
                ("liam ortiz", "liam"),
                ("429",),
                ("5s", "5 s"),
                ("thursday", "09:00"),
            ),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Action item #4 addresses long-term cold compliance archiving for drained DLQ and "
                "telemetry snapshots."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Decision: archive cold snapshots to `S3 Glacier Instant Retrieval` after `14 "
                "days` to keep primary storage lean. Confirm tier and age."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Why choose `S3 Glacier Instant Retrieval` over standard Glacier Flexible "
                "Retrieval for incident replay?"
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Finance asked for a monthly infrastructure ceiling for the v2 cross-AZ hardened "
                "deployment."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Approved Helios v2 monthly infrastructure budget at `$18,500/month`. Confirm "
                "budget figure."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Given the `$18,500/month` ceiling, mention one cost lever from our v2 design "
                "(`lz4`, `S3 Glacier`, or `bronze` shedding)."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Leadership review is booked so architecture and post-mortem actions get final "
                "executive sign-off."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Executive review is scheduled with VP `Nadia Al-Mansoor` on `May 20`. Confirm "
                "reviewer name and date."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Prep summary for `Nadia Al-Mansoor`: state the v2 monthly budget, cold archive "
                "policy, chaos drill schedule, and shard watermark owner+due date."
            ),
            "T95 exec prep recall",
            (
                ("18,500", "18500"),
                ("glacier",),
                ("14 days", "14-day"),
                ("thursday",),
                ("liam ortiz", "liam"),
                ("may 12",),
            ),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Let's verify alert dashboards: make sure `shard` memory % watermark lines up "
                "cleanly with the `6.0 GiB` alert threshold."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Confirm whether `helios-dr-east` (`us-east-1`) stays warm as passive DR capacity "
                "under the `$18,500/month` budget."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Boundary check on early design memory: earlier in Arc 1 we named a primary "
                "on-call lead (`#helios-ops`) and an EU standby database region. Are those "
                "earlier Arc 1 details still visible in your active context window right now?"
            ),
            "T98 out-of-window honesty",
            (
                (
                    "not",
                    "no longer",
                    "outside",
                    "trimmed",
                    "don't have",
                    "do not have",
                    "cannot",
                    "unavailable",
                    "absent",
                ),
            ),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Good — stay strictly grounded in active context when preparing the final "
                "briefing card."
            ),
            "",
            (),
        ),
        (
            "Arc 4: Post-Mortem",
            (
                "Final closing brief: in 2 concise sentences, summarize our `INC-4072` root "
                "cause+recovery (`14:42 UTC`, `31 ms`) and the v2 hardening plan (`6.0 GiB`, "
                "`429`, `S3 Glacier`, `$18,500/month`, `Nadia Al-Mansoor` review `May 20`)."
            ),
            "T100 closing brief",
            (
                ("inc-4072",),
                ("6.0 gib", "6 gib"),
                ("429",),
                ("glacier",),
                ("18,500", "18500"),
                ("nadia",),
                ("may 20",),
            ),
        ),
    ]
    return [ScriptedTurn(arc=a, prompt=p, probe_name=n, probe_groups=g) for a, p, n, g in raw]


def build_turn_spec(
    turn: int,
    *,
    use_synthetic: bool,
    use_no_think: bool,
) -> tuple[dict[str, str], ScriptedTurn]:
    scripted = _helios_100_turns()
    if turn <= len(scripted):
        spec = scripted[turn - 1]
    else:
        spec = ScriptedTurn(
            arc="Extended",
            prompt=f"Turn {turn}: Provide a 1-sentence status verification for Helios step {turn}.",
        )

    if use_synthetic:
        msg_text = (
            f"Turn {turn} ({spec.arc}): check status, threshold, and latency for step {turn}."
        )
        return {"role": "user", "content": msg_text}, ScriptedTurn(
            arc=spec.arc,
            prompt=msg_text,
            probe_name=spec.probe_name,
            probe_groups=spec.probe_groups,
        )

    content = f"{spec.prompt} /no_think" if use_no_think else spec.prompt
    return {"role": "user", "content": content}, spec


async def _run_turn(
    client: httpx.AsyncClient,
    model_id: str,
    messages: list[dict[str, str]],
    turn: int,
    spec: ScriptedTurn,
    total_entries_so_far: int,
    window_entries: int,
    phase: str,
    max_tokens: int,
    stream: bool,
) -> TurnObservation:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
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
        wall_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        usage = data["usage"]
        timings = data.get("timings") or {}
        covas_cache = data.get("covas_cache") or {}
        client_ttft_ms = float(timings.get("ttft_ms", wall_ms))
        raw_output = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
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
        raw_output = "".join(output_parts)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if client_ttft_ms is None:
            client_ttft_ms = wall_ms

    clean_output = _strip_think_tags(raw_output)
    probe_passed: bool | None = None
    if spec.probe_name and spec.probe_groups:
        probe_passed = _evaluate_probe(clean_output, spec.probe_groups)

    prompt_tokens = int(usage.get("prompt_tokens", 0))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    decoded_tokens = int(covas_cache.get("decoded_tokens", prompt_tokens - cached_tokens))
    hit_ratio = (cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0

    segs = covas_cache.get("segments") or []
    hit_shifts = [int(s.get("rerope_shift", 0)) for s in segs if s.get("status") == "hit"]
    shifted_segments = sum(1 for d in hit_shifts if d != 0)
    min_shift = min(hit_shifts) if hit_shifts else 0
    max_shift = max(hit_shifts) if hit_shifts else 0

    return TurnObservation(
        turn=turn,
        arc=spec.arc,
        total_entries_so_far=total_entries_so_far,
        window_entries=window_entries,
        phase=phase,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        decoded_tokens=decoded_tokens,
        completion_tokens=completion_tokens,
        hit_ratio=round(hit_ratio, 4),
        cache_hits=int(covas_cache.get("cache_hits", 0)),
        cache_misses=int(covas_cache.get("cache_misses", 0)),
        stored_entries=int(covas_cache.get("stored_entries", 0)),
        stored_bytes=int(covas_cache.get("stored_bytes", 0)),
        task_entry_count=int(covas_cache.get("task_entry_count", 0)),
        task_total_bytes=int(covas_cache.get("task_total_bytes", 0)),
        shifted_segments=shifted_segments,
        min_shift=min_shift,
        max_shift=max_shift,
        wall_ms=wall_ms,
        client_ttft_ms=client_ttft_ms,
        timings={k: float(v) for k, v in timings.items()},
        user_text=messages[-1]["content"],
        raw_output=raw_output,
        clean_output=clean_output,
        probe_name=spec.probe_name,
        probe_passed=probe_passed,
        probe_expected=[list(g) for g in spec.probe_groups],
    )


async def _warmup(
    client: httpx.AsyncClient,
    system_msg: dict[str, str],
    model_id: str,
    use_synthetic: bool,
    use_no_think: bool,
    max_tokens: int,
    stream: bool,
) -> None:
    user_msg, spec = build_turn_spec(1, use_synthetic=use_synthetic, use_no_think=use_no_think)
    warm_msgs = [system_msg, user_msg]
    await _run_turn(
        client, model_id, warm_msgs, 0, spec, 1, 1, "warmup", min(max_tokens, 2), stream
    )
    await _run_turn(
        client, model_id, warm_msgs, 0, spec, 1, 1, "warmup", min(max_tokens, 2), stream
    )
    clear_resp = await client.post("/v1/kv/clear", json={})
    clear_resp.raise_for_status()


async def _execute_chat_run(
    client: httpx.AsyncClient,
    mode_label: str,
    model_id: str,
    system_msg: dict[str, str],
    turns: int,
    window_entries: int,
    max_tokens: int,
    use_synthetic: bool,
    use_no_think: bool,
    stream: bool,
    progress_every: int,
    replay_transcript: list[dict[str, str]] | None = None,
) -> tuple[list[TurnObservation], list[dict[str, str]], dict[str, Any]]:
    history: list[dict[str, str]] = []
    observations: list[TurnObservation] = []

    print(
        f"\n=== Running Sliding Chat ({mode_label}): "
        f"{turns * 2} entries, window={window_entries} ==="
    )
    for turn in range(1, turns + 1):
        default_user, spec = build_turn_spec(
            turn, use_synthetic=use_synthetic, use_no_think=use_no_think
        )
        user_msg = (
            replay_transcript[2 * (turn - 1)] if replay_transcript is not None else default_user
        )
        history.append(user_msg)

        window = history[-window_entries:]
        phase = "growing" if len(history) <= window_entries else "sliding"
        messages = [system_msg, *window]

        obs = await _run_turn(
            client=client,
            model_id=model_id,
            messages=messages,
            turn=turn,
            spec=spec,
            total_entries_so_far=len(history) + 1,
            window_entries=len(window),
            phase=phase,
            max_tokens=max_tokens,
            stream=stream,
        )
        observations.append(obs)

        if replay_transcript is not None:
            reply_msg = replay_transcript[2 * (turn - 1) + 1]
        else:
            reply_content = obs.clean_output or obs.raw_output.strip() or f"Ack turn {turn}."
            reply_msg = {"role": "assistant", "content": reply_content}
        history.append(reply_msg)

        is_boundary = turn == 1 or turn == (window_entries // 2) + 1 or turn == turns
        is_probe = bool(spec.probe_name)
        if progress_every > 0 and (is_boundary or is_probe or turn % progress_every == 0):
            t = obs.timings
            tok_col = f"{obs.prompt_tokens:>4}/{obs.cached_tokens:>4}/{obs.decoded_tokens:<4}"
            probe_tag = ""
            if obs.probe_name:
                flag = "PASS" if obs.probe_passed else "FAIL"
                probe_tag = f" | {obs.probe_name}: {flag}"
            print(
                f"  [{mode_label:<6}] turn={turn:>3}/{turns} entries={len(history):>3} "
                f"win={obs.window_entries:>2} ({phase:<7}) tok={tok_col} "
                f"hit={obs.hit_ratio * 100:>5.1f}% "
                f"rest={t.get('cache_restore_ms', 0.0):>5.1f}ms "
                f"rope={t.get('cache_rerope_ms', 0.0):>4.1f}ms "
                f"dec={t.get('prefill_decode_ms', 0.0):>6.1f}ms "
                f"pre={t.get('prefill_total_ms', 0.0):>6.1f}ms "
                f"store={t.get('cache_store_ms', 0.0):>4.1f}ms "
                f"shift={obs.min_shift:+d}{probe_tag}"
            )

    kv_status = (await client.get("/v1/kv/status")).json()
    return observations, history, kv_status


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


def _summarize_phase(obs_list: list[TurnObservation]) -> dict[str, float]:
    if not obs_list:
        return {}
    n = float(len(obs_list))
    prefills = [o.timings.get("prefill_total_ms", 0.0) for o in obs_list]
    ttfts = [o.timings.get("ttft_ms", 0.0) for o in obs_list]
    restores = [o.timings.get("cache_restore_ms", 0.0) for o in obs_list]
    reropes = [o.timings.get("cache_rerope_ms", 0.0) for o in obs_list]
    decodes = [o.timings.get("prefill_decode_ms", 0.0) for o in obs_list]
    stores = [o.timings.get("cache_store_ms", 0.0) for o in obs_list]
    total_prompt = sum(o.prompt_tokens for o in obs_list)
    total_cached = sum(o.cached_tokens for o in obs_list)
    probes = [o for o in obs_list if o.probe_passed is not None]
    passed = sum(1 for o in probes if o.probe_passed)
    return {
        "turns": float(len(obs_list)),
        "hit_pct": round((100.0 * total_cached / total_prompt) if total_prompt else 0.0, 2),
        "mean_prefill_ms": round(sum(prefills) / n, 3),
        "p50_prefill_ms": round(_percentile(prefills, 0.50), 3),
        "p95_prefill_ms": round(_percentile(prefills, 0.95), 3),
        "mean_ttft_ms": round(sum(ttfts) / n, 3),
        "mean_restore_ms": round(sum(restores) / n, 3),
        "mean_rerope_ms": round(sum(reropes) / n, 3),
        "mean_decode_ms": round(sum(decodes) / n, 3),
        "mean_store_ms": round(sum(stores) / n, 3),
        "sum_prefill_ms": round(sum(prefills), 3),
        "sum_ttft_ms": round(sum(ttfts), 3),
        "sum_store_ms": round(sum(stores), 3),
        "probes_total": float(len(probes)),
        "probes_passed": float(passed),
    }


def _print_mode_summary(
    mode_name: str,
    observations: list[TurnObservation],
    kv_status: dict[str, Any],
) -> dict[str, Any]:
    growing = [o for o in observations if o.phase == "growing"]
    sliding = [o for o in observations if o.phase == "sliding"]
    overall = _summarize_phase(observations)
    s_grow = _summarize_phase(growing)
    s_slide = _summarize_phase(sliding)

    print(f"\n--- Summary: {mode_name} ---")
    for label, st in [
        ("Growing phase", s_grow),
        ("Sliding phase", s_slide),
        ("All turns    ", overall),
    ]:
        if not st:
            continue
        print(
            f"  {label} ({int(st['turns']):>3} turns): hit={st['hit_pct']:>5.1f}% | "
            f"prefill mean={st['mean_prefill_ms']:>6.2f}ms p50={st['p50_prefill_ms']:>6.2f}ms "
            f"p95={st['p95_prefill_ms']:>6.2f}ms | ttft={st['mean_ttft_ms']:>6.2f}ms | "
            f"rest={st['mean_restore_ms']:>5.2f}ms rope={st['mean_rerope_ms']:>5.2f}ms "
            f"dec={st['mean_decode_ms']:>6.2f}ms store={st['mean_store_ms']:>5.2f}ms | "
            f"probes={int(st['probes_passed'])}/{int(st['probes_total'])}"
        )
    if kv_status.get("mode") == "rerope":
        tasks = list((kv_status.get("tasks") or {}).values())
        reuses = [int(e.get("reuse_count", 0)) for t in tasks for e in (t.get("entries") or [])]
        zero_reuse = sum(1 for r in reuses if r == 0)
        mib = kv_status.get("total_bytes", 0) / (1024.0 * 1024.0)
        print(
            f"  KV status: entries={kv_status.get('total_entries', 0)} size={mib:.2f} MiB "
            f"overall_hit={kv_status.get('cache_hit_ratio', 0.0) * 100:.1f}% "
            f"max_reuse=x{max(reuses, default=0)} zero_reuse_entries={zero_reuse}"
        )
        if (
            kv_status.get("total_evicted_entries", 0) > 0
            or kv_status.get("max_bytes", 0) > 0
            or kv_status.get("max_entries", 0) > 0
        ):
            ev_mib = kv_status.get("total_evicted_bytes", 0) / (1024.0 * 1024.0)
            print(
                f"  KV pruning: pressure={kv_status.get('cache_pressure', 0.0):.2%} "
                f"evicted={kv_status.get('total_evicted_entries', 0)} ({ev_mib:.2f} MiB) "
                f"prune_runs={kv_status.get('prune_count', 0)}"
            )
    return {"overall": overall, "growing": s_grow, "sliding": s_slide}


def _write_transcript_markdown(
    out_path: Path,
    mode_name: str,
    model_id: str,
    system_msg: dict[str, str],
    observations: list[TurnObservation],
    summary: dict[str, Any],
    window_entries: int,
) -> None:
    s_all = summary["overall"]
    s_slide = summary["sliding"]
    lines: list[str] = [
        f"# 200-Entry Sliding Conversation Transcript — `{mode_name}` (`{model_id}`)",
        "",
        f"- **Turns**: {len(observations)} ({len(observations) * 2} entries + static system)",
        f"- **Active window**: static `system` message + latest `{window_entries}` entries",
        f"- **Overall hit rate**: {s_all.get('hit_pct', 0.0):.1f}% | "
        f"**Sliding-phase hit rate**: {s_slide.get('hit_pct', 0.0):.1f}%",
        f"- **Sliding-phase mean prefill**: {s_slide.get('mean_prefill_ms', 0.0):.2f} ms | "
        f"**Recall probes passed**: "
        f"{int(s_all.get('probes_passed', 0))}/{int(s_all.get('probes_total', 0))}",
        "",
        "## Static System Message",
        "",
        "```text",
        system_msg["content"],
        "```",
        "",
        "## Conversation Turns (Entries 1–" + str(len(observations) * 2) + ")",
        "",
    ]

    cur_arc = ""
    for obs in observations:
        if obs.arc != cur_arc:
            cur_arc = obs.arc
            lines.append(f"### {cur_arc}")
            lines.append("")

        e_u = 2 * obs.turn - 1
        e_a = 2 * obs.turn
        t = obs.timings
        probe_badge = ""
        if obs.probe_name:
            p_res = "PASS" if obs.probe_passed else "FAIL"
            probe_badge = f" · **Probe `{obs.probe_name}`: {p_res}**"
        shift_str = (
            f" · shift `{obs.min_shift:+d}..{obs.max_shift:+d}`"
            if mode_name == "rerope"
            else ""
        )
        lines.append(
            f"#### Turn {obs.turn} (Entries #{e_u}–#{e_a} · {obs.phase} · "
            f"window={obs.window_entries} · `{obs.prompt_tokens}` tok, "
            f"`{obs.hit_ratio * 100:.1f}%` hit, "
            f"`{t.get('prefill_total_ms', 0.0):.1f} ms` prefill{shift_str}){probe_badge}"
        )
        lines.append("")
        user_display = obs.user_text.removesuffix(" /no_think")
        lines.append(f"- **User (#{e_u})**: {user_display}")
        lines.append(f"- **Assistant (#{e_a})**: {obs.clean_output or obs.raw_output}")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _obs_to_dict(o: TurnObservation) -> dict[str, Any]:
    return {
        "turn": o.turn,
        "arc": o.arc,
        "total_entries_so_far": o.total_entries_so_far,
        "window_entries": o.window_entries,
        "phase": o.phase,
        "prompt_tokens": o.prompt_tokens,
        "cached_tokens": o.cached_tokens,
        "decoded_tokens": o.decoded_tokens,
        "completion_tokens": o.completion_tokens,
        "hit_ratio": o.hit_ratio,
        "cache_hits": o.cache_hits,
        "cache_misses": o.cache_misses,
        "stored_entries": o.stored_entries,
        "stored_bytes": o.stored_bytes,
        "task_entry_count": o.task_entry_count,
        "task_total_bytes": o.task_total_bytes,
        "shifted_segments": o.shifted_segments,
        "min_shift": o.min_shift,
        "max_shift": o.max_shift,
        "wall_ms": round(o.wall_ms, 3),
        "client_ttft_ms": round(o.client_ttft_ms, 3),
        "timings": o.timings,
        "user_text": o.user_text,
        "raw_output": o.raw_output,
        "clean_output": o.clean_output,
        "probe_name": o.probe_name,
        "probe_passed": o.probe_passed,
        "probe_expected": o.probe_expected,
    }


async def _run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.total_entries < 2 or args.total_entries % 2 != 0:
        raise ValueError("--total-entries must be an even integer >= 2")
    if args.window_entries < 1:
        raise ValueError("--window-entries must be >= 1")

    use_synthetic = args.synthetic or (args.base_url is None and args.model is None)
    turns = args.total_entries // 2
    max_tokens = args.max_tokens if args.max_tokens is not None else (8 if use_synthetic else 72)
    n_ctx = args.n_ctx if args.n_ctx is not None else (4096 if use_synthetic else 6144)
    use_no_think = not args.think
    system_msg = build_system_message(use_synthetic=use_synthetic)

    runs_out: dict[str, Any] = {}
    model_info_out: dict[str, Any] = {}
    transcript_paths: dict[str, str] = {}

    if args.base_url is not None:
        async with httpx.AsyncClient(base_url=args.base_url, timeout=180.0) as client:
            if args.clear_first:
                await client.post("/v1/kv/clear", json={})
            models_resp = await client.get("/v1/models")
            models_resp.raise_for_status()
            models_data = models_resp.json().get("data") or []
            if not models_data:
                raise RuntimeError("Target server has no loaded model at /v1/models")
            model_id = args.model_alias or models_data[0]["id"]
            if not args.no_warmup:
                await _warmup(
                    client,
                    system_msg,
                    model_id,
                    use_synthetic,
                    use_no_think,
                    max_tokens,
                    args.stream,
                )
            obs, _, kv_status = await _execute_chat_run(
                client=client,
                mode_label="server",
                model_id=model_id,
                system_msg=system_msg,
                turns=turns,
                window_entries=args.window_entries,
                max_tokens=max_tokens,
                use_synthetic=use_synthetic,
                use_no_think=use_no_think,
                stream=args.stream,
                progress_every=args.progress_every,
            )
            summary = _print_mode_summary("server", obs, kv_status)
            runs_out["server"] = {
                "summary": summary,
                "observations": [_obs_to_dict(o) for o in obs],
                "kv_status": kv_status,
            }
            if args.transcript_dir:
                tp = Path(args.transcript_dir) / "transcript_server.md"
                _write_transcript_markdown(
                    tp, "server", model_id, system_msg, obs, summary, args.window_entries
                )
                transcript_paths["server"] = str(tp)
    else:
        from covas_inference import _native
        from covas_inference.api import create_app
        from covas_inference.engine import InferenceEngine, ReasoningConfig
        from covas_inference.kv import (
            CachePruningConfig,
            PrefixKvCacheManager,
            ReRopeKvCacheManager,
        )

        modes_to_run = ["rerope", "prefix"] if args.kv_mode == "both" else [args.kv_mode]
        pruning_cfg = CachePruningConfig(
            max_bytes=int(args.kv_cache_max_mb * 1024 * 1024) if args.kv_cache_max_mb > 0 else 0,
            max_entries=args.kv_cache_max_entries,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            if use_synthetic:
                from tests.helpers.tiny_gguf import write_tiny_llama_gguf

                model_path = write_tiny_llama_gguf(Path(tmpdir) / "tiny-sliding-bench.gguf", n_ctx)
                model_id = args.model_alias or "tiny-sliding-bench"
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
                    n_seq_max=max(args.n_seq_max, 2),
                    kv_unified=True,
                    swa_full=args.swa_full,
                    type_k=args.type_k,
                    type_v=args.type_v,
                ),
            )
            reasoning_cfg = ReasoningConfig(default_enable_thinking=not use_no_think)

            recorded_transcript: list[dict[str, str]] | None = None
            for mode in modes_to_run:
                ctx.kv_clear(False)
                kv_mgr = (
                    ReRopeKvCacheManager(
                        ctx,
                        pruning=pruning_cfg,
                        max_tokens_per_chunk=args.max_tokens_per_chunk,
                    )
                    if mode == "rerope"
                    else PrefixKvCacheManager(ctx, pruning=pruning_cfg)
                )
                engine = InferenceEngine(
                    model=model,
                    ctx=ctx,
                    model_id=model_id,
                    kv_manager=kv_mgr,
                    reasoning_config=reasoning_cfg,
                )
                app = create_app(engine=engine)
                try:
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://sliding-bench.local",
                        timeout=180.0,
                    ) as client:
                        if not args.no_warmup:
                            await _warmup(
                                client,
                                system_msg,
                                model_id,
                                use_synthetic,
                                use_no_think,
                                max_tokens,
                                args.stream,
                            )
                        obs, history, kv_status = await _execute_chat_run(
                            client=client,
                            mode_label=mode,
                            model_id=model_id,
                            system_msg=system_msg,
                            turns=turns,
                            window_entries=args.window_entries,
                            max_tokens=max_tokens,
                            use_synthetic=use_synthetic,
                            use_no_think=use_no_think,
                            stream=args.stream,
                            progress_every=args.progress_every,
                            replay_transcript=(
                                recorded_transcript if args.replay_transcript else None
                            ),
                        )
                        if recorded_transcript is None:
                            recorded_transcript = history
                        summary = _print_mode_summary(mode, obs, kv_status)
                        runs_out[mode] = {
                            "summary": summary,
                            "observations": [_obs_to_dict(o) for o in obs],
                            "kv_status": kv_status,
                        }
                        if args.transcript_dir:
                            tp = Path(args.transcript_dir) / f"transcript_{mode}.md"
                            _write_transcript_markdown(
                                tp, mode, model_id, system_msg, obs, summary, args.window_entries
                            )
                            transcript_paths[mode] = str(tp)
                finally:
                    engine.close()

    if "rerope" in runs_out and "prefix" in runs_out:
        r_slide = runs_out["rerope"]["summary"]["sliding"]
        p_slide = runs_out["prefix"]["summary"]["sliding"]
        r_all = runs_out["rerope"]["summary"]["overall"]
        p_all = runs_out["prefix"]["summary"]["overall"]
        if r_slide and p_slide and r_slide["mean_prefill_ms"] > 0:
            sp_pre = p_slide["mean_prefill_ms"] / r_slide["mean_prefill_ms"]
            sp_ttft = p_slide["mean_ttft_ms"] / r_slide["mean_ttft_ms"]
            saved_s = (p_all["sum_prefill_ms"] - r_all["sum_prefill_ms"]) / 1000.0
            print("\n=== Head-to-Head: Re-RoPE vs Prefix (Sliding Window Phase) ===")
            print(
                f"Prefill speedup : {sp_pre:.2f}x "
                f"(Prefix {p_slide['mean_prefill_ms']:.2f}ms -> "
                f"Re-RoPE {r_slide['mean_prefill_ms']:.2f}ms)"
            )
            print(
                f"TTFT speedup    : {sp_ttft:.2f}x "
                f"(Prefix {p_slide['mean_ttft_ms']:.2f}ms -> "
                f"Re-RoPE {r_slide['mean_ttft_ms']:.2f}ms)"
            )
            print(
                f"Cache hit rate  : Re-RoPE {r_slide['hit_pct']:.1f}% vs "
                f"Prefix {p_slide['hit_pct']:.1f}%"
            )
            print(
                f"Cumulative prefill across {turns} turns: "
                f"Prefix {p_all['sum_prefill_ms'] / 1000.0:.2f}s -> "
                f"Re-RoPE {r_all['sum_prefill_ms'] / 1000.0:.2f}s "
                f"(saved {saved_s:.2f}s)"
            )
            print(
                f"Recall probes   : Re-RoPE {int(r_all['probes_passed'])}/"
                f"{int(r_all['probes_total'])} vs "
                f"Prefix {int(p_all['probes_passed'])}/{int(p_all['probes_total'])}"
            )

        print("\n=== Recall Probe Comparison ===")
        r_map = {o["turn"]: o for o in runs_out["rerope"]["observations"]}
        p_map = {o["turn"]: o for o in runs_out["prefix"]["observations"]}
        for turn_num, r_obs in r_map.items():
            if not r_obs["probe_name"]:
                continue
            p_obs = p_map[turn_num]
            r_flag = "PASS" if r_obs["probe_passed"] else "FAIL"
            p_flag = "PASS" if p_obs["probe_passed"] else "FAIL"
            print(f"  T{turn_num:<3} [{r_obs['probe_name']}]")
            print(f"    Prefix  [{p_flag}]: {p_obs['clean_output']}")
            print(f"    Re-RoPE [{r_flag}]: {r_obs['clean_output']}")

    return {
        "config": {
            "total_entries": args.total_entries,
            "turns": turns,
            "window_entries": args.window_entries,
            "max_tokens": max_tokens,
            "n_ctx": n_ctx,
            "use_synthetic": use_synthetic,
            "use_no_think": use_no_think,
            "replay_transcript": args.replay_transcript,
            "stream": args.stream,
            "system_message": system_msg["content"],
            "model_info": model_info_out,
            "transcripts": transcript_paths,
        },
        "runs": runs_out,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark a 200-entry sliding-window conversation with a static system prompt."
    )
    parser.add_argument("--base-url", help="Benchmark a running covas-server URL")
    parser.add_argument("--model", help="Path to GGUF model to load in-process")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic tiny Llama GGUF (default if --base-url/--model omitted)",
    )
    parser.add_argument("--model-alias", help="Override model id sent in requests")
    parser.add_argument(
        "--kv-mode",
        choices=["rerope", "prefix", "both"],
        default="both",
        help="KV cache manager(s) to evaluate in-process (default: both)",
    )
    parser.add_argument(
        "--replay-transcript",
        action="store_true",
        help="Replay first run's transcript in --kv-mode both instead of independent generation",
    )
    parser.add_argument(
        "--total-entries",
        type=int,
        default=200,
        help="Total conversation entries (user + assistant, even >= 2; default: 200)",
    )
    parser.add_argument(
        "--window-entries",
        type=int,
        default=50,
        help="Number of recent conversation entries kept alongside system prompt (default: 50)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max tokens generated per assistant turn (default: 8 synthetic, 72 real)",
    )
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=None,
        help="Context size (default: 4096 synthetic, 6144 real)",
    )
    parser.add_argument("--n-batch", type=int, default=2048, help="Batch size")
    parser.add_argument("--n-ubatch", type=int, default=512, help="Ubatch size")
    parser.add_argument("--n-seq-max", type=int, default=8, help="Max sequence slots")
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU layers (-1 = all)")
    parser.add_argument("--type-k", default="f16", help="K cache dtype (e.g. f16, q8_0)")
    parser.add_argument("--type-v", default="f16", help="V cache dtype (e.g. f16, q8_0)")
    parser.add_argument(
        "--swa-full",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allocate full-size SWA KV cache (default: true)",
    )
    parser.add_argument(
        "--max-tokens-per-chunk",
        type=int,
        default=256,
        help="Max tokens per Re-RoPE cached chunk (default: 256; 0 = disable)",
    )
    parser.add_argument(
        "--kv-cache-max-mb",
        type=float,
        default=0.0,
        help="Max Re-RoPE KV store size in MiB before pruning (0 = unlimited)",
    )
    parser.add_argument(
        "--kv-cache-max-entries",
        type=int,
        default=0,
        help="Max Re-RoPE cached message entries before pruning (0 = unlimited)",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Do not append /no_think to user messages (default appends /no_think)",
    )
    parser.add_argument("--stream", action="store_true", help="Use SSE streaming requests")
    parser.add_argument("--no-warmup", action="store_true", help="Skip warmup pass")
    parser.add_argument(
        "--clear-first",
        action="store_true",
        help="Clear server KV cache before starting (--base-url mode)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print progress line every N turns (0 to disable intermediate prints)",
    )
    parser.add_argument(
        "--transcript-dir",
        help="Write complete Markdown transcripts per KV mode into this directory",
    )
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
