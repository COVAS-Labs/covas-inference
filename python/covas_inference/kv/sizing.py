from __future__ import annotations

import array
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

from covas_inference import _native
from covas_inference.kv.types import CacheStorage

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024

_PROBE_FILLER_SENTENCES = (
    "Orbital telemetry confirms nominal thermal balance across port radiator manifolds.",
    "Long-range sensors detected an uncharted metallic asteroid belt near the fourth moon.",
    "Navigation computer updated hyperspace jump vectors for the upcoming departure window.",
    "Communications array received an encrypted relay packet from the regional outpost.",
    "Reactor output remains steady at eighty-four percent with minimal harmonic drift.",
    "Cargo manifest audit completed with zero discrepancies in refinery storage bays.",
    "Shield capacitor recharge rate stabilized after routing auxiliary power to systems.",
    "Docking controller cleared pad seven for inbound freighter traffic on vector north.",
    "Atmospheric entry guidance calibrated for high-gravity planetary approach profile.",
    "Life support scrubbers reported clean oxygen mixture and normal cabin pressure.",
    "Deep-space beacon signal locked at twelve light-years with strong carrier clarity.",
    "Fuel scoop intake closed automatically after reaching full main tank capacity.",
)


@dataclass(slots=True)
class KvMemoryProfile:
    """Hardware-independent model + KV/recurrent profile measured by the runtime probe.

    Contains all raw physical quantities needed to compute VRAM/RAM budgets for arbitrary
    settings and to estimate raw PP (FLOPs-bound), TG (memory-bandwidth-bound), and
    cache hit rate / effective PP when combined with a target GPU's specs.
    """

    attn_bytes_per_token: float
    recr_checkpoint_bytes: int
    n_ctx: int
    is_hybrid: bool
    is_recurrent: bool
    n_swa: int
    swa_full: bool
    replay_window: int | None = None
    decay_curve: dict[int, float] = field(default_factory=dict)
    # Hardware-independent model architecture & compute/bandwidth raw numbers
    architecture: str = ""
    description: str = ""
    n_params: int = 0
    n_params_active: int = 0
    weights_bytes: int = 0
    active_weights_bytes: int = 0
    flops_per_token: int = 0
    n_layer: int = 0
    n_embd: int = 0
    n_head: int = 0
    n_head_kv: int = 0
    n_ctx_train: int = 0
    expert_count: int = 0
    expert_used_count: int = 0
    type_k: str = "q8_0"
    type_v: str = "q8_0"
    memory_can_shift: bool = True
    recommended_kv_mode: str = "rerope"
    state_header_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "description": self.description,
            "n_params": self.n_params,
            "n_params_active": self.n_params_active,
            "weights_bytes": self.weights_bytes,
            "active_weights_bytes": self.active_weights_bytes,
            "flops_per_token": self.flops_per_token,
            "n_layer": self.n_layer,
            "n_embd": self.n_embd,
            "n_head": self.n_head,
            "n_head_kv": self.n_head_kv,
            "n_ctx_train": self.n_ctx_train,
            "expert_count": self.expert_count,
            "expert_used_count": self.expert_used_count,
            "is_hybrid": self.is_hybrid,
            "is_recurrent": self.is_recurrent,
            "n_swa": self.n_swa,
            "swa_full": self.swa_full,
            "memory_can_shift": self.memory_can_shift,
            "recommended_kv_mode": self.recommended_kv_mode,
            "type_k": self.type_k,
            "type_v": self.type_v,
            "attn_bytes_per_token": round(self.attn_bytes_per_token, 2),
            "state_header_bytes": self.state_header_bytes,
            "recr_checkpoint_bytes": self.recr_checkpoint_bytes,
            "replay_window": self.replay_window,
            "decay_curve": {str(k): v for k, v in self.decay_curve.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, n_ctx: int = 16384) -> KvMemoryProfile:
        raw_curve = data.get("decay_curve") or {}
        return cls(
            attn_bytes_per_token=float(data.get("attn_bytes_per_token", 0.0)),
            recr_checkpoint_bytes=int(data.get("recr_checkpoint_bytes", 0)),
            n_ctx=int(data.get("n_ctx", n_ctx)),
            is_hybrid=bool(data.get("is_hybrid", False)),
            is_recurrent=bool(data.get("is_recurrent", False)),
            n_swa=int(data.get("n_swa", 0)),
            swa_full=bool(data.get("swa_full", True)),
            replay_window=(
                int(data["replay_window"]) if data.get("replay_window") is not None else None
            ),
            decay_curve={int(k): float(v) for k, v in raw_curve.items()},
            architecture=str(data.get("architecture", "")),
            description=str(data.get("description", "")),
            n_params=int(data.get("n_params", 0)),
            n_params_active=int(data.get("n_params_active", 0)),
            weights_bytes=int(data.get("weights_bytes", 0)),
            active_weights_bytes=int(data.get("active_weights_bytes", 0)),
            flops_per_token=int(data.get("flops_per_token", 0)),
            n_layer=int(data.get("n_layer", 0)),
            n_embd=int(data.get("n_embd", 0)),
            n_head=int(data.get("n_head", 0)),
            n_head_kv=int(data.get("n_head_kv", 0)),
            n_ctx_train=int(data.get("n_ctx_train", 0)),
            expert_count=int(data.get("expert_count", 0)),
            expert_used_count=int(data.get("expert_used_count", 0)),
            type_k=str(data.get("type_k", "q8_0")),
            type_v=str(data.get("type_v", "q8_0")),
            memory_can_shift=bool(data.get("memory_can_shift", True)),
            recommended_kv_mode=str(data.get("recommended_kv_mode", "rerope")),
            state_header_bytes=int(data.get("state_header_bytes", 0)),
        )


@dataclass(slots=True)
class KvCacheSizingRecommendation:
    """Computed KV cache byte budget and breakdown for startup logging & telemetry."""

    recommended_bytes: int
    profile: KvMemoryProfile
    storage: CacheStorage
    target_tokens: int
    attn_budget_bytes: int
    recr_budget_bytes: int
    cap_bytes: int
    capped: bool
    cap_reason: str = ""


def _read_available_ram_bytes() -> int:
    """Best-effort available host RAM in bytes (Linux /proc/meminfo, fallback sysconf)."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return 8 * _GIB


def _read_free_vram_bytes() -> int:
    """Best-effort free GPU VRAM in bytes via native backend introspection."""
    try:
        info = _native.get_backend_info()
        dgpu_free = [
            int(d.memory_free)
            for d in info.devices
            if getattr(d, "type", "").lower() == "gpu"
            and getattr(d, "memory_free", 0) > 0
        ]
        if dgpu_free:
            return max(dgpu_free)
        igpu_free = [
            int(d.memory_free)
            for d in info.devices
            if getattr(d, "type", "").lower() == "igpu"
            and getattr(d, "memory_free", 0) > 0
        ]
        if igpu_free:
            return max(igpu_free)
    except Exception:
        pass
    return 0


def _partial_state_rel_l2(buf_a: bytes, buf_b: bytes) -> float:
    n_bytes = min(len(buf_a), len(buf_b))
    start = 256
    end = start + ((n_bytes - start) // 4) * 4
    if end <= start:
        return 0.0
    fa = array.array("f")
    fb = array.array("f")
    fa.frombytes(buf_a[start:end])
    fb.frombytes(buf_b[start:end])
    diff_sq = 0.0
    norm_sq = 0.0
    step = max(1, len(fa) // 65536)
    for i in range(0, len(fa), step):
        ai = fa[i]
        bi = fb[i]
        if math.isfinite(ai) and math.isfinite(bi) and abs(ai) < 1e6 and abs(bi) < 1e6:
            d = ai - bi
            diff_sq += d * d
            norm_sq += ai * ai
    return math.sqrt(diff_sq) / (math.sqrt(norm_sq) + 1e-9)


def probe_recurrent_decay(
    ctx: Any,
    *,
    distances: tuple[int, ...] = (0, 64, 128, 256, 512, 1024),
    decay_threshold: float = 0.20,
) -> tuple[int, dict[int, float]]:
    """Measure empirical recurrent impulse-response decay at runtime to pick `replay_window`."""
    model = ctx.model
    n_ctx_seq = int(getattr(ctx, "n_ctx_seq", getattr(ctx, "n_ctx", 4096)) or 4096)
    max_len = min(max(distances), max(128, n_ctx_seq - 128))
    valid_dists = tuple(d for d in distances if d <= max_len)
    if not valid_dists or valid_dists[-1] < 64:
        return 512, {}

    t0 = time.perf_counter()
    prefix = model.tokenize("System initialization context for decay probe.", add_special=True)
    pert_a = model.tokenize(
        "Status: Docked at Sol station, balance 754989 credits, fuel 8.0 tons, hull 99.",
        add_special=False,
    )[:32]
    pert_b = model.tokenize(
        "Alert: UnderAttack in Lave sector, balance 421900 credits, fuel 1.4 tons, hull 37.",
        add_special=False,
    )[: len(pert_a)]
    while len(pert_b) < len(pert_a):
        pert_b.append(pert_b[-1])

    filler: list[int] = []
    sent_idx = 0
    while len(filler) < max_len:
        sent = _PROBE_FILLER_SENTENCES[sent_idx % len(_PROBE_FILLER_SENTENCES)]
        filler.extend(model.tokenize(f" [{sent_idx + 1}] {sent}", add_special=False))
        sent_idx += 1
    filler = filler[:max_len]

    def _run(pert: list[int]) -> dict[int, bytes]:
        ctx.kv_clear(False)
        pos = 0
        head = prefix + pert
        rc = ctx.decode_tokens(head, pos, seq_id=0, output_last_logits=False)
        if rc != 0:
            return {}
        pos += len(head)
        snaps: dict[int, bytes] = {}
        prev_d = 0
        for d in valid_dists:
            if d > prev_d:
                rc = ctx.decode_tokens(
                    filler[prev_d:d], pos, seq_id=0, output_last_logits=False
                )
                if rc != 0:
                    return {}
                pos += d - prev_d
                prev_d = d
            snaps[d] = ctx.state_seq_get_bytes(
                0, flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY
            )
        return snaps

    snaps_a = _run(pert_a)
    snaps_b = _run(pert_b)
    ctx.kv_clear(False)

    chosen = 512
    curve: dict[int, float] = {}
    if snaps_a and snaps_b:
        d0 = max(_partial_state_rel_l2(snaps_a[0], snaps_b[0]), 1e-9)
        picked: int | None = None
        for d in valid_dists:
            rel = _partial_state_rel_l2(snaps_a[d], snaps_b[d])
            norm = rel / d0
            curve[d] = round(norm, 4)
            if picked is None and d >= 128 and norm <= decay_threshold:
                picked = d
        chosen = picked if picked is not None else min(512, valid_dists[-1])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "[kv] hybrid replay_window=%d tok (probed in %.0fms, curve=%s)",
        chosen,
        elapsed_ms,
        curve,
    )
    return chosen, curve


def _safe_meta_int(model: Any, key: str) -> int:
    if not hasattr(model, "meta_value"):
        return 0
    try:
        raw = model.meta_value(key)
        return int(raw) if raw else 0
    except Exception:
        return 0


def _safe_meta_str(model: Any, key: str) -> str:
    if not hasattr(model, "meta_value"):
        return ""
    try:
        return str(model.meta_value(key) or "")
    except Exception:
        return ""


def probe_kv_memory_profile(
    ctx: Any,
    *,
    type_k: str = "q8_0",
    type_v: str = "q8_0",
    probe_decay: bool = False,
    decay_threshold: float = 0.20,
) -> KvMemoryProfile:
    """Measure exact per-token attention KV bytes, fixed recurrent/partial checkpoint bytes,
    raw model compute/bandwidth primitives, and (optionally for hybrid models) empirical
    recurrent decay window (`replay_window`).

    All reported metrics are hardware-independent (determined solely by model weights,
    architecture, and KV cache quantization).
    """
    model = ctx.model
    model_info = model.info()
    is_hybrid = bool(getattr(model_info, "is_hybrid", False))
    is_recurrent = bool(getattr(model_info, "is_recurrent", False))
    n_swa = int(getattr(model_info, "n_swa", 0) or 0)
    swa_full = bool(getattr(ctx, "swa_full", True))
    n_ctx = int(getattr(ctx, "n_ctx", 4096) or 4096)
    can_shift = bool(ctx.memory_can_shift()) if hasattr(ctx, "memory_can_shift") else True
    bos = int(getattr(model_info, "bos_token", 1) or 1)
    if bos < 0:
        bos = 1

    arch = _safe_meta_str(model, "general.architecture")
    desc = str(getattr(model_info, "description", "") or "")
    n_params = int(getattr(model_info, "n_params", 0) or 0)
    weights_bytes = int(getattr(model_info, "size_bytes", 0) or 0)
    n_layer = int(getattr(model_info, "n_layer", 0) or 0)
    n_embd = int(getattr(model_info, "n_embd", 0) or 0)
    n_head = int(getattr(model_info, "n_head", 0) or 0)
    n_head_kv = int(getattr(model_info, "n_head_kv", 0) or 0)
    n_ctx_train = int(getattr(model_info, "n_ctx_train", 0) or 0)

    expert_count = _safe_meta_int(model, f"{arch}.expert_count") if arch else 0
    expert_used_count = _safe_meta_int(model, f"{arch}.expert_used_count") if arch else 0
    if expert_count > 1 and 0 < expert_used_count < expert_count:
        # Approximate active fraction for MoE models (FFN dominates parameter count)
        active_ratio = min(1.0, (expert_used_count / expert_count) * 0.85 + 0.15)
        n_params_active = int(round(n_params * active_ratio))
        active_weights_bytes = int(round(weights_bytes * active_ratio))
    else:
        n_params_active = n_params
        active_weights_bytes = weights_bytes
    flops_per_token = 2 * n_params_active

    if can_shift and not is_recurrent and not is_hybrid:
        recommended_kv_mode = "rerope"
    elif can_shift and is_hybrid and not is_recurrent:
        recommended_kv_mode = "hybrid_rerope"
    else:
        recommended_kv_mode = "prefix"

    attn_bpt = 0.0
    recr_ckpt_bytes = 0
    state_header_bytes = 0

    ctx.kv_clear(False)
    try:
        ctx.decode_tokens([bos], 0, 0, False)
        if is_hybrid:
            s1_attn = int(ctx.state_seq_get_size(0, _native.STATE_SEQ_FLAG_ATTN_ONLY))
            recr_ckpt_bytes = int(ctx.state_seq_get_size(0, _native.STATE_SEQ_FLAG_PARTIAL_ONLY))
            ctx.decode_tokens([bos], 1, 0, False)
            s2_attn = int(ctx.state_seq_get_size(0, _native.STATE_SEQ_FLAG_ATTN_ONLY))
            attn_bpt = float(max(0, s2_attn - s1_attn))
            state_header_bytes = max(0, int(s1_attn - attn_bpt))
        elif is_recurrent:
            recr_ckpt_bytes = int(ctx.state_seq_get_size(0, _native.STATE_SEQ_FLAG_PARTIAL_ONLY))
        else:
            s1 = int(ctx.state_seq_get_size(0, _native.STATE_SEQ_FLAG_NONE))
            if n_swa > 0 and not swa_full:
                recr_ckpt_bytes = int(
                    ctx.state_seq_get_size(0, _native.STATE_SEQ_FLAG_PARTIAL_ONLY)
                )
            ctx.decode_tokens([bos], 1, 0, False)
            s2 = int(ctx.state_seq_get_size(0, _native.STATE_SEQ_FLAG_NONE))
            attn_bpt = float(max(0, s2 - s1))
            state_header_bytes = max(0, int(s1 - attn_bpt))
    finally:
        ctx.kv_clear(False)

    replay_window: int | None = None
    decay_curve: dict[int, float] = {}
    if probe_decay and is_hybrid and not is_recurrent and hasattr(model, "tokenize"):
        replay_window, decay_curve = probe_recurrent_decay(
            ctx, decay_threshold=decay_threshold
        )

    return KvMemoryProfile(
        attn_bytes_per_token=attn_bpt,
        recr_checkpoint_bytes=recr_ckpt_bytes,
        n_ctx=n_ctx,
        is_hybrid=is_hybrid,
        is_recurrent=is_recurrent,
        n_swa=n_swa,
        swa_full=swa_full,
        replay_window=replay_window,
        decay_curve=decay_curve,
        architecture=arch,
        description=desc,
        n_params=n_params,
        n_params_active=n_params_active,
        weights_bytes=weights_bytes,
        active_weights_bytes=active_weights_bytes,
        flops_per_token=flops_per_token,
        n_layer=n_layer,
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=n_head_kv,
        n_ctx_train=n_ctx_train,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        type_k=type_k,
        type_v=type_v,
        memory_can_shift=can_shift,
        recommended_kv_mode=recommended_kv_mode,
        state_header_bytes=state_header_bytes,
    )


def _round_up(value: int, step: int) -> int:
    if value <= 0 or step <= 0:
        return max(0, value)
    return ((value + step - 1) // step) * step


def recommend_kv_cache_bytes(
    ctx: Any,
    *,
    storage: CacheStorage = "ram",
    target_ctx_multiplier: float = 2.0,
    expected_active_tasks: int = 3,
    checkpoints_per_task: int = 8,
    min_bytes: int = 64 * _MIB,
    max_ram_cap_bytes: int = 8 * _GIB,
    vram_headroom_bytes: int = 512 * _MIB,
    vram_free_fraction: float = 0.50,
    ram_free_fraction: float = 0.25,
    available_ram_bytes: int | None = None,
    free_vram_bytes: int | None = None,
    profile: KvMemoryProfile | None = None,
) -> KvCacheSizingRecommendation:
    """Compute an optimal KV cache byte budget from the model's measured KV/recurrent footprint.

    Empirically across COVAS workloads, holding ~2.0x `n_ctx` worth of attention KV tokens
    gives headroom for both the main conversation and auxiliary prompts (memory creation,
    routing, etc.) without cache thrashing.
    (plus recurrent checkpoints for hybrid models) lands in the 80-87% hit-rate plateau with
    minimal eviction turnover while staying safely within host RAM or free GPU VRAM headroom.
    """
    prof = profile if profile is not None else probe_kv_memory_profile(ctx)
    mult = max(0.25, float(target_ctx_multiplier))
    target_tokens = max(512, int(round(prof.n_ctx * mult)))

    attn_budget = int(round(target_tokens * prof.attn_bytes_per_token))
    recr_budget = (
        prof.recr_checkpoint_bytes * max(1, checkpoints_per_task) * max(1, expected_active_tasks)
        if prof.recr_checkpoint_bytes > 0
        else 0
    )
    raw_bytes = attn_budget + recr_budget

    # Round nicely (64 MiB steps for real models, 16 MiB for small/synthetic models)
    step = 64 * _MIB if raw_bytes >= 128 * _MIB else 16 * _MIB
    recommended = max(min_bytes, _round_up(raw_bytes, step))

    capped = False
    cap_reason = ""
    if storage == "vram":
        free_vram = _read_free_vram_bytes() if free_vram_bytes is None else free_vram_bytes
        if free_vram > 0:
            usable = max(0, free_vram - vram_headroom_bytes)
            cap_bytes = int(usable * vram_free_fraction)
            cap_bytes = max(min_bytes, (cap_bytes // (16 * _MIB)) * (16 * _MIB))
        else:
            cap_bytes = max(min_bytes, min(recommended, 512 * _MIB))
        if recommended > cap_bytes:
            recommended = cap_bytes
            capped = True
            cap_reason = (
                f"capped to {cap_bytes / _MIB:.0f} MiB to preserve VRAM headroom "
                f"(free_vram={free_vram / _MIB:.0f} MiB)"
            )
    else:
        avail_ram = (
            _read_available_ram_bytes()
            if available_ram_bytes is None
            else available_ram_bytes
        )
        cap_bytes = min(max_ram_cap_bytes, int(avail_ram * ram_free_fraction))
        cap_bytes = max(min_bytes, (cap_bytes // (64 * _MIB)) * (64 * _MIB))
        if recommended > cap_bytes:
            recommended = cap_bytes
            capped = True
            cap_reason = (
                f"capped to {cap_bytes / _MIB:.0f} MiB "
                f"(avail_ram={avail_ram / _MIB:.0f} MiB)"
            )

    return KvCacheSizingRecommendation(
        recommended_bytes=recommended,
        profile=prof,
        storage=storage,
        target_tokens=target_tokens,
        attn_budget_bytes=attn_budget,
        recr_budget_bytes=recr_budget,
        cap_bytes=cap_bytes,
        capped=capped,
        cap_reason=cap_reason,
    )
