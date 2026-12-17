#!/usr/bin/env python3
"""Probe one or more GGUF models and write hardware-independent profiles to a JSON catalog.

Example:
    uv run python scripts/probe_models.py /path/to/a.gguf /path/to/b.gguf \
        --out python/covas_inference/data/model_profiles.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from covas_inference import _native
from covas_inference.kv import probe_kv_memory_profile

DEFAULT_OUT = (
    Path(__file__).resolve().parents[1]
    / "python"
    / "covas_inference"
    / "data"
    / "model_profiles.json"
)


def probe_gguf(
    model_path: Path,
    *,
    type_k: str = "q8_0",
    type_v: str = "q8_0",
    n_gpu_layers: int = -1,
) -> dict[str, Any]:
    model = _native.Model.load(
        _native.ModelConfig(model_path=str(model_path), n_gpu_layers=n_gpu_layers)
    )
    info = model.info()
    ctx = _native.Context(
        model,
        _native.ContextConfig(
            n_ctx=2048,
            n_batch=2048,
            n_ubatch=512,
            n_seq_max=2,
            kv_unified=True,
            swa_full=True,
            type_k=type_k,
            type_v=type_v,
        ),
    )
    prof = probe_kv_memory_profile(
        ctx,
        type_k=type_k,
        type_v=type_v,
        probe_decay=bool(info.is_hybrid and not info.is_recurrent),
    )
    out = prof.to_dict()
    out["filename"] = model_path.name
    del ctx, model
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate hardware-independent model KV profiles.")
    parser.add_argument("models", nargs="+", type=Path, help="GGUF file path(s) to probe")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output JSON catalog path (default: {DEFAULT_OUT})",
    )
    parser.add_argument("--type-k", default="q8_0", help="K cache ggml type (default: q8_0)")
    parser.add_argument("--type-v", default="q8_0", help="V cache ggml type (default: q8_0)")
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument(
        "--hf-repo",
        default="",
        help="Optional Hugging Face repo id (e.g. unsloth/gemma-4-E4B-it-GGUF)",
    )
    args = parser.parse_args()

    _native.init_backend()
    _native.set_log_level(_native.LogLevel.ERROR)

    catalog: dict[str, Any] = {"schema_version": 1, "models": {}}
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("models"), dict):
                catalog = existing
        except Exception:
            pass

    for path in args.models:
        entry = probe_gguf(
            path,
            type_k=args.type_k,
            type_v=args.type_v,
            n_gpu_layers=args.n_gpu_layers,
        )
        prev = catalog["models"].get(path.name, {})
        hf_repo = args.hf_repo or prev.get("hf_repo", "")
        if hf_repo:
            entry["hf_repo"] = hf_repo
            entry["url"] = f"https://huggingface.co/{hf_repo}/resolve/main/{path.name}"
        elif "url" in prev:
            entry["url"] = prev["url"]
        # Refresh measured fields while preserving curated sampling and template metadata.
        catalog["models"][path.name] = {**prev, **entry}
        print(
            f"Probed {path.name}: arch={entry['architecture']} "
            f"params={entry['n_params']/1e9:.2f}B weights={entry['weights_bytes']/1e9:.2f}GB "
            f"kv={entry['attn_bytes_per_token']/1024:.2f}KiB/tok ({args.type_k}) "
            f"recr={entry['recr_checkpoint_bytes']/1048576:.1f}MiB "
            f"replay_window={entry['replay_window']}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(catalog, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(catalog['models'])} model profile(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
