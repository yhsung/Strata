#!/usr/bin/env python3
"""Inspect the Qwen4-MLX stacked-expert layout and emit a resident/stream plan.

This tool does not build or commit model weights.  It is an expert-layout
diagnostic: PLE tables are intentionally omitted from streaming because this
Task 7 status uses resident PLE mmap/Reader storage.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

LAYERS = 40
EXPERTS = 256
GATE_UP_EXPERT_SHAPE = (512, 256)
DOWN_EXPERT_SHAPE = (2048, 80)
PLE_HEADS = 16


def tensor_header(model: Path, name: str) -> dict:
    index = model / "model.safetensors.index.json"
    index_data = json.loads(index.read_text())
    shard_name = index_data["weight_map"][name]
    shard = model / shard_name
    with shard.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"truncated safetensors shard: {shard}")
        size = struct.unpack("<Q", raw)[0]
        header = json.loads(f.read(size).decode("utf-8"))
    return header[name]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", type=Path,
                    default=Path("/Volumes/Samsung970EVOPlus/dev-projects/strata-qwen4-assets/model"))
    ap.add_argument("--out", type=Path,
                    default=Path("/Volumes/Samsung970EVOPlus/dev-projects/strata-qwen4-assets/bench-results/2026-12-04-qwen4mlx-metal-status/qwen4mlx-sidecar-plan.json"))
    args = ap.parse_args()

    model = args.model.resolve(strict=True)
    if not (model / "model.safetensors.index.json").is_file():
        raise SystemExit(f"missing model.safetensors.index.json under {model}")

    expert_shapes: dict[str, list[int]] = {}
    for layer in range(LAYERS):
        prefix = f"model.layers.{layer}.mlp.switch_mlp"
        for kind, shape in (("gate", [256, 512, 256]), ("up", [256, 512, 256]), ("down", [256, 2048, 80])):
            name = prefix + f".{kind}_proj.weight"
            meta = tensor_header(model, name)
            shape_now = [int(v) for v in meta["shape"]]
            if shape_now != shape:
                raise SystemExit(f"unexpected {name} shape {shape_now}; wanted {shape}")
            if meta["dtype"] != "U32":
                raise SystemExit(f"unexpected {name} dtype {meta['dtype']}; wanted U32")
            expert_shapes[kind] = shape

    ple_rows: list[int] = []
    for head in range(PLE_HEADS):
        name = f"model.layers.1.ple.ple_embedding.ngram_embedding.{head}.weight"
        meta = tensor_header(model, name)
        rows = int(meta["shape"][0])
        if meta["dtype"] != "U32" or int(meta["shape"][1]) != 16:
            raise SystemExit(f"unexpected PLE layout for {name}: {meta}")
        ple_rows.append(rows)

    gate_up_bytes = EXPERTS * GATE_UP_EXPERT_SHAPE[0] * GATE_UP_EXPERT_SHAPE[1] * 4
    down_bytes = EXPERTS * DOWN_EXPERT_SHAPE[0] * DOWN_EXPERT_SHAPE[1] * 4
    expert_layer_bytes = gate_up_bytes + gate_up_bytes + down_bytes
    ple_weight_bytes = sum(rows * 16 * 4 for rows in ple_rows)
    ple_scale_bias_bytes = sum(rows * 2 * 2 * 2 for rows in ple_rows)  # two tensors, BF16, 2 values/row

    plan = {
        "format": "qwen4mlx-stream-layout-plan-v1",
        "model": str(model),
        "sidecar_built": False,
        "sidecar_stream_integrated": False,
        "resident_only_measured": True,
        "stacked_experts": {
            "layers": LAYERS,
            "experts": EXPERTS,
            "gate_shape_u32": [256, 512, 256],
            "up_shape_u32": [256, 512, 256],
            "down_shape_u32": [256, 2048, 80],
            "gate_up_per_expert_bytes": EXPERTS and GATE_UP_EXPERT_SHAPE[0] * GATE_UP_EXPERT_SHAPE[1] * 4,
            "down_per_expert_bytes": DOWN_EXPERT_SHAPE[0] * DOWN_EXPERT_SHAPE[1] * 4,
            "all_expert_bytes": expert_layer_bytes * LAYERS,
        },
        "ple": {
            "resident": True,
            "heads": PLE_HEADS,
            "rows": ple_rows,
            "weight_bytes": ple_weight_bytes,
            "scale_bias_bytes": ple_scale_bias_bytes,
            "total_bytes": ple_weight_bytes + ple_scale_bias_bytes,
        },
        "bench_resident_vs_stream": "resident-only measured; stream comparison unavailable without a sidecar build and engine integration",
        "weights_committed": False,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2) + "\n")

    print(json.dumps({
        "model": str(model),
        "checked_layers": LAYERS,
        "checked_experts_per_layer": EXPERTS,
        "expert_total_gib": round(expert_layer_bytes * LAYERS / 2**30, 3),
        "ple_total_gib": round((ple_weight_bytes + ple_scale_bias_bytes) / 2**30, 3),
        "sidecar_built": False,
        "out": str(args.out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
