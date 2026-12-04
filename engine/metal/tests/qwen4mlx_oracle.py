#!/usr/bin/env python3
"""Dump final-token logits from the pinned Qwen4 MLX reference model."""

import argparse
import hashlib
from pathlib import Path


def dump_logits(model_dir, ids, out):
    import mlx.core as mx
    import numpy as np

    from mlx_qwen4_moe import patch_qwen4_moe

    patch_qwen4_moe()
    from mlx_lm import load

    model, _ = load(str(model_dir))
    logits = model(mx.array([list(ids)], dtype=mx.int32))
    if isinstance(logits, tuple):
        logits = logits[0]
    if hasattr(logits, "logits"):
        logits = logits.logits
    mx.eval(logits)
    final = np.asarray(logits[0, -1].astype(mx.float32), dtype=np.dtype("<f4"))
    if final.ndim != 1:
        raise ValueError(f"expected 1-D final-position logits, got {final.shape}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = final.tobytes(order="C")
    out.write_bytes(payload)
    digest = hashlib.md5(payload).hexdigest()
    print(digest)
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--ids", required=True, help="comma-separated token IDs")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    ids = [int(token) for token in args.ids.split(",")]
    if not ids:
        parser.error("--ids must contain at least one token ID")
    dump_logits(args.model, ids, args.out)


if __name__ == "__main__":
    main()
