#!/usr/bin/env python3
"""Run MLX oracle and native Qwen4 Metal logits sequentially, then compare FP32 dumps."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def measured(command):
    started = time.monotonic()
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    vmmap = ""
    while proc.poll() is None:
        if not vmmap:
            probe = subprocess.run(["vmmap", "-summary", str(proc.pid)], capture_output=True, text=True)
            vmmap = probe.stdout.strip()
        time.sleep(1)
    stdout, stderr = proc.communicate()
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command, stdout, stderr)
    pressure = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout.strip()
    swap = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    return time.monotonic() - started, {"memory_pressure": pressure, "swap": swap, "vmmap": vmmap}

import numpy as np


def cases():
    dense = {f"dense-{n}": [2] + [1000 + ((i * 17) % 503) for i in range(n - 1)]
             for n in (1023, 1024, 1025)}
    sparse = {f"sparse-{n}": [2] + [1000 + ((i * 17) % 503) for i in range(n - 1)]
              for n in (2049, 2052, 4096, 4100)}
    return {
        "short-1": [2],
        "short-3": [2, 1000, 1001],
        "short-32": [2] + [1000 + ((i * 17) % 503) for i in range(31)],
        **dense,
        **sparse,
    }


def compare(ref_path, got_path):
    ref = np.fromfile(ref_path, dtype="<f4")
    got = np.fromfile(got_path, dtype="<f4")
    if ref.shape != (248320,) or got.shape != ref.shape:
        raise ValueError(f"expected 248320 logits, got oracle {ref.shape}, engine {got.shape}")
    if not np.isfinite(ref).all() or not np.isfinite(got).all():
        raise ValueError("non-finite logits")
    dot = float(np.dot(ref, got))
    cosine = dot / (float(np.linalg.norm(ref)) * float(np.linalg.norm(got)))
    log_p = ref - np.logaddexp.reduce(ref)
    log_q = got - np.logaddexp.reduce(got)
    p = np.exp(log_p)
    kl = float(np.sum(np.where(p > 0, p * (log_p - log_q), 0.0)))
    order = np.argpartition(ref, -2)[-2:]
    top2 = order[np.argsort(ref[order])[-2:]]
    gap = float(ref[top2[-1]] - ref[top2[-2]])
    top1 = int(np.argmax(ref)) == int(np.argmax(got))
    return {"cosine": cosine, "kl": kl, "top1": top1, "oracle_top2_gap": gap}


def run(args):
    args.artifacts.mkdir(parents=True, exist_ok=True)
    report = {"model": str(args.model), "oracle": str(args.oracle), "engine": str(args.engine), "cases": {}}
    if args.max_context < 1:
        raise ValueError("--max-context must be >= 1")
    max_context = args.max_context
    for name, ids in cases().items():
        if len(ids) > max_context:
            raise ValueError("--max-context must be >= token count")
        oracle_out = args.artifacts / f"{name}.oracle.f32"
        engine_out = args.artifacts / f"{name}.engine.f32"
        cmd_oracle = [sys.executable, str(args.oracle), "--model", str(args.model), "--ids",
                      ",".join(map(str, ids)), "--out", str(oracle_out)]
        oracle_seconds, oracle_mem = measured(cmd_oracle)
        cmd_engine = [str(args.engine), "--native", str(args.model), "--tokens", ",".join(map(str, ids)),
                      "--dump-logits", str(engine_out), "--n", str(len(ids)), "--max-context", str(max_context)]
        engine_seconds, engine_mem = measured(cmd_engine)
        metrics = compare(oracle_out, engine_out)
        if metrics["cosine"] < 0.999 or metrics["kl"] > 0.01 or (metrics["oracle_top2_gap"] >= 0.25 and not metrics["top1"]):
            raise AssertionError(f"{name} parity failure: {metrics}")
        report["cases"][name] = {
            "n": len(ids), "path": "dense" if len(ids) <= 2048 else "sparse",
            "oracle_seconds": oracle_seconds, "engine_seconds": engine_seconds,
            "oracle_memory": oracle_mem, "engine_memory": engine_mem, **metrics,
            "oracle_md5": hashlib.md5(oracle_out.read_bytes()).hexdigest(),
            "engine_md5": hashlib.md5(engine_out.read_bytes()).hexdigest(),
        }
    report["notes"] = [
        "Oracle exits before the native engine starts for every case.",
        "Unsloth _stack_experts() concatenates gate/up; separate engine projections may accumulate in a different order.",
        "This compares only against the pinned MLX reference implementation family.",
    ]
    path = args.artifacts / "parity.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--max-context", required=True, type=int)
    args = parser.parse_args()
    if args.max_context < 1:
        parser.error("--max-context must be >= 1")
    if not args.model.is_dir() or not args.engine.is_file() or not args.oracle.is_file():
        parser.error("model directory, engine binary, and oracle script must exist")
    run(args)


if __name__ == "__main__":
    main()
