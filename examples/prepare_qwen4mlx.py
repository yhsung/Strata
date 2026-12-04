#!/usr/bin/env python3
"""Validate the pinned HF snapshot and prepare external Qwen4-MLX assets."""

import argparse
import importlib.util
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
import struct

from safetensors import safe_open

REVISION = "a24adf00bacd9ff46c46471bc98c6985fca48b9d"
MODEL_NAME = "unsloth/Qwen4-35B-A3B-MLX-4bit"
ASSETS = Path("/Volumes/Samsung970EVOPlus/dev-projects/strata-qwen4-assets")
SHARD_COUNT = 7
TEXT_TENSOR_COUNT = 2271


def write_once(path, content):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"refusing to overwrite {path} with different content")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise FileExistsError(f"refusing to overwrite {path} with different content")
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_serve_config(path, data):
    """Update only a previously generated config's stale tokenizer location."""
    path = Path(path)
    encoded = (json.dumps(data, indent=2) + "\n").encode()
    if not path.exists():
        write_once(path, encoded)
        return
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise FileExistsError(f"refusing to overwrite {path} with different content")
    if not isinstance(existing, dict):
        raise FileExistsError(f"refusing to overwrite {path} with different content")
    existing["tokenizer"] = data["tokenizer"]
    if existing != data:
        raise FileExistsError(f"refusing to overwrite {path} with different content")
    path.write_bytes(encoded)

def read_sample(path, name, shape, dtype, rows):
    if dtype == "U32":
        code = "I"
        size = 4
    elif dtype == "BF16":
        code = "H"
        size = 2
    else:
        raise ValueError(f"unsupported affine sample dtype {dtype} for {name}")
    with Path(path).open("rb") as source:
        header_size = struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(header_size))
        offset = 8 + header_size + header[name]["data_offsets"][0]
        row_width = math.prod(shape[1:]) if len(shape) > 1 else 1
        count = rows * row_width
        source.seek(offset)
        raw = source.read(count * size)
    if len(raw) != count * size:
        raise OSError(f"short read of affine sample tensor {name} in {path}")
    values = []
    for (value,) in struct.iter_unpack(f"<{code}", raw):
        if dtype == "BF16":
            value = struct.unpack("<f", struct.pack("<I", value << 16))[0]
        values.append(value)
    return [values[i:i + row_width] for i in range(0, count, row_width)]


def get_device_info():
    import mlx.core as mx

    return mx.device_info()


def validate_config(config):
    text = config.get("text_config", config)
    checks = {
        "model_type": (config.get("model_type"), "qwen4_moe"),
        "text model_type": (text.get("model_type"), "qwen4_moe_text"),
        "layers": (text.get("num_hidden_layers"), 40),
        "hidden_size": (text.get("hidden_size"), 2048),
        "vocab_size": (text.get("vocab_size"), 248320),
        "num_experts": (text.get("num_experts"), 256),
        "num_experts_per_tok": (text.get("num_experts_per_tok"), 8),
        "eos_token_id": (config.get("eos_token_id"), [248046, 248044]),
    }
    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise ValueError(f"invalid {name}: expected {expected!r}, got {actual!r}")
    quant = config.get("quantization_config")
    if not isinstance(quant, dict):
        raise ValueError("missing quantization_config")
    if quant.get("group_size") != 64 or quant.get("bits") != 4 or quant.get("mode") != "affine":
        raise ValueError("unsupported quantization_config; expected group_size=64, bits=4, mode=affine")


def validate_snapshot(snapshot, revision=REVISION):
    snapshot = Path(snapshot)
    if revision != REVISION:
        raise ValueError(f"revision must be {REVISION}, got {revision}")
    with (snapshot / "config.json").open() as source:
        config = json.load(source)
    validate_config(config)
    index_path = snapshot / "model.safetensors.index.json"
    with index_path.open() as source:
        weight_map = json.load(source)["weight_map"]
    text_map = {name: shard for name, shard in weight_map.items() if not name.startswith(("vision_tower.", "mtp."))}
    text_shards = sorted(set(text_map.values()))
    if len(text_shards) != SHARD_COUNT:
        raise ValueError(f"expected {SHARD_COUNT} text shards, got {len(text_shards)}")
    tensor_count = 0
    largest = {"name": None, "bytes": 0}
    affine_sample = {}
    dtype_bytes = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4,
                   "BF16": 2, "F16": 2, "I16": 2, "U16": 2, "F8_E4M3": 1,
                   "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1}
    entries = []
    manifest = ["name\tdtype\tshape\tshard"]
    for shard_name in text_shards:
        shard_path = snapshot / shard_name
        if not shard_path.is_file():
            raise ValueError(f"missing text shard: {shard_path}")
        shard_hash = hashlib.sha256()
        with shard_path.open("rb") as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                shard_hash.update(block)
        with safe_open(str(shard_path), framework="numpy") as shard:
            keys = shard.keys()
            tensor_count += sum(not name.startswith(("vision_tower.", "mtp.")) for name in keys)
            for name in keys:
                if name.startswith(("vision_tower.", "mtp.")):
                    continue
                if text_map.get(name) != shard_name:
                    raise ValueError(f"index/shard mismatch for tensor {name}")
                tensor_slice = shard.get_slice(name)
                shape, dtype = tensor_slice.get_shape(), tensor_slice.get_dtype()
                if dtype not in dtype_bytes:
                    raise ValueError(f"unsupported tensor dtype {dtype} for {name}")
                size = math.prod(shape) * dtype_bytes[dtype]
                if size > largest["bytes"]:
                    largest = {"name": name, "bytes": size}
                if name in ("model.embed_tokens.weight", "model.embed_tokens.scales", "model.embed_tokens.biases"):
                    rows = min(10, shape[0]) if shape else 1
                    affine_sample[name.rsplit(".", 1)[1]] = {
                        "dtype": dtype,
                        "shape": shape,
                        "values": read_sample(shard_path, name, shape, dtype, rows),
                    }
                manifest.append(f"{name}\t{dtype}\t{json.dumps(shape, separators=(',', ':'))}\t{shard_name}")
        entries.append({
            "name": shard_name,
            "sha256": shard_hash.hexdigest(),
            "bytes": shard_path.stat().st_size,
        })
    if tensor_count != TEXT_TENSOR_COUNT:
        raise ValueError(f"expected {TEXT_TENSOR_COUNT} text tensors, got {tensor_count}")
    if tensor_count != len(text_map):
        raise ValueError(f"index lists {len(text_map)} text tensors, text shards contain {tensor_count}")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if not (snapshot / name).is_file():
            raise ValueError(f"missing tokenizer file: {name}")
    return config, entries, "\n".join(manifest) + "\n", largest, affine_sample


def build_tokenizer_pack(snapshot, out_dir, chat_template):
    """Build the Strata serve tokenizer pack from the pinned HF tokenizer files."""
    root = Path(__file__).resolve().parents[1]
    script = root / "terminal" / "tools" / "qwen4mlx_tokenizer.py"
    spec = importlib.util.spec_from_file_location("qwen4mlx_tokenizer", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load tokenizer pack converter: {script}")
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    out_dir = Path(out_dir)
    with tempfile.TemporaryDirectory(prefix="qwen4mlx-tokenizer-") as temp:
        generated = Path(temp) / "pack"
        converter.convert_files(Path(snapshot) / "tokenizer.json", Path(chat_template), generated)
        for name in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"):
            write_once(out_dir / name, (generated / name).read_bytes())


def prepare_assets(snapshot, assets=ASSETS, revision=REVISION, chat_template=None, max_buffer_length=None):
    snapshot, assets = Path(snapshot).resolve(), Path(assets)
    _, shard_hashes, manifest, largest, affine_sample = validate_snapshot(snapshot, revision)
    model_link = assets / "model"
    assets.mkdir(parents=True, exist_ok=True)
    if model_link.is_symlink():
        if model_link.resolve() != snapshot:
            raise FileExistsError(f"refusing to replace model symlink {model_link}")
    elif model_link.exists():
        raise FileExistsError(f"refusing to replace existing model path {model_link}")
    else:
        model_link.symlink_to(snapshot, target_is_directory=True)
    if model_link.resolve() != snapshot:
        raise ValueError(f"model symlink does not resolve to pinned snapshot: {model_link}")
    tokenizer = assets / "tokenizer"
    for name in ("tokenizer.json", "tokenizer_config.json"):
        write_once(tokenizer / name, (snapshot / name).read_bytes())
    if chat_template is None:
        chat_template = snapshot / "chat_template.jinja"
    build_tokenizer_pack(snapshot, assets / "tokenizer-pack", Path(chat_template))
    write_once(tokenizer / "chat_template.jinja", Path(chat_template).read_bytes())
    write_once(assets / "tensor_manifest.tsv", manifest.encode())
    write_once(assets / "shard_hashes.json", (json.dumps(shard_hashes, indent=2) + "\n").encode())
    device = get_device_info()
    if max_buffer_length is None:
        max_buffer_length = device["max_buffer_length"]
    limits = {
        "device": device["device_name"],
        "max_buffer_length": max_buffer_length,
        "largest_tensor": largest,
        "largest_tensor_fits": largest["bytes"] < max_buffer_length,
    }
    write_once(assets / "tensor_limits.json", (json.dumps(limits, indent=2) + "\n").encode())
    if len(affine_sample) == 3:
        write_once(assets / "affine_sample.json", (json.dumps(affine_sample, indent=2) + "\n").encode())
    common = {
        "arch": "qwen4_moe",
        "exe": str(Path(__file__).resolve().parents[1] / "engine" / "build-metal" / "strata-qwen4mlx-metal"),
        "args": ["--native", str(model_link), "--max-context", "8192"],
        "tokenizer": str(assets / "tokenizer-pack"),
        "model_name": MODEL_NAME,
        "eos_token_id": [248046, 248044],
    }
    oracle = assets / "oracle.py"
    if not oracle.exists():
        write_once(oracle, (Path(__file__).resolve().parents[1] / "engine" / "metal" / "tests" / "qwen4mlx_oracle.py").read_bytes())
    for name, extra in (("config.json", []), ("serve-resident.json", []), ("serve-stream.json", ["--stream", "--arena-gb", "4"])):
        data = {**common, "args": common["args"] + extra}
        write_serve_config(assets / name, data)
    return assets
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args(argv)
    try:
        prepare_assets(args.snapshot, args.assets, args.revision)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(f"Prepared {args.assets}")


if __name__ == "__main__":
    main()
