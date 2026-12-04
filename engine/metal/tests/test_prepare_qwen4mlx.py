import importlib.util
import json
import struct
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "examples" / "prepare_qwen4mlx.py"
spec = importlib.util.spec_from_file_location("prepare_qwen4mlx", SCRIPT)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)

REVISION = "a24adf00bacd9ff46c46471bc98c6985fca48b9d"


def make_snapshot(root, *, vocab=248320, tensors=2271, quant=True):
    root.mkdir(parents=True)
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "vocab_size": vocab,
            "num_experts": 256,
            "num_experts_per_tok": 8,
        },
        "eos_token_id": [248046, 248044],
    }
    if quant:
        config["quantization_config"] = {"group_size": 64, "bits": 4, "mode": "affine"}
    (root / "config.json").write_text(json.dumps(config))
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (root / name).write_text(name)
    shard_names = [f"model-{i:05}-of-00007.safetensors" for i in range(1, 8)]
    index = {"metadata": {}, "weight_map": {}}
    counts = [tensors // 7 + (i < tensors % 7) for i in range(7)]
    for shard_name, count in zip(shard_names, counts):
        entries = {}
        for i in range(count):
            tensor_number = len(index["weight_map"])
            sample_names = ("model.embed_tokens.weight", "model.embed_tokens.scales", "model.embed_tokens.biases")
            key = sample_names[tensor_number] if tensor_number < len(sample_names) else f"tensor_{tensor_number:04}"
            offset = i * 4
            entries[key] = {"dtype": "F32", "shape": [1], "data_offsets": [offset, offset + 4]}
            index["weight_map"][key] = shard_name
        header = json.dumps(entries, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        (root / shard_name).write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * count * 4)
    index["weight_map"]["vision_tower.weight"] = "model-vision.safetensors"
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    return root


def test_rejects_wrong_revision(tmp_path):
    snapshot = make_snapshot(tmp_path / "snapshot")
    with pytest.raises(ValueError, match="revision"):
        prepare.prepare_assets(snapshot, tmp_path / "assets", "wrong", snapshot / "chat_template.jinja")


def test_rejects_wrong_vocab(tmp_path):
    snapshot = make_snapshot(tmp_path / "snapshot", vocab=123)
    with pytest.raises(ValueError, match="vocab"):
        prepare.validate_snapshot(snapshot, REVISION)


def test_rejects_wrong_tensor_count(tmp_path):
    snapshot = make_snapshot(tmp_path / "snapshot", tensors=2604)
    with pytest.raises(ValueError, match="2271"):
        prepare.validate_snapshot(snapshot, REVISION)


def test_rejects_missing_quantization_config(tmp_path):
    snapshot = make_snapshot(tmp_path / "snapshot", quant=False)
    with pytest.raises(ValueError, match="quantization_config"):
        prepare.validate_snapshot(snapshot, REVISION)



def test_validates_text_only_manifest_and_ignores_vision_shard(tmp_path):
    snapshot = make_snapshot(tmp_path / "snapshot")
    _, shards, manifest, _, sample = prepare.validate_snapshot(snapshot, REVISION)
    assert len(shards) == 7
    assert len(manifest.splitlines()) == 2272
    assert set(sample) == {"weight", "scales", "biases"}
    assert "vision_tower" not in manifest

def test_existing_asset_with_different_content_is_not_overwritten(tmp_path):
    target = tmp_path / "assets" / "config.json"
    target.parent.mkdir()
    target.write_text("user data")
    with pytest.raises(FileExistsError, match="different content"):
        prepare.write_once(target, b"generated data")
    assert target.read_text() == "user data"
