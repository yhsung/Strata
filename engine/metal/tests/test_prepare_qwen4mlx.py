import hashlib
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
        data = bytearray()
        for i in range(count):
            tensor_number = len(index["weight_map"])
            sample_names = ("model.embed_tokens.weight", "model.embed_tokens.scales", "model.embed_tokens.biases")
            key = sample_names[tensor_number] if tensor_number < len(sample_names) else f"tensor_{tensor_number:04}"
            dtype = {"model.embed_tokens.weight": "U32", "model.embed_tokens.scales": "BF16", "model.embed_tokens.biases": "BF16"}.get(key, "F32")
            if dtype == "U32":
                raw = struct.pack("<I", tensor_number + 1)
            elif dtype == "BF16":
                raw = struct.pack("<H", 0x3F80 if key.endswith("scales") else 0xBF80)
            else:
                raw = struct.pack("<f", 0.0)
            start = len(data)
            data.extend(raw)
            entries[key] = {"dtype": dtype, "shape": [1], "data_offsets": [start, len(data)]}
            index["weight_map"][key] = shard_name
        header = json.dumps(entries, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        (root / shard_name).write_bytes(struct.pack("<Q", len(header)) + header + data)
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


def test_rejects_missing_chat_template(tmp_path):
    snapshot = make_snapshot(tmp_path / "snapshot")
    (snapshot / "chat_template.jinja").unlink()
    with pytest.raises(ValueError, match="chat_template.jinja"):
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


def test_prepare_assets_points_at_loadable_strata_tokenizer_pack(tmp_path, monkeypatch):
    import sys

    snapshot = make_snapshot(tmp_path / "snapshot")
    assets = tmp_path / "assets"
    monkeypatch.setattr(
        prepare,
        "get_device_info",
        lambda: {"device_name": "test", "max_buffer_length": 4096},
        raising=False,
    )

    def make_pack(snapshot, out_dir, chat_template):
        out_dir.mkdir(parents=True)
        (out_dir / "vocab.json").write_text('{"a":0,"b":1}', encoding="utf-8")
        (out_dir / "merges.txt").write_text("a b", encoding="utf-8")
        (out_dir / "token_type.json").write_text("[1,1]", encoding="utf-8")
        (out_dir / "tokenizer.json").write_text('{"pre":"qwen35","special_ids":{}}', encoding="utf-8")
        (out_dir / "chat_template.jinja").write_text("template", encoding="utf-8")

    monkeypatch.setattr(prepare, "build_tokenizer_pack", make_pack, raising=False)
    prepare.prepare_assets(snapshot, assets, max_buffer_length=4096)

    expected = (assets / "tokenizer-pack").resolve()
    for name in ("config.json", "serve-resident.json", "serve-stream.json"):
        config = json.loads((assets / name).read_text())
        assert Path(config["tokenizer"]) == expected
    assert all((expected / name).is_file() for name in
               ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json"))

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "terminal"))
    try:
        from serve.server import load_serve_tokenizer
        tokenizer = load_serve_tokenizer({"arch": "qwen4_moe"}, expected)
    finally:
        sys.path.pop(0)
    assert tokenizer.decode([0]) == "a"


def test_prepare_assets_is_idempotent_and_keeps_hf_template(tmp_path, monkeypatch):
    snapshot = make_snapshot(tmp_path / "snapshot")
    assets = tmp_path / "assets"
    monkeypatch.setattr(
        prepare,
        "get_device_info",
        lambda: {"device_name": "test", "max_buffer_length": 4096},
        raising=False,
    )
    def make_pack(snapshot, out_dir, chat_template):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "vocab.json").write_text('{"a":0}', encoding="utf-8")
        (out_dir / "merges.txt").write_text("", encoding="utf-8")
        (out_dir / "token_type.json").write_text("[1]", encoding="utf-8")
        (out_dir / "tokenizer.json").write_text('{"pre":"qwen35"}', encoding="utf-8")
        (out_dir / "chat_template.jinja").write_bytes(Path(chat_template).read_bytes())
    monkeypatch.setattr(prepare, "build_tokenizer_pack", make_pack, raising=False)

    prepare.prepare_assets(snapshot, assets, chat_template=None, max_buffer_length=4096)
    first_config = (assets / "config.json").read_bytes()
    first_template = (assets / "tokenizer" / "chat_template.jinja").read_bytes()
    prepare.prepare_assets(snapshot, assets, chat_template=None, max_buffer_length=4096)

    assert (assets / "model").resolve() == snapshot.resolve()
    assert first_template == (snapshot / "chat_template.jinja").read_bytes()
    assert (assets / "config.json").read_bytes() == first_config
    assert json.loads(first_config)["arch"] == "qwen4_moe"
    assert (assets / "serve-resident.json").is_file()
    assert (assets / "serve-stream.json").is_file()
    hashes = json.loads((assets / "shard_hashes.json").read_text())
    assert {"name", "sha256", "bytes"} == hashes[0].keys()
    assert hashes[0]["sha256"] == hashlib.sha256((snapshot / hashes[0]["name"]).read_bytes()).hexdigest()
    assert hashes[0]["bytes"] == (snapshot / hashes[0]["name"]).stat().st_size
    sample = json.loads((assets / "affine_sample.json").read_text())
    assert sample["weight"]["values"] == [[1]]
    assert sample["scales"]["values"] == [[1.0]]
    assert sample["biases"]["values"] == [[-1.0]]

    (assets / "config.json").write_text("preserve me")
    with pytest.raises(FileExistsError, match="different content"):
        prepare.prepare_assets(snapshot, assets, chat_template=None, max_buffer_length=4096)
    assert (assets / "config.json").read_text() == "preserve me"
