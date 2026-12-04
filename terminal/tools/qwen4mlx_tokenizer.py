"""tools/qwen4mlx_tokenizer.py - the Qwen4-35B-A3B tokenizer directory in the form serve/server.py reads.

The HF snapshot (assets/tokenizer/tokenizer.json) is byte-level BPE with the
Qwen pre-tokenizer split, 248044 base tokens, 33 added tokens and 247587
merges.  `convert()` checks the file really says that and refuses anything
else (never splits with another model's rule), then writes the pack directory
serve reads: vocab.json, merges.txt, token_type.json, tokenizer.json (pre
"qwen35", the rule tools/strata_tokenizer.py already transcribes) and the
snapshot's chat_template.jinja copied verbatim.

Two deliberate deviations from a literal transcription, both tested in
engine/metal/tests/test_qwen4mlx_text.py:

* The config's vocab_size is 248320 but the snapshot names only 248077 ids
  (the last 243 rows are padding the training left for tensor cores).  The
  pack pads ids 248077..248319 with distinct `<|unused_N|>` NORMAL tokens so
  an engine-emitted id there still decodes (HF decodes them as ""); the
  encoder can only produce one for input that literally spells it, which
  round-trips.
* The snapshot's BPE block says `"ignore_merges": true`, yet rank-ordered
  BPE over its full merges list reproduces the HF `tokenizers` encoder
  byte-exactly on the test corpus (CJK, mixed script, code, whitespace,
  emoji).  The pack keeps the merges and the test pins the equality; it is
  measured, not assumed.

Token types follow the GGUF convention strata_tokenizer reads: 3 (CONTROL)
for added tokens the file marks `special`, 4 (USER_DEFINED) for the ones it
does not, 1 (NORMAL) for the rest.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PRE = "qwen35"  # tools/strata_tokenizer.py pre_tokenizer_kind(): the Qwen split rule
VOCAB_SIZE = 248320  # config.json / the checkpoint's embedding rows
N_MERGES = 247587

#: the snapshot's pre-tokenizer, exactly as its tokenizer.json spells it
_QWEN_SPLIT = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
               " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")


class NotQwen4MlxTokenizer(ValueError):
    """The file is not the Qwen4-35B-A3B byte-level BPE with the Qwen split rule this module knows."""


def _check_pre(tok: dict) -> None:
    pre = tok.get("pre_tokenizer") or {}
    parts = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not parts or len(parts) != 2:
        raise NotQwen4MlxTokenizer("the pre-tokenizer is not the Qwen split plus the byte mapping")
    first, second = parts
    if (first.get("type") != "Split" or (first.get("pattern") or {}).get("Regex") != _QWEN_SPLIT
            or first.get("behavior") != "Isolated"):
        raise NotQwen4MlxTokenizer("split 1 of the pre-tokenizer is not the Qwen rule this Strata knows")
    if second.get("type") != "ByteLevel" or second.get("add_prefix_space") or second.get("use_regex"):
        raise NotQwen4MlxTokenizer("the byte mapping is not the plain GPT-2 one")
    if (tok.get("model") or {}).get("type") != "BPE":
        raise NotQwen4MlxTokenizer("the model is not byte-level BPE")
    if tok.get("normalizer") not in (None, {}):
        raise NotQwen4MlxTokenizer("the file has a text normalizer; this Strata applies none")


def convert(tokenizer_json, chat_template: str, out_dir, *, bos: int = 248044, eos: int = 248046) -> dict:
    """Write the tokenizer directory from the HF tokenizer JSON (text or dict) and the chat template."""
    tok = json.loads(tokenizer_json) if isinstance(tokenizer_json, (str, bytes)) else tokenizer_json
    _check_pre(tok)
    base = tok["model"]["vocab"]
    added = tok.get("added_tokens") or []
    size = max(max(base.values()) if base else -1, max((a["id"] for a in added), default=-1)) + 1
    tokens: list[str | None] = [None] * size
    types = [1] * size
    for t, i in base.items():
        tokens[i] = t
    for a in added:
        if tokens[a["id"]] is not None and tokens[a["id"]] != a["content"]:
            raise NotQwen4MlxTokenizer(f"token id {a['id']} is both {tokens[a['id']]!r} and the added {a['content']!r}")
        tokens[a["id"]] = a["content"]
        types[a["id"]] = 3 if a.get("special") else 4
    if any(t is None for t in tokens):
        first = next(i for i, t in enumerate(tokens) if t is None)
        raise NotQwen4MlxTokenizer(f"the vocabulary has holes (first {first})")
    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]]
    if len(merges) != N_MERGES:
        raise NotQwen4MlxTokenizer(f"expected {N_MERGES} merges, got {len(merges)}")
    # Pad the 243 unnamed rows (see module docstring).  The names below are
    # layout sentinels only; load_pack_tokenizer() makes token_bytes/decode
    # return b"" for 248077..248319, exactly as HF does.
    for i in range(size, VOCAB_SIZE):
        tokens.append(f"<|unused_{i}|>")
        types.append(1)
    special = {"bos": bos, "eos": eos}
    cfg = {"model": "gpt2", "pre": PRE, "vocab_size": VOCAB_SIZE, "n_merges": len(merges),
           "special_ids": special, "add_bos_token": False,
           "source": "Qwen4-35B-A3B HF snapshot (tokenizer.json, chat_template.jinja)"}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False),
                                     encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "chat_template.jinja").write_text(chat_template, encoding="utf-8", newline="\n")
    return cfg


def convert_files(hf_json_path, template_path, out_dir, *, bos: int = 248044, eos: int = 248046) -> dict:
    """(tokenizer.json, chat_template.jinja) from the HF snapshot -> the directory."""
    return convert(Path(hf_json_path).read_text(encoding="utf-8"),
                   Path(template_path).read_text(encoding="utf-8"), out_dir, bos=bos, eos=eos)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hf-json", required=True, help="the snapshot's tokenizer.json")
    ap.add_argument("--template", required=True, help="the snapshot's chat_template.jinja")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = convert_files(a.hf_json, a.template, a.out)
    print(f"tokenizer: vocab {cfg['vocab_size']}, merges {cfg['n_merges']}, pre {cfg['pre']}, specials {cfg['special_ids']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
