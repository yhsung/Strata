"""serve/qwen4mlx_dialect.py - the Qwen4-35B-A3B text path's template contract.

The model's own chat template (the HF snapshot's chat_template.jinja, copied
verbatim into the pack) documents three things this module enforces on the
serve side:

* reasoning levels: `reasoning_effort` is exactly xhigh | high | low | off.
  `enable_thinking=true` with off, and `=false` with xhigh/high/low, are
  template errors, so they are rejected here before the render (a 400, not a
  500).  `enable_thinking=false` with no effort means off.  There is no
  "medium" and no "max": those are other families' words and the template
  raises on them.
* the assistant's reasoning arrives wrapped in `<think>...</think>` and tool
  calls in `<tool_call>\\n<function=NAME>...`: the Qwen spelling serve's
  OutputParser already reads, so the output needs no translation (feed() is
  the identity) and a forced call needs no respelling (force_text is too).
* the flat-string limitation the template header owns up to: message text is
  encoded with allow_special=false, so a literal `<|im_end|>` in user text
  is ordinary text to the true encoder but a control token to a flat
  render + parse_special encode.  encode/decode/token_bytes/specials are
  tools/strata_tokenizer.Tokenizer's own (see load_pack_tokenizer); this
  module only names the constants the serve wiring needs.

Selected by the config's arch ("qwen4_moe"), never by the Qwen fallback:
serve/server.py's render_prompt and start-up branches check the arch
directly, and frontend.use_family("qwen4mlx") installs EFFORT below for
request-level effort words.
"""
from __future__ import annotations

from pathlib import Path

#: the session's first token id (the snapshot's <|endoftext|>, reused as BOS)
BOS = 248044
#: the ids that end a reply: <|im_end|> and <|endoftext|>, each one pack token
EOS_IDS = (248046, 248044)
#: the checkpoint's embedding rows (the snapshot names 248077; the pack pads
#: the 243 unused rows with <|unused_N|> NORMAL tokens so decode never raises)
VOCAB_SIZE = 248320
#: ids the snapshot's tokenizer.json names
NAMED_VOCAB_SIZE = 248077

#: request-level reasoning words -> the template's (None: thinking off).
#: "medium" and "max" are deliberately absent: the template rejects them.
EFFORT = {
    "none": None, "off": None, "disabled": None, "false": None,
    "low": "low", "high": "high", "xhigh": "xhigh",
}

#: what the template assumes when the request names no level.
DEFAULT_EFFORT = "high"


def normalize_effort(value) -> str:
    """A client/config effort word -> the template's xhigh | high | low | off.

    None/"" is the template default (high).  ValueError names anything else,
    so "medium" (another family) fails here instead of inside the render.
    """
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return DEFAULT_EFFORT
    if isinstance(value, bool):
        raise ValueError(f"unknown reasoning effort {value!r}: use xhigh, high, low or off")
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use xhigh, high, low or off")
    return EFFORT[key] or "off"


def template_kwargs(kwargs: dict) -> dict:
    """The kwargs the Qwen4 template reads, from the ones the frontends build.

    They say `enable_thinking: false` or `reasoning_effort: <level>`; the
    template's conflict rules (enable_thinking=true with off, =false with a
    level) raise here as ValueError.  enable_thinking=false with no level
    means off.  Everything else passes through untouched.
    """
    out = dict(kwargs or {})
    thinking = out.get("enable_thinking", None)
    if thinking is not None and not isinstance(thinking, bool):
        raise ValueError(f"enable_thinking must be true or false, not {thinking!r}")
    effort = out.get("reasoning_effort", None)
    if effort is not None and not isinstance(effort, str):
        raise ValueError(f"reasoning_effort must be xhigh, high, low or off, not {effort!r}")
    word = normalize_effort(effort) if effort is not None else None
    if thinking is True and word == "off":
        raise ValueError("conflicting thinking settings: enable_thinking=true with reasoning_effort=off")
    if thinking is False and word in ("xhigh", "high", "low"):
        raise ValueError(f"conflicting thinking settings: enable_thinking=false with reasoning_effort={effort!r}")
    if thinking is False:
        word = "off"
    if word is not None:
        out["reasoning_effort"] = word
    return out


def force_text(force):
    """A forced call's opener: the Qwen spelling is already the model's own."""
    return force


def load_pack_tokenizer(pack_dir):
    """tools/strata_tokenizer.Tokenizer over the pack directory this family reads."""
    import sys
    tools = Path(__file__).resolve().parents[1] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    import json
    import strata_tokenizer as ST
    d = Path(pack_dir)
    raw_vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    tokens: list[str | None] = [None] * len(raw_vocab)
    for text, i in raw_vocab.items():
        tokens[i] = text
    if any(t is None for t in tokens):
        raise ValueError(f"{d} vocab.json leaves ids without a token")
    merges = (d / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((d / "token_type.json").read_text(encoding="utf-8"))
    try:
        cfg = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    except OSError:
        cfg = {}
    tok = ST.Tokenizer([str(t) for t in tokens], merges, types,
                        cfg.get("pre") or "qwen35", cfg.get("special_ids") or None)
    # HF reserves ids 248077..248319 in the checkpoint-vocab hole.  Its
    # decode returns b"" for every one (a config-row padding range, not a
    # fake `<|unused_N|>` token).  Keep the sentinel names only as pack
    # layout strings, but make token_bytes/decode return empty at runtime.
    original_token_bytes = tok.token_bytes
    def qwen4_token_bytes(i: int) -> bytes:
        if 248077 <= i <= 248319:
            return b""
        return original_token_bytes(i)
    tok.token_bytes = qwen4_token_bytes
    return tok
