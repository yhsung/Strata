#!/usr/bin/env python3
"""Dump final logits and fixed stages from the pinned Qwen4 MLX reference."""

import argparse
import hashlib
from pathlib import Path


def dump_logits(model_dir, ids, out, stage_dir=None, incremental=False):
    import mlx.core as mx
    import numpy as np
    from mlx_qwen4_moe import patch_qwen4_moe
    patch_qwen4_moe()
    from mlx_lm import load
    from mlx_lm.models import qwen4_exp

    model, _ = load(str(model_dir))
    mx_ids = mx.array([list(ids)], dtype=mx.int32)
    text_model = model.model
    cache = [None] * len(text_model.layers)
    h = text_model.embed_tokens(mx_ids)
    stage_dir = Path(stage_dir) if stage_dir else None

    def dump_stage(name, value):
        if stage_dir:
            mx.eval(value)
            if name.startswith("ple_") or name.startswith("attn_"):
                final = np.asarray(value.astype(mx.float32).reshape(-1), dtype=np.dtype("<f4"))
            else:
                final = np.asarray(value.astype(mx.float32)[0, -1], dtype=np.dtype("<f4"))
            final.tofile(stage_dir / f"{name}.oracle.f32")

    if stage_dir:
        stage_dir.mkdir(parents=True, exist_ok=True)
    h = mx.tile(h, (1, 1, text_model.hc))
    dump_stage("embedding", h)
    attn_cache = cache[text_model.first_attention]
    mask = qwen4_exp.create_attention_mask(h, cache=attn_cache[0] if attn_cache is not None else None)
    conv_mask = qwen4_exp.create_ssm_mask(h, cache=cache[text_model.first_linear])

    if stage_dir:
        import math
        original_ple_call = qwen4_exp.PLELayer.__call__
        def ple_stage_call(self, hidden, ids, cache=None, *, mask=None):
            if mask is not None:
                ids = mx.where(mask, ids, self.ple_embedding.eos_token_id)
            emb = self.ple_embedding(ids, cache)
            key = self.norm_key(self.key_proj(emb))
            key = key.reshape(*key.shape[:-1], self.hc, self.d)
            value = self.value_proj(emb)
            query = self.norm_query(hidden)
            query = query.reshape(*query.shape[:-1], self.hc, self.d)
            gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.d)
            gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
            gated = mx.sigmoid(gate) * value[..., None, :]
            gated = gated.reshape(*gated.shape[:-2], -1)
            normed = self.norm_conv(gated)
            conv = self._short_conv(normed, cache)
            dump_stage("ple_emb", emb.reshape(-1, emb.shape[-1]))
            dump_stage("ple_key", key.reshape(-1, key.shape[-2] * key.shape[-1]))
            dump_stage("ple_value", value)
            dump_stage("ple_query", query.reshape(-1, query.shape[-2] * query.shape[-1]))
            dump_stage("ple_gated", gated)
            dump_stage("ple_normed", normed)
            dump_stage("ple_conv", conv)
            return gated + conv
        qwen4_exp.PLELayer.__call__ = ple_stage_call
    if stage_dir:
        def decoder_stage_call(self, h, *, mask, conv_mask, cache, ids):
            if self.ple is not None:
                h = h + self.ple(h, ids, cache, mask=conv_mask)
            x, inject = self.attn_hyper_connection(h)
            if self.layer_type == "linear_attention":
                x = self.linear_attn(x, conv_mask, cache)
                h0 = qwen4_exp._inject(h, x, inject)
                if self is text_model.layers[2]:
                    dump_stage("gdn_branch", h0)
                h = h0
            else:
                x = self.self_attn(x, mask, cache)
                h0 = qwen4_exp._inject(h, x, inject)
                if self is text_model.layers[3]:
                    dump_stage("attention_branch", h0)
                h = h0
            x, inject = self.mlp_hyper_connection(h)
            h = qwen4_exp._inject(h, self.mlp(x), inject)
            if self is text_model.layers[2]:
                dump_stage("gdn_moe", h)
            if self is text_model.layers[3]:
                dump_stage("attention_moe", h)
            return h
        qwen4_exp.DecoderLayer.__call__ = decoder_stage_call
    if stage_dir:
        # Stage hooks replicate internals for diagnosis. The manual attention
        # below is exact only at S=1 (single-token prefill or incremental
        # decode steps): the out tensor is laid out (B,H,S,D) so head indexing
        # is valid, and with one query position no causal mask is needed.
        # Multi-token prefill with stages is not supported (S>1 would need the
        # reference mask); use --incremental for multi-token stage dumps.
        def attn_stage_call(self, x, mask=None, cache=None):
            B,S,_=x.shape
            kv_cache,idx_cache=(cache[0],cache[1]) if cache is not None else (None,None)
            offset=kv_cache.offset if kv_cache is not None else 0
            q,gate=mx.split(self.q_proj(x).reshape(B,S,self.n_heads,-1),2,axis=-1)
            gate=gate.reshape(B,S,-1)
            q=self.q_norm(q).transpose(0,2,1,3)
            k=self.k_norm(self.k_proj(x).reshape(B,S,self.n_kv_heads,-1)).transpose(0,2,1,3)
            v=self.v_proj(x).reshape(B,S,self.n_kv_heads,-1).transpose(0,2,1,3)
            q,k=self.rope(q,offset=offset),self.rope(k,offset=offset)
            dump_stage("attn_q",q.reshape(-1,16*256))
            dump_stage("attn_k",k.reshape(-1,2*256))
            dump_stage("attn_v",v.reshape(-1,2*256))
            if kv_cache is not None:
                k,v=kv_cache.update_and_fetch(k,v)
            out=mx.zeros((B,self.n_heads,S,self.head_dim),dtype=q.dtype)
            for hh in range(self.n_heads):
                scores=(q[:,hh,:,None,:]*k[:,hh//8,None,:,:]).sum(axis=-1)/mx.sqrt(mx.array(self.head_dim,dtype=mx.float32))
                weights=mx.softmax(scores,axis=-1)
                out[:,hh,:,:]=(weights[...,None]*v[:,hh//8,None,:,:]).sum(axis=-2)
            out=out.transpose(0,2,1,3).reshape(B,S,-1)
            gated=out*mx.sigmoid(gate)
            dump_stage("attn_out",gated.reshape(-1,4096))
            result=self.o_proj(gated)
            dump_stage("attn_o",result)
            return result
        qwen4_exp.Attention.__call__=attn_stage_call
    # One-shot prefill reference path (Task 1 artifacts). Skipped in
    # incremental mode, where the per-step hooked loop below produces both
    # logits and stage dumps.
    if not incremental:
        for layer_index, (layer, c) in enumerate(zip(text_model.layers, cache, strict=True)):
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=mx_ids)
            name = "ple" if layer_index == 1 else "gdn" if layer_index == 2 else "attention_moe" if layer_index == 3 else None
            if name:
                dump_stage(name, h)

        h = text_model.hyper_connection_mixer(h)
        dump_stage("final_mixer", h)
    # Incremental (decode-style) ground truth: one token per forward with a
    # persistent cache. The native engine is decode-style (forward_chunk with
    # KV/GDN/PLE state carried across tokens), so multi-token parity must be
    # measured against this mode, not one-shot prefill: the pinned reference
    # itself differs between prefill and decode (fused prefill kernels vs
    # step kernels). Prefill remains available for Task 1 one-shot artifacts.
    if incremental:
        inc_cache = model.make_cache()
        logits = None
        for tok in ids:
            logits = model(mx.array([[tok]], dtype=mx.int32), cache=inc_cache)
    else:
        logits = model(mx_ids)
    if isinstance(logits, tuple):
        logits = logits[0]
    if hasattr(logits, "logits"):
        logits = logits.logits
    mx.eval(logits)
    final = np.asarray(logits[0, -1].astype(mx.float32), dtype=np.dtype("<f4"))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = final.tobytes(order="C")
    out.write_bytes(payload)
    if stage_dir:
        final.tofile(stage_dir / "lm_head.oracle.f32")
    print(hashlib.md5(payload).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dump-stages-dir", type=Path)
    parser.add_argument("--incremental", action="store_true",
                        help="decode-style ground truth: one token per forward with a persistent cache (matches the native engine); default is one-shot prefill (Task 1 historical artifacts)")
    args = parser.parse_args(argv)
    ids = [int(x) for x in args.ids.split(",")]
    if not ids:
        parser.error("--ids must contain at least one token ID")
    dump_logits(args.model, ids, args.out, args.dump_stages_dir, args.incremental)


if __name__ == "__main__":
    main()
