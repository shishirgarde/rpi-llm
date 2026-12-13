"""
reference.py - numpy references for the Qwen3 forward pass.

Q8Model reads an .asmbin file the way rpi-llm does (export_weights.py layout:
Q8_0 weights, or Q4_0 / Q4_K ones) and runs the same arithmetic: activations
quantized to Q8_0 per matvec with the exact rounding of quantize_q8, integer dot products per block, f32 everywhere
else, f32 KV cache. Differences against rpi-llm then come only from the order
of float additions and from exp/sqrt approximations: a few ulp per step.

FloatModel reads the Hugging Face checkpoint (safetensors) and runs the same
network with unquantized f32 weights and activations. It does not share any
code path with the .asmbin reader, so it checks the layout interpretation.
"""

import json
import math
import os
import struct

import numpy as np

HDR = "<4sIIIIIIIIIffIIIIQQQQQQ"
FLAG_FP16_SCALES = 4
FLAG_Q4_LAYERS = 8
FLAG_Q4_EMBED = 16
FLAG_Q4K = 32


def align64(n):
    return (n + 63) & ~63


def rmsnorm(x, w, eps):
    """RMSNorm over the last axis with rmsnorm's (src/math.s) exact f32
    arithmetic: four 4-lane fused multiply-add accumulators over blocks of
    16, the n % 16 tail into the first, then the same pairwise reduction.
    (FMA is modelled in f64: x*x is exact there, and the sum is rounded to
    f32 once, as fmla does, except in rare double-rounding cases.)"""
    f32, f64 = np.float32, np.float64
    x = x.astype(f32)
    n = x.shape[-1]
    lead = x.shape[:-1]
    acc = np.zeros(lead + (4, 4), f32)                  # [accumulator][lane]
    full = n // 16 * 16
    blocks = x[..., :full].reshape(lead + (-1, 4, 4)).astype(f64)
    for g in range(blocks.shape[-3]):
        acc = (acc.astype(f64) + blocks[..., g, :, :] ** 2).astype(f32)
    tail = x[..., full:].reshape(lead + (-1, 4)).astype(f64)
    for t in range(tail.shape[-2]):
        acc[..., 0, :] = (acc[..., 0, :].astype(f64) + tail[..., t, :] ** 2).astype(f32)
    v = (acc[..., 0, :] + acc[..., 1, :]) + (acc[..., 2, :] + acc[..., 3, :])
    s = (v[..., 0] + v[..., 1]) + (v[..., 2] + v[..., 3])
    rms = np.sqrt(s / f32(n) + f32(eps)).astype(f32)
    inv = (f32(1.0) / rms).astype(f32)[..., None]
    return ((x * inv).astype(f32) * w).astype(f32)


def silu_mul(g, u):
    g64 = g.astype(np.float64)
    return (g64 / (1.0 + np.exp(-g64)) * u).astype(np.float32)


def softmax(s):
    s = s.astype(np.float64)
    e = np.exp(s - np.max(s))
    return (e / e.sum()).astype(np.float32)


def rope_tables(head_dim, theta, pos):
    half = head_dim // 2
    inv = np.exp(-math.log(theta) * (2.0 * np.arange(half, dtype=np.float64)) / head_dim)
    ang = pos * inv
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def rope(v, cos, sin):
    half = v.shape[-1] // 2
    a, b = v[..., :half], v[..., half:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1).astype(np.float32)


def quantize_q8(x):
    """Bit-exact model of quantize_q8 (and upstream's quantize_x_q8_0).
    Also returns how close the closest value came to a rounding boundary
    (x.5), in quantization steps: below ~1e-4, a last-bit difference in x can
    round it the other way."""
    b = x.astype(np.float32).reshape(-1, 32)
    amax = np.max(np.abs(b), axis=1)
    scale = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
    safe = np.where(amax > 0, amax, np.float32(1)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / safe, np.float32(0)).astype(np.float32)
    y = (b * inv[:, None]).astype(np.float32)
    q = np.clip(np.rint(y), -127, 127).astype(np.int8)
    # Exact x.5 values are not counted: they come from exactly representable
    # products (int8 embedding x bf16 norm weight), which rpi-llm computes
    # bit-identically (rmsnorm above), so both round them to even.
    d = np.abs(np.abs(y - np.floor(y)) - 0.5)
    d = d[d > 0]
    tie = float(np.min(d)) if d.size else float("inf")
    return q, scale, tie


class Transformer:
    """The Qwen3 network; subclasses supply weights and the matvec.

    self.tie: the closest any activation quantization has come to a rounding
    boundary since the last reset (Q8Model only; inf for FloatModel). Once it
    is tiny, an implementation that adds floats in another order may round
    that value the other way, and from then on its results legitimately
    differ from this reference by quantization noise (through the KV cache,
    for all later positions)."""

    tie = float("inf")

    def forward_all(self, ids):
        """(logits f32 [n, vocab] of every position, tie after each position)"""
        n = len(ids)
        kc = np.zeros((self.n_layers, n, self.n_kv, self.hd), np.float32)
        vc = np.zeros_like(kc)
        self.tie = float("inf")
        out, ties = [], []
        for p, t in enumerate(ids):
            out.append(self.forward(t, p, kc, vc))
            ties.append(self.tie)
        return np.stack(out), ties

    def forward(self, token, pos, kc, vc):
        hd, nh, nkv = self.hd, self.n_heads, self.n_kv
        x = self.embed(token)
        cos, sin = rope_tables(hd, self.theta, pos)
        scale = np.float32(1.0 / math.sqrt(hd))
        for l in range(self.n_layers):
            L = self.layer(l)
            h = rmsnorm(x, L["in_norm"], self.eps)
            q = self.mv(L["q"], h).reshape(nh, hd)
            k = self.mv(L["k"], h).reshape(nkv, hd)
            v = self.mv(L["v"], h).reshape(nkv, hd)
            q = rope(rmsnorm(q, L["q_norm"], self.eps), cos, sin)
            k = rope(rmsnorm(k, L["k_norm"], self.eps), cos, sin)
            kc[l, pos], vc[l, pos] = k, v
            att = np.zeros((nh, hd), np.float32)
            for i in range(nh):
                g = i // (nh // nkv)
                s = (kc[l, :pos + 1, g].astype(np.float64) @ q[i]).astype(np.float32) * scale
                att[i] = softmax(s) @ vc[l, :pos + 1, g]
            x = (x + self.mv(L["o"], att.reshape(-1))).astype(np.float32)
            h = rmsnorm(x, L["post_norm"], self.eps)
            a = silu_mul(self.mv(L["gate"], h), self.mv(L["up"], h))
            x = (x + self.mv(L["down"], a)).astype(np.float32)
        x = rmsnorm(x, self.final_norm, self.eps)
        return self.mv(self.lm_head, x)

    def greedy(self, ids, n_new, stop=()):
        """Greedy continuation: (new ids, logits of each step, tie before each step)."""
        total = len(ids) + n_new
        kc = np.zeros((self.n_layers, total, self.n_kv, self.hd), np.float32)
        vc = np.zeros_like(kc)
        self.tie = float("inf")
        for p, t in enumerate(ids):
            lg = self.forward(t, p, kc, vc)
        out, steps, ties = [], [], []
        pos = len(ids)
        for _ in range(n_new):
            steps.append(lg)
            ties.append(self.tie)
            t = int(np.argmax(lg))
            if t in stop:
                break
            out.append(t)
            if len(out) == n_new:
                break
            lg = self.forward(t, pos, kc, vc)
            pos += 1
        return out, steps, ties


class Q8Model(Transformer):
    """An .asmbin model: Q8_0 (v1/v2) or with Q4_0 / Q4_K tensors (v4).
    Each matrix is a tuple (kind, ...): ("q8", q int8, s), ("q4_0", c - 8 int8, d)
    or ("q4k", q uint8, d*sc per block, dmin*mn per block)."""

    def __init__(self, path):
        self.buf = open(path, "rb").read()
        self._spans = {}  # id(matrix tuple) -> (offset, bytes), for raw_of
        h = struct.unpack_from(HDR, self.buf, 0)
        (_, self.version, self.dim, self.hidden, self.n_layers, self.n_heads, self.n_kv, self.hd,
         self.vocab, self.max_seq, self.eps, self.theta, self.eos1, self.eos2, _, self.flags,
         self.off_tok, off_emb, off_layers, stride, off_norm, _) = h
        off_lm, mask = struct.unpack_from("<QI", self.buf, 112)
        self.eps = float(np.float32(self.eps))
        self.fp16 = bool(self.flags & FLAG_FP16_SCALES)
        if self.flags & FLAG_Q4_LAYERS:
            self.q4_mask = (mask & 0x7F) or 0x7F
        else:
            self.q4_mask = 0
        q4kind = "q4k" if self.flags & FLAG_Q4K else "q4_0"
        emb_kind = "q4_0" if self.flags & FLAG_Q4_EMBED else "q8"
        self.emb = self._mat(off_emb, self.vocab, self.dim, emb_kind)
        self.lm_head = self._mat(off_lm, self.vocab, self.dim, "q8") if off_lm else self.emb
        self.final_norm = self._f32(off_norm, self.dim)
        qd, kvd = self.n_heads * self.hd, self.n_kv * self.hd
        self.layers = []
        for l in range(self.n_layers):
            p = off_layers + l * stride
            L = {}
            for name, n in (("in_norm", self.dim), ("q_norm", self.hd), ("k_norm", self.hd), ("post_norm", self.dim)):
                L[name] = self._f32(p, n)
                p += 4 * n
            for bit, (name, rows, k) in enumerate((("q", qd, self.dim), ("k", kvd, self.dim), ("v", kvd, self.dim),
                                                   ("o", self.dim, qd), ("gate", self.hidden, self.dim),
                                                   ("up", self.hidden, self.dim), ("down", self.dim, self.hidden))):
                kind = q4kind if self.q4_mask >> bit & 1 else "q8"
                p = align64(p)
                L[name] = self._mat(p, rows, k, kind)
                p += rows * self._stride(k, kind)
            self.layers.append(L)

    def _stride(self, k, kind):
        if kind != "q8":
            return k // 2 + k // 16
        return k + (k // 32) * (2 if self.fp16 else 4)

    def _f32(self, off, n):
        return np.frombuffer(self.buf, "<f4", n, off)

    def _mat(self, off, rows, k, kind):
        m = self._decode(off, rows, k, kind)
        self._spans[id(m)] = (off, rows * self._stride(k, kind))
        return m

    def raw_of(self, m):
        """The file bytes a matrix tuple was decoded from."""
        off, n = self._spans[id(m)]
        return self.buf[off:off + n]

    def _decode(self, off, rows, k, kind):
        raw = np.frombuffer(self.buf, np.uint8, rows * self._stride(k, kind), off).reshape(rows, -1)
        if kind == "q8":
            q = raw[:, :k].view(np.int8)
            s = np.ascontiguousarray(raw[:, k:]).view("<f2" if self.fp16 else "<f4").astype(np.float32)
            return ("q8", q, s)
        packed = raw[:, :k // 2].reshape(rows, k // 64, 1, 32)
        codes = np.concatenate([packed & 15, packed >> 4], axis=2).reshape(rows, k)
        tail = np.ascontiguousarray(raw[:, k // 2:])
        if kind == "q4_0":
            d = tail.view("<f2").astype(np.float32)
            return ("q4_0", (codes.astype(np.int16) - 8).astype(np.int8), d)
        h = tail.reshape(rows, k // 256, 16)
        d = np.ascontiguousarray(h[:, :, 0:2]).view("<f2").astype(np.float32)        # [rows, nsb, 1]
        dm = np.ascontiguousarray(h[:, :, 2:4]).view("<f2").astype(np.float32)
        b = h[:, :, 4:12].astype(np.uint32)
        hb = np.ascontiguousarray(h[:, :, 12:16]).view("<u4").astype(np.uint32)
        sh = np.arange(8, dtype=np.uint32) * 2
        sc = (b & 15) | (((hb >> sh) & 3) << 4)
        mn = (b >> 4) | (((hb >> (sh + 16)) & 3) << 4)
        s_eff = (d * sc.astype(np.float32)).astype(np.float32).reshape(rows, -1)
        m_eff = (dm * mn.astype(np.float32)).astype(np.float32).reshape(rows, -1)
        return ("q4k", codes, s_eff, m_eff)

    def layer(self, l):
        return self.layers[l]

    def embed(self, t):
        _, q, s = self.emb[:3]  # Q8_0 or Q4_0: code * block scale
        return (q[t].reshape(-1, 32).astype(np.float32) * s[t][:, None]).reshape(-1)

    def mv(self, w, x):
        kind, wq = w[0], w[1]
        xq, xs, tie = quantize_q8(x)
        self.tie = min(self.tie, tie)
        rows, k = wq.shape
        out = np.empty(rows, np.float32)
        xq32 = xq.astype(np.int32)
        if kind == "q4k":
            xsum = (xq32.reshape(-1, 32).sum(axis=1).astype(np.float32) * xs).astype(np.float32)
        for r0 in range(0, rows, 8192):  # bounded memory for the vocab-sized LM head
            r1 = r0 + 8192
            blk = wq[r0:r1].reshape(-1, k // 32, 32).astype(np.int32)
            dots = np.einsum("rbi,bi->rb", blk, xq32).astype(np.float64)
            if kind == "q8":
                out[r0:r1] = (dots * (w[2][r0:r1].astype(np.float64) * xs)).sum(axis=1)
            elif kind == "q4_0":
                # the kernel multiplies the two scales in f32
                out[r0:r1] = (dots * (w[2][r0:r1] * xs).astype(np.float32)).sum(axis=1)
            else:
                f = (dots * (w[2][r0:r1] * xs).astype(np.float32)).sum(axis=1)
                g = (w[3][r0:r1].astype(np.float64) * xsum).sum(axis=1)
                out[r0:r1] = f - g
        return out

    def piece(self, t):
        b2t, offs, data, _ = struct.unpack_from("<QQQQ", self.buf, self.off_tok)
        a, b = struct.unpack_from("<II", self.buf, self.off_tok + offs + 4 * t)
        return self.buf[self.off_tok + data + a:self.off_tok + data + b]

    def find(self, piece):
        """Lowest token id whose bytes are `piece` (like tok_find), or None."""
        _, offs, data, _ = struct.unpack_from("<QQQQ", self.buf, self.off_tok)
        o = np.frombuffer(self.buf, "<u4", self.vocab + 1, self.off_tok + offs).astype(np.int64)
        base = self.off_tok + data
        for t in np.nonzero(o[1:] - o[:-1] == len(piece))[0]:
            if self.buf[base + o[t]:base + o[t + 1]] == piece:
                return int(t)
        return None


def read_safetensors(path):
    """All tensors of one .safetensors file as f32 numpy arrays (BF16, F16, F32)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, m in meta.items():
        if name == "__metadata__":
            continue
        a, b = m["data_offsets"]
        raw = data[a:b]
        if m["dtype"] == "BF16":
            arr = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        elif m["dtype"] == "F16":
            arr = np.frombuffer(raw, "<f2").astype(np.float32)
        else:
            arr = np.frombuffer(raw, "<f4").astype(np.float32)
        out[name] = arr.reshape(m["shape"])
    return out


class FloatModel(Transformer):
    def __init__(self, model_dir):
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        w = {}
        for fn in sorted(os.listdir(model_dir)):
            if fn.endswith(".safetensors"):
                w.update(read_safetensors(os.path.join(model_dir, fn)))
        self.w = w
        self.dim, self.hidden = cfg["hidden_size"], cfg["intermediate_size"]
        self.n_layers, self.n_heads = cfg["num_hidden_layers"], cfg["num_attention_heads"]
        self.n_kv, self.hd = cfg["num_key_value_heads"], cfg["head_dim"]
        self.eps = float(np.float32(cfg["rms_norm_eps"]))
        self.theta = float(np.float32(cfg["rope_theta"]))
        self.vocab = cfg["vocab_size"]
        self.emb_w = w["model.embed_tokens.weight"]
        self.lm_head = self.emb_w if cfg.get("tie_word_embeddings", True) else w["lm_head.weight"]
        self.final_norm = w["model.norm.weight"]

    def layer(self, l):
        p = f"model.layers.{l}."
        g = lambda n: self.w[p + n]
        return dict(in_norm=g("input_layernorm.weight"), post_norm=g("post_attention_layernorm.weight"),
                    q_norm=g("self_attn.q_norm.weight"), k_norm=g("self_attn.k_norm.weight"),
                    q=g("self_attn.q_proj.weight"), k=g("self_attn.k_proj.weight"),
                    v=g("self_attn.v_proj.weight"), o=g("self_attn.o_proj.weight"),
                    gate=g("mlp.gate_proj.weight"), up=g("mlp.up_proj.weight"), down=g("mlp.down_proj.weight"))

    def embed(self, t):
        return self.emb_w[t].astype(np.float32)

    def mv(self, w, x):
        return (w.astype(np.float32) @ x.astype(np.float32)).astype(np.float32)
