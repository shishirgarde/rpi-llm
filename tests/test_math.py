#!/usr/bin/env python3
"""
test_math.py - compare the NEON math kernels (src/math.s, run through the
build/test-math harness) with float64 references from Python/numpy.

Record format and ops: see tests/test_math.s.
Targets follow upstream llm.asm's scripts/test_math.py where it has one.

Usage: test_math.py --bin build/test-math [--runner qemu-aarch64]
"""

import argparse
import math
import shlex
import struct
import subprocess
import sys

import numpy as np

(OP_EXP, OP_SINCOS, OP_FREQ, OP_CS, OP_APPLY, OP_RMS, OP_SOFTMAX, OP_SILU, OP_VADD,
 OP_QUANT, OP_MATVEC, OP_DEQUANT, OP_POOL, OP_MATVEC_Q4, OP_DEQUANT_Q4, OP_XSUM,
 OP_SAMPLE, OP_RNG, OP_JSTRING, OP_JESCAPE, OP_JNUMBER, OP_JSKIP) = range(1, 23)
EXP_LO = -87.33654
EXP_HI = 88.3762626647949

f16 = np.float16
f32 = np.float32
f64 = np.float64


class Batch:
    """Builds the stdin payload and remembers how to slice the output."""

    def __init__(self):
        self.parts = []
        self.outputs = []  # (name, dtype, count)

    def add(self, op, n, inputs, outs, param=0.0, aux=0):
        self.parts.append(struct.pack("<IIfI", op, n, param, aux))
        for arr in inputs:
            # bytes go in as they are (numpy would make b"" one NUL byte)
            self.parts.append(arr if isinstance(arr, bytes) else np.ascontiguousarray(arr).tobytes())
        self.outputs.extend(outs)

    def run(self, cmd):
        payload = b"".join(self.parts)
        r = subprocess.run(cmd, input=payload, capture_output=True)
        if r.returncode != 0:
            sys.exit(f"harness failed (exit {r.returncode}): {r.stderr.decode(errors='replace')}")
        raw, off, res = r.stdout, 0, {}
        for name, dt, count, *keep in self.outputs:
            dt = np.dtype(dt)
            arr = np.frombuffer(raw, dtype=dt, count=count, offset=off)
            res[name] = arr.copy() if keep else arr.astype(f64)
            off += dt.itemsize * count
        if off != len(raw):
            sys.exit(f"harness wrote {len(raw)} bytes, expected {off}")
        return res


failures = 0


def report(name, err, target, note=""):
    global failures
    ok = bool(err < target)  # also False for NaN
    if not ok:
        failures += 1
    print(f"{'PASS' if ok else 'FAIL'} {name:<34} {err:.3e}  (target < {target:g}){note}")


def ref_exp(x):
    return np.array([0.0 if v < EXP_LO else math.exp(min(float(v), EXP_HI)) for v in x])


def ref_silu(g, u):
    out = []
    for gv, uv in zip(g.astype(f64), u.astype(f64)):
        s = 1.0 / (1.0 + math.exp(-gv)) if gv >= 0 else math.exp(gv) / (1.0 + math.exp(gv))
        out.append(gv * s * uv)
    return np.array(out)


def ref_softmax(x):
    x = x.astype(f64)
    e = np.exp(x - np.max(x))
    return e / e.sum()


def ref_quant_q8(x):
    """Upstream quantize_x_q8_0, in float32 exactly as the kernel does it."""
    xb = x.astype(f32).reshape(-1, 32)
    amax = np.max(np.abs(xb), axis=1).astype(f32)
    scale = (amax * f32(1.0 / 127.0)).astype(f32)
    with np.errstate(divide="ignore"):
        inv = np.where(amax > 0, f32(127.0) / amax, f32(0.0)).astype(f32)
    q = np.clip(np.rint((xb * inv[:, None]).astype(f32)), -127, 127).astype(np.int8)
    return q.ravel(), scale


def make_q8_rows(rng, rows, k, fp16, extreme=False):
    """Random weight rows in the .asmbin per-row split Q8_0 layout."""
    nb = k // 32
    if extreme:
        q = np.full((rows, k), 127, dtype=np.int8)
        q[1::2] = -127
    else:
        q = rng.integers(-127, 128, size=(rows, k), dtype=np.int8)
    sc = rng.uniform(1e-3, 2e-2, size=(rows, nb)).astype(f16 if fp16 else f32)
    data = b"".join(q[r].tobytes() + sc[r].astype("<f2" if fp16 else "<f4").tobytes() for r in range(rows))
    return q, sc.astype(f32), data


def ref_matvec_q8(q, wscale, x):
    """Exact (float64) result of the kernel's arithmetic, and the size of what it adds up.

    The kernel keeps 4 int32 lanes per block (lane l holds products i with
    (i % 8) // 2 == l), scales each lane in f32 and sums the lanes at the end,
    so rounding error is relative to the lane terms, which can partly cancel.
    """
    xq, xs = ref_quant_q8(x)
    rows, k = q.shape
    prod = q.astype(np.int64).reshape(rows, -1, 32) * xq.astype(np.int64).reshape(1, -1, 32)
    lane = (np.arange(32) % 8) // 2
    lanes = np.stack([prod[:, :, lane == l].sum(axis=2) for l in range(4)], axis=2)  # rows, blocks, 4
    scale = (wscale * xs[None, :]).astype(f32).astype(f64)  # the kernel multiplies the scales in f32
    terms = lanes.astype(f64) * scale[:, :, None]
    return terms.sum(axis=(1, 2)), np.abs(terms).sum(axis=(1, 2))


def pack_nibbles(codes):
    """[rows, K] codes in 0..15 -> [rows, K/2] bytes in the .asmbin Q4 order:
    byte j of 64-weight group g = code 64g+j | code 64g+32+j << 4."""
    rows, k = codes.shape
    c = codes.astype(np.uint8).reshape(rows, k // 64, 2, 32)
    return (c[:, :, 0, :] | (c[:, :, 1, :] << 4)).reshape(rows, k // 2)


def make_q4_rows(rng, kind, rows, k, extreme=False):
    """Random Q4_0 or Q4_K rows (export_weights.py layout), with the codes,
    scales and exactly dequantized weights the references need."""
    if extreme:
        codes = np.full((rows, k), 15, dtype=np.uint8)
        codes[1::2] = 0
    else:
        codes = rng.integers(0, 16, size=(rows, k), dtype=np.uint8)
    packed = pack_nibbles(codes)
    if kind == "q4_0":
        d = rng.uniform(1e-3, 2e-2, size=(rows, k // 32)).astype(f16)
        if extreme:
            d[:] = f16(65504.0 / 8 / 1024)  # large, but no f32 overflow in a row
        data = np.concatenate([packed, d.astype("<f2").view(np.uint8).reshape(rows, -1)], axis=1)
        dense = ((codes.astype(f32) - 8).reshape(rows, -1, 32) * d.astype(f32)[:, :, None]).reshape(rows, k)
        return {"data": data.tobytes(), "codes": codes, "d": d.astype(f32), "dense": dense}
    nsb = k // 256
    d = rng.uniform(1e-4, 1e-3, size=(rows, nsb)).astype(f16)
    dm = rng.uniform(1e-4, 1e-3, size=(rows, nsb)).astype(f16)
    sc = rng.integers(0, 64, size=(rows, nsb, 8)).astype(np.uint32)
    mn = rng.integers(0, 64, size=(rows, nsb, 8)).astype(np.uint32)
    if extreme:
        sc[:], mn[:] = 63, 63
        mn[:, :, 1::2] = 0
    hdr = np.zeros((rows, nsb, 16), dtype=np.uint8)
    hdr[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(rows, nsb, 2)
    hdr[:, :, 2:4] = dm.astype("<f2").view(np.uint8).reshape(rows, nsb, 2)
    hdr[:, :, 4:12] = ((sc & 15) | ((mn & 15) << 4)).astype(np.uint8)
    sh = np.arange(8, dtype=np.uint32) * 2
    hi = np.sum(((sc >> 4) & 3) << sh, axis=-1) + np.sum(((mn >> 4) & 3) << (sh + 16), axis=-1)
    hdr[:, :, 12:16] = hi.astype("<u4").view(np.uint8).reshape(rows, nsb, 4)
    data = np.concatenate([packed, hdr.reshape(rows, -1)], axis=1)
    df, dmf = d.astype(f32)[:, :, None], dm.astype(f32)[:, :, None]
    s_eff = (df * sc.astype(f32)).astype(f32).reshape(rows, -1)    # per 32-block
    m_eff = (dmf * mn.astype(f32)).astype(f32).reshape(rows, -1)
    dense = (codes.astype(f32).reshape(rows, -1, 32) * s_eff[:, :, None] - m_eff[:, :, None]).reshape(rows, k)
    return {"data": data.tobytes(), "codes": codes, "s_eff": s_eff, "m_eff": m_eff, "dense": dense}


def q4_lanes(codes_signed, xq):
    """Per block, the 4 int32 lanes of the NEON int dot (see ref_matvec_q8)."""
    rows = codes_signed.shape[0]
    prod = codes_signed.astype(np.int64).reshape(rows, -1, 32) * xq.astype(np.int64).reshape(1, -1, 32)
    lane = (np.arange(32) % 8) // 2
    return np.stack([prod[:, :, lane == l].sum(axis=2) for l in range(4)], axis=2)


def ref_matvec_q4_0(w, x):
    xq, xs = ref_quant_q8(x)
    lanes = q4_lanes(w["codes"].astype(np.int64) - 8, xq)
    scale = (w["d"] * xs[None, :]).astype(f32).astype(f64)
    terms = lanes.astype(f64) * scale[:, :, None]
    return terms.sum(axis=(1, 2)), np.abs(terms).sum(axis=(1, 2))


def ref_matvec_q4k(w, x):
    xq, xs = ref_quant_q8(x)
    xsum = (xq.astype(np.int32).reshape(-1, 32).sum(axis=1).astype(f32) * xs).astype(f32)
    lanes = q4_lanes(w["codes"], xq)
    s = (w["s_eff"] * xs[None, :]).astype(f32).astype(f64)
    f_terms = lanes.astype(f64) * s[:, :, None]
    g_terms = w["m_eff"].astype(f64) * xsum[None, :].astype(f64)
    want = f_terms.sum(axis=(1, 2)) - g_terms.sum(axis=1)
    return want, np.abs(f_terms).sum(axis=(1, 2)) + np.abs(g_terms).sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--runner", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(12345)
    b = Batch()

    # exp: edge values, the clamp/flush region, random values; n = 67 exercises the 3-element tail
    x_exp = np.concatenate([
        np.array([-120, -88, -87.4, -87.3, -87.0, -50, -10, -1, -0.5, 0, 0.5, 1, 2, 5, 10, 20, 50, 80, 88,
                  -1e-7, 1e-7, -0.3465, 0.3465], dtype=f32),
        rng.uniform(-20, 15, size=44).astype(f32),
    ])
    b.add(OP_EXP, len(x_exp), [x_exp], [("exp", "<f4", len(x_exp))])

    # sin/cos: RoPE-scale angles and quadrant boundaries
    x_sc = np.concatenate([
        np.array([-4096, -1000, -math.pi, -math.pi / 2, -1, -0.1, 0, 0.1, 1, math.pi / 4, math.pi / 2,
                  3 * math.pi / 4, math.pi, 10, 100, 1000, 4095, 12345.67], dtype=f32),
        rng.uniform(-500, 500, size=46).astype(f32),
    ])
    b.add(OP_SINCOS, len(x_sc), [x_sc], [("sin", "<f4", len(x_sc)), ("cos", "<f4", len(x_sc))])

    # RoPE: Qwen3 values (head_dim 128, theta 1e6) and a small case
    b.add(OP_FREQ, 128, [], [("freq128", "<f8", 64)], param=1e6)
    b.add(OP_FREQ, 8, [], [("freq8", "<f8", 4)], param=10000.0)
    positions = [0, 1, 7, 100, 2047, 4095, 40959]
    for p in positions:
        b.add(OP_CS, 128, [], [(f"cos{p}", "<f4", 64), (f"sin{p}", "<f4", 64)], param=1e6, aux=p)

    # rope_apply: Qwen3-0.6B q shape (16 heads x 128) and a tiny shape (2 x 8)
    rope_cases = []
    for nh, hd in [(16, 128), (8, 128), (2, 8)]:
        half = hd // 2
        ang = rng.uniform(-50, 50, size=half)
        c, s = np.cos(ang).astype(f32), np.sin(ang).astype(f32)
        v = rng.normal(0, 2, size=nh * hd).astype(f32)
        rope_cases.append((nh, hd, c, s, v))
        b.add(OP_APPLY, hd, [c, s, v], [(f"rope{nh}x{hd}", "<f4", nh * hd)], aux=nh)

    # rmsnorm: Qwen3 sizes (head_dim 128, dim 1024), n = 4 (tail only), n = 20 (16 + 4)
    rms_cases = []
    for n in [4, 20, 128, 1024]:
        x = rng.normal(0, 2, size=n).astype(f32)
        w = rng.normal(1, 0.3, size=n).astype(f32)
        rms_cases.append((n, x, w))
        b.add(OP_RMS, n, [x, w], [(f"rms{n}", "<f4", n)], param=1e-6)

    # softmax: attention lengths 1..1000 (tails of 0..3), and with masked (-inf) entries
    sm_cases = []
    for n in [1, 2, 3, 4, 5, 7, 17, 100, 1000]:
        x = rng.normal(0, 4, size=n).astype(f32)
        sm_cases.append((f"softmax{n}", x))
    x = rng.normal(0, 4, size=13).astype(f32)
    x[[2, 5, 11]] = -np.inf
    sm_cases.append(("softmax_masked", x))
    x = np.full(9, 30.0, dtype=f32)
    sm_cases.append(("softmax_equal", x))
    for name, x in sm_cases:
        b.add(OP_SOFTMAX, len(x), [x], [(name, "<f4", len(x))])

    # silu_mul: extreme gates plus Qwen3-0.6B hidden size 3072
    g_edge = np.array([-150, -90, -20, -5, -1, 0, 1, 5, 20, 90, 150, -1e-3, 1e-3, -50, 50, -100], dtype=f32)
    g = np.concatenate([g_edge, rng.normal(0, 5, size=3072 - 16).astype(f32)])
    u = rng.normal(0, 2, size=3072).astype(f32)
    b.add(OP_SILU, 3072, [g, u], [("silu", "<f4", 3072)])

    va = rng.normal(0, 3, size=1024).astype(f32)
    vb = rng.normal(0, 3, size=1024).astype(f32)
    b.add(OP_VADD, 1024, [va, vb], [("vadd", "<f4", 1024)])

    # Q8_0 activation quantization: random data, an all-zero block, exact .5 ties
    # (amax = 127 makes the multiplier exactly 1), a negative amax, a tiny block
    x_q = rng.normal(0, 3, size=1024).astype(f32)
    x_q[32:64] = 0.0
    x_q[64:96] = np.array([127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 126.5, -126.5] + [3.0] * 23, dtype=f32)
    x_q[96:128] = rng.normal(0, 1, size=32).astype(f32)
    x_q[96 + 7] = -40.0
    x_q[128:160] = rng.normal(0, 1e-30, size=32).astype(f32)
    b.add(OP_QUANT, 1024, [x_q], [("quant_q", "<i1", 1024), ("quant_s", "<f4", 32)])

    # matvec: Qwen3-0.6B shapes (K = 1024 for q/k/v/o/gate/up, 3072 for down),
    # K = 32 / 96 / 160 for the single-block tail, odd row counts, both scale types
    mv_cases = []
    for k, rows, fp16, extreme in [(32, 3, True, False), (64, 5, True, False), (96, 7, False, False),
                                   (160, 9, True, False), (1024, 64, True, False), (1024, 33, False, False),
                                   (3072, 16, True, False), (1024, 4, True, True)]:
        q, sc, data = make_q8_rows(rng, rows, k, fp16, extreme)
        x = (np.full(k, 2.0, dtype=f32) if extreme else rng.normal(0, 1.5, size=k).astype(f32))
        name = f"mv{k}x{rows}{'h' if fp16 else 'f'}{'x' if extreme else ''}"
        mv_cases.append((name, q, sc, x))
        b.add(OP_MATVEC, k, [x, np.frombuffer(data, dtype=np.uint8)], [(name, "<f4", rows)],
              aux=rows | (int(fp16) << 31))

    # dequantize one row (the embedding lookup), both scale types
    dq_cases = []
    for k, fp16 in [(1024, True), (96, False)]:
        q, sc, data = make_q8_rows(rng, 1, k, fp16)
        dq_cases.append((f"dq{k}{'h' if fp16 else 'f'}", q[0], sc[0]))
        b.add(OP_DEQUANT, k, [np.frombuffer(data, dtype=np.uint8)], [(dq_cases[-1][0], "<f4", k)], aux=int(fp16))

    # Q4_K min term: activation block sums (x_q has a zero block and exact ties)
    xsum_cases = [("xsum1024", x_q), ("xsum3072", rng.normal(0, 2, size=3072).astype(f32))]
    for name, x in xsum_cases:
        b.add(OP_XSUM, len(x), [x], [(name, "<f4", len(x) // 32)])

    # Q4_0 / Q4_K matvec: K = 1024 (q/k/v/o/gate/up) and 3072 (down) as in
    # Qwen3-0.6B, small K, odd row counts, and all-extreme codes / scales
    q4_cases = []
    for kind, k, rows, extreme in [("q4_0", 64, 3, False), ("q4_0", 192, 5, False), ("q4_0", 1024, 33, False),
                                   ("q4_0", 3072, 16, False), ("q4_0", 1024, 4, True),
                                   ("q4_k", 256, 3, False), ("q4_k", 768, 5, False), ("q4_k", 1024, 33, False),
                                   ("q4_k", 3072, 16, False), ("q4_k", 1024, 4, True)]:
        w = make_q4_rows(rng, kind, rows, k, extreme)
        x = (np.full(k, 2.0, dtype=f32) if extreme else rng.normal(0, 1.5, size=k).astype(f32))
        name = f"{kind}_{k}x{rows}{'x' if extreme else ''}"
        q4_cases.append((name, kind, w, x))
        b.add(OP_MATVEC_Q4, k, [x, np.frombuffer(w["data"], dtype=np.uint8)], [(name, "<f4", rows)],
              aux=rows | (int(kind == "q4_k") << 31))
    dq4_cases = []
    for k in (64, 1024):
        w = make_q4_rows(rng, "q4_0", 1, k)
        dq4_cases.append((f"dq4_{k}", w))
        b.add(OP_DEQUANT_Q4, k, [np.frombuffer(w["data"], dtype=np.uint8)], [(f"dq4_{k}", "<f4", k)])

    res = b.run(shlex.split(a.runner) + [a.bin])

    # --- checks ---
    ref = ref_exp(x_exp)
    report("exp max rel err", np.max(np.abs(res["exp"] - ref) / np.maximum(ref, 1e-30)), 1e-6)
    report("exp(x < lo) is exactly 0", float(np.max(np.abs(res["exp"][x_exp < EXP_LO]))), 1e-45)

    report("sin max abs err", np.max(np.abs(res["sin"] - np.sin(x_sc.astype(f64)))), 1e-6)
    report("cos max abs err", np.max(np.abs(res["cos"] - np.cos(x_sc.astype(f64)))), 1e-6)

    ref128 = 1.0 / (1e6 ** (np.arange(0, 128, 2, dtype=f64) / 128))
    ref8 = 1.0 / (10000.0 ** (np.arange(0, 8, 2, dtype=f64) / 8))
    report("rope inv_freq (hd 128, theta 1e6)", np.max(np.abs(res["freq128"] - ref128)), 1e-12)
    report("rope inv_freq (hd 8, theta 1e4)", np.max(np.abs(res["freq8"] - ref8)), 1e-12)
    err = max(max(np.max(np.abs(res[f"cos{p}"] - np.cos(p * ref128))),
                  np.max(np.abs(res[f"sin{p}"] - np.sin(p * ref128)))) for p in positions)
    report(f"rope cos/sin, pos up to {positions[-1]}", err, 1e-6)

    for nh, hd, c, s, v in rope_cases:
        half = hd // 2
        vv = v.astype(f64).reshape(nh, hd)
        cc, ss = c.astype(f64), s.astype(f64)
        x1, x2 = vv[:, :half], vv[:, half:]
        want = np.concatenate([x1 * cc - x2 * ss, x2 * cc + x1 * ss], axis=1).ravel()
        report(f"rope_apply {nh}x{hd} max abs err", np.max(np.abs(res[f"rope{nh}x{hd}"] - want)), 1e-5)

    for n, x, w in rms_cases:
        xd = x.astype(f64)
        want = xd / math.sqrt(np.mean(xd * xd) + 1e-6) * w.astype(f64)
        report(f"rmsnorm n={n} max rel err", np.max(np.abs(res[f"rms{n}"] - want) / np.maximum(np.abs(want), 1.0)), 1e-6)

    for name, x in sm_cases:
        want = ref_softmax(x)
        got = res[name]
        err = max(np.max(np.abs(got - want)), abs(got.sum() - 1.0))
        report(f"{name} (abs err, |sum-1|)", err, 1e-6)

    want = ref_silu(g, u)
    report("silu_mul n=3072 rel err", np.max(np.abs(res["silu"] - want) / np.maximum(np.abs(want), 1.0)), 1e-6)

    want = (va + vb).astype(f64)  # f32 addition, so this must be exact
    report("vadd n=1024 (exact)", float(np.max(np.abs(res["vadd"] - want))), 1e-45)

    want_q, want_s = ref_quant_q8(x_q)
    report("quantize_q8 int8 codes (exact)", float(np.sum(res["quant_q"] != want_q)), 0.5,
           "  [count of differing codes]")
    report("quantize_q8 scales (exact)", float(np.max(np.abs(res["quant_s"] - want_s))), 1e-45)
    report("quantize_q8 ties to even", float(np.sum(res["quant_q"][64:73] != [127, 0, 2, 2, 0, -2, -2, 126, -126])), 0.5)

    for name, q, sc, x in mv_cases:
        want, size = ref_matvec_q8(q, sc, x)
        report(f"matvec {name} rel err", np.max(np.abs(res[name] - want) / np.maximum(size, 1e-30)), 1e-6)
    # sanity check against the unquantized product: only the expected Q8 rounding noise
    name, q, sc, x = mv_cases[4]
    dense = (q.astype(f64).reshape(q.shape[0], -1, 32) * sc[:, :, None]).reshape(q.shape) @ x.astype(f64)
    report(f"matvec {name} vs float x (quant. noise)",
           np.linalg.norm(res[name] - dense) / np.linalg.norm(dense), 1e-2)

    for name, q, sc in dq_cases:
        want = (q.astype(f32).reshape(-1, 32) * sc[:, None]).ravel()
        report(f"dequant_row_q8 {name} (exact)", float(np.max(np.abs(res[name] - want))), 1e-45)

    for name, x in xsum_cases:
        xq, xs = ref_quant_q8(x)
        want = (xq.astype(np.int32).reshape(-1, 32).sum(axis=1).astype(f32) * xs).astype(f32)
        report(f"q8_block_sums {name} (exact)", float(np.max(np.abs(res[name] - want))), 1e-45)

    for name, kind, w, x in q4_cases:
        want, size = ref_matvec_q4_0(w, x) if kind == "q4_0" else ref_matvec_q4k(w, x)
        report(f"matvec {name} rel err", np.max(np.abs(res[name] - want) / np.maximum(size, 1e-30)), 1e-6)
        dense = w["dense"].astype(f64) @ x.astype(f64)
        report(f"matvec {name} vs float x (quant. noise)",
               np.linalg.norm(res[name] - dense) / np.linalg.norm(dense), 2e-2)

    for name, w in dq4_cases:
        report(f"dequant_row_q4_0 {name} (exact)", float(np.max(np.abs(res[name] - w["dense"][0]))), 1e-45)

    # thread pool: one process per thread count (pool_init runs once per process)
    jobs = 2000
    for threads in (2, 3, 4, 8):
        pb = Batch()
        pb.add(OP_POOL, jobs, [], [("pool", "<u8", 11)], aux=threads)
        out = pb.run(shlex.split(a.runner) + [a.bin])["pool"]
        n, mismatches, counts, total = int(out[0]), int(out[1]), out[2:10], int(out[10])
        problems = (n != threads) + mismatches + int(np.sum(counts[:n] != jobs)) + int(np.sum(counts[n:] != 0)) \
            + (total != jobs * n * (n + 1) // 2)
        report(f"pool {threads} threads, {jobs} jobs: every thread ran every job once, outputs visible",
               float(problems), 0.5, f"  [threads {n}, late counts {mismatches}, counts {counts[:n].astype(int).tolist()}]")

    check_sample_json(shlex.split(a.runner) + [a.bin])

    print(f"\n{'OK' if failures == 0 else 'FAILED'}: {failures} failure(s)")
    sys.exit(1 if failures else 0)


# ---------------------------------------------------------------------------
# sampler (src/sample.s) and JSON (src/json.s)
# ---------------------------------------------------------------------------

M64 = (1 << 64) - 1


def ref_splitmix(seed, n):
    out, s = [], seed
    for _ in range(n):
        s = (s + 0x9E3779B97F4A7C15) & M64
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        out.append(z ^ (z >> 31))
    return out


def ref_nucleus(logits, temp, top_p):
    """Kept token set (bool mask) and p, in float64; None if the cut is too
    close to call (the kernel works in f32)."""
    p = np.exp((logits.astype(f64) - logits.max()) / temp)
    if top_p >= 1:
        return p, np.ones(len(p), bool)
    target = p.sum() * max(top_p, 0.0)
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(p[order])
    k = int(np.searchsorted(cum, target))          # first prefix with cum >= target
    k = min(k, len(p) - 1)
    if abs(cum[k] - target) < 1e-4 * target or (k > 0 and abs(cum[k - 1] - target) < 1e-4 * target):
        return None
    tau = p[order[k]]
    if k + 1 < len(p) and p[order[k + 1]] > tau * (1 - 1e-4):
        return None                                 # near-tie at the cut
    return p, p >= tau


def check_sample_json(cmd):
    rng = np.random.default_rng(7)

    # rng_next: splitmix64 and its uniforms
    b = Batch()
    seeds = [0, 1, 42, 0xFFFFFFFFFFFFFFFF, 0x0123456789ABCDEF]
    for i, sd in enumerate(seeds):
        b.add(OP_RNG, 64, [np.array([sd], np.uint64)],
              [(f"rng{i}", "<u8", 64, True), (f"rngu{i}", "<f8", 64, True)])

    # sample: u at the middle of a chosen token's slice, so f32 rounding
    # cannot move the pick; the nucleus cut is checked to be clear too
    cases = []
    tries = 0
    while len(cases) < 40 and tries < 400:
        tries += 1
        n = int(rng.choice([1, 7, 64, 1000, 5003]))
        scale = float(rng.choice([0.5, 2.0, 6.0]))
        logits = (rng.standard_normal(n) * scale).astype(f32)
        temp = float(rng.choice([0.3, 0.7, 1.0, 1.5]))
        top_p = float(rng.choice([0.1, 0.5, 0.8, 0.95, 1.0]))
        r = ref_nucleus(logits, f32(temp), f32(top_p))
        if r is None:
            continue
        p, kept = r
        pk = np.where(kept, p, 0.0)
        cum = np.cumsum(pk)
        tot = cum[-1]
        idx = np.flatnonzero(kept)
        tok = int(rng.choice(idx))
        lo = cum[tok] - pk[tok]
        if pk[tok] / tot < 1e-3:
            continue
        u = (lo + pk[tok] / 2) / tot
        cases.append((logits, temp, top_p, u, tok))
    # big vocabulary, one case
    logits = (rng.standard_normal(151936) * 3).astype(f32)
    r = ref_nucleus(logits, f32(0.7), f32(0.8))
    if r is not None:
        p, kept = r
        pk = np.where(kept, p, 0.0)
        cum = np.cumsum(pk)
        tok = int(np.argmax(pk))
        cases.append((logits, 0.7, 0.8, (cum[tok] - pk[tok] / 2) / cum[-1], tok))
    # greedy: temperature 0 and negative -> first largest logit
    greedy = []
    for temp in (0.0, -1.0):
        logits = rng.standard_normal(500).astype(f32)
        logits[[17, 300]] = logits.max() + 1           # tie: the first wins
        greedy.append((logits, temp, 0.8, 0.5, 17))
    # top_p = 0: only the most likely token
    logits = rng.standard_normal(500).astype(f32)
    greedy.append((logits, 1.0, 0.0, 0.999, int(np.argmax(logits))))
    allc = cases + greedy
    for i, (lg, temp, top_p, u, _) in enumerate(allc):
        b.add(OP_SAMPLE, len(lg), [np.array([top_p], f32), np.zeros(1, np.uint32), np.array([u], f64), lg],
              [(f"smp{i}", "<u8", 1, True)], param=temp)

    # JSON reader / writer
    def pad(bs):
        return bs + b"\0" * (-len(bs) % 8)

    jstr = [
        (b'"abc"', b"abc", 5),
        (b'"" , 1', b"", 2),
        (rb'"a\n\t\"\\\/b\r\b\f"', b'a\n\t"\\/b\r\b\x0c', 20),
        (rb'"\u00e9\u20AC"', b'\xc3\xa9' + b'\xe2\x82\xac', 14),
        (rb'"\ud83d\ude00!"', b'\xf0\x9f\x98\x80' + b'!', 15),
        (rb'"\ud800x"', b"\xef\xbf\xbdx", 9),
        (rb'"\ude00"', b"\xef\xbf\xbd", 8),
        (b'"h' + b'\xc3\xa9' + b'llo ' + b'\xf0\x9f\x98\x80' + b'"', b'h' + b'\xc3\xa9' + b'llo ' + b'\xf0\x9f\x98\x80', 13),
        (rb'"\u0000z"', b"\0z", 9),
        (b'"a\x01"', None, -1),
        (b'"abc', None, -1),
        (rb'"\x"', None, -1),
        (rb'"\u12g4"', None, -1),
        (rb'"\u12"', None, -1),
        (b'abc"', None, -1),
    ]
    for i, (src, _, _) in enumerate(jstr):
        n = len(src)
        b.add(OP_JSTRING, n, [pad(src)], [(f"js{i}", "<i8", 2, True), (f"jsb{i}", "u1", n + (-n % 8), True)])

    jesc = [
        (b'plain text', 1), (b'q"b\\s\n\r\t\x01\x1f\x7f', 1),
        (b'h' + b'\xc3\xa9' + b'llo ' + b'\xe2\x82\xac' + b' ' + b'\xf0\x9f\x98\x80', 1),
        (b"\xff\xfe a \xc0\xaf \xe0\x80\x80 \xed\xa0\x80 \xf4\x90\x80\x80 \xf8", 1),
        (b"\x80x\xbf", 1),
        ((b'ab' + b'\xe2\x82\xac')[:-1], 0), ((b'ab' + b'\xe2\x82\xac')[:-1], 1),
        ("ab\U0001F600".encode()[:-3], 0), ("ab\U0001F600".encode()[:-1], 0),
        (b"ab\xe2\x28", 0), (b"", 1),
        (bytes(range(256)), 1),
    ]
    for i, (src, fin) in enumerate(jesc):
        n = len(src)
        b.add(OP_JESCAPE, n, [pad(src)], [(f"je{i}", "<u8", 2, True), (f"jeb{i}", "u1", 6 * (n + (-n % 8)), True)],
              aux=fin)

    jnum = [(b"0", 0.0, 1), (b"-1", -1.0, 2), (b"3.14", 3.14, 4), (b"1e3", 1e3, 3), (b"-2.5E-3", -2.5e-3, 7),
            (b"0.7,", 0.7, 3), (b"1.0}", 1.0, 3), (b"12345678901", 12345678901.0, 11), (b"2E+2 ", 200.0, 4),
            (b"0.8", 0.8, 3), (b"1e-7", 1e-7, 4),
            (b"-", None, -1), (b".5", None, -1), (b"abc", None, -1), (b"1.", None, -1), (b"1e+", None, -1)]
    for i, (src, _, _) in enumerate(jnum):
        b.add(OP_JNUMBER, len(src), [pad(src)], [(f"jn{i}", "<i8", 1, True), (f"jnv{i}", "<f8", 1, True)])

    deep_ok = b"[" * 60 + b"]" * 60
    deep_bad = b"[" * 100 + b"]" * 100
    obj = b'{"a":[1,2.5e3,{"b":null}],"c":"x\\"y","d":true,"e":{}}'
    jskip = [(obj + b" tail", len(obj)), (b"  [true,false] ,", 14), (b'"s"', 3), (b"-0.5]", 4), (b"null", 4),
             (deep_ok, len(deep_ok)),
             (b"[1,]", -1), (b'{"a" 1}', -1), (b"[", -1), (deep_bad, -1), (b"{1:2}", -1), (b"tru", -1),
             (b"", -1), (b'{"a":1,}', -1)]
    for i, (src, _) in enumerate(jskip):
        b.add(OP_JSKIP, len(src), [pad(src)], [(f"jk{i}", "<i8", 1, True)])

    res = b.run(cmd)

    bad = 0
    for i, sd in enumerate(seeds):
        want = ref_splitmix(sd, 64)
        got = [int(v) for v in res[f"rng{i}"]]
        bad += sum(g != w for g, w in zip(got, want))
        bad += int(np.sum(res[f"rngu{i}"] != np.array([(w >> 11) * 2.0 ** -53 for w in want])))
    report("rng_next splitmix64 (exact, 5 seeds x 64)", float(bad), 0.5)

    bad = [i for i, c in enumerate(cases) if int(res[f"smp{i}"][0]) != c[4]]
    report(f"sample: {len(cases)} cases, picks the token u points at", float(len(bad)), 0.5,
           f"  [mismatch {bad[:5]}]" if bad else "")
    bad = [i for i, c in enumerate(greedy) if int(res[f"smp{len(cases) + i}"][0]) != c[4]]
    report("sample: T<=0 is argmax, top_p=0 the top token", float(len(bad)), 0.5)

    bad = []
    for i, (src, want, cons) in enumerate(jstr):
        c, ln = int(res[f"js{i}"][0]), int(res[f"js{i}"][1])
        if c != cons or (want is not None and bytes(res[f"jsb{i}"][:ln]) != want):
            bad.append((src, c, bytes(res[f"jsb{i}"][:max(ln, 0)])))
    report(f"json_string: {len(jstr)} cases (escapes, surrogates, errors)", float(len(bad)), 0.5,
           f"  {bad[:3]}" if bad else "")

    bad = []
    for i, (src, fin) in enumerate(jesc):
        c, w = (int(v) for v in res[f"je{i}"])
        out = bytes(res[f"jeb{i}"][:w])
        want_c, want = ref_json_escape(src, fin)
        ok = (c, out) == (want_c, want)
        try:                                        # valid UTF-8 and valid JSON
            dec = json_loads(b'"' + out + b'"')
            if fin and src.decode("utf-8", "strict") != dec:
                ok = False
        except UnicodeDecodeError:
            pass                                    # src not UTF-8: exact match above is the test
        except Exception:
            ok = False
        if not ok:
            bad.append((src[:20], fin, c, out[:40], want_c, want[:40]))
    report(f"json_escape: {len(jesc)} cases (UTF-8 checks, holdback)", float(len(bad)), 0.5,
           f"  {bad[:2]}" if bad else "")

    bad = []
    for i, (src, want, cons) in enumerate(jnum):
        c, v = int(res[f"jn{i}"][0]), float(res[f"jnv{i}"][0])
        if c != cons or (want is not None and abs(v - want) > 4e-16 * max(abs(want), 1e-300) + 1e-300):
            bad.append((src, c, v))
    report(f"json_number: {len(jnum)} cases", float(len(bad)), 0.5, f"  {bad[:3]}" if bad else "")

    bad = [(src[:20], int(res[f"jk{i}"][0])) for i, (src, cons) in enumerate(jskip) if int(res[f"jk{i}"][0]) != cons]
    report(f"json_skip: {len(jskip)} cases (nesting limit, errors)", float(len(bad)), 0.5,
           f"  {bad[:3]}" if bad else "")


def json_loads(bs):
    import json
    return json.loads(bs.decode("utf-8", "strict"))


def ref_json_escape(src, final):
    """The kernel's rules: " \\ and controls escaped (\\n \\r \\t short,
    others \\u00xx), strict UTF-8 copied, each bad byte one U+FFFD."""
    out, i, n = bytearray(), 0, len(src)
    while i < n:
        c = src[i]
        if c < 0x80:
            i += 1
            if c in (0x22, 0x5C):
                out += bytes([0x5C, c])
            elif c < 0x20:
                out += {10: b"\\n", 13: b"\\r", 9: b"\\t"}.get(c, b"\\u%04x" % c)
            else:
                out.append(c)
            continue
        lo, hi, ln = 0x80, 0xBF, 0
        if 0xC2 <= c <= 0xDF:
            ln = 2
        elif 0xE0 <= c <= 0xEF:
            ln, lo, hi = 3, 0xA0 if c == 0xE0 else 0x80, 0x9F if c == 0xED else 0xBF
        elif 0xF0 <= c <= 0xF4:
            ln, lo, hi = 4, 0x90 if c == 0xF0 else 0x80, 0x8F if c == 0xF4 else 0xBF
        good = ln > 0
        incomplete = False
        for k in range(1, ln):
            if i + k >= n:
                incomplete = True
                break
            d = src[i + k]
            if (k == 1 and not lo <= d <= hi) or (k > 1 and d & 0xC0 != 0x80):
                good = False
                break
        if good and incomplete and not final:
            break
        if good and not incomplete:
            out += src[i:i + ln]
            i += ln
        else:
            out += b"\xef\xbf\xbd"
            i += 1
    return i, bytes(out)


if __name__ == "__main__":
    main()
