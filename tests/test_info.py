#!/usr/bin/env python3
"""
test_info.py - check `rpi-llm info` against .asmbin files made by upstream's
exporter from a synthetic (random-weight) Qwen3 checkpoint, plus corrupted
copies that must be rejected.

No real model is needed: upstream scripts/make_synth_hf.py fabricates a tiny
Hugging Face style checkpoint and scripts/export_weights.py turns it into
.asmbin files in each supported format.

Usage: test_info.py --bin build/rpi-llm --upstream third_party/llm.asm
                    --work build/test [--runner qemu-aarch64]
"""

import argparse
import os
import shlex
import struct
import subprocess
import sys

from common import Q4_SHAPE_NAME, export, make_synth

U32_FIELDS = [  # (key printed by rpi-llm, header offset)
    ("version", 4), ("flags", 60), ("dim", 8), ("hidden_dim", 12),
    ("n_layers", 16), ("n_heads", 20), ("n_kv_heads", 24), ("head_dim", 28),
    ("vocab_size", 32), ("max_seq_len", 36), ("rms_eps_f32bits", 40),
    ("rope_theta_f32bits", 44), ("eos_1", 48), ("eos_2", 52), ("ht_mask", 56),
    ("q4_mask", 120),
]
U64_FIELDS = [
    ("off_tokenizer", 64), ("off_embed", 72), ("off_layers", 80),
    ("layer_stride", 88), ("off_final_norm", 96), ("off_lm_head", 112),
    ("file_size", 104),
]

# (name, exporter args, expected "weights=" value)
VARIANTS = [
    ("q8_fp16", ["--scale-dtype", "fp16"], "Q8_0 (FP16 scales)"),
    ("q8_fp32", ["--scale-dtype", "fp32"], "Q8_0 (FP32 scales)"),
    ("q4_0", ["--quant", "q4_0"], "Q4_0"),
    ("q4_k", ["--quant", "q4_k"], "Q4_K"),
]

failures = 0


def check(cond, what):
    global failures
    print(("PASS " if cond else "FAIL ") + what)
    if not cond:
        failures += 1


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def run_bin(args, binary, runner):
    return run(shlex.split(runner) + [binary] + args)


def parse_kv(text):
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def expected_fields(path):
    with open(path, "rb") as f:
        h = f.read(128)
    exp = {k: str(struct.unpack_from("<I", h, off)[0]) for k, off in U32_FIELDS}
    exp.update({k: str(struct.unpack_from("<Q", h, off)[0]) for k, off in U64_FIELDS})
    exp["mapped_bytes"] = str(os.path.getsize(path))
    return exp


def corrupt_copy(src, dst, patch=None, truncate=None):
    with open(src, "rb") as f:
        data = bytearray(f.read())
    if patch:
        for off, fmt, val in patch:
            struct.pack_into(fmt, data, off, val)
    if truncate is not None:
        data = data[:truncate]
    with open(dst, "wb") as f:
        f.write(data)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--runner", default="")
    a = ap.parse_args()

    os.makedirs(a.work, exist_ok=True)
    synth_q8 = make_synth(a.upstream, a.work, "tiny")
    synth_q4 = make_synth(a.upstream, a.work, Q4_SHAPE_NAME)

    # --- every exporter format must load, and every header field must match ---
    exported = {}
    for name, args, weights in VARIANTS:
        synth = synth_q4 if name.startswith("q4") else synth_q8
        out = os.path.join(a.work, f"synth-{name}.asmbin")
        err = export(a.upstream, synth, out, args)
        if err is not None:
            print(f"SKIP {name}: exporter refused this shape: {err.strip().splitlines()[-1:]}")
            continue
        exported[name] = out
        r = run_bin(["info", out], a.bin, a.runner)
        check(r.returncode == 0, f"{name}: info exits 0 (got {r.returncode}, stderr={r.stderr.strip()!r})")
        got = parse_kv(r.stdout)
        exp = expected_fields(out)
        bad = [f"{k}: got {got.get(k)} want {v}" for k, v in exp.items() if got.get(k) != v]
        check(not bad, f"{name}: all {len(exp)} header fields match" + ("" if not bad else f" ({bad})"))
        check(got.get("weights") == weights, f"{name}: weights={got.get('weights')!r} (want {weights!r})")

    check("q8_fp16" in exported, "baseline Q8_0 FP16 export exists")
    if "q8_fp16" not in exported:
        return
    base = exported["q8_fp16"]
    size = os.path.getsize(base)

    # --- corrupted files must be rejected with exit 1 and the right message ---
    def rejected(path, msg_part, what):
        r = run_bin(["info", path], a.bin, a.runner)
        check(r.returncode == 1 and msg_part in r.stderr,
              f"rejects {what} (exit {r.returncode}, stderr={r.stderr.strip()!r})")

    w = lambda n: os.path.join(a.work, n)
    rejected(w("does-not-exist.asmbin"), "cannot open", "missing file")
    rejected(corrupt_copy(base, w("bad-small.asmbin"), truncate=100), "smaller than", "file under 128 bytes")
    rejected(corrupt_copy(base, w("bad-magic.asmbin"), patch=[(0, "<I", 0x12345678)]), "bad magic", "bad magic")
    rejected(corrupt_copy(base, w("bad-v3.asmbin"), patch=[(4, "<I", 3)]), "unsupported", "version 3 (Qwen3.5)")
    rejected(corrupt_copy(base, w("bad-trunc.asmbin"), truncate=size - 64), "does not match", "truncated file")
    rejected(corrupt_copy(base, w("bad-dim.asmbin"), patch=[(8, "<I", 0)]), "dimensions", "dim = 0")
    rejected(corrupt_copy(base, w("bad-gqa.asmbin"), patch=[(24, "<I", 3)]), "dimensions", "n_heads not divisible by n_kv_heads")
    rejected(corrupt_copy(base, w("bad-align.asmbin"), patch=[(72, "<Q", 200)]), "offsets", "unaligned section offset")
    rejected(corrupt_copy(base, w("bad-past.asmbin"), patch=[(72, "<Q", size + 64)]), "offsets", "offset past end of file")
    rejected(corrupt_copy(base, w("bad-layers.asmbin"), patch=[(88, "<Q", size)]), "offsets", "layers running past end of file")
    tok = struct.unpack_from("<Q", open(base, "rb").read(128), 64)[0]
    rejected(corrupt_copy(base, w("bad-tok-offs.asmbin"), patch=[(tok + 8, "<Q", 1 << 40)]), "tokenizer",
             "tokenizer offsets table outside the section")
    rejected(corrupt_copy(base, w("bad-tok-ht.asmbin"), patch=[(tok + 24, "<Q", size)]), "tokenizer",
             "merge table outside the section")
    rejected(corrupt_copy(base, w("bad-tok-mask.asmbin"), patch=[(56, "<I", 1000)]), "tokenizer",
             "merge table size not a power of two")

    # --- command line ---
    r = run_bin([], a.bin, a.runner)
    check(r.returncode == 2 and "usage:" in r.stderr, f"no arguments: usage on stderr, exit 2 (got {r.returncode})")
    r = run_bin(["--help"], a.bin, a.runner)
    check(r.returncode == 0 and "usage:" in r.stdout, f"--help: usage on stdout, exit 0 (got {r.returncode})")
    r = run_bin(["info"], a.bin, a.runner)
    check(r.returncode == 2, f"info without a path: exit 2 (got {r.returncode})")
    r = run_bin(["serve"], a.bin, a.runner)
    check(r.returncode == 2, f"serve without a path: exit 2 (got {r.returncode})")
    r = run_bin(["serve", base, "--bogus"], a.bin, a.runner)        # (test_serve.py runs the server)
    check(r.returncode == 2 and "usage:" in r.stderr, f"serve with an unknown option: exit 2 (got {r.returncode})")


if __name__ == "__main__":
    main()
    print(f"\n{'OK' if failures == 0 else 'FAILED'}: {failures} failure(s)")
    sys.exit(1 if failures else 0)
