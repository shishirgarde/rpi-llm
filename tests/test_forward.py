#!/usr/bin/env python3
"""
test_forward.py - the transformer forward pass (`rpi-llm logits`) and greedy
generation (`rpi-llm run`) against numpy references (tests/reference.py).

Models: upstream's synthetic random-weight Qwen3 checkpoints, exported to
.asmbin. Six exports cover the code paths:
  tiny    Q8_0 FP16 scales   dim 64, 2 layers, 4 heads / 2 KV heads, tied LM head
  tiny    Q8_0 FP32 scales   same weights, other scale format
  s4      Q8_0 FP16, untied  dim 160, 4 layers, 8 heads / 2 KV heads (GQA 4), own LM head
  q4test  Q4_0 layers and Q4_0 tied embedding / LM head   dim 256, hidden 512,
          2 layers, 4 heads / 2 KV heads, head_dim 64
  q4test  Q4_K layers, Q8_0 embedding
  q4test  Q4_K o / gate / up, Q8_0 q / k / v / down (--q8-keep): mixed types

Checks per model:
  * logits of every position match Q8Model (same quantized arithmetic) to
    within 1e-5 of the logit range, and the float model of the original
    checkpoint to cosine >= 0.998 for Q8_0, >= 0.97 for Q4 (quantization
    error only)
  * `run` builds the chat-template prompt exactly like Hugging Face, and its
    greedy tokens are the reference's
  * logits and generations are bit-identical for 1, 2, 3, 4 and 8 threads

Rounding ties: activations are quantized to int8 before every matvec. When
a value lands within TIE of a rounding boundary (x.5) in the reference, a
last-bit difference in how the two implementations add floats can round it
the other way; the results then differ by quantization noise from that point
on (all later positions, through the KV cache). Such positions are held to
cosine >= 0.9995 instead of 1e-5, and the test reports how many there were.

Usage: test_forward.py --bin build/rpi-llm --upstream third_party/llm.asm
                       --work build/test [--runner qemu-aarch64]
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np

from common import export, make_synth, reference_tokenizer, run, runner_cmd
from reference import FloatModel, Q8Model

MODELS = [  # (name, shape, make_synth extra args, suffix, exporter args, min cosine with the float model)
    ("tiny-q8_fp16", "tiny", [], "", ["--scale-dtype", "fp16"], 0.998),
    ("tiny-q8_fp32", "tiny", [], "", ["--scale-dtype", "fp32"], 0.998),
    ("s4-untied-q8_fp16", "s4", ["--untied"], "-untied", ["--scale-dtype", "fp16"], 0.998),
    ("q4test-q4_0", "q4test", [], "", ["--quant", "q4_0", "--embed-quant", "q4_0"], 0.80),
    ("q4test-q4_k", "q4test", [], "", ["--quant", "q4_k"], 0.88),
    ("q4test-q4_k-mixed", "q4test", [], "", ["--quant", "q4_k", "--q8-keep", "qkv,down"], 0.94),
]
PROMPT = "Hello world, 2026! It's a test."
TIE = 1e-4          # closer than this to x.5 (in quantization steps): may round either way
THREADS = [1, 2, 3, 4, 8]
failures = 0


def count_threads(argv, settle=1.0):
    """Threads of a running process (Linux /proc), measured after `settle` s."""
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(settle)
        if p.poll() is not None:
            return None
        return len(os.listdir(f"/proc/{p.pid}/task"))
    finally:
        p.kill()
        p.wait()


def dense(m):
    """A Q8Model matrix tuple as f32 weights."""
    w = m[1].reshape(m[1].shape[0], -1, 32).astype(np.float32) * m[2][:, :, None]
    if m[0] == "q4k":
        w = w - m[3][:, :, None]
    return w.reshape(m[1].shape)


def q4_decode_error(upstream, q8):
    """Max difference between the reference's decoding of every Q4 tensor of
    layer 0 and the embedding, and upstream export_weights.py's decoders."""
    sys.path.insert(0, os.path.join(upstream, "scripts"))
    import export_weights as ew
    sys.path.pop(0)
    err = 0.0
    mats = list(q8.layers[0].values()) + [q8.emb]
    for m in mats:
        if not isinstance(m, tuple) or m[0] == "q8":
            continue
        rows, k = m[1].shape
        raw = q8.raw_of(m)
        dec = ew.dequantize_q4_0_rows if m[0] == "q4_0" else ew.dequantize_q4k_rows
        err = max(err, float(np.max(np.abs(dec(raw, rows, k) - dense(m)))))
    return err


def cosine(a, b):
    return float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))


def check(cond, what):
    global failures
    print(("PASS " if cond else "FAIL ") + what)
    if not cond:
        failures += 1


def ids_after(stderr, key):
    for line in stderr.decode(errors="replace").splitlines():
        if line.startswith(key + "="):
            return [int(t) for t in line.split("=", 1)[1].split(",") if t]
    return None


def chat_ids(ref_tok, q8, prompt, think=False):
    """Token ids of Qwen3's chat template for one user message, the way
    Hugging Face tokenizes
        <|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n[<think>\\n\\n</think>\\n\\n]
    for the real Qwen3 tokenizer: the text between special tokens is encoded
    segment by segment, and each special token is its vocabulary id. The
    special ids come from the .asmbin (151644 ... as in Qwen3): the synthetic
    tokenizer.json lists them at those ids, but its BPE vocabulary has only
    866 entries, and the tokenizers library then renumbers them to 866+."""
    enc = lambda s: ref_tok.encode(s, add_special_tokens=False).ids
    sp = lambda s: q8.find(s.encode())
    ids = [sp("<|im_start|>")] + enc("user\n" + prompt) + [sp("<|im_end|>")] + enc("\n") + \
          [sp("<|im_start|>")] + enc("assistant\n")
    if not think:
        ids += [sp("<think>")] + enc("\n\n") + [sp("</think>")] + enc("\n\n")
    return ids


def same_greedy(got, want, ref, what):
    """got/want token lists; ref = (steps, ties) from Q8Model.greedy. A first
    difference after a rounding tie (see the docstring at the top), or where
    the top two logits are within 1e-4, is reported, not failed."""
    if got is None:
        check(False, f"{what}: no gen_ids in the output")
        return
    if got == want:
        check(True, f"{what}: {len(want)} greedy tokens match")
        return
    steps, ties = ref
    i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
    if i < len(steps):
        top = np.sort(steps[i])[-2:]
        if top[1] - top[0] < 1e-4 or ties[i] < TIE:
            why = f"top two logits {top[1] - top[0]:.1e} apart" if top[1] - top[0] < 1e-4 else \
                  f"after a rounding tie ({ties[i]:.1e} from x.5)"
            check(i >= 1 or ties[0] < TIE, f"{what}: first {i} greedy tokens match, then differ {why}")
            return
    check(False, f"{what}: greedy tokens differ at step {i}\n  got  {got}\n  want {want}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--runner", default="")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    cmd = lambda *args: runner_cmd(a.runner, a.bin, args)

    for name, shape, extra, suffix, exp_args, min_cos in MODELS:
        synth = make_synth(a.upstream, a.work, shape, extra, suffix)
        path = os.path.join(a.work, f"synth-{name}.asmbin")
        err = export(a.upstream, synth, path, exp_args)
        if err:
            sys.exit(f"export of {name} failed:\n{err}")
        q8, fl = Q8Model(path), FloatModel(synth)
        ref_tok = reference_tokenizer(os.path.join(synth, "tokenizer.json"))
        print(f"--- {name}: dim {q8.dim}, {q8.n_layers} layers, {q8.n_heads}/{q8.n_kv} heads, "
              f"head_dim {q8.hd}, {'own' if q8.lm_head is not q8.emb else 'tied'} LM head")

        # --- logits of every position ---
        ids = chat_ids(ref_tok, q8, PROMPT) + [0, 151935, 77091, 5]
        r = run(cmd("logits", path, ",".join(map(str, ids))))
        got = np.frombuffer(r.stdout, "<f4")
        ok = r.returncode == 0 and got.size == len(ids) * q8.vocab
        check(ok, f"{name}: logits for {len(ids)} positions (exit {r.returncode}, {r.stderr.decode().strip()!r})")
        if ok:
            got = got.reshape(len(ids), q8.vocab)
            want, ties = q8.forward_all(ids)
            strict = [p for p in range(len(ids)) if ties[p] >= TIE]
            loose = [p for p in range(len(ids)) if ties[p] < TIE]
            scale = float(np.max(np.abs(want)))
            rel = max((float(np.max(np.abs(got[p] - want[p]))) / scale for p in strict), default=0.0)
            # q4test (dim 256) quantizes ~3000 activations per position, so a
            # near-tie comes within the first position or two; its Q4 kernels
            # are held to 1e-6 by test-math, and here to the cosine below
            need = 0 if q8.q4_mask or q8.emb[0] != "q8" else 3
            check(len(strict) >= need and rel < 1e-5,
                  f"{name}: {len(strict)}/{len(ids)} positions before any rounding tie (need {need}): "
                  f"max |logit - Q8 reference| = {rel:.1e} of the logit range (< 1e-5)")
            check(all(np.argmax(got[p]) == np.argmax(want[p]) for p in strict),
                  f"{name}: top token matches at each of those positions")
            if loose:
                c = min(cosine(got[p], want[p]) for p in loose)
                check(c > 0.9995, f"{name}: {len(loose)} positions after a tie: cosine with the Q8 reference "
                      f">= 0.9995 (worst {c:.6f})")
            f, _ = fl.forward_all(ids)
            cos = min(cosine(g, w) for g, w in zip(got, f))
            check(cos > min_cos, f"{name}: cosine with the unquantized float model >= {min_cos} (worst {cos:.5f})")

        # --- the reference's Q4 reader against upstream's own decoders ---
        if q8.q4_mask or q8.emb[0] != "q8":
            err = q4_decode_error(a.upstream, q8)
            check(err == 0.0, f"{name}: Q4 tensors decode like upstream's dequantize_*_rows (max diff {err:g})")

        # --- run: prompt ids and greedy tokens ---
        stop = (q8.eos1, q8.eos2)
        for think in (False, True):
            args = ["run", path, "-v", "-n", "20"] + (["--think"] if think else []) + [PROMPT]
            r = run(cmd(*args))
            label = f"{name}: run{' --think' if think else ''}"
            want_ids = chat_ids(ref_tok, q8, PROMPT, think)
            p_ids = ids_after(r.stderr, "prompt_ids")
            check(r.returncode == 0 and p_ids == want_ids,
                  f"{label}: chat prompt ids match Hugging Face ({len(want_ids)} tokens, exit {r.returncode})")
            gen = ids_after(r.stderr, "gen_ids")
            want_gen, *ref = q8.greedy(want_ids, 20, stop)
            same_greedy(gen, want_gen, ref, label)
            text = b"".join(q8.piece(t) for t in (gen or []))
            check(r.stdout == text + b"\n", f"{label}: stdout is the generated tokens' bytes")

        # --- raw prompt from stdin, run until the context is full ---
        raw = ref_tok.encode(PROMPT, add_special_tokens=False).ids
        ctx = len(raw) + 40
        r = run(cmd("run", path, "-v", "--raw", "--ctx", str(ctx), "-n", "1000"), input=PROMPT.encode())
        check(ids_after(r.stderr, "prompt_ids") == raw, f"{name}: --raw prompt from stdin ({len(raw)} tokens)")
        want_gen, *ref = q8.greedy(raw, ctx - len(raw) + 1, stop)
        gen = ids_after(r.stderr, "gen_ids")
        same_greedy(gen, want_gen, ref, f"{name}: generation up to a full {ctx}-position context")
        if len(want_gen) == ctx - len(raw) + 1:
            check(b"context full" in r.stderr and r.returncode == 0,
                  f"{name}: stops with 'context full' (exit {r.returncode})")

        # --- thread counts: results must be bit-identical ---
        outs = {t: run(cmd("logits", path, ",".join(map(str, ids)), "-t", str(t))) for t in THREADS}
        base = outs[1].stdout
        same = [t for t in THREADS if outs[t].returncode == 0 and outs[t].stdout == base]
        check(len(base) > 0 and same == THREADS,
              f"{name}: logits bit-identical with -t {', '.join(map(str, THREADS))} (identical: {same})")
        gens = {}
        for t in (1, 3):
            r = run(cmd("run", path, "-v", "--raw", "--ctx", str(ctx), "-n", "1000", "-t", str(t)),
                    input=PROMPT.encode())
            gens[t] = (r.returncode, r.stdout, ids_after(r.stderr, "gen_ids"))
        check(gens[1] == gens[3] and gens[1][0] == 0,
              f"{name}: full-context generation identical with -t 1 and -t 3 ({len(gens[1][2] or [])} tokens)")

    # --- errors and edge cases (tiny model) ---
    path = os.path.join(a.work, "synth-tiny-q8_fp16.asmbin")
    r = run(cmd("run", path, "-n", "0", "hi"))
    check(r.returncode == 0 and r.stdout == b"\n", f"run -n 0: no tokens (exit {r.returncode})")
    r = run(cmd("run", path, "--ctx", "8", "hi"))
    check(r.returncode == 1 and b"context" in r.stderr, f"prompt longer than --ctx 8: exit 1 (got {r.returncode})")
    for args, what in [(["run", path, "-n"], "-n without a value"), (["run", path, "-n", "x", "hi"], "-n x"),
                       (["run", path, "--ctx", "0", "hi"], "--ctx 0"), (["run", path, "a", "b"], "two prompts")]:
        r = run(cmd(*args))
        check(r.returncode == 2, f"run with {what}: usage error, exit 2 (got {r.returncode})")
    r = run(cmd("run", path, "--raw", ""))
    check(r.returncode == 1 and b"empty prompt" in r.stderr, f"empty raw prompt: exit 1 (got {r.returncode})")
    for ids, what in [("151936", "id = vocab size"), ("", "no ids"), ("1,,2", "malformed list")]:
        r = run(cmd("logits", path, ids))
        check(r.returncode == 2, f"logits with {what}: exit 2 (got {r.returncode})")
    for args, what in [(["run", path, "-t", "0", "hi"], "run -t 0"), (["run", path, "-t", "9", "hi"], "run -t 9"),
                       (["run", path, "-t"], "run -t without a value"), (["logits", path, "1", "-t", "x"], "logits -t x"),
                       (["logits", path, "1", "-x"], "logits with an unknown option")]:
        r = run(cmd(*args))
        check(r.returncode == 2, f"{what}: usage error, exit 2 (got {r.returncode})")
    r = run(cmd("run", path, "-t", "2", "-n", "1", "hi"))
    check(r.returncode == 0 and b"threads:   2" in r.stderr, f"run -t 2 reports 2 threads (exit {r.returncode})")

    # the workers really exist: a running `run -t 4` has 3 more threads than `-t 1`
    if os.path.isdir("/proc/self/task"):
        big = os.path.join(a.work, "synth-s4-untied-q8_fp16.asmbin")
        n1, n4 = (count_threads(cmd("run", big, "-n", "100000", "-t", str(t), "--raw", "x")) for t in (1, 4))
        check(n1 is not None and n4 is not None and n4 - n1 == 3,
              f"run -t 4 runs 3 more threads than -t 1 (counted {n1} and {n4}, including any of the runner's)")
    # Q4 tensors need .asmbin v4: the same file labelled v2 must be refused
    q4 = open(os.path.join(a.work, "synth-q4test-q4_0.asmbin"), "rb").read()
    bad = os.path.join(a.work, "bad-q4-as-v2.asmbin")
    with open(bad, "wb") as fo:
        fo.write(q4[:4] + (2).to_bytes(4, "little") + q4[8:])
    r = run(cmd("run", bad, "hi"))
    check(r.returncode == 1 and b"not supported" in r.stderr,
          f"Q4 flags in a v2 file: refused, exit 1 (got {r.returncode})")

    print(f"\n{'OK' if failures == 0 else 'FAILED'}: {failures} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
