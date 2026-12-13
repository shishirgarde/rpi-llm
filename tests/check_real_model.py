#!/usr/bin/env python3
"""
check_real_model.py - rpi-llm on the real Qwen3-0.6B, before it goes to the Pi.

Not part of `make test` (it needs the 1.5 GB checkpoint and takes minutes
under qemu). Checks, for every .asmbin given:
  * `info` accepts it
  * the tokenizer gives the same ids as Qwen's own tokenizer.json
    (Hugging Face tokenizers) on a set of texts
  * logits of a chat prompt: against Q8Model (the same quantized arithmetic,
    exact for Q8_0 files) and against the unquantized BF16 model (cosine,
    and whether the top token agrees)
  * a greedy answer to a question with a known answer

Usage: check_real_model.py --bin build/rpi-llm --hf models/Qwen3-0.6B
                           [--runner qemu-aarch64] model.asmbin ...
"""

import argparse
import os
import sys

import numpy as np
from tokenizers import Tokenizer

from common import run, runner_cmd
from reference import FloatModel, Q8Model

TEXTS = [
    "Hello world", "What is the capital of France?", "  leading spaces and\ttabs\n\nnewlines",
    "Numbers: 3.14159, 2026, 1,000,000 and 0x7F.", "def f(x):\n    return x ** 2  # square\n",
    '{"key": "value", "list": [1, 2, 3]}', "I'm sure it's fine, isn't it? They'll see.",
    "Привет, мир! Как дела?", "你好，世界。今天天气很好。", "こんにちは世界", "مرحبا بالعالم",
    "नमस्ते दुनिया", "Emoji: 😀🚀🍕 and flags 🇫🇷", "Ünïcödé àccents ñ ß œ", "a" * 300,
    "The Raspberry Pi 3 Model B has a quad-core Cortex-A53 at 1.2 GHz and 1 GB of RAM.",
]
QUESTION = "What is the capital of France? Answer in one word."
failures = 0


def check(cond, what):
    global failures
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        failures += 1
    return cond


def cosine(a, b):
    return float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--runner", default="")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    cmd = lambda *args: runner_cmd(a.runner, a.bin, args)
    tok = Tokenizer.from_file(os.path.join(a.hf, "tokenizer.json"))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    print("loading the BF16 checkpoint as f32 ...", flush=True)
    fl = FloatModel(a.hf)

    for path in a.models:
        name = os.path.basename(path)
        print(f"--- {name}", flush=True)
        r = run(cmd("info", path))
        check(r.returncode == 0, f"{name}: info ({r.stdout.decode().split(chr(10))[1:2]})")
        if r.returncode:
            continue

        # tokenizer
        bad = []
        for t in TEXTS:
            r = run(cmd("tokenize", path, t))
            got = [int(x) for x in r.stdout.decode().strip().split(",") if x]
            if got != enc(t):
                bad.append(t[:30])
        check(not bad, f"{name}: tokenizer matches Qwen's tokenizer.json on {len(TEXTS)} texts {bad}")

        # logits of a chat prompt
        q8 = Q8Model(path)
        sp = lambda s: q8.find(s.encode())
        ids = [sp("<|im_start|>")] + enc("user\n" + QUESTION) + [sp("<|im_end|>")] + enc("\n") + \
              [sp("<|im_start|>")] + enc("assistant\n") + [sp("<think>")] + enc("\n\n") + \
              [sp("</think>")] + enc("\n\n")
        r = run(cmd("logits", path, ",".join(map(str, ids))))
        got = np.frombuffer(r.stdout, "<f4")
        if not check(r.returncode == 0 and got.size == len(ids) * q8.vocab,
                     f"{name}: logits of {len(ids)} positions (exit {r.returncode})"):
            continue
        # Against Q8Model: with dim 1024 and 28 layers a rounding tie (see
        # test_forward.py) comes already at position 0, and 28 layers amplify
        # its effect more than the synthetic models' 2 to 4, so: the same top
        # token everywhere, cosine >= 0.997.
        got = got.reshape(len(ids), q8.vocab)
        want, _ = q8.forward_all(ids)
        worst = min(cosine(got[p], want[p]) for p in range(len(ids)))
        same_top = sum(int(np.argmax(g) == np.argmax(w)) for g, w in zip(got, want))
        check(same_top == len(ids) and worst > 0.997,
              f"{name}: vs Q8Model (same quantized arithmetic): top token equal at {same_top}/{len(ids)} "
              f"positions, worst cosine {worst:.5f}")
        # Against the BF16 model: the quantization error is the reference's
        # too, so the engine must be as close as the reference is.
        f, _ = fl.forward_all(ids)
        eng = [cosine(g, w) for g, w in zip(got, f)]
        ref = [cosine(g, w) for g, w in zip(want, f)]
        top = sum(int(np.argmax(g) == np.argmax(w)) for g, w in zip(got, f))
        print(f"     vs BF16 model: cosine mean {np.mean(eng):.4f} (reference {np.mean(ref):.4f}), "
              f"min {min(eng):.4f} (reference {min(ref):.4f}); top token agrees at {top}/{len(ids)}", flush=True)
        check(np.mean(eng) >= np.mean(ref) - 0.002,
              f"{name}: as close to the BF16 model as the quantized reference is")

        # greedy answer
        r = run(cmd("run", path, "-n", "12", QUESTION))
        ans = r.stdout.decode(errors="replace").strip()
        print(f"     answer: {ans!r}   {r.stderr.decode().strip().splitlines()[-1:]}", flush=True)
        check(r.returncode == 0 and "Paris" in ans, f"{name}: answers 'Paris'")

    print(f"\n{'OK' if failures == 0 else 'FAILED'}: {failures} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
