#!/usr/bin/env python3
"""
test_tokenizer.py - `rpi-llm tokenize` must give the token ids Hugging Face's
tokenizer gives (the Qwen pre-tokenizer + byte-level BPE, as AutoTokenizer),
and `rpi-llm detokenize` must give back the exact bytes.

The model is upstream's synthetic Qwen3 checkpoint: a tokenizer.json with a
byte-level BPE vocabulary trained on a small corpus, exported to .asmbin.
Run with --tokenizer-json/--model to check a real model's tokenizer instead.

Texts are NFC and contain no special tokens: the reference normalizes and
splits out special tokens first, rpi-llm (like upstream) does neither.

Needs the `tokenizers` package (make test creates .venv with it).
Usage: test_tokenizer.py --bin build/rpi-llm --upstream third_party/llm.asm
                         --work build/test [--runner qemu-aarch64]
"""

import argparse
import os
import sys

from common import export, make_synth, reference_tokenizer, run, runner_cmd

# One or more texts per alternative of the expression (from upstream
# scripts/test_pretok.py, MIT): contractions, letter runs with a leading
# character, single digits, punctuation runs with line ends, line ends after
# spaces, trailing spaces, other scripts, bad classes.
TEXTS = [
    "hello world", "I'm sure it's fine, they'LL say we'Ve DONE it; don't, can'T, he'd, 're 'r 'l '",
    "def fib(n):\n    if n < 2:\n        return n  # café ☕\n", "\tif (x==1) {\n\t\treturn;\n\t}\n",
    "a  b   c    d     e", "x\n\n\ny \n \n z\r\n\r\nw", "   leading and trailing   ", " ", "  ", "\n", " \n ", "\t\t",
    "12345 3.14159 1,000,000 0x1F 2026-11-30", "a1b22c333 ٣٤٥ Ⅷ ½ x²",
    "!!! ??? ... --- ;;;\n\n### $$$ @@@", "(foo) [bar] {baz} <qux> \"q\" 'q' `q`", "a.b,c;d:e!f?g", "foo_bar baz-qux a/b\\c",
    "Привет, мир! 你好，世界。 こんにちは 안녕",
    "naïve résumé über straße İstanbul", "emoji \U0001F600\U0001F680 and ☃️ end",
    "tabs\tand nbsp em ideographic　space", "end with spaces  \nnext",
    "x = [i**2 for i in range(10) if i % 2 == 0]", "    return {'a': 1, \"b\": [1, 2, 3]}\n\n\n    # done",
    "https://example.com/a?b=c&d=1#frag", "'", "''", "'s", "it's", "  x", "a b c\u0085d",
    "The capital of France is Paris. Numbers: 0 1 2 3 10 42 100 2024.",
    # added here: JSON as an API client sends it, a long single word, mixed scripts
    '{"model": "qwen3", "messages": [{"role": "user", "content": "Hi!"}], "max_tokens": 64}',
    "a" * 300, "supercalifragilisticexpialidocious" * 3, "Ελληνικά עברית العربية हिन्दी ไทย",
]

failures = 0


def check(cond, what):
    global failures
    print(("PASS " if cond else "FAIL ") + what)
    if not cond:
        failures += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--runner", default="")
    ap.add_argument("--tokenizer-json", help="check this tokenizer.json ...")
    ap.add_argument("--model", help="... against this .asmbin export of it")
    a = ap.parse_args()
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        sys.exit("test_tokenizer.py needs the `tokenizers` package (pip install tokenizers==0.23.3)")

    if a.model:
        tok_json, model = a.tokenizer_json, a.model
    else:
        os.makedirs(a.work, exist_ok=True)
        synth = make_synth(a.upstream, a.work, "tiny")
        model = os.path.join(a.work, "synth-q8_fp16.asmbin")
        err = export(a.upstream, synth, model, ["--scale-dtype", "fp16"])
        if err:
            sys.exit("export failed:\n" + err)
        tok_json = os.path.join(synth, "tokenizer.json")
    ref = reference_tokenizer(tok_json)
    cmd = lambda *args: runner_cmd(a.runner, a.bin, args)

    # every text: same ids as the reference, and the ids decode to the same bytes
    mismatches = 0
    for text in TEXTS:
        want = ref.encode(text, add_special_tokens=False).ids
        r = run(cmd("tokenize", model, text))
        got = [int(t) for t in r.stdout.decode().strip().split(",") if t] if r.returncode == 0 else None
        if got != want:
            mismatches += 1
            print(f"  text={text!r}\n  want={want}\n  got ={got} (exit {r.returncode}, {r.stderr.decode()!r})")
        else:
            d = run(cmd("detokenize", model, ",".join(map(str, got))))
            if d.returncode != 0 or d.stdout != text.encode("utf-8"):
                mismatches += 1
                print(f"  round trip failed for {text!r}: got {d.stdout!r} (exit {d.returncode})")
    check(mismatches == 0, f"{len(TEXTS) - mismatches}/{len(TEXTS)} texts: ids match the reference and decode back exactly")

    # the digits rule matters: with it, every digit is its own piece
    ids = ref.encode("2024", add_special_tokens=False).ids
    check(len(ids) == 4, f"reference splits '2024' into 4 tokens (got {len(ids)})")

    # stdin input, larger than any argument: 60 KiB of mixed text
    big = ("The quick brown fox, 12 times. Ça va? 你好 \n\t" * 1400)[:60000]
    want = ref.encode(big, add_special_tokens=False).ids
    r = run(cmd("tokenize", model), input=big.encode("utf-8"))
    got = [int(t) for t in r.stdout.decode().strip().split(",") if t] if r.returncode == 0 else None
    check(got == want, f"60 KB text from stdin: {len(want)} tokens match (exit {r.returncode})")

    # empty input: no tokens, exit 0
    r = run(cmd("tokenize", model, ""))
    check(r.returncode == 0 and r.stdout == b"\n", f"empty text gives an empty line (exit {r.returncode}, {r.stdout!r})")

    # input over 1 MiB is refused, not truncated
    r = run(cmd("tokenize", model), input=b"x" * ((1 << 20) + 1))
    check(r.returncode == 1 and b"larger than 1 MiB" in r.stderr, f"stdin over 1 MiB refused (exit {r.returncode})")

    # detokenize errors
    for ids, what in [("1,x", "not a number"), ("5,,6", "empty entry"), ("99999999999", "11 digits"),
                      ("151936", "id = vocab size"), ("4294967296", "over 32 bits")]:
        r = run(cmd("detokenize", model, ids))
        check(r.returncode == 2, f"detokenize rejects {what} ({ids!r}) with exit 2 (got {r.returncode})")
    r = run(cmd("detokenize", model, ""))
    check(r.returncode == 0 and r.stdout == b"", "detokenize of an empty list writes nothing")

    print(f"\n{'OK' if failures == 0 else 'FAILED'}: {failures} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
