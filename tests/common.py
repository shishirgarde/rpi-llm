"""Helpers shared by the test scripts."""

import json
import os
import shlex
import subprocess
import sys

# Upstream's "tiny" shape has K = 64/96, but Q4_0 needs K % 64 == 0 and Q4_K
# needs K % 256 == 0. This extra shape (added at run time, upstream's script
# is not modified) keeps every K (dim, hidden, n_heads*head_dim) at 256 or 512.
Q4_SHAPE_NAME = "q4test"
Q4_SHAPE = dict(dim=256, hidden=512, layers=2, heads=4, kv_heads=2, head_dim=64)


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def runner_cmd(runner, binary, args):
    return shlex.split(runner) + [binary] + list(args)


def make_synth(upstream, work, shape, extra=(), suffix=""):
    """Fabricate a random-weight Qwen3 checkpoint with upstream make_synth_hf.py.
    extra: more make_synth_hf.py arguments (e.g. --untied), named by suffix."""
    out = os.path.join(work, f"synth-hf-{shape}{suffix}")
    if os.path.exists(os.path.join(out, "model.safetensors")):
        return out
    script = os.path.join(upstream, "scripts", "make_synth_hf.py")
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('make_synth_hf', {script!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        f"m.SHAPES[{Q4_SHAPE_NAME!r}] = {Q4_SHAPE!r}\n"
        f"sys.argv = ['make_synth_hf.py', '--out', {out!r}, '--shape', {shape!r}, *{list(extra)!r}]\n"
        "m.main()\n"
    )
    r = run([sys.executable, "-c", code], text=True)
    if r.returncode != 0:
        sys.exit(f"make_synth_hf.py ({shape}) failed:\n{r.stderr}")
    return out


def export(upstream, model_dir, out, args=()):
    """Export a checkpoint to .asmbin with upstream export_weights.py. Returns stderr on failure."""
    if os.path.exists(out):
        return None
    r = run([sys.executable, os.path.join(upstream, "scripts/export_weights.py"),
             "--model-dir", model_dir, "--out", out, *args], text=True)
    return None if r.returncode == 0 else r.stderr


# --- reference tokenizer -------------------------------------------------
# From upstream llm.asm scripts/test_pretok.py (MIT): builds the Hugging Face
# tokenizer that AutoTokenizer uses for Qwen (regex Split + ByteLevel in front
# of the BPE model) from a tokenizer.json, filling in fields the synthetic
# tokenizer.json leaves out.

QWEN_RE = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
           r"|\s*[\r\n]+|\s+(?!\S)|\s+")
BYTE_LEVEL = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=False, use_regex=False)


def reference_tokenizer(tokenizer_json):
    from tokenizers import Tokenizer
    with open(tokenizer_json, encoding="utf-8") as f:
        spec = json.load(f)
    spec.setdefault("version", "1.0")
    for key in ("truncation", "padding", "normalizer", "post_processor"):
        spec.setdefault(key, None)
    spec.setdefault("decoder", BYTE_LEVEL)
    for token in spec.setdefault("added_tokens", []):
        for key in ("single_word", "lstrip", "rstrip", "normalized"):
            token.setdefault(key, False)
        token.setdefault("special", True)
    model = spec["model"]
    model["merges"] = [m.split(" ") if isinstance(m, str) else m for m in model["merges"]]
    for key, value in (("dropout", None), ("unk_token", None), ("continuing_subword_prefix", ""),
                       ("end_of_word_suffix", ""), ("fuse_unk", False), ("byte_fallback", False),
                       ("ignore_merges", False)):
        model.setdefault(key, value)
    if not spec.get("pre_tokenizer"):
        split = dict(type="Split", pattern=dict(Regex=QWEN_RE), behavior="Isolated", invert=False)
        spec["pre_tokenizer"] = dict(type="Sequence", pretokenizers=[split, BYTE_LEVEL])
    return Tokenizer.from_str(json.dumps(spec))
