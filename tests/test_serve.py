#!/usr/bin/env python3
"""
test_serve.py - `rpi-llm serve`, the OpenAI-style HTTP server, end to end.

Starts the server (under the runner) on free local ports with upstream's
synthetic tiny model and talks to it over plain sockets:

  * endpoints: /health, /v1/models, 404 / 405, query strings
  * HTTP limits and errors: 400 (bad JSON, bad fields, bad request line),
    401 (--api-key-file), 411 (chunked), 413 (body), 431 (headers),
    Expect: 100-continue
  * chat: the prompt is Qwen3's chat template exactly as Hugging Face
    tokenizes it (system / developer / user / assistant, </think> stripping,
    text parts, \\u escapes, enable_thinking); greedy tokens are those of
    `rpi-llm run`; content is their bytes as valid UTF-8; usage counts;
    finish_reason "length" / "stop"; context_length_exceeded
  * streaming: the chunks add up to the non-streamed reply, end with [DONE]
  * sampling: the same seed gives the same reply
  * the KV cache is reused for a shared prompt prefix, with the same output
  * while generating: /health says busy, other requests get 429, and a
    client that goes away stops the generation

Usage: test_serve.py --bin build/rpi-llm --upstream third_party/llm.asm
                     --work build/test [--runner qemu-aarch64]
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time

from common import export, make_synth, reference_tokenizer, run, runner_cmd
from reference import Q8Model
from test_math import ref_json_escape

PROMPT = "Hello world, 2026! It's a test."
failures = 0


def check(cond, what):
    global failures
    print(("PASS " if cond else "FAIL ") + what)
    if not cond:
        failures += 1
    return cond


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def text_of(ids, q8):
    """The reply text for generated ids: their bytes, malformed UTF-8 as U+FFFD
    per byte (the server's json_escape rule)."""
    raw = b"".join(q8.piece(t) for t in ids)
    _, esc = ref_json_escape(raw, 1)
    return json.loads(b'"' + esc + b'"')


# --- HTTP over plain sockets ------------------------------------------------

def http(port, method, path, body=None, headers=None, raw=None, timeout=120, expect_continue=False):
    """One request; returns (status, headers {lower: value}, body bytes)."""
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        if raw is not None:
            s.sendall(raw)
        else:
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            h = {"Host": "localhost"}
            if body is not None:
                h["Content-Length"] = str(len(body))
                h["Content-Type"] = "application/json"
            if expect_continue:
                h["Expect"] = "100-continue"
            h.update(headers or {})
            head = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in h.items()) + "\r\n"
            s.sendall(head.encode())
            if expect_continue:
                interim = b""
                while b"\r\n\r\n" not in interim:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    interim += chunk
                if not interim.startswith(b"HTTP/1.1 100 "):
                    return parse_response(interim + read_all(s))
            if body:
                s.sendall(body)
        return parse_response(read_all(s))
    finally:
        s.close()


def read_all(s):
    data = b""
    while True:
        try:
            chunk = s.recv(65536)
        except ConnectionResetError:
            break
        if not chunk:
            break
        data += chunk
    return data


def parse_response(data):
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    try:
        status = int(lines[0].split(" ")[1])
    except (IndexError, ValueError):
        return None, {}, data
    hdrs = {}
    for line in lines[1:]:
        k, _, v = line.partition(":")
        hdrs[k.strip().lower()] = v.strip()
    if "content-length" in hdrs:
        body = body[:int(hdrs["content-length"])]
    return status, hdrs, body


def jbody(body):
    try:
        return json.loads(body)
    except ValueError:
        return None


def sse_events(body):
    """data: payloads of an event stream, in order."""
    return [blk[6:] for blk in body.decode().split("\n\n") if blk.startswith("data: ")]


def chat(port, payload, **kw):
    st, h, b = http(port, "POST", "/v1/chat/completions", payload, **kw)
    return st, h, jbody(b) if not payload.get("stream") or st != 200 else b


# --- the server -------------------------------------------------------------

class Server:
    def __init__(self, cmd, model, work, name, *args):
        self.port = free_port()
        self.log = os.path.join(work, f"serve-{name}.log")
        self.err = open(self.log, "wb")
        self.argv = cmd("serve", model, "--port", str(self.port), *args)
        self.p = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=self.err)
        deadline = time.time() + 30
        while time.time() < deadline:
            if self.p.poll() is not None:
                break
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
                return
            except OSError:
                time.sleep(0.1)
        sys.exit(f"server did not start: {self.argv}\n{self.text()}")

    def text(self):
        with open(self.log, "rb") as f:
            return f.read().decode(errors="replace")

    def entries(self):
        """One dict per finished chat request: cached, prompt_ids, gen_ids, gone."""
        out, cur = [], {}
        for line in self.text().splitlines():
            if "client went away" in line:
                cur["gone"] = True
            elif line.startswith("cached:"):
                cur["cached"] = int(line.split()[1])
            elif line.startswith("generated:"):
                cur["generated"] = int(line.split()[1])
                out.append(cur)
                cur = {}
            elif line.startswith("prompt_ids=") or line.startswith("gen_ids="):
                k, v = line.split("=", 1)
                out[-1][k] = [int(t) for t in v.split(",") if t]
        return out

    def wait_entry(self, n, timeout=60):
        """The n-th (1-based) log entry, once complete (ids follow with -v)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            e = self.entries()
            if len(e) >= n and ("gen_ids" in e[n - 1] or "-v" not in self.argv):
                return e[n - 1]
            time.sleep(0.05)
        return None

    def stop(self):
        self.p.kill()
        self.p.wait()
        self.err.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--runner", default="")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    cmd = lambda *args: runner_cmd(a.runner, a.bin, args)

    synth = make_synth(a.upstream, a.work, "tiny")
    model = os.path.join(a.work, "synth-tiny-q8_fp16.asmbin")
    err = export(a.upstream, synth, model, ["--scale-dtype", "fp16"])
    if err:
        sys.exit(f"export failed:\n{err}")
    q8 = Q8Model(model)
    tok = reference_tokenizer(os.path.join(synth, "tokenizer.json"))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    sp = lambda s: q8.find(s.encode())
    IM_START, IM_END, THINK, THINK_END = sp("<|im_start|>"), sp("<|im_end|>"), sp("<think>"), sp("</think>")

    def template(msgs, think=False):
        """Qwen3's chat template, tokenized the Hugging Face way (see
        test_forward.chat_ids): each role + content segment on its own."""
        ids = []
        for role, content in msgs:
            role = "system" if role == "developer" else role
            if role == "assistant":
                content = content.split("</think>")[-1].lstrip("\n")
            ids += [IM_START] + enc(role + "\n" + content) + [IM_END] + enc("\n")
        ids += [IM_START] + enc("assistant\n")
        if not think:
            ids += [THINK] + enc("\n\n") + [THINK_END] + enc("\n\n")
        return ids

    def run_greedy(prompt, n):
        r = run(cmd("run", model, "-v", "-n", str(n), prompt))
        for line in r.stderr.decode().splitlines():
            if line.startswith("gen_ids="):
                return [int(t) for t in line[8:].split(",") if t]
        return None

    # --- startup and option errors ----------------------------------------
    r = run(cmd("serve", model, "--port", "x"))
    check(r.returncode == 2, f"serve --port x: usage error, exit 2 (got {r.returncode})")
    r = run(cmd("serve", model, "--temp", "3"))
    check(r.returncode == 2, f"serve --temp 3: usage error, exit 2 (got {r.returncode})")
    r = run(cmd("serve", os.path.join(a.work, "missing.asmbin")))
    check(r.returncode == 1, f"serve with a missing model: exit 1 (got {r.returncode})")
    r = run(cmd("serve", model, "--api-key-file", os.path.join(a.work, "missing.key")))
    check(r.returncode == 1 and b"api-key-file" in r.stderr, f"serve with a missing key file: exit 1 ({r.stderr!r})")

    srv = Server(cmd, model, a.work, "main", "-t", "2", "-v")
    n_entries = 0
    try:
        busy_listen = socket.socket()
        busy_listen.bind(("127.0.0.1", 0))
        busy_listen.listen()
        r = run(cmd("serve", model, "--port", str(busy_listen.getsockname()[1])))
        busy_listen.close()
        check(r.returncode == 1 and b"cannot listen" in r.stderr, f"serve on a port in use: exit 1 ({r.stderr!r})")

        check(f"listening on http://127.0.0.1:{srv.port} (threads 2, ctx " in srv.text(),
              f"startup line names the address, threads and context ({srv.text().splitlines()[:1]})")

        # --- endpoints ----------------------------------------------------
        st, h, b = http(srv.port, "GET", "/health")
        check(st == 200 and jbody(b) == {"status": "ok"} and h.get("content-type") == "application/json"
              and h.get("connection") == "close", f"GET /health: 200 {b!r}")
        st, _, b = http(srv.port, "GET", "/health?probe=1")
        check(st == 200, "GET /health?probe=1: the query string is ignored")
        st, _, b = http(srv.port, "GET", "/v1/models")
        m = jbody(b) or {}
        check(st == 200 and m.get("object") == "list" and [d.get("id") for d in m.get("data", [])]
              == ["synth-tiny-q8_fp16"], f"GET /v1/models: the model, named after its file ({b[:120]!r})")
        for method, path, want in [("GET", "/nope", 404), ("POST", "/health", 405),
                                   ("GET", "/v1/chat/completions", 405), ("DELETE", "/v1/models", 405)]:
            st, _, b = http(srv.port, method, path, b"" if method == "POST" else None)
            e = (jbody(b) or {}).get("error", {})
            check(st == want and e.get("type") == "invalid_request_error",
                  f"{method} {path}: {want} with an error object (got {st})")

        # --- HTTP-level errors ----------------------------------------------
        st, _, b = http(srv.port, None, None, raw=b"NONSENSE\r\n\r\n")
        check(st == 400, f"malformed request line: 400 (got {st})")
        st, _, _ = http(srv.port, None, None, raw=b"GET /health HTTP/1.1\r\nX: " + b"a" * 9000 + b"\r\n\r\n")
        check(st == 431, f"9000-byte header: 431 (got {st})")
        st, _, _ = http(srv.port, None, None, raw=b"POST /v1/chat/completions HTTP/1.1\r\n"
                                                  b"Content-Length: 70000\r\n\r\n")
        check(st == 413, f"Content-Length 70000: 413 (got {st})")
        st, _, _ = http(srv.port, None, None, raw=b"POST /v1/chat/completions HTTP/1.1\r\n"
                                                  b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
        check(st == 411, f"chunked body: 411 (got {st})")
        st, _, b = http(srv.port, None, None, raw=b"POST /v1/chat/completions HTTP/1.1\r\n\r\n")
        check(st in (400, 411), f"POST without Content-Length: rejected (got {st})")

        bad = [
            (b"{not json", "invalid JSON"),
            ({"messages": []}, "empty messages"),
            ({}, "no messages"),
            ({"messages": "hi"}, "messages not an array"),
            ({"messages": [{"role": "tool", "content": "x"}]}, "unknown role"),
            ({"messages": [{"content": "x"}]}, "message without a role"),
            ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
             "image content part"),
            ({"messages": [{"role": "user", "content": "x"}], "temperature": 3}, "temperature 3"),
            ({"messages": [{"role": "user", "content": "x"}], "temperature": -0.5}, "temperature -0.5"),
            ({"messages": [{"role": "user", "content": "x"}], "top_p": 1.5}, "top_p 1.5"),
            ({"messages": [{"role": "user", "content": "x"}], "max_tokens": 0}, "max_tokens 0"),
            ({"messages": [{"role": "user", "content": "x"}], "max_tokens": 2.5}, "max_tokens 2.5"),
            ({"messages": [{"role": "user", "content": "x"}], "seed": "a"}, "seed as a string"),
            ({"messages": [{"role": "user", "content": "x"}], "stream": 1}, "stream 1"),
            (b'{"messages":[{"role":"user","content":"x"}]} trailing', "trailing bytes"),
            (b'{"messages":[{"role":"user","content":"\\ud800\\u"}]}', "broken \\u escape"),
        ]
        for body, what in bad:
            st, _, b = http(srv.port, "POST", "/v1/chat/completions", body)
            e = (jbody(b) or {}).get("error", {})
            check(st == 400 and e.get("type") == "invalid_request_error" and e.get("message"),
                  f"chat with {what}: 400 ({st}, {e.get('message')!r})")

        # --- greedy chat ----------------------------------------------------
        N = 12
        want_prompt = template([("user", PROMPT)])
        want_gen = run_greedy(PROMPT, N)
        body = {"model": "anything", "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": N, "temperature": 0}
        st, h, rep = chat(srv.port, body)
        n_entries += 1
        e = srv.wait_entry(n_entries) or {}
        ok = st == 200 and isinstance(rep, dict)
        check(ok, f"greedy chat: 200 ({st})")
        if ok:
            ch = rep["choices"][0]
            check(rep.get("object") == "chat.completion" and rep.get("model") == "synth-tiny-q8_fp16"
                  and rep.get("id", "").startswith("chatcmpl-") and isinstance(rep.get("created"), int)
                  and ch["message"]["role"] == "assistant",
                  "greedy chat: object, model, id, created, role")
            check(e.get("prompt_ids") == want_prompt,
                  f"greedy chat: prompt ids are the Hugging Face chat template ({len(want_prompt)} tokens)")
            check(e.get("gen_ids") == want_gen, f"greedy chat: tokens are `run`'s ({want_gen})")
            check(ch["message"]["content"] == text_of(want_gen or [], q8),
                  f"greedy chat: content is the tokens' text ({ch['message']['content']!r})")
            fin = "length" if len(want_gen or []) == N else "stop"
            check(ch.get("finish_reason") == fin, f"greedy chat: finish_reason {fin!r} ({ch.get('finish_reason')!r})")
            check(rep.get("usage") == {"prompt_tokens": len(want_prompt), "completion_tokens": len(want_gen or []),
                                       "total_tokens": len(want_prompt) + len(want_gen or [])},
                  f"greedy chat: usage {rep.get('usage')}")
            first_content = ch["message"]["content"]

        # Expect: 100-continue, and max_completion_tokens as max_tokens
        body2 = dict(body, max_completion_tokens=N)
        del body2["max_tokens"]
        st, h, b = http(srv.port, "POST", "/v1/chat/completions", body2, expect_continue=True)
        n_entries += 1
        e = srv.wait_entry(n_entries) or {}
        rep = jbody(b) or {}
        check(st == 200 and e.get("gen_ids") == want_gen,
              f"Expect: 100-continue and max_completion_tokens: same reply ({st})")
        check(e.get("cached") == len(want_prompt) - 1,
              f"same prompt again: {len(want_prompt) - 1} positions reused from the KV cache ({e.get('cached')})")

        # --- streaming ----------------------------------------------------
        st, h, b = chat(srv.port, dict(body, stream=True))
        n_entries += 1
        e = srv.wait_entry(n_entries) or {}
        ev = sse_events(b) if isinstance(b, bytes) else []
        check(st == 200 and h.get("content-type") == "text/event-stream" and ev[-1:] == ["[DONE]"],
              f"stream: 200 text/event-stream ending with data: [DONE] ({len(ev)} events)")
        chunks = [json.loads(x) for x in ev[:-1]]
        if chunks:
            text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            check(all(c.get("object") == "chat.completion.chunk" for c in chunks)
                  and chunks[0]["choices"][0]["delta"].get("role") == "assistant"
                  and len({c["id"] for c in chunks}) == 1,
                  "stream: chunk objects, one id, the first names the role")
            check(text == text_of(want_gen or [], q8) and e.get("gen_ids") == want_gen,
                  f"stream: the chunks add up to the non-streamed reply ({text!r})")
            last = chunks[-1]
            check(last["choices"][0].get("finish_reason") in ("length", "stop") and
                  all(c["choices"][0].get("finish_reason") is None for c in chunks[:-1]) and
                  last.get("usage", {}).get("completion_tokens") == len(want_gen or []),
                  f"stream: only the last chunk has finish_reason and usage ({last.get('usage')})")

        # --- the chat template ----------------------------------------------
        conv = [("system", "You are terse."), ("developer", "Answer in English."),
                ("user", "What is 2+2?"), ("assistant", "<think>\nadding\n</think>\n\nIt is 4."),
                ("user", "café \U0001F600 and \"quotes\"\n\ttab")]
        msgs = [{"role": r, "content": c} for r, c in conv]
        msgs[2]["content"] = [{"type": "text", "text": "What is "}, {"type": "text", "text": "2+2?"}]
        for think in (False, True):
            st, _, rep = chat(srv.port, {"messages": msgs, "max_tokens": 1, "temperature": 0,
                                         "enable_thinking": think})
            n_entries += 1
            e = srv.wait_entry(n_entries) or {}
            want = template(conv, think)
            check(st == 200 and e.get("prompt_ids") == want,
                  f"template: system, developer, text parts, assistant </think> stripped, UTF-8, "
                  f"enable_thinking={think} ({len(want)} tokens, {st})")
        raw_body = (b'{"messages":[{"role":"user","content":"caf\\u00e9 \\ud83d\\ude00 \\"q\\"\\n\\u0041"}],'
                    b'"max_tokens":1,"temperature":0}')
        st, _, _ = http(srv.port, "POST", "/v1/chat/completions", raw_body)
        n_entries += 1
        e = srv.wait_entry(n_entries) or {}
        check(st == 200 and e.get("prompt_ids") == template([("user", "café \U0001F600 \"q\"\nA")]),
              "template: \\u escapes and surrogate pairs decode to UTF-8")

        # --- prefix cache: extend the conversation ------------------------------
        base = [{"role": "user", "content": PROMPT}]
        longer = base + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more please"}]
        st, _, r1 = chat(srv.port, {"messages": base, "max_tokens": 1, "temperature": 0})
        n_entries += 1
        srv.wait_entry(n_entries)
        st, _, r2 = chat(srv.port, {"messages": longer, "max_tokens": 6, "temperature": 0})
        n_entries += 1
        e_cached = srv.wait_entry(n_entries) or {}
        p_short, p_long = template([("user", PROMPT)]), e_cached.get("prompt_ids") or []
        common = next((i for i in range(min(len(p_short), len(p_long))) if p_short[i] != p_long[i]),
                      min(len(p_short), len(p_long)))
        check(e_cached.get("cached") == common and common > 10,
              f"longer conversation: its shared prefix ({common} tokens) comes from the KV cache "
              f"({e_cached.get('cached')})")
        st, _, _ = chat(srv.port, {"messages": [{"role": "system", "content": "zzz"}], "max_tokens": 1,
                                   "temperature": 0})
        n_entries += 1
        srv.wait_entry(n_entries)
        st, _, r3 = chat(srv.port, {"messages": longer, "max_tokens": 6, "temperature": 0})
        n_entries += 1
        e_fresh = srv.wait_entry(n_entries) or {}
        check(e_fresh.get("cached", 99) < common and e_fresh.get("gen_ids") == e_cached.get("gen_ids")
              and (r3 or {}).get("choices") == (r2 or {}).get("choices"),
              f"the same request with little cached ({e_fresh.get('cached')}): the same tokens")

        # --- sampling ---------------------------------------------------------
        samp = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 16, "temperature": 1.0,
                "top_p": 0.95}
        gens = []
        for seed in (1234, 1234, 1, 2, 3):
            st, _, rep = chat(srv.port, dict(samp, seed=seed))
            n_entries += 1
            gens.append((srv.wait_entry(n_entries) or {}).get("gen_ids"))
        check(gens[0] is not None and gens[0] == gens[1], "seed 1234 twice: the same tokens")
        check(len({tuple(g or []) for g in gens[1:]}) > 1, "seeds 1234, 1, 2, 3: not all the same tokens")
        st, _, rep = chat(srv.port, {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 3})
        n_entries += 1
        e = srv.wait_entry(n_entries) or {}
        check(st == 200 and len(e.get("gen_ids", [])) <= 3 and (rep or {}).get("usage", {}).get(
            "completion_tokens") == len(e.get("gen_ids", [])),
              f"no seed, default temperature: {len(e.get('gen_ids', []))} tokens of at most 3")

        # --- busy: /health and a second chat while one generates -----------------
        long_req = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 1500, "temperature": 0}
        result = {}
        t = threading.Thread(target=lambda: result.update(r=chat(srv.port, long_req)))
        t.start()
        saw_busy = False
        deadline = time.time() + 30
        while time.time() < deadline and t.is_alive():
            st, _, b = http(srv.port, "GET", "/health", timeout=10)
            if st == 200 and jbody(b) == {"status": "busy"}:
                saw_busy = True
                break
            time.sleep(0.05)
        check(saw_busy, "/health during a generation: {\"status\":\"busy\"}")
        if saw_busy:
            st, h, b = http(srv.port, "POST", "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "x"}]}, timeout=10)
            e = (jbody(b) or {}).get("error", {})
            check(st == 429 and h.get("retry-after") == "1" and e.get("type") == "server_busy",
                  f"chat during a generation: 429, Retry-After: 1 ({st}, {e.get('type')!r})")
        t.join(600)
        st, _, rep = result.get("r", (None, None, None))
        n_entries += 1
        e = srv.wait_entry(n_entries) or {}
        check(st == 200 and (rep or {}).get("usage", {}).get("completion_tokens") == len(e.get("gen_ids", [-1])),
              f"the long request still completes ({st}, {len(e.get('gen_ids', []))} tokens)")

        # --- a client that goes away ------------------------------------------
        s = socket.create_connection(("127.0.0.1", srv.port), timeout=60)
        gone = json.dumps(dict(long_req, stream=True)).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(gone) + gone)
        got = b""
        while b"data: " not in got:                # the role chunk: generation has begun
            chunk = s.recv(4096)
            if not chunk:
                break
            got += chunk
        s.close()
        n_entries += 1
        e = srv.wait_entry(n_entries) or {}
        check(e.get("gone") is True and len(e.get("gen_ids", [])) < 1500,
              f"client closes a stream: generation stops ({len(e.get('gen_ids', []))} of 1500 tokens)")
        st, _, b = http(srv.port, "GET", "/health")
        check(st == 200 and jbody(b) == {"status": "ok"}, "and the server is idle again")
    finally:
        srv.stop()

    # --- options: API key, small context, defaults -------------------------------
    keyfile = os.path.join(a.work, "serve-test.key")
    with open(keyfile, "w") as f:
        f.write("sk-test-123\n")
    ctx = 48
    srv = Server(cmd, model, a.work, "opts", "--api-key-file", keyfile, "--ctx", str(ctx),
                 "--max-tokens", "5", "--temp", "0", "-v")
    n_entries = 0
    try:
        auth = {"Authorization": "Bearer sk-test-123"}
        req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 50}
        for hdrs, what in [({}, "no key"), ({"Authorization": "Bearer sk-test-124"}, "wrong key"),
                           ({"Authorization": "Bearer sk-test-12"}, "a prefix of the key"),
                           ({"Authorization": "Basic sk-test-123"}, "not Bearer")]:
            st, _, b = http(srv.port, "POST", "/v1/chat/completions", req, headers=hdrs)
            check(st == 401 and (jbody(b) or {}).get("error", {}).get("code") == "invalid_api_key",
                  f"--api-key-file, {what}: 401 invalid_api_key ({st})")
        st, _, _ = http(srv.port, "GET", "/v1/models")
        check(st == 401, f"--api-key-file: /v1/models needs the key too ({st})")
        st, _, b = http(srv.port, "GET", "/health")
        check(st == 200, f"--api-key-file: /health does not ({st})")

        st, _, rep = chat(srv.port, req, headers=auth)
        n_entries += 1
        e = srv.wait_entry(n_entries) or {}
        want = run_greedy("hi", 5)
        check(st == 200 and e.get("gen_ids") == want and (rep or {}).get("usage", {}).get("completion_tokens")
              == len(want or []), f"right key: 200; --max-tokens 5 caps max_tokens 50, --temp 0 is greedy ({st})")

        long_prompt = " ".join(["word"] * 200)
        st, _, rep = chat(srv.port, {"messages": [{"role": "user", "content": long_prompt}]}, headers=auth)
        e = (rep or {}).get("error", {})
        check(st == 400 and e.get("code") == "context_length_exceeded",
              f"prompt longer than --ctx {ctx}: 400 context_length_exceeded ({st}, {e.get('code')!r})")

        k = 1                                       # a prompt 2..3 positions short of the context
        while len(template([("user", " ".join(["ab"] * (k + 1)))])) <= ctx - 2:
            k += 1
        fill = " ".join(["ab"] * k)
        p_len = len(template([("user", fill)]))
        st, _, rep = chat(srv.port, {"messages": [{"role": "user", "content": fill}]}, headers=auth)
        n_entries += 1
        e = srv.wait_entry(n_entries) or {}
        use = (rep or {}).get("usage", {})
        room = ctx - p_len
        check(st == 200 and use.get("prompt_tokens") == p_len and
              use.get("completion_tokens", 99) <= min(5, room + 1),
              f"prompt of {p_len} in a {ctx}-position context: at most {min(5, room + 1)} tokens ({use})")
    finally:
        srv.stop()

    print(f"\n{'OK' if failures == 0 else 'FAILED'}: {failures} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
