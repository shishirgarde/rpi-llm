<div align="center">

# rpi-llm

### A Qwen3 chat that boots straight off the SD card. No Linux, no libc, no C.

**A Qwen3 inference engine written in pure AArch64 assembly for the Raspberry Pi 3 Model B.**
It runs as a 42 KB static Linux binary with an OpenAI-compatible HTTP API, or as a
53 KB bare-metal `kernel8.img` that takes a Raspberry Pi 3B from power-on to a
chat on the HDMI screen, typed on a USB keyboard, with **no operating system at all**.

<i>Inspired by <a href="https://github.com/alesha-pro/llm.asm">llm.asm</a> by Alexey Fateev.</i>

[![Architecture](https://img.shields.io/badge/arch-AArch64%20(ARMv8.0)%20assembly-38bdf8?style=flat-square)](src/)
[![Boot](https://img.shields.io/badge/boot-bare%20metal%20%7C%20no%20OS-4ade80?style=flat-square)](bm/)
[![Dependencies](https://img.shields.io/badge/runtime%20deps-0%20libc%20%C2%B7%200%20C-22d3ee?style=flat-square)](Makefile)
[![Model](https://img.shields.io/badge/model-Qwen3--0.6B%20Q4__K%20%2F%20Q8__0-a78bfa?style=flat-square)](#2-get-a-model)
[![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square)](LICENSE)

[Bare metal](#bare-metal-the-pi-boots-into-a-chat) · [Performance](#measured-performance) · [Architecture](#architecture) · [Quick start](#quick-start) · [HTTP API](#http-server-openai-compatible) · [Boards](#which-raspberry-pi) · [Layout](#repository-layout) · [Credits](#credits)

<img src="assets/chat-1080p.png" alt="rpi-llm's bare-metal chat screen at 1920x1080: a chat box with a conversation about the Raspberry Pi, and a side panel with temperature, clock, memory, speed graph and system info" width="900" />

<sub><i>The bare-metal chat at <code>1920x1080</code>. This conversation ran on a real Pi 3B at <b>2.95 tok/s</b>; the image is the same conversation replayed in qemu's <code>raspi3b</code> model (replies are greedy, so they are identical), because a photo of a monitor is not readable. The side panel shows qemu's values.</i></sub>

</div>

> [!IMPORTANT]
> **Built for the Raspberry Pi 3 Model B.** The bare-metal kernel talks to the Pi 3B's own hardware (BCM2837: its USB controller, mailbox, interrupt and timer layout) and has only been tested on a Pi 3B. It may not work on any other model, including close relatives like the 3B+. The Linux binary is more portable and has also run on a Pi 5, but the Pi 3B is the only supported board. See [Which Raspberry Pi?](#which-raspberry-pi)

> [!NOTE]
> **This project is mostly vibe-coded.** Almost all of the assembly, tests and docs were written by an AI coding assistant (Claude Code) working from my direction, prompts and testing on real hardware; I did not write most of it by hand. It is checked by the test suites (a numpy reference model, Hugging Face's tokenizer, qemu boots) and runs on a real Pi 3B, but it has not had a line-by-line human review. Treat it as an experiment, not as reference-quality assembly.

---

## What it is

<table>
<tr>
<td width="50%" valign="top">

### On Linux: one static binary
- **`rpi-llm run`** answers a prompt with Qwen3's chat template, greedy.
- **`rpi-llm serve`** is an OpenAI-compatible HTTP server (`/v1/chat/completions`, streaming, sampling, API key) with a **prefix KV cache**, so a resent system prompt or chat history costs nothing.
- **Q8_0, Q4_0 and Q4_K** weights (and mixed files), NEON kernels written for the Cortex-A53 (ARMv8.0: no `SDOT`, no LSE atomics).
- **All cores** through a `clone` + `futex` thread pool. Results are **bit-identical for any thread count**.
- Weights are `mmap`ed from the file; no allocator, no libc, raw syscalls.

</td>
<td width="50%" valign="top">

### Bare metal: the Pi boots into a chat
- **`kernel8.img`**: the GPU firmware loads it and the model (as an initramfs), and it boots to a chat in a few seconds.
- Its own **USB host driver** (DWC2, through the Pi's hub, split transactions), **USB keyboard**, **framebuffer console** with ANSI colours and word wrap, **MMU and caches**, **all four cores**.
- A chat-app screen: header, chat box, and a live side panel with **SoC temperature, clock, under-voltage state, memory, tokens/s graph, context use**.
- The same engine as the Linux build, assembled a second time with `BAREMETAL=1`.
- `Esc` stops a reply; `/reset`, `/max N`, `/gen`, `/cores N`, `/help`.

</td>
</tr>
</table>

About 14,600 lines of assembly in total (`src/` engine and server, `bm/` the bare-metal OS), tested against a numpy reference and Hugging Face's tokenizer, everything in qemu first.

---

## Measured performance

Qwen3-0.6B, greedy, 4 cores. `q4_k-e4` is Q4_K with a Q4_0 embedding table (345 MB); `q4_k` keeps a Q8_0 embedding (423 MB).

| Board | Mode | Model | Prompt (tok/s) | Generation (tok/s) | Notes |
|---|---|---|---:|---:|---|
| **Raspberry Pi 5** (8 GB, 2.4 GHz) | Linux | `q4_k-e4` | **39** | **27-28** | sustained, 8 runs back to back, no throttling ([results](results/pi5-2026-12-12.md)) |
| Raspberry Pi 5 | Linux | `q4_k` | 38 | 24.5-26 | same binary as the Pi 3, no `SDOT` yet |
| **Raspberry Pi 3B** (1 GB, 1.2 GHz) | Linux | `q4_k-e4` | 6.94 | **4.29** | ([results](results/pi3b-2026-12-11.md)) |
| Raspberry Pi 3B | Linux | `q4_k` | 6.96 | 4.02 | |
| Raspberry Pi 3B | Linux | `q8_0` | 4.07 | 2.92 | 643 MB: fits, with little room left |
| **Raspberry Pi 3B** | **bare metal** | `q4_k-e4` | 4.14 | **2.95** (peak 5.33) | ARM clock left at **600 MHz** by the firmware (see [roadmap](#roadmap)) |
| qemu `raspi3b` | bare metal | `q4_k-e4` | 1.3-1.7 | 1.1-1.35 | emulated, depends on the PC |

Single-thread to four-thread scaling on the Pi 3B is 2.6x for generation. The prefix cache reused 145 of 160 prompt tokens on a repeated HTTP request.

Things learned measuring them: the first run after boot reads the model from the SD card while it processes the prompt (prompt speed 15 instead of 38 tok/s on the Pi 5); a 5 V / 3 A supply under-volts a Pi 5 on four cores; and a bare Pi 5 reaches 85 °C and throttles within a minute. A case or heatsink fixes that.

---

## Architecture

```mermaid
flowchart LR
    subgraph Linux["Linux: build/rpi-llm (static ELF)"]
        MAIN["main.s<br/>run / serve / tokenize"] --> TOK["tokenizer.s + pretok.s<br/>BPE, Qwen2 pre-tokenizer"]
        MAIN --> SRV["serve.s + json.s<br/>HTTP, OpenAI API, SSE, prefix cache"]
        TOK --> TF
        SRV --> TF
        TF["transformer.s<br/>Qwen3 forward, KV cache, RoPE, GQA"] --> MM["matmul.s + math.s<br/>Q8_0 / Q4_0 / Q4_K NEON kernels"]
        TF --> POOL["threads.s<br/>clone + futex pool"]
    end
    subgraph Bare["Bare metal: build/kernel8.img"]
        FW["GPU firmware<br/>kernel + model initramfs"] --> BOOT["boot.s + mmu.s<br/>EL2 to EL1, MMU, caches"]
        BOOT --> SMP["smp.s<br/>4 cores, spin table"]
        BOOT --> USB["usb.s + kbd.s<br/>DWC2 host, hub, HID keyboard"]
        BOOT --> FB["fb.s + ui.s<br/>framebuffer, console, side panel"]
        BOOT --> LLM["llm.s<br/>chat loop over the same engine"]
    end
    MM -. "same sources, --defsym BAREMETAL=1" .-> LLM
```

<details>
<summary><b>Design notes</b></summary>

- **Cortex-A53 first.** The kernels use only ARMv8.0 NEON: Q4_K and Q4_0 weights are unpacked to int8 and multiplied with widening `smull`/`sadalp`, the activations quantized to Q8 once per matrix-vector product. The assembler runs with `-march=armv8-a`, so nothing a Pi 3 cannot execute gets in.
- **Deterministic threading.** Every parallel job splits rows statically by thread id, so the floating-point summation order never depends on the thread count: `-t 1` and `-t 4` give the same logits bit for bit. The tests check 1 to 8 threads.
- **Memory.** The model is `mmap`ed read-only; the KV cache is one anonymous mapping that grows as positions are used (224 KiB per position for Qwen3-0.6B, f32). On bare metal the context is the longest that fits in what's left of RAM, up to 2048.
- **One engine, two worlds.** `math.s`, `matmul.s`, `transformer.s`, `tokenizer.s`, `pretok.s`, `sample.s` and `model.s` are assembled twice. With `BAREMETAL=1`, `mmap` becomes a bump allocator and the thread pool's futexes become `ldaxr`/`stlxr` counters with `WFE`/`SEV`.
- **The model file.** llm.asm's `.asmbin` format (v4, fp16 scales), exported from Hugging Face weights with llm.asm's own exporter.
- **Bare-metal boot.** The firmware loads `kernel8.img` at `0x80000` and the model as an initramfs at `0x08000000`; the device tree gives the model's exact length. Core 0 drops from EL2 to EL1, builds the page tables (framebuffer non-cacheable), and starts the other cores through the spin table. USB DMA and mailbox buffers are cleaned and invalidated by hand.
- **Screen.** 8x8 font scaled to the resolution, ANSI SGR colours, word wrap, a 28-column side panel when the screen has at least 72x30 cells. Sensor values come from the firmware's mailbox (temperature, measured clock, throttled flags), each checked for an answer.

</details>

---

## Quick start

### 1. Build and test (Windows + WSL, or any x86-64 Linux)

```bash
sudo apt install binutils-aarch64-linux-gnu qemu-user qemu-system-arm python3-numpy python3-venv
make                  # build/rpi-llm and build/kernel8.img
make test             # fetches llm.asm at a pinned commit, runs the Linux suites under qemu-aarch64
make test-baremetal   # boots kernel8.img in qemu's raspi3b: console, USB keyboard, screen, the model
```

The tests need no real model: they fabricate small random-weight Qwen3 checkpoints with llm.asm's `make_synth_hf.py`, export them in every format, and compare logits, generated tokens and text against a numpy reference (`tests/reference.py`) and Hugging Face's tokenizer.

<details>
<summary><b>What the suites check</b></summary>

`make test` creates `.venv` (system numpy plus `tokenizers==0.23.3`, the reference tokenizer) on first use, then runs five suites: `test-info` (model loading and rejection of corrupt files), `test-math` (the math and Q8_0 / Q4_0 / Q4_K kernels, the sampler and the JSON code against numpy and Python, plus a thread pool stress test), `test-tokenizer` (token ids against Hugging Face's tokenizer, and round trips), `test-forward` (logits and greedy generation against the numpy reference, identical results for 1-8 threads) and `test-serve` (the HTTP server end to end over local sockets).

`make test-baremetal` (164 checks) boots the kernel in `qemu-system-aarch64 -M raspi3b`, types on the serial port and on an emulated USB keyboard, reads the screen back through QMP and decodes it with the font, and checks that the bare-metal engine gives exactly the Linux build's tokens on 1-4 cores for every synthetic model. Screenshots land in `build/test/screens/`.

</details>

### 2. Get a model

Qwen3-0.6B from Hugging Face in `models/Qwen3-0.6B` (`config.json`, `tokenizer.json`, `model.safetensors`), then:

```bash
make upstream               # llm.asm, for its exporter
scripts/export-qwen3.sh     # models/qwen3-0.6b-{q8_0,q4_k,q4_k-e4}.asmbin
.venv/bin/python tests/check_real_model.py --bin build/rpi-llm --hf models/Qwen3-0.6B \
    --runner qemu-aarch64 models/qwen3-0.6b-*.asmbin    # tokenizer, logits, an answer
```

### 3. Run it on a Pi under Linux (Raspberry Pi OS **64-bit**)

```bash
scp build/rpi-llm models/qwen3-0.6b-q4_k-e4.asmbin pi@<pi>:
ssh pi@<pi> './rpi-llm run qwen3-0.6b-q4_k-e4.asmbin "What is a Raspberry Pi?"'
ssh pi@<pi> './rpi-llm serve qwen3-0.6b-q4_k-e4.asmbin --host 0.0.0.0'   # OpenAI API on :8080
```

`make CROSS=` builds natively on the Pi. `scripts/bench-pi.sh` runs the full benchmark (1-4 threads, every model, HTTP with the prefix cache, temperature and throttling recorded, optionally llama.cpp on the same board).

### 4. Bare metal in the emulator

```bash
make emu MODEL=models/qwen3-0.6b-q4_k-e4.asmbin   # a 1280x800 window with a USB keyboard; type a question
```

Click into the window and type: that is the emulated Pi's USB keyboard (US layout). The terminal running `make emu` is the serial port; typing there works too.

### 5. Bare metal on a real Raspberry Pi 3B

Two ways, both in [docs/first-boot.md](docs/first-boot.md):

- **A spare SD card:** `make sdcard` fills `build/sdcard/` with `config.txt`, the kernel, the model and the GPU firmware (which you supply, see [firmware/README.md](firmware/README.md)). Copy it onto a FAT32 card.
- **Your Raspberry Pi OS card, dual boot:** [`tools/pi-dualboot.sh`](tools/pi-dualboot.sh) puts `rpillm8.img` and the model next to Linux's files and adds `include rpillm.txt` to `config.txt`. An empty `rpillm.txt` boots Linux; `pi-dualboot.sh chat` fills it and the next boot is the chat. To get back, empty `rpillm.txt` from any PC. `pi-dualboot.sh uninstall` restores `config.txt` byte for byte.

Expect a rainbow square, 20-40 seconds of black while the firmware loads the 345 MB model, a second of boot messages, then the chat. The console is also on the serial pins (GPIO 14/15, 115200 baud, 3.3 V only).

---

## Bare metal: using the chat

<p align="center">
<img src="assets/pi3b-real-hardware.jpg" alt="Photo of the monitor connected to a real Raspberry Pi 3B running the bare-metal chat, cleaned up" width="720" />
<br />
<sub><i>The real Pi 3B: a photo of the monitor, cleaned up to remove the camera's blurry picture. The cleanup changed a few characters (for example <code>rpi-11m</code>, <code>automaation</code>); the screen itself showed them correctly. 2.95 tok/s, 62.3 °C, ARM clock 600 MHz, 3 USB devices.</i></sub>
</p>

| Key / command | Does |
|---|---|
| type, `Enter` | send a message; the conversation stays in the KV cache, so a new message only reads its own tokens |
| `Esc` or `Ctrl-C` | stop the reply |
| `/reset` | new conversation |
| `/max N` | longest reply (512 at boot) |
| `/gen <text>` | raw continuation, no chat template (like `rpi-llm run --raw`) |
| `/cores N` | use 1-4 cores |
| `/help` | the list |

After each reply a dim status line shows `[tokens, tok/s | prompt tokens read | context used]`. The side panel (on screens of at least 72x30 characters, so 1280x800 and 1080p) updates once a second, also while the model generates. The font is ASCII; other characters show as `?` on screen (the serial port gets UTF-8).

---

## Linux usage

```bash
M=models/qwen3-0.6b-q8_0.asmbin
rpi-llm run $M "What is a Raspberry Pi?"          # answer, greedy, up to 256 tokens
rpi-llm run $M -n 64 --ctx 1024 --think "Why?"    # options before or after the prompt
echo "Once upon a time" | rpi-llm run $M --raw    # no chat template, prompt from stdin
rpi-llm info $M
rpi-llm tokenize $M "Hello world"                 # prints comma-separated ids
echo "Hello world" | rpi-llm tokenize $M
rpi-llm detokenize $M 9707,1879                   # prints the text
rpi-llm logits $M 9707,1879 > logits.f32          # raw f32 logits of every position
```

`run` options: `-t N` (threads, 1–8, default one per CPU; `logits` takes it
too), `-n N` (at most N new tokens, default 256), `--ctx N` (KV
cache positions, default 2048 and at most the model's `max_seq_len`), `--raw`
(no chat template), `--think` (leave thinking on; by default the prompt ends
with an empty `<think></think>` block, like `enable_thinking=False`), `-v`
(print the prompt and generated token ids to stderr). The answer goes to
stdout; token counts and speed go to stderr. Generation stops at an
end-of-sequence token, after N tokens, or when the context is full.

Memory: the weights are mapped from the file, and the KV cache (f32) grows
as positions are used: for Qwen3-0.6B, 224 KiB per position (K and V, each
28 layers × 8 KV heads × 128 × 4 bytes), so 224 MiB at 1024 positions. A
Q8_0 Qwen3-0.6B (about 640 MB) plus a long context does not fit the Pi 3's
1 GB; Q4 weights take about 0.56 bytes per weight instead of 1.06. Export one
with upstream's `export_weights.py --quant q4_k` (or `q4_0`, optionally
`--embed-quant q4_0` for a tied embedding, and `--q8-keep` groups to keep
some projections at Q8_0).

`tokenize` reads the text from the argument or, without one, from stdin (up to
1 MiB). It does not apply NFC normalization or recognize special tokens such as
`<|im_start|>` written as text.

---

## HTTP server (OpenAI-compatible)

```bash
rpi-llm serve $M                                  # http://127.0.0.1:8080
rpi-llm serve $M --host 0.0.0.0 --port 8080 --ctx 1024 --api-key-file key.txt

curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "system", "content": "Be brief."},
               {"role": "user", "content": "What is a Raspberry Pi?"}],
  "max_tokens": 128, "stream": true}'
```

Any OpenAI client works with `base_url="http://<pi>:8080/v1"` (the `model`
field is accepted and ignored).

| Endpoint | Answer |
|---|---|
| `GET /health` | `{"status":"ok"}`, or `{"status":"busy"}` while a request generates |
| `GET /v1/models` | the loaded model; its id is the file name without `.asmbin` |
| `POST /v1/chat/completions` | a `chat.completion`, or with `"stream": true` server-sent `chat.completion.chunk`s ending in `data: [DONE]` |

Request fields: `messages` (roles `system`, `developer` (treated as system),
`user`, `assistant`; `content` a string or a list of `{"type":"text"}`
parts), `max_tokens` or `max_completion_tokens`, `temperature` (0–2, 0 is
greedy), `top_p` (0–1), `seed` (same seed, same reply), `stream`, and the
non-standard `enable_thinking` (default false, as with `run`). Other fields
are ignored. The reply has `finish_reason` `"stop"` (end-of-sequence token)
or `"length"` (`max_tokens` or the context ran out), and `usage` (in the
last chunk when streaming). Prompts use Qwen3's chat template exactly as
Hugging Face renders it; an earlier assistant turn keeps only the text after
its last `</think>`.

`serve` options: `--host IP` (default `127.0.0.1`; `0.0.0.0` for the LAN),
`--port N` (8080), `--ctx N` and `-t N` (as for `run`), `--max-tokens N`
(a cap on every request's `max_tokens`; without it, a request that gives
none runs to an end-of-sequence token or a full context), `--temp T`
(default temperature, 0.7) and `--top-p P` (0.8; these defaults are
Qwen3's for non-thinking mode), `--api-key-file F` (require
`Authorization: Bearer <key>`, the key being the file's contents without
trailing whitespace; `/health` stays open), `-v` (log token ids).
Each request is logged to stderr with its prompt and generation speed and
how many prompt positions came from the cache.

How it behaves:
- **One request at a time**, using all threads. While it generates, other
  connections get `429` with `Retry-After: 1` straight away.
- **Prefix cache**: the KV cache of the last request is kept, and a request
  whose prompt starts with the same tokens (same system prompt, a
  conversation that grew by one turn) only computes the new part.
- A client that disconnects stops its generation.
- Limits: headers 8 KiB (`431`), body 64 KiB (`413`), `Content-Length`
  required (chunked bodies get `411`), prompt plus at least one token must
  fit in `--ctx` (else `400 context_length_exceeded`). Errors are OpenAI-style
  `{"error": {"message", "type", "code"}}` objects.
- No TLS and no request queue: put a reverse proxy in front for anything
  beyond a trusted network.

Exit status: 0 OK, 1 bad or unsupported model file, or bad input (prompt
too long for the context, input over 1 MiB), or `serve` cannot listen or
read its key file, 2 usage error or bad id list.

---

## Which Raspberry Pi?

**This project targets the Raspberry Pi 3 Model B only.** Everything else in this table is untested or an estimate and may not work. The Linux binary is plain ARMv8.0, so it has a good chance on other 64-bit Pis; the bare-metal kernel's drivers are written for the Pi 3B's chip and will not run on a Pi 4 or 5.

| Board | Chip | Linux binary | Bare-metal kernel |
|---|---|---|---|
| **Pi 3B** | BCM2837 | **supported, tested** | **supported, tested** |
| Pi 3B+ | BCM2837B0 | untested, likely | untested, may not work (different USB hub chip, own `.dtb`) |
| Pi 2 v1.2 | BCM2837 | untested, likely | untested, may not work |
| Zero 2 W | RP3A0 | untested, likely | will not work as is: 512 MB RAM, no USB hub |
| Pi 4 / 400 | BCM2711 | untested, likely | does not work: needs a port (peripheral base, GIC, xHCI USB over PCIe) |
| Pi 5 | BCM2712 + RP1 | ran once (27-28 tok/s), not supported | does not work: USB and UART sit behind RP1 on PCIe |
| Pi 1, Zero, Zero W, Pi 2 v1.1 | 32-bit | no | no |

---

## Repository layout

| Path | What's there |
|---|---|
| [`src/`](src/) | the engine and the Linux program: `model.s` (file checks), `math.s` (RMSNorm, RoPE, softmax, SiLU), `matmul.s` (Q8_0 / Q4_0 / Q4_K kernels), `transformer.s` (forward pass, KV cache), `tokenizer.s` + `pretok.s` (BPE), `sample.s`, `threads.s`, `run.s`, `json.s`, `serve.s`, `io.s`, `main.s` |
| [`bm/`](bm/) | the bare-metal kernel: `boot.s`, `mmu.s`, `smp.s`, `uart.s`, `fdt.s`, `usb.s`, `kbd.s`, `fb.s`, `ui.s`, `font8x8.s`, `llm.s`, `main.s`, plus `config.txt` and `rpillm.txt` for the SD card |
| [`include/`](include/) | shared constants: syscalls, the `.asmbin` header, transformer state, USB, framebuffer |
| [`tests/`](tests/) | numpy reference model and the test suites (Linux and bare metal) |
| [`scripts/`](scripts/) | `export-qwen3.sh` (Hugging Face to `.asmbin`), `bench-pi.sh` (the Pi benchmark) |
| [`tools/`](tools/) | `pi-dualboot.sh`: Linux and the chat on one SD card |
| [`docs/`](docs/) | [`first-boot.md`](docs/first-boot.md): the real-hardware checklist |
| [`results/`](results/) | measured runs on the Pi 3B and Pi 5 |
| [`assets/`](assets/) | screenshots |
| [`PLAN.md`](PLAN.md) | the design and every milestone as it was done, with what each one found |

---

## Limitations

- **A 0.6B model at 4 bits makes things up.** "The capital of South Africa is Sulawie" comes from quantization, not the engine: the numpy reference gives the same answer from the same file, and the full-precision weights say Pretoria.
- The model's Markdown (`**bold**`, `###`) is shown as raw text.
- Bare metal runs at **600 MHz** on the Pi 3B: with no OS governor, the firmware leaves the ARM clock at its minimum.
- The bare-metal screen font is ASCII only; there is no network on bare metal.
- `serve` handles one request at a time (others get `429`), and has no TLS.

## Roadmap

- [ ] Raise the ARM clock on bare metal (mailbox "set clock rate", or `force_turbo=1`), roughly 2x on the Pi 3B.
- [ ] An `SDOT` build for the Pi 5 (Cortex-A76, ARMv8.2): int8 dot products in one instruction.
- [ ] Bigger Qwen3 models on the Pi 5's 8 GB (1.7B, 4B: same architecture, same exporter).
- [ ] Render the model's Markdown on the bare-metal screen.
- [ ] Bare metal on the Pi 3B+ and Zero 2 W; then a Pi 4 / Pi 5 port (USB is the big part).
- [ ] llama.cpp on the same boards, for comparison.

---

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Results from other boards are especially useful: run `scripts/bench-pi.sh` and add the summary to `results/`.

## Credits

- **How it was made:** mostly vibe-coded with Claude Code (see the note at the top); [PLAN.md](PLAN.md) is the record of each milestone as it was built and tested.

- **[llm.asm](https://github.com/alesha-pro/llm.asm)** by Alexey Fateev (MIT): the idea, the `.asmbin` model format, the weight exporter and test-model generator this project uses, and the 8x8 font table. rpi-llm is its Raspberry Pi counterpart, written from scratch for AArch64.
- **[Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B)** by the Qwen team (Apache 2.0).
- **[font8x8](https://github.com/dhepper/font8x8)** by Daniel Hepper (public domain).

## License

[MIT](LICENSE). Model weights and the Raspberry Pi firmware are not included and keep their own licences.
