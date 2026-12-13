# Contributing to rpi-llm

Thanks for looking. A few things keep this project workable:

## Ground rules

- **Assembly only** for anything that runs: `src/` and `bm/` are GNU `as`
  AArch64. Python is for tests, references and tools.
- **ARMv8.0 by default.** The build uses `-march=armv8-a` so nothing a Pi 3
  (Cortex-A53) cannot run gets in. Faster paths for newer cores (`SDOT` on
  the Pi 5) are welcome as separate, selectable code.
- **Same numbers for any thread count.** Parallel work splits rows by thread
  id; do not introduce reductions whose order depends on the thread count.
- **The emulator first.** Bare-metal changes must pass `make test-baremetal`
  in qemu before anyone puts them on a board.

## Before a pull request

```bash
make test             # Linux suites under qemu-aarch64
make test-baremetal   # the kernel in qemu raspi3b
```

Both must pass. If you change behaviour, add a check for it in `tests/`.

## Benchmarks from your board

Run `scripts/bench-pi.sh` on the Pi (Raspberry Pi OS 64-bit) and add the
summary as `results/<board>-<date>.md`. Say how it was powered and cooled:
both change the numbers (see `results/pi5-2026-12-12.md`).

## Reporting a bare-metal problem

A photo of the screen where it stopped is the most useful thing; the boot
messages show each step. The serial console (GPIO 14/15, 115200 baud,
3.3 V) shows the same text. Also say which board, which power supply, and
what is plugged into USB.
