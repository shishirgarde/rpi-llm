#!/usr/bin/env python3
"""
test_baremetal.py - kernel8.img (Phase 2) booted in qemu's Raspberry Pi 3B
model, driven over its serial port (PL011 UART0, qemu's -serial stdio).

Checks: the banner, the drop to EL1 from the level the board starts in,
the console commands, line editing (backspace, an over-long line), and the
exception path (`brk` is reported with the right syndrome and returns), and
the MMU: caches on, and every protection rule of `prot`.

The HDMI console: qemu's screen is read back (QMP screendump) and decoded
cell by cell with the kernel's own font; it must show exactly what the serial
output draws on a terminal of the same size (wrapping, scrolling, backspace),
with the cursor bar under the right cell. Screenshots go to --shots.

USB: boots with qemu's hub, keyboard and mouse attached in several layouts
(on qemu's DWC2 controller, the Pi's) and checks the device tree the kernel
prints, including running out of addresses without hanging.

Keyboard: qemu's USB keyboard is typed on through QMP (real key presses and
releases, not serial bytes): commands, Shift, Caps Lock, the number pad,
Backspace, key repeat while a key is held, typing while the serial port is
also used, and the screen showing the same.

Model: the Phase 1 engine inside the kernel. Each synthetic model of
test_forward.py goes in as the initramfs; `gen -v` must give the same prompt
tokens, generated tokens and text as `rpi-llm run --raw -v -t 1` on Linux.
Also: the device tree's /chosen initrd address (a hand-made DTB with the model
put elsewhere), a truncated initramfs, broken model files, and no model.

Usage: test_baremetal.py --kernel build/kernel8.img [--qemu qemu-system-aarch64]
"""

import argparse
import json
import os
import re
import shutil
import socket
import struct
import tempfile
import subprocess
import sys
import threading
import time
import zlib

import numpy as np

from common import export, make_synth, runner_cmd
from test_forward import MODELS

PROMPT = b"you>\x1b[0m "                          # "you> ", coloured
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
failures = 0


def check(cond, what):
    global failures
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        failures += 1
    return cond


class Board:
    """qemu -M raspi3b with the UART on stdin/stdout."""

    def __init__(self, qemu, kernel, extra=()):
        self.tmp = tempfile.mkdtemp(prefix="rpi-bm-")       # unix sockets need a Linux filesystem
        self.qmp_path = os.path.join(self.tmp, "qmp")
        self.p = subprocess.Popen([qemu, "-M", "raspi3b", "-kernel", kernel, "-serial", "stdio",
                                   "-display", "none", "-monitor", "none",
                                   "-qmp", f"unix:{self.qmp_path},server=on,wait=off", *extra],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.buf = b""
        self.log = b""                                      # everything the board printed
        self.qmp = None
        self.lock = threading.Lock()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        while True:
            b = self.p.stdout.read1(4096)
            if not b:
                return
            with self.lock:
                self.buf += b
                self.log += b

    def until(self, marker=PROMPT, timeout=10):
        """Output up to and including the next marker (None on timeout)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                i = self.buf.find(marker)
                if i >= 0:
                    out, self.buf = self.buf[:i + len(marker)], self.buf[i + len(marker):]
                    return ANSI.sub("", out.decode(errors="replace")).replace("\r\n", "\n")
            time.sleep(0.01)
        return None

    def cmd(self, line, raw=False):
        """Type a line (Enter = CR, as a terminal sends it); its output up to the next prompt."""
        self.p.stdin.write(line if raw else line.encode() + b"\r")
        self.p.stdin.flush()
        return self.until() or ""

    def _qmp(self, cmd, **args):
        if self.qmp is None:
            for _ in range(100):
                try:
                    s = socket.socket(socket.AF_UNIX)
                    s.connect(self.qmp_path)
                    break
                except OSError:
                    time.sleep(0.05)
            self.qmp = s.makefile("rwb")
            self.qmp.readline()                             # greeting
            self._qmp("qmp_capabilities")
        self.qmp.write(json.dumps({"execute": cmd, "arguments": args}).encode() + b"\n")
        self.qmp.flush()
        while True:
            r = json.loads(self.qmp.readline())
            if "return" in r or "error" in r:
                return r

    def key(self, *names, hold=None):
        """Press keys together (qcode names, e.g. "shift", "a"), then release."""
        args = {"keys": [{"type": "qcode", "data": n} for n in names]}
        if hold:
            args["hold-time"] = hold
        r = self._qmp("send-key", **args)
        if "error" in r:
            raise RuntimeError(r["error"])
        time.sleep((hold or 100) / 1000 + 0.06)             # let it be released and polled

    def type(self, text):
        """Type text on the USB keyboard (US layout)."""
        for ch in text:
            self.key(*QCODES[ch]) if ch in QCODES else self.key(ch.lower()) if not ch.isupper() \
                else self.key("shift", ch.lower())

    def screen(self):
        """The display as (width, height, rows of RGB bytes)."""
        path = os.path.join(self.tmp, "screen.ppm")
        r = self._qmp("screendump", filename=path)
        if "error" in r:
            raise RuntimeError(r["error"])
        data = open(path, "rb").read()
        tok, pos = [], 0
        while len(tok) < 4:                                 # P6 width height maxval
            m = re.compile(rb"\s*(\S+)").match(data, pos)
            tok.append(m.group(1))
            pos = m.end()
        w, h = int(tok[1]), int(tok[2])
        pix = data[pos + 1:]
        return w, h, [pix[y * w * 3:(y + 1) * w * 3] for y in range(h)]

    def stop(self):
        self.p.kill()
        self.p.wait()
        shutil.rmtree(self.tmp, ignore_errors=True)


QCODES = {" ": ("spc",), "/": ("slash",), ",": ("comma",), ".": ("dot",), "!": ("shift", "1"), "-": ("minus",),
          "?": ("shift", "slash"), "\r": ("ret",), "\b": ("backspace",), "_": ("shift", "minus"),
          ";": ("semicolon",), ":": ("shift", "semicolon"), "'": ("apostrophe",), '"': ("shift", "apostrophe")}


def load_font(path):
    """bm/font8x8.s: 95 glyphs of 8 bytes, ASCII 0x20..0x7E."""
    vals = [int(v, 16) for line in open(path) if line.strip().startswith(".byte")
            for v in re.findall(r"0x([0-9A-Fa-f]{2})", line.split("//")[0])]
    assert len(vals) == 95 * 8, len(vals)
    return {tuple(vals[i * 8:i * 8 + 8]): chr(0x20 + i) for i in range(95)}


def scale_of(w, h):
    return max(1, min(w // 640, h // 400))


def decode(screen, font):
    """Read the text grid back: cells of 8x10 pixels times the scale, glyph
    rows 0-7, the cursor bar in row 8. A pixel is lit if it differs from the
    cell's background (its bottom-right pixel: row 9 is always background).
    -> (lines, (cursor col, row) list)."""
    w, h, rows = screen
    s = scale_of(w, h)
    cols, nrows = w // (8 * s), h // (10 * s)
    px = lambda x, y: rows[y][x * 3:x * 3 + 3]
    lines, cursors = [], []
    for r in range(nrows):
        line = ""
        for c in range(cols):
            x0, y0 = c * 8 * s, r * 10 * s
            bg = px(x0 + 7 * s, y0 + 9 * s)
            lit = lambda x, y: px(x, y) != bg
            g = tuple(sum(1 << i for i in range(8) if lit(x0 + i * s, y0 + j * s)) for j in range(8))
            line += font.get(g, "?")
            if all(lit(x0 + i * s, y0 + 8 * s) for i in range(8)):
                cursors.append((c, r))
        lines.append(line)
    return lines, cursors


def layout(cols, rows):
    """ui.s: the chat pane (column, row, columns, rows) and the side panel's width."""
    side = 28 if cols >= 72 and rows >= 30 else 0
    return (1, 2, cols - side - 2, rows - 4), side


def terminal(text, cols, rows):
    """What the console (fbcon_putc) shows in a pane of this size for this
    byte stream: ANSI colour sequences skipped, UTF-8 characters as '?',
    words that reach the right edge moved down whole, Backspace from column
    0 to the end of what the line above holds."""
    grid = [[" "] * cols for _ in range(rows)]
    rowlen, soft = [0] * rows, [0] * rows
    cx = cy = esc = 0

    def newline(wrap):
        nonlocal cx, cy
        cx, cy = 0, cy + 1
        if cy == rows:
            grid.pop(0)
            grid.append([" "] * cols)
            rowlen.pop(0)
            rowlen.append(0)
            soft.pop(0)
            soft.append(0)
            cy = rows - 1
        soft[cy], rowlen[cy] = wrap, 0

    def put(c):
        nonlocal cx
        if cx == 0 and cy > 0 and c != " " and soft[cy] and grid[cy - 1][cols - 1] != " ":
            sp = next((i for i in range(cols - 2, 0, -1) if grid[cy - 1][i] == " "), None)
            if sp is not None:
                word = grid[cy - 1][sp + 1:]
                for i, ch in enumerate(word):
                    grid[cy][i], grid[cy - 1][sp + 1 + i] = ch, " "
                cx, rowlen[cy - 1] = len(word), cols - len(word)
        grid[cy][cx] = c
        cx += 1
        if cx == cols:
            rowlen[cy] = cols
            newline(1)

    for ch in text:
        o = ord(ch)
        if esc == 1:
            esc = 2 if ch == "[" else 0
        elif esc == 2:
            if ch == "m" or (o >= 0x40 and ch != ";"):
                esc = 0
        elif o == 27:
            esc = 1
        elif ch == "\n":
            rowlen[cy] = cx
            newline(0)
        elif ch == "\r":
            cx = 0
        elif ch == "\b":
            if cx > 0:
                cx -= 1
            elif cy > 0:
                cy -= 1
                cx = max(rowlen[cy], 1) - 1
        elif 0x20 <= o <= 0x7E:
            put(ch)
        elif 0xC0 <= o <= 0xFE:
            put("?")
    return ["".join(r) for r in grid], (cx, cy)


def make_dtb(start, end, wide_start=True):
    """A minimal flattened device tree: / (#address-cells, #size-cells) and
    /chosen with linux,initrd-start (8 bytes if wide_start) and -end (4)."""
    strings = b""
    def name(n):
        nonlocal strings
        if n.encode() + b"\0" not in strings:
            strings += n.encode() + b"\0"
        return strings.index(n.encode() + b"\0")
    def struct_pack(*words):
        return b"".join(w.to_bytes(4, "big") for w in words)

    def node(n):
        b = n.encode() + b"\0"
        return struct_pack(1) + b + b"\0" * (-len(b) % 4)
    def prop(n, v):
        return struct_pack(3, len(v), name(n)) + v + b"\0" * (-len(v) % 4)
    body = node("") + prop("#address-cells", (1).to_bytes(4, "big")) + prop("#size-cells", (1).to_bytes(4, "big"))
    body += node("chosen") + prop("linux,initrd-start", start.to_bytes(8 if wide_start else 4, "big"))
    body += prop("linux,initrd-end", end.to_bytes(4, "big")) + struct_pack(2) + struct_pack(2) + struct_pack(9)
    off_struct = 40 + 16
    total = off_struct + len(body) + len(strings)
    hdr = b"".join(x.to_bytes(4, "big") for x in (0xd00dfeed, total, off_struct, off_struct + len(body), 40,
                                                   17, 16, 0, len(strings), len(body)))
    return hdr + b"\0" * 16 + body + strings


def gen_result(out):
    """From `gen -v` console output: (text, prompt ids, generated ids)."""
    text = out.split("\n", 1)[1].rsplit("\nprompt: ", 1)[0] if "\nprompt: " in out else None
    ids = lambda k: (re.search(rf"^{k}=([0-9,]*)$", out, re.M) or [None, None])[1]
    return text, ids("prompt_ids"), ids("gen_ids")


def save_png(screen, path):
    w, h, rows = screen
    raw = b"".join(b"\0" + r for r in rows)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def check_screen(b, font, what, shots, name):
    """The screen: header, footer and side panel in place, and the chat pane
    showing what the serial port printed since the layout went up (from the
    first chat line, or all of it when the boot log was replayed: no
    model), cursor included."""
    try:
        scr = b.screen()
    except Exception as e:                                  # noqa: BLE001
        return check(False, f"screen ({what}): screendump failed: {e}")
    if shots:
        save_png(scr, os.path.join(shots, name + ".png"))
    lines, cursors = decode(scr, font)
    (px, py, pc, pr), side = layout(len(lines[0]), len(lines))
    frame = [lines[0].startswith(" rpi-llm  "), "Esc stop" in lines[-1] and "/help" in lines[-1],
             "chat" in lines[1][:12]]
    if side:
        frame += [t in lines[r][-side:] for t, r in (("pi 3", 1), ("memory", 7), ("speed", 14), ("system", 24))]
    check(all(frame), f"screen ({what}): header, footer, chat box{' and side panel' if side else ''} ({frame})")
    log = b.log.decode("latin-1")
    i = log.find("chat: type a message")
    want, cur = terminal(log[i:] if i >= 0 else log, pc, pr)
    got = [l[px:px + pc] for l in lines[py:py + pr]]
    bad = [k for k in range(pr) if got[k] != want[k]]
    check(not bad, f"screen ({what}): all {pr} rows of the chat pane match the serial output"
          + (f"; row {bad[0]}: {got[bad[0]].rstrip()!r} != {want[bad[0]].rstrip()!r}" if bad else ""))
    check(cursors == [(cur[0] + px, cur[1] + py)],
          f"screen ({what}): one cursor, at column {cur[0]} row {cur[1]} of the pane ({cursors[:3]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--qemu", default="qemu-system-aarch64")
    ap.add_argument("--font", default=os.path.join(os.path.dirname(__file__), "..", "bm", "font8x8.s"))
    ap.add_argument("--shots", default=None, help="save screenshots (PNG) here")
    ap.add_argument("--bin", required=True, help="the Linux build, for reference outputs")
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--runner", default="")
    a = ap.parse_args()
    font = load_font(a.font)
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)

    size = os.path.getsize(a.kernel)
    check(size < 64 * 1024, f"kernel8.img is {size} bytes")

    b = Board(a.qemu, a.kernel)
    try:
        boot = b.until()
        check(boot is not None and "rpi-llm bare metal (Raspberry Pi 3, AArch64)" in boot,
              f"boots to the console prompt ({boot!r})")
        m = re.search(r"running at EL(\d) \(entered at EL(\d)\), core (\d)", boot or "")
        check(m is not None and m.group(1) == "1" and m.group(3) == "0",
              f"runs at EL1 on core 0 (entered at EL{m.group(2) if m else '?'})")

        check("MMU and caches on" in (boot or ""), "the MMU and both caches are on")
        check("usb: nothing connected" in (boot or ""), "usb: nothing connected, and no hang")
        check("cores: using 4 of 4 running" in (boot or ""), "cores 1-3 started and checked in")
        check(b.cmd("/cores") == "/cores\ncores: using 4 of 4 running\nyou> ", "cores: shows what is in use")
        for bad in ["0", "5", "x", "12"]:
            check("usage: /cores [N], N from 1 to 4" in b.cmd(f"/cores {bad}"), f"cores {bad}: refused")
        check("using 2 of 4" in b.cmd("/cores 2") and "using 2 of 4" in b.cmd("/cores"), "cores 2: set, and kept")
        check("model: none" in (boot or ""), "model: none loaded, said so")
        check("model: none" in b.cmd("/gen hello"), "gen without a model says so")
        m = re.search(r"screen (\d+)x(\d+), (\d+)x(\d+) characters", boot or "")
        check(m is not None and m.groups() == ("640", "480", "80", "48"),
              f"HDMI console: qemu's 640x480 display, 80x48 characters ({m.group(0) if m else boot!r})")
        check_screen(b, font, "after boot", a.shots, "1-boot")
        lines, _ = decode(b.screen(), font)
        check(lines[3][1:].startswith("rpi-llm bare metal (Raspberry Pi 3, AArch64)")
              and any("model: none" in l for l in lines),
              f"screen: no model, so the boot log is in the chat box, banner first ({lines[3].rstrip()!r})")

        out = b.cmd("/help")
        check(all(f"/{c}" in out for c in ("help", "el", "mem", "prot", "speed", "brk", "reset", "max", "verbose", "gen",
                                            "model", "cores")), "help lists the commands")
        check("model: none" in b.cmd("Hello there"), "a message without a model: says there is none")
        out = b.cmd("/el")
        check("running at EL1" in out, "el")
        out = b.cmd("/mem")
        check(re.search(r"kernel image 0x80000 \.\. 0x[0-9a-f]+ \(\d+ bytes", out) is not None,
              f"mem: the image starts at 0x80000 ({out.strip().splitlines()[:1]})")

        out = b.cmd("/prot")
        rules = re.findall(r"^  (.+): (blocked|allowed) \((ok|WRONG)\)$", out, re.M)
        want = {"read address 0": "blocked", "read past the end of memory": "blocked", "write to code": "blocked",
                "write to constants": "blocked", "run data as code": "blocked", "run constants as code": "blocked",
                "read code": "allowed", "write to data": "allowed", "run code": "allowed"}
        check({r[0]: r[1] for r in rules} == want and all(r[2] == "ok" for r in rules),
              f"prot: all {len(want)} protection rules hold ({out!r})")
        check(b.cmd("/prot") == out, "prot: the same again (the probes disarm)")
        out = b.cmd("/speed")
        m = re.search(r"reading 16 KB .*: (\d+) MB/s, 8 MB .*: (\d+) MB/s", out)
        check(m is not None and int(m.group(1)) > 0 and int(m.group(2)) > 0,
              f"speed: runs ({out.strip().splitlines()[-2:-1]}; emulated, so not a real speed)")

        out = b.cmd("/brk")
        m = re.search(r"exception: synchronous from EL1, ESR (0x[0-9a-f]+) ELR (0x[0-9a-f]+)", out)
        esr = int(m.group(1), 16) if m else 0
        check(m is not None and esr >> 26 == 0x3C and esr & 0xFFFF == 0x42,
              f"brk: reported as EC 0x3c (BRK), immediate 0x42 ({m.group(0) if m else out!r})")
        check("back from the exception handler" in out, "brk: execution resumes after the handler")
        out = b.cmd("/el")
        check("running at EL1" in out, "the console still works after the exception")

        out = b.cmd("/bogus")
        check("unknown command: /bogus (try /help)" in out, "unknown command is reported")
        out = b.cmd(b"/elx\x7f\r", raw=True)
        check("running at EL1" in out, "backspace (DEL) edits the line")
        out = b.cmd(b"/memzz\x08\x08\r", raw=True)
        check("kernel image" in out, "backspace (BS) edits the line")
        out = b.cmd("/" + "x" * 299)
        check("unknown command: /" + "x" * 254 + " (try /help)" in out, "an over-long line is cut at 255 characters")
        out = b.cmd(b"\r\r", raw=True)
        b.until()
        out = b.cmd("/el")
        check("running at EL1" in out, "empty lines are ignored")

        # by now the console has wrapped a long line, scrolled, and backspaced
        check(b.log.count(b"\n") > 48, f"the session is longer than the screen ({b.log.count(b'\n')} lines)")
        check_screen(b, font, "after wrapping, scrolling and backspace", a.shots, "2-scrolled")
        b.p.stdin.write(b"x" * 100 + b"\x7f" * 30)              # wrap, then backspace back over the edge
        b.p.stdin.flush()
        time.sleep(1)
        check_screen(b, font, "backspace across a wrapped line", a.shots, "3-backspace")
        out = b.cmd(b"\x7f" * 70 + b"/screen\r", raw=True)
        check("screen 640x480, 80x48 characters" in out, "screen command")
        check_screen(b, font, "at the end", a.shots, "4-end")
    finally:
        b.stop()

    # USB layouts: qemu args -> the lines `usb` must print
    HUB, KBD, MOUSE = "0409:55aa full speed, hub, 8 ports", "0627:0001 full speed, keyboard", "0627:0001 full speed, mouse"
    layouts = [
        ("a keyboard (qemu puts a hub in front, as the Pi's board has)", ["-device", "usb-kbd"],
         ["usb: 2 devices", "  1:  root port: " + HUB, "  2:    hub 1 port 1: " + KBD]),
        ("a hub with a keyboard and a mouse", ["-device", "usb-hub", "-device", "usb-kbd,port=1.1",
                                               "-device", "usb-mouse,port=1.3"],
         ["usb: 3 devices", "  1:  root port: " + HUB, "  2:    hub 1 port 1: " + KBD, "  3:    hub 1 port 3: " + MOUSE]),
        ("a hub behind a hub", ["-device", "usb-hub", "-device", "usb-mouse,port=1.1", "-device", "usb-hub,port=1.2",
                                "-device", "usb-kbd,port=1.2.4", "-device", "usb-kbd,port=1.5"],
         ["usb: 5 devices", "  1:  root port: " + HUB, "  2:    hub 1 port 1: " + MOUSE, "  3:    hub 1 port 2: " + HUB,
          "  4:      hub 3 port 4: " + KBD, "  5:    hub 1 port 5: " + KBD]),
    ]
    for what, args, want in layouts:
        b = Board(a.qemu, a.kernel, args)
        try:
            boot = b.until(timeout=20)
            out = b.cmd("/usb")
            got = [l for l in out.splitlines() if l.startswith(("usb:", "  "))]
            check(got == want, f"usb, {what}: " + (" | ".join(got) if got == want else f"{got!r} != {want!r}"))
            check(boot is not None and "\n".join(want) in boot, f"usb, {what}: listed at boot too")
        finally:
            b.stop()

    # More devices than addresses (15): the rest are reported, nothing hangs.
    args = ["-device", "usb-hub"] + sum((["-device", f"usb-kbd,port=1.{p}"] for p in range(1, 8)), [])
    args += ["-device", "usb-hub,port=1.8"] + sum((["-device", f"usb-mouse,port=1.8.{p}"] for p in range(1, 9)), [])
    b = Board(a.qemu, a.kernel, args)
    try:
        boot = b.until(timeout=30) or ""
        fails = re.findall(r"usb: out of addresses, skipped the device on hub 9 port (\d) \(error -5\)", boot)
        m = re.search(r"usb: (\d+) devices", boot)
        check(m is not None and m.group(1) == "15" and fails == ["7", "8"],
              f"usb: 17 devices, 15 addresses: 15 listed, the last 2 reported (error -5), prompt back "
              f"({m.group(0) if m else None}, ports {fails})")
        check_screen(b, font, "with the USB list", a.shots, "6-usb")
    finally:
        b.stop()

    # Typing on the USB keyboard
    b = Board(a.qemu, a.kernel, ["-device", "usb-kbd"])
    try:
        boot = b.until(timeout=20) or ""
        check("usb: keyboard at address 2 is ready for typing" in boot, "keyboard: set up at boot")
        b.type("/help\r")
        out = b.until() or ""
        check("Commands:" in out and "/reset" in out, f"keyboard: typing help runs it ({out[:20]!r})")
        b.type("/Hello, World! semi;colon: 'q' \"Q\" a_b?\r")
        out = b.until() or ""
        check("unknown command: /Hello, World! semi;colon: 'q' \"Q\" a_b? (try /help)" in out,
              f"keyboard: Shift and punctuation ({out.strip().splitlines()[-2:-1]})")
        b.type("/")
        b.key("caps_lock")
        b.type("abc")
        b.key("shift", "d")
        b.key("caps_lock")
        b.type("e1\r")
        out = b.until() or ""
        check("unknown command: /ABCde1 (try /help)" in out, f"keyboard: Caps Lock (letters only; Shift undoes it) "
              f"({out.strip().splitlines()[-2:-1]})")
        for k in ("slash", "kp_1", "kp_2", "kp_add", "kp_9", "kp_multiply", "kp_0", "kp_decimal", "kp_enter"):
            b.key(k)
        out = b.until() or ""
        check("unknown command: /12+9*0. (try /help)" in out, f"keyboard: number pad ({out.strip().splitlines()[-2:-1]})")
        b.type("/elxy\b\b\r")
        out = b.until() or ""
        check("running at EL1" in out, "keyboard: Backspace edits the line")
        b.type("/")
        b.key("x", hold=1500)                               # held: 1 + repeats after 0.5 s every 33 ms
        b.type("\r")
        out = b.until() or ""
        m = re.search(r"unknown command: /(x+) \(try /help\)", out)
        n = len(m.group(1)) if m else 0
        check(15 <= n <= 45, f"keyboard: a held key repeats ({n} x's in 1.5 s; about 31 expected)")
        b.type("zz")
        b.key("backspace", hold=1000)                       # held Backspace clears more than typed
        b.type("/el\r")
        out = b.until() or ""
        check("running at EL1" in out, "keyboard: a held Backspace repeats too")
        b.key("slash")                                      # mixed: keyboard and serial on one line
        b.key("e")
        b.p.stdin.write(b"l")
        b.p.stdin.flush()
        time.sleep(0.2)
        b.key("ret")
        out = b.until() or ""
        check("running at EL1" in out, "keyboard and serial port type into the same line")
        check_screen(b, font, "after typing on the keyboard", a.shots, "7-keyboard")
    finally:
        b.stop()

    # The engine: every synthetic model, against the Linux build
    PROMPT, N = "Hello world, 2026! It's a test.", 16
    wants = {}
    for name, shape, extra, suffix, exp_args, _ in MODELS:
        path = os.path.join(a.work, f"synth-{name}.asmbin")
        err = export(a.upstream, make_synth(a.upstream, a.work, shape, extra, suffix), path, exp_args)
        if err:
            sys.exit(f"export of {name} failed:\n{err}")
        r = subprocess.run(runner_cmd(a.runner, a.bin, ["run", path, "--raw", "-v", "-t", "1", "-n", str(N), PROMPT]),
                           capture_output=True)
        lin_text = r.stdout.decode(errors="replace").replace("\r\n", "\n")
        lin_err = r.stderr.decode()
        want = (lin_text[:-1] if lin_text.endswith("\n") else lin_text,
                (re.search(r"^prompt_ids=([0-9,]*)$", lin_err, re.M) or [None, None])[1],
                (re.search(r"^gen_ids=([0-9,]*)$", lin_err, re.M) or [None, None])[1])
        wants[name] = want
        b = Board(a.qemu, a.kernel, ["-initrd", path])
        try:
            boot = b.until(timeout=30) or ""
            m = re.search(r"model: (.+), (\d+) layers, dim (\d+), .* at 0x8000000\nmodel: context (\d+) tokens", boot)
            check("model: no device tree, so the length is taken from the file's header" in boot,
                  f"model {name}: without a device tree, says the length is not checked")
            check(m is not None, f"model {name}: found at 0x8000000 and set up ({m.group(0).replace(chr(10), ' / ') if m else boot[-200:]!r})")
            out = b.cmd(f"/gen -v -n {N} {PROMPT}")
            got = gen_result(out)
            check(got == want and want[2] is not None,
                  f"model {name}: same tokens and text as Linux (prompt {len(want[1].split(',')) if want[1] else 0}, "
                  f"generated {len(want[2].split(',')) if want[2] else 0})" + ("" if got == want else f"\n  got  {got}\n  want {want}"))
            if name == "q4test-q4_k":
                check_screen(b, font, "after generating", a.shots, "8-gen")
                check(gen_result(b.cmd(f"/gen -v -n {N} {PROMPT}")) == want, f"model {name}: the same again (fresh context)")
                rate = {}
                for n in [1, 2, 3, 4]:                      # any number of cores: the same tokens
                    b.cmd(f"/cores {n}")
                    out = b.cmd(f"/gen -v -n {N} {PROMPT}")
                    m = re.search(r"generated: \d+ tokens, ([0-9.]+) tok/s", out)
                    rate[n] = float(m.group(1)) if m else 0.0
                    check(gen_result(out) == want, f"model {name}: {n} core(s), same tokens as Linux ({rate[n]:.1f} tok/s)")
                check(rate[4] > 1.5 * rate[1], f"model {name}: 4 cores faster than 1 ({rate[4] / max(rate[1], 1e-9):.1f}x)")
                out = b.cmd("/gen -n 3")
                check("usage: /gen" in out, "gen: options without text: usage")
        finally:
            b.stop()

    # The device tree's /chosen says where the initramfs is: put the model
    # somewhere else (qemu's loader device) and tell the kernel there.
    path = os.path.join(a.work, "synth-tiny-q8_fp16.asmbin")
    size = os.path.getsize(path)
    tmp = tempfile.mkdtemp(prefix="rpi-dtb-")
    try:
        for what, end, wide, expect in [
                ("device tree (64-bit start, 32-bit end)", 0x10000000 + size, True, "at 0x10000000"),
                ("device tree (32-bit values)", 0x10000000 + size, False, "at 0x10000000"),
                ("device tree: initramfs shorter than the file", 0x10000000 + 4096, True,
                 "model: the initramfs is shorter than the model file says"),
                ("device tree: a truncated file (bad-trunc) is caught", None, True,
                 "model: the initramfs is shorter than the model file says")]:
            if end is None:                         # the whole truncated file, as the firmware would say
                path = os.path.join(a.work, "bad-trunc.asmbin")
                end = 0x10000000 + os.path.getsize(path)
            dtb = os.path.join(tmp, "t.dtb")
            open(dtb, "wb").write(make_dtb(0x10000000, end, wide))
            b = Board(a.qemu, a.kernel, ["-dtb", dtb, "-device", f"loader,file={path},addr=0x10000000,force-raw=on"])
            try:
                boot = b.until(timeout=30) or ""
                check(expect in boot, f"model: {what} ({[l for l in boot.splitlines() if l.startswith('model')]})")
            finally:
                b.stop()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Esc or Ctrl-C stops gen, from the serial port or the USB keyboard;
    # other keys typed meanwhile wait for the prompt
    path = os.path.join(a.work, "synth-q4test-q4_k.asmbin")
    b = Board(a.qemu, a.kernel, ["-initrd", path, "-device", "usb-kbd"])
    try:
        b.until(timeout=30)
        for what, press in [("Esc on the serial port", lambda: b.cmd(b"\x1b", raw=True)),
                            ("Ctrl-C on the serial port", lambda: b.cmd(b"\x03", raw=True)),
                            ("Esc on the USB keyboard", lambda: (b.key("esc"), b.until())[1]),
                            ("Ctrl-C on the USB keyboard", lambda: (b.key("ctrl", "c"), b.until())[1])]:
            b.p.stdin.write(f"/gen -n 1000 {PROMPT}\r".encode())
            b.p.stdin.flush()
            time.sleep(2.5)
            t = time.time()
            out = press() or ""
            m = re.search(r"\[stopped\]\nprompt: \d+ tokens.*\ngenerated: (\d+) tokens", out)
            check(m is not None and int(m.group(1)) < 1000 and time.time() - t < 3,
                  f"gen: {what} stops it ({m.group(0).splitlines()[-1] if m else out[-120:]!r})")
        out = b.cmd(f"/gen -n 1000 {'ab ' * 80}\r\x1b".encode(), raw=True)   # Esc right behind Enter:
        out = out.split("\n", 1)[1] if "\n" in out else out                  # there before the prompt is read
        check(out.endswith("[stopped]\nyou> ") and "prompt:" not in out,
              f"gen: Esc while it reads the prompt stops it ({out[-60:]!r})")
        b.p.stdin.write(f"/gen -n 6 {PROMPT}\r".encode())         # type-ahead: kept
        b.p.stdin.flush()
        time.sleep(0.5)
        b.p.stdin.write(b"/el\r")
        b.p.stdin.flush()
        b.until()
        out = b.until(timeout=15) or ""
        check("running at EL1" in out, f"gen: a command typed during it runs afterwards ({out[-80:]!r})")
        check(gen_result(b.cmd(f"/gen -v -n {N} {PROMPT}")) == wants["q4test-q4_k"],
              "gen: after a stop, the next gen is the same as a fresh one")
    finally:
        b.stop()

    # Chat: the conversation stays in the KV cache; each turn reads only its
    # new tokens. Turn 1 = Linux `rpi-llm run -v` (chat template); later
    # turns: the history ids must be exactly what came before plus <|im_end|>\n
    # plus the new turn's template, and every reply token must be the argmax
    # of Linux's `rpi-llm logits` at its position (teacher forcing).
    def linux_run(path, text, n):
        r = subprocess.run(runner_cmd(a.runner, a.bin, ["run", path, "-v", "-t", "1", "-n", str(n), text]),
                           capture_output=True)
        e = r.stderr.decode()
        ids = lambda k: [int(v) for v in re.search(rf"^{k}=([0-9,]*)$", e, re.M).group(1).split(",") if v]
        out = r.stdout.decode(errors="replace")
        return (out[:-1] if out.endswith("\n") else out), ids("prompt_ids"), ids("gen_ids")

    def linux_argmax(path, ids):
        r = subprocess.run(runner_cmd(a.runner, a.bin, ["logits", path, ",".join(map(str, ids)), "-t", "1"]),
                           capture_output=True)
        lg = np.frombuffer(r.stdout, dtype=np.float32)
        return list(lg.reshape(len(ids), -1).argmax(axis=1)) if lg.size % len(ids) == 0 and lg.size else []

    def turn(b, text):
        out = b.cmd(text)
        m = re.search(r"^\[\d+ tok, [0-9.]+ tok/s \| read (\d+) \| ctx \d+/\d+\]$", out, re.M)
        ids = lambda k: [int(v) for v in ((re.search(rf"^{k}=([0-9,]*)$", out, re.M) or [None, ""])[1] or "").split(",") if v]
        reply = (out.split("\nqwen> ", 1)[1].rsplit("\n[", 1)[0]
                 .removesuffix("\n[stopped]").removesuffix("\n[context full: /reset starts a new conversation]")
                 if "\nqwen> " in out else None)
        return out, reply, int(m.group(1)) if m else -1, ids("prompt_ids"), ids("gen_ids")

    def reply_ok(path, prompt, gen):
        if not gen:
            return False
        am = linux_argmax(path, prompt + gen[:-1])
        return [int(x) for x in am[len(prompt) - 1:]] == gen

    IM_END, NL, MAXR = 151645, 198, 12
    for name in ["q4test-q4_k", "tiny-q8_fp16"]:
        path = os.path.join(a.work, f"synth-{name}.asmbin")
        b = Board(a.qemu, a.kernel, ["-initrd", path])
        try:
            boot = b.until(timeout=30) or ""
            check("chat: type a message (/help for commands)" in boot, f"chat {name}: ready at boot")
            check("verbose: on" in b.cmd("/verbose") and f"at most {MAXR} tokens" in b.cmd(f"/max {MAXR}"),
                  f"chat {name}: /verbose, /max {MAXR}")
            t1 = "Hello world, 2026! It's a test."
            l_text, l_p1, l_g1 = linux_run(path, t1, MAXR)
            out, reply, nread, p1, g1 = turn(b, t1)
            check((reply, p1, g1) == (l_text, l_p1, l_g1) and nread == len(p1),
                  f"chat {name}: turn 1 = Linux `run` (prompt {len(p1)}, reply {len(g1)} tokens, all read)"
                  + ("" if p1 == l_p1 and g1 == l_g1 else f"\n  got  {p1} {g1}\n  want {l_p1} {l_g1}"))
            hist = p1 + g1
            for t in ["Tell me more.", "And a third: Ünïcödé, 日本語?"]:
                _, l_t, _ = linux_run(path, t, 1)
                out, reply, nread, p, g = turn(b, t)
                want = hist + [IM_END, NL] + l_t
                check(p == want, f"chat {name}: {t!r}: the history plus the new turn ({len(p)} tokens)"
                      + ("" if p == want else f"\n  got  {p}\n  want {want}"))
                check(nread == len(want) - len(hist) + 1, f"chat {name}: {t!r}: only the new tokens are read "
                      f"({nread}; the last reply token, <|im_end|>\\n and the template)")
                check(reply_ok(path, p, g), f"chat {name}: {t!r}: every reply token is Linux's argmax ({len(g)} tokens)")
                hist = p + g
            # a turn stopped while it is read is dropped; one stopped while it replies is kept
            out = b.cmd(b"Dropped turn\r\x1b", raw=True)
            check(out.endswith("[stopped]\nyou> "), f"chat {name}: Esc while the turn is read: stopped ({out[-30:]!r})")
            b.p.stdin.write(b"/max 1000\rKept, though stopped\r")
            b.p.stdin.flush()
            b.until()
            time.sleep(2)
            out = b.cmd(b"\x1b", raw=True)
            ids = lambda k: [int(v) for v in ((re.search(rf"^{k}=([0-9,]*)$", out, re.M) or [None, ""])[1] or "").split(",") if v]
            p, g = ids("prompt_ids"), ids("gen_ids")
            _, l_t, _ = linux_run(path, "Kept, though stopped", 1)
            check("[stopped]" in out and p == hist + [IM_END, NL] + l_t and 0 < len(g) < 1000,
                  f"chat {name}: the dropped turn is gone from the history, Esc stops a reply ({len(g)} tokens)")
            hist = p + g
            b.cmd(f"/max {MAXR}")
            _, l_t, _ = linux_run(path, "After the stop.", 1)
            out, reply, nread, p, g = turn(b, "After the stop.")
            check(p == hist + [IM_END, NL] + l_t and reply_ok(path, p, g),
                  f"chat {name}: the stopped reply stays in the history, and the next reply is right")
            # /gen uses the KV cache: the next turn reads the whole conversation again
            b.cmd("/gen -n 2 Some text")
            out, reply, nread, p2, g2 = turn(b, "After gen.")
            check(nread == len(p2) and reply_ok(path, p2, g2), f"chat {name}: after /gen, the conversation is read again ({nread} tokens)")
            check("conversation cleared" in b.cmd("/reset"), f"chat {name}: /reset")
            out, reply, nread, p, g = turn(b, t1)
            check((p, g) == (l_p1, l_g1) and nread == len(p), f"chat {name}: after /reset, turn 1 again = Linux")
            if name == "q4test-q4_k":
                for bad in ["0", "x", "70000", "-3"]:
                    check("usage: /max [N]" in b.cmd(f"/max {bad}"), f"chat: /max {bad} refused")
                check(f"at most {MAXR} tokens" in b.cmd("/max"), "chat: /max shows the limit, unchanged")
                check("verbose: off" in b.cmd("/verbose"), "chat: /verbose toggles off")
                out, reply, nread, p, g = turn(b, "Quiet now.")
                check(not p and not g and nread > 0, "chat: without /verbose, no ids")
                check_screen(b, font, "after a chat (UTF-8 shown as '?')", a.shots, "9-chat")
                out = b.cmd("/Ünï日x\x7f\x7f\x7f\r".encode(), raw=True)
                check("unknown command: /Ün (try /help)" in out, f"line editing: Backspace removes whole UTF-8 characters ({out[-40:]!r})")
        finally:
            b.stop()

    # Broken files are named, not run
    for bad, expect in [("bad-magic", "model: none"), ("bad-v3", "model: unsupported .asmbin version"),
                        ("bad-tok-offs", "model: invalid tokenizer section")]:
        path = os.path.join(a.work, f"{bad}.asmbin")
        if not os.path.exists(path):
            check(False, f"model: {bad}.asmbin missing (made by make test-info)")
            continue
        b = Board(a.qemu, a.kernel, ["-initrd", path])
        try:
            boot = b.until(timeout=30) or ""
            check(expect in boot and "model: none" in b.cmd("/gen hi") if expect != "model: none" else expect in boot,
                  f"model: {bad} is refused ({[l for l in boot.splitlines() if l.startswith('model')]})")
        finally:
            b.stop()

    # A full-HD monitor, as a real Pi usually reports over HDMI: font at scale 2.
    b = Board(a.qemu, a.kernel, ["-global", "bcm2835-fb.xres=1920", "-global", "bcm2835-fb.yres=1080"])
    try:
        boot = b.until()
        m = re.search(r"screen (\d+)x(\d+), (\d+)x(\d+) characters", boot or "")
        check(m is not None and m.groups() == ("1920", "1080", "120", "54"),
              f"1920x1080 display: 120x54 characters at scale 2 ({m.group(0) if m else boot!r})")
        for _ in range(8):
            b.cmd("/help")
        check_screen(b, font, "1920x1080, scrolled", a.shots, "5-fullhd")
    finally:
        b.stop()

    # The chat screen at 1280x800 (make emu's size), with a model
    path = os.path.join(a.work, "synth-q4test-q4_k.asmbin")
    b = Board(a.qemu, a.kernel, ["-global", "bcm2835-fb.xres=1280", "-global", "bcm2835-fb.yres=800",
                                 "-initrd", path, "-device", "usb-kbd"])
    try:
        b.until(timeout=30)
        time.sleep(1.2)                                     # a side panel refresh
        scr = b.screen()
        lines, _ = decode(scr, font)
        (px, py, pc, pr), side = layout(len(lines[0]), len(lines))
        check((len(lines[0]), len(lines), pc, pr, side) == (80, 40, 50, 36, 28),
              f"ui 1280x800: 80x40 cells, a 50x36 chat pane, a 28-column side panel")
        check(lines[py][px:].startswith("chat: type a message"), f"ui: the screen opens on the chat ({lines[py][px:px + 40]!r})")
        check("Q4_K, 2 layers" in lines[0] and "4/4 cores" in lines[0] and "ctx 0/2048" in lines[0],
              f"ui: the header names the model, cores and context ({lines[0].strip()!r})")
        sidetxt = [l[-side + 2:-2].rstrip() for l in lines]
        want = {2: "temp    25.0 C", 4: "clock   700 MHz", 5: "power   ok", 8: "model   48 MB",
                21: "ctx     0 of 2048", 25: "cores   4 of 4", 27: "screen  1280x800", 28: "usb     2 devices"}
        check(all(sidetxt[r] == t for r, t in want.items()),
              f"ui: the side panel: qemu's temperature and clock, memory, context, system "
              f"({[(r, sidetxt[r]) for r, t in want.items() if sidetxt[r] != t]})")
        b.cmd("/max 6")
        b.cmd("The quick brown fox jumps over the lazy dog, and then it keeps running far away.")
        time.sleep(1.2)
        check_screen(b, font, "1280x800 chat", a.shots, "8-ui")
        lines, _ = decode(b.screen(), font)
        pane = [l[px:px + pc] for l in lines[py:py + pr]]
        k = next(i for i, l in enumerate(pane) if l.startswith("you> The quick"))
        said = "you> The quick brown fox jumps over the lazy dog, and then it keeps running far away."
        check(pane[k].rstrip() + " " + pane[k + 1].strip() == said and said.startswith(pane[k].rstrip() + " "),
              f"ui: a long line wraps between words ({pane[k].rstrip()!r} / {pane[k + 1].rstrip()!r})")
        check("ctx 0/2048" not in lines[0] and re.search(r"ctx \d+/2048  \|  [0-9.]+ tok/s", lines[0]),
              f"ui: after a reply, the header has the context in use and the speed ({lines[0].strip()!r})")
        w, h, rows = scr = b.screen()
        s = scale_of(w, h)
        colour = lambda c, r: next((rows[r * 10 * s + j][(c * 8 * s + i) * 3:(c * 8 * s + i) * 3 + 3]
                                    for j in range(8 * s) for i in range(8 * s)
                                    if rows[r * 10 * s + j][(c * 8 * s + i) * 3:(c * 8 * s + i) * 3 + 3] != bytes([0x14, 0x16, 0x19])), None)
        you = colour(px, py + k)
        q = next(i for i, l in enumerate(pane) if l.startswith("qwen>"))
        check(you == bytes([0x7f, 0xb5, 0xae]) and colour(px, py + q) == bytes([0xd2, 0xb0, 0x6c]),
              f"ui: 'you>' in the accent colour, 'qwen>' in the warm one ({you}, {colour(px, py + q)})")
    finally:
        b.stop()

    print(f"\n{'OK' if failures == 0 else 'FAILED'}: {failures} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
