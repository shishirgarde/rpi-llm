# firmware/

`make sdcard` copies the Raspberry Pi GPU firmware from here onto the card.
The files are Broadcom's and are not part of this repository; put them here
yourself:

| File | What it is |
|---|---|
| `bootcode.bin` | second-stage boot loader (Pi 3 and earlier) |
| `start.elf` | GPU firmware: reads `config.txt`, loads the kernel and the model |
| `fixup.dat` | memory split for `start.elf` |
| `bcm2710-rpi-3-b.dtb` | optional: device tree for the Pi 3B (the kernel finds the model's size in it) |
| `LICENCE.broadcom` | the firmware's licence, copied along with it |

Two ways to get them:

- **From a Raspberry Pi OS card** (any recent 64-bit image): they are in the
  boot partition (`/boot/firmware/` on a running Pi).
- **From the official repository:**
  [github.com/raspberrypi/firmware](https://github.com/raspberrypi/firmware),
  folder `boot/`.

Not needed at all if you use the dual-boot setup (`tools/pi-dualboot.sh`),
which keeps Raspberry Pi OS's own firmware. See
[docs/first-boot.md](../docs/first-boot.md).
