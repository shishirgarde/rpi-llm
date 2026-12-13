# First boot of rpi-llm bare metal on the Raspberry Pi 3

This boots the Pi straight into the chat, with no Linux. It runs from its
own SD card: **use a spare card**, and keep your Raspberry Pi OS card as it
is (put it back to get Linux again; nothing on it is changed).

## No spare card: the same card as Linux

The firmware can start either system from your Raspberry Pi OS card. Our
kernel goes on the boot partition as `rpillm8.img` with the model as
`rpillm-model.asmbin` (Linux's own files are not touched), and one line at
the end of `config.txt`, `include rpillm.txt`, decides: `rpillm.txt` empty
boots Linux, with our lines in it boots the chat. The boot partition needs
350 MB free (a current Raspberry Pi OS card has about 430 MB).

`tools/pi-dualboot.sh` does it, run on the Pi from `~/rpillm-boot/` (copy
`tools/pi-dualboot.sh`, `bm/rpillm.txt` and `build/kernel8.img` renamed to
`rpillm8.img` there):

```
sudo ~/rpillm-boot/pi-dualboot.sh install   # once; config.txt backed up; next boot still Linux
sudo reboot                                 # optional: check Linux still boots with the include line
sudo ~/rpillm-boot/pi-dualboot.sh chat      # next boot: the chat
sudo reboot
```

**Back to Linux:** power off, put the card in a PC, open `rpillm.txt` on
the card's boot drive (the small FAT drive Windows shows), delete
everything in it, save (keep the file), eject, put it back in the Pi.
`sudo ~/rpillm-boot/pi-dualboot.sh uninstall` removes it all again. After a
new kernel build, copy `build/kernel8.img` over `/boot/firmware/rpillm8.img`.

The rest of this file is for a separate card; "4. Boot" and "If it does not
get there" apply to both.

## You need

- a spare microSD card, 1 GB or more (everything on it is erased)
- an HDMI monitor or TV, and a USB keyboard
- the Pi's usual power supply (a weak one shows up as "UNDER-VOLTAGE" in
  the side panel, and as the red LED blinking)
- optional: a 3.3 V USB-to-serial adapter on GPIO 14/15 (115200 baud) to see
  the same console on a PC. Never a 5 V one.

## 1. The firmware files

The Pi's GPU starts from three files that come from Raspberry Pi, not from
this project: `bootcode.bin`, `start.elf`, `fixup.dat`. Put them in
`firmware/` in this project (also `bcm2710-rpi-3-b.dtb` and
`LICENCE.broadcom` if you have them: with the device tree the kernel checks
the model file's length against what the firmware loaded). They are on the
boot partition of any Raspberry Pi OS card (`/boot/firmware/` on the
running Pi), or in the `boot/` folder of github.com/raspberrypi/firmware.

## 2. Build the card's contents

```
make sdcard
```

`build/sdcard/` then holds: the firmware files, `config.txt`,
`kernel8.img` (our kernel, about 50 KB), `model.asmbin` (Qwen3-0.6B Q4_K,
345 MB) and this file. Another model: `make sdcard SD_MODEL=...`.

## 3. Make the card

1. Format the card as **FAT32** (Windows: right-click the card in Explorer,
   Format, FAT32. If FAT32 is not offered, the card is over 32 GB: use
   Raspberry Pi Imager's "Erase" choice, which formats it FAT32).
2. Copy **all files** from `build/sdcard/` to the top level of the card
   (not inside a folder).
3. Eject the card properly before removing it.

## 4. Boot

Plug in the monitor and keyboard first, then insert the card and power on.
What should happen:

| Time | Screen |
|---|---|
| 0-2 s | a rainbow square (the firmware) |
| about 20-40 s | black: the firmware reads the 345 MB model from the card |
| 1-3 s | white boot messages: CPU, memory, screen, USB devices, keyboard, model, cores |
| then | the chat screen: header, chat box, side panel, footer |

Type a question and press Enter. Esc or Ctrl-C stops a reply. Worth
trying and reporting:

- a question or two: the speed shows after each reply and in the side
  panel (the Pi should be about 4 tok/s; qemu gave about 1.2)
- the side panel's **temp**, **clock** and **power** lines (real values
  now; qemu always showed 25.0 C, 700 MHz and ok)
- `/usb` (the devices found), `/cores`, `/mem`, `/screen`

## If it does not get there

Take a photo of the screen: the boot messages say how far it got.

- **Only the rainbow square, or black forever, green LED blinking a
  pattern:** the firmware did not find something. 3 blinks: `start.elf`;
  4: `start.elf` damaged; 7: `kernel8.img`; 8: the RAM. Check the files are
  at the top level of a FAT32 card.
- **Black after the model load, no messages:** our kernel stopped before
  the screen came up. The serial adapter would show more.
- **Boot messages stop part way:** the last line says where (most likely
  USB: the keyboard is behind the Pi's own USB hub, a path qemu never
  tested). The photo is what I need.
- **"exception: ..."** on the screen: the photo, please, all of it.
- **Chat screen but the keyboard does nothing:** try another keyboard
  (a plain wired one), and note what `/usb` shows if the serial port works.
- **Red LED blinking, or "UNDER-VOLTAGE":** the supply sags under load; the
  speed will be low and it may crash. A 2.5 A supply and a short cable help.

To go back to Linux, power off and put the original card back.
