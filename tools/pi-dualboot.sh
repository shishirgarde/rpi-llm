#!/bin/sh
# pi-dualboot.sh - one SD card, two systems: Raspberry Pi OS (Linux) or
# rpi-llm bare metal (boots straight into the chat). Run on the Pi with sudo,
# from the folder that holds rpillm8.img and rpillm.txt (~/rpillm-boot).
#
#   sudo ./pi-dualboot.sh install [model.asmbin]   once: copy our files to the
#        boot partition, add "include rpillm.txt" to config.txt (backup kept
#        as config.txt.before-rpillm), next boot still Linux
#   sudo ./pi-dualboot.sh chat     next boot: the chat
#   sudo ./pi-dualboot.sh linux    next boot: Linux (from Linux, if you want
#        to undo "chat" before rebooting)
#   ./pi-dualboot.sh status        which one boots next
#   sudo ./pi-dualboot.sh uninstall   remove our files and the include line
#
# From the chat back to Linux: power off, put the card in a PC, open
# rpillm.txt on its boot drive, delete everything in it, save, put it back.
# Linux's own files (kernel8.img, initramfs8, cmdline.txt, ...) are never
# touched.
set -e
B=${BOOT:-/boot/firmware}                      # BOOT=dir: test on a copy
D=$(cd "$(dirname "$0")" && pwd)
MARK="# rpi-llm bare metal: rpillm.txt empty = Linux (see ~/rpillm-boot/pi-dualboot.sh)"

need_root() { [ -n "$BOOT" ] || [ "$(id -u)" = 0 ] || { echo "run it with sudo"; exit 1; }; }
installed() { grep -q '^include rpillm.txt' "$B/config.txt"; }

case "$1" in
install)
    need_root
    model=${2:-$D/../bench/models/qwen3-0.6b-q4_k-e4.asmbin}
    [ -f "$D/rpillm8.img" ] && [ -f "$D/rpillm.txt" ] || { echo "rpillm8.img and rpillm.txt must be next to this script"; exit 1; }
    [ -f "$model" ] || { echo "no model at $model (give its path)"; exit 1; }
    need=$(( $(stat -c %s "$model") / 1024 + 1024 ))
    free=$(df -k --output=avail "$B" | tail -1)
    have=0; [ -f "$B/rpillm-model.asmbin" ] && have=$(( $(stat -c %s "$B/rpillm-model.asmbin") / 1024 ))
    [ $((free + have)) -gt "$need" ] || { echo "not enough room on $B (${free} KB free, ${need} KB needed)"; exit 1; }
    cp "$D/rpillm8.img" "$B/rpillm8.img"
    echo "copying the model (a minute) ..."
    cp "$model" "$B/rpillm-model.asmbin"
    [ -f "$B/config.txt.before-rpillm" ] || cp "$B/config.txt" "$B/config.txt.before-rpillm"
    [ -f "$B/rpillm.txt" ] || : > "$B/rpillm.txt"
    if ! installed; then
        printf '\n[all]\n%s\ninclude rpillm.txt\n' "$MARK" >> "$B/config.txt"
    fi
    sync
    echo "installed. Next boot: still Linux. To boot the chat: sudo $0 chat && sudo reboot"
    ;;
chat)
    need_root
    installed || { echo "not installed yet: sudo $0 install"; exit 1; }
    cp "$D/rpillm.txt" "$B/rpillm.txt"
    sync
    echo "next boot: the chat. Now: sudo reboot"
    echo "(back to Linux later: card into a PC, empty rpillm.txt on its boot drive)"
    ;;
linux)
    need_root
    : > "$B/rpillm.txt"
    sync
    echo "next boot: Linux"
    ;;
status)
    if ! installed; then echo "not installed: Linux boots"
    elif grep -q '^kernel=' "$B/rpillm.txt" 2>/dev/null; then echo "next boot: the chat"
    else echo "next boot: Linux"; fi
    ;;
uninstall)
    need_root
    if installed; then
        # drop our three lines: the "[all]" just before the marker, the marker, the include
        awk -v m="$MARK" '
            { line[NR] = $0 }
            END {
                for (i = 1; i <= NR; i++) {
                    if (line[i] == m) { skip[i] = 1; if (line[i-1] == "[all]") skip[i-1] = 1;
                                        if (i > 2 && line[i-2] == "") skip[i-2] = 1 }
                    if (line[i] == "include rpillm.txt") skip[i] = 1
                }
                for (i = 1; i <= NR; i++) if (!skip[i]) print line[i]
            }' "$B/config.txt" > "$B/config.txt.new"
        mv "$B/config.txt.new" "$B/config.txt"
    fi
    rm -f "$B/rpillm.txt" "$B/rpillm8.img" "$B/rpillm-model.asmbin"
    sync
    echo "removed; config.txt is as before (backup still in config.txt.before-rpillm)"
    ;;
*)
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
