# rpi-llm - Qwen3 inference server in AArch64 assembly for the Raspberry Pi 3B.
#
# Cross-build (WSL/Ubuntu):  sudo apt install binutils-aarch64-linux-gnu qemu-user python3-numpy
# Native build on the Pi:    make CROSS=
#
#   make            build build/rpi-llm and build/kernel8.img
#   make kernel     build only build/kernel8.img (bare metal, Phase 2)
#   make upstream   fetch llm.asm (pinned) for its model exporter and test fixtures
#   make test       build, then run the tests (under qemu-aarch64 when cross-building)

CROSS    ?= aarch64-linux-gnu-
AS       := $(CROSS)as
LD       := $(CROSS)ld
OBJCOPY  := $(CROSS)objcopy
# armv8-a only: the assembler then rejects anything a Pi 3 (Cortex-A53) cannot run.
ASFLAGS  := -march=armv8-a -I include
LDFLAGS  := -static -s

SRC      := $(wildcard src/*.s)
OBJ      := $(patsubst src/%.s,build/%.o,$(SRC))
BIN      := build/rpi-llm
INC      := $(wildcard include/*.inc)

# Phase 2: kernel8.img, the same model code booted with no OS (bm/).
BM_SRC   := $(wildcard bm/*.s)
BM_OBJ   := $(patsubst bm/%.s,build/bm/%.o,$(BM_SRC))
# the Phase 1 engine, assembled for kernel8.img (BAREMETAL: no syscalls)
ENG      := math matmul transformer tokenizer pretok sample model
BM_OBJ   += $(patsubst %,build/bm/eng_%.o,$(ENG))
KERNEL   := build/kernel8.img

UPSTREAM_DIR    := third_party/llm.asm
UPSTREAM_URL    := https://github.com/alesha-pro/llm.asm
UPSTREAM_COMMIT := 4329d9dd47dbe6484dba1863e0409ae3583f8409

# Run the binary with qemu when cross-building on a non-ARM host.
ifeq ($(shell uname -m),aarch64)
RUNNER   ?=
else
RUNNER   ?= qemu-aarch64
endif

# make sdcard: build/sdcard/ holds everything a FAT32 SD card for the Pi 3 needs:
# the GPU firmware (from firmware/, see docs/first-boot.md), config.txt, our
# kernel and the model.
SD_MODEL ?= models/qwen3-0.6b-q4_k-e4.asmbin
FIRMWARE := bootcode.bin start.elf fixup.dat

.PHONY: all kernel emu sdcard test test-info test-math test-tokenizer test-forward test-serve test-baremetal upstream clean

all: $(BIN) $(KERNEL)

kernel: $(KERNEL)

build:
	mkdir -p build

build/%.o: src/%.s $(INC) | build
	$(AS) $(ASFLAGS) -o $@ $<

$(BIN): $(OBJ)
	$(LD) $(LDFLAGS) -o $@ $(OBJ)
	@ls -l $@

build/bm:
	mkdir -p build/bm

build/bm/%.o: bm/%.s include/bm.inc include/usb.inc include/fb.inc | build/bm
	$(AS) $(ASFLAGS) -o $@ $<

build/bm/eng_%.o: src/%.s $(INC) | build/bm
	$(AS) $(ASFLAGS) --defsym BAREMETAL=1 -o $@ $<

build/kernel8.elf: $(BM_OBJ) bm/link.ld
	$(LD) -T bm/link.ld --no-warn-rwx-segments -o $@ $(BM_OBJ)

$(KERNEL): build/kernel8.elf
	$(OBJCOPY) -O binary $< $@
	@ls -l $@

# Test harnesses: their own _start, linked with the library objects (no main.o).
LIB_OBJ  := $(filter-out build/main.o build/run.o build/serve.o,$(OBJ))
TEST_MATH := build/test-math

build/test_%.o: tests/test_%.s $(INC) | build
	$(AS) $(ASFLAGS) -o $@ $<

$(TEST_MATH): build/test_math.o $(LIB_OBJ)
	$(LD) $(LDFLAGS) -o $@ $^

upstream: $(UPSTREAM_DIR)/.pinned

$(UPSTREAM_DIR)/.pinned:
	rm -rf $(UPSTREAM_DIR)
	git init -q $(UPSTREAM_DIR)
	git -C $(UPSTREAM_DIR) fetch -q --depth 1 $(UPSTREAM_URL) $(UPSTREAM_COMMIT)
	git -C $(UPSTREAM_DIR) checkout -q FETCH_HEAD
	touch $@

# Python for the tests: a local venv (system numpy + the reference tokenizer).
VENV := .venv
PY   := $(VENV)/bin/python

$(VENV)/.ok:
	python3 -m venv --system-site-packages $(VENV)
	$(VENV)/bin/pip install -q tokenizers==0.23.3
	touch $@

test: test-info test-math test-tokenizer test-forward test-serve test-baremetal

test-info: $(BIN) upstream $(VENV)/.ok
	$(PY) tests/test_info.py --bin $(BIN) --upstream $(UPSTREAM_DIR) --work build/test --runner "$(RUNNER)"

test-math: $(TEST_MATH) $(VENV)/.ok
	$(PY) tests/test_math.py --bin $(TEST_MATH) --runner "$(RUNNER)"

test-tokenizer: $(BIN) upstream $(VENV)/.ok
	$(PY) tests/test_tokenizer.py --bin $(BIN) --upstream $(UPSTREAM_DIR) --work build/test --runner "$(RUNNER)"

test-forward: $(BIN) upstream $(VENV)/.ok
	$(PY) tests/test_forward.py --bin $(BIN) --upstream $(UPSTREAM_DIR) --work build/test --runner "$(RUNNER)"

test-serve: $(BIN) upstream $(VENV)/.ok
	$(PY) tests/test_serve.py --bin $(BIN) --upstream $(UPSTREAM_DIR) --work build/test --runner "$(RUNNER)"

test-baremetal: $(KERNEL) $(BIN) upstream $(VENV)/.ok
	$(PY) tests/test_baremetal.py --kernel $(KERNEL) --shots build/test/screens \
		--bin $(BIN) --upstream $(UPSTREAM_DIR) --work build/test --runner "$(RUNNER)"

# The emulated Pi 3B with its HDMI screen in a window, a USB keyboard (qemu
# puts a hub in front of it, like the Pi's board), and the serial console in
# this terminal (Ctrl-C quits). MODEL=file.asmbin loads a model as the
# initramfs, at 0x8000000 as on the Pi.
emu: $(KERNEL)
	qemu-system-aarch64 -M raspi3b -kernel $(KERNEL) -serial stdio -device usb-kbd \
		-global bcm2835-fb.xres=1280 -global bcm2835-fb.yres=800 \
		$(if $(MODEL),-initrd $(MODEL))

sdcard: $(KERNEL) bm/config.txt
	rm -rf build/sdcard && mkdir -p build/sdcard
	cp $(KERNEL) bm/config.txt build/sdcard/
	cp $(SD_MODEL) build/sdcard/model.asmbin
	cp docs/first-boot.md build/sdcard/FIRST-BOOT.txt
	@missing=""; for f in $(FIRMWARE); do \
	  if [ -f firmware/$$f ]; then cp firmware/$$f build/sdcard/; else missing="$$missing $$f"; fi; done; \
	for f in firmware/*.dtb firmware/LICENCE.broadcom; do [ -f "$$f" ] && cp "$$f" build/sdcard/; done; \
	ls -l build/sdcard; \
	if [ -n "$$missing" ]; then echo "sdcard: firmware/ is missing:$$missing (see docs/first-boot.md)"; exit 1; fi

clean:
	rm -rf build
