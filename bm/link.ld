/* link.ld - kernel8.img for the Raspberry Pi 3: the firmware (and qemu's
 * raspi3b board) loads the image at 0x80000 and starts core 0 at its first
 * byte. Cores 1-3 wait on the spin table at 0xd8/0xe0/0xe8/0xf0.
 *
 * Code, constants and data start on their own 4 KiB pages: mmu.s maps them
 * read-only + executable, read-only, and read-write. */

ENTRY(_start)

SECTIONS
{
    . = 0x80000;
    __text_start = .;
    .text : {
        KEEP(*(.text.boot))
        *(.text .text.*)
    }
    . = ALIGN(4096);
    __text_end = .;
    .rodata : { *(.rodata .rodata.*) }
    . = ALIGN(4096);
    __rodata_end = .;
    .data : { *(.data .data.*) }
    .bss (NOLOAD) : ALIGN(4096) {
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(16);
        __bss_end = .;
    }
    __end = .;
    /DISCARD/ : { *(.comment) *(.note*) }
}

/* the model goes in at 0x8000000 (bm/llm.s): the kernel must end below it */
ASSERT(__end <= 0x8000000, "kernel too big: it would overlap the model")
/* mmu.s maps only the first 2 MiB in 4 KiB pages */
ASSERT(__rodata_end <= 0x200000, "code and constants must stay below 2 MiB")
