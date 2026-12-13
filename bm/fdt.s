// fdt.s - the one thing we need from the device tree the firmware passes in
// x0: where it put the initramfs (/chosen linux,initrd-start / -end), which
// holds the model. The Pi firmware fills these in for config.txt's
// `initramfs` line; qemu does for -initrd when given a -dtb.
//
// Runs before the MMU is on, where memory is Device type and an unaligned
// load faults: every load here is a 4-byte aligned word or a byte.

    .include "bm.inc"

    .equ FDT_MAGIC,      0xd00dfeed
    .equ FDT_BEGIN_NODE, 1
    .equ FDT_END_NODE,   2
    .equ FDT_PROP,       3
    .equ FDT_NOP,        4
    .equ FDT_END,        9

    .text
// fdt_initrd(x0 = device tree, or 0) -> initrd_start / initrd_end (0 if
// there is none). Leaf; x0-x15.
    .global fdt_initrd
fdt_initrd:
    LA      x15, initrd_start
    stp     xzr, xzr, [x15]
    cbz     x0, 9f
    tst     x0, #3
    b.ne    9f
    ldr     w1, [x0]
    rev     w1, w1
    MOV32   x2, FDT_MAGIC
    cmp     w1, w2
    b.ne    9f
    ldr     w1, [x0, #4]                        // total size
    rev     w1, w1
    add     x3, x0, x1                          // end
    ldr     w1, [x0, #8]                        // structure block
    rev     w1, w1
    add     x4, x0, x1                          // p
    ldr     w1, [x0, #12]                       // strings block
    rev     w1, w1
    add     x5, x0, x1
    mov     x6, #0                              // depth
    mov     x7, #0                              // inside /chosen
1:  cmp     x4, x3
    b.hs    9f
    ldr     w8, [x4], #4
    rev     w8, w8
    cmp     w8, #FDT_BEGIN_NODE
    b.eq    2f
    cmp     w8, #FDT_END_NODE
    b.eq    4f
    cmp     w8, #FDT_PROP
    b.eq    5f
    cmp     w8, #FDT_NOP
    b.eq    1b
    b       9f                                  // FDT_END or garbage
2:  add     x6, x6, #1                          // a node: is it /chosen?
    mov     x7, #0
    cmp     x6, #2
    b.ne    3f
    mov     x0, x4
    LA      x1, s_chosen
21: ldrb    w9, [x0], #1
    ldrb    w10, [x1], #1
    cmp     w9, w10
    b.ne    3f
    cbnz    w9, 21b
    mov     x7, #1
3:  ldrb    w9, [x4], #1                        // skip the name, then align
    cbnz    w9, 3b
    add     x4, x4, #3
    and     x4, x4, #~3
    b       1b
4:  cmp     x6, #2
    csel    x7, xzr, x7, eq
    sub     x6, x6, #1
    b       1b
5:  ldr     w9, [x4]                            // a property: length, name
    rev     w9, w9
    ldr     w10, [x4, #4]
    rev     w10, w10
    add     x11, x4, #8                         // its value
    add     x4, x11, x9
    add     x4, x4, #3
    and     x4, x4, #~3
    cbz     x7, 1b
    add     x10, x5, x10                        // name
    LA      x12, s_start
    mov     x13, #0
6:  mov     x0, x10
    mov     x1, x12
61: ldrb    w2, [x0], #1
    ldrb    w14, [x1], #1
    cmp     w2, w14
    b.ne    7f
    cbnz    w2, 61b
    ldr     w2, [x11]                           // 4 or 8 bytes, big-endian
    rev     w2, w2
    cmp     w9, #8
    b.ne    62f
    ldr     w14, [x11, #4]
    rev     w14, w14
    orr     x2, x14, x2, lsl #32
62: str     x2, [x15, x13]
    b       1b
7:  cbnz    x13, 1b                             // tried both names
    LA      x12, s_end
    mov     x13, #8
    b       6b
9:  ret

    .section .rodata
s_chosen:   .asciz "chosen"
s_start:    .asciz "linux,initrd-start"
s_end:      .asciz "linux,initrd-end"

    .data
    .balign 8
    .global initrd_start, initrd_end
initrd_start:   .quad 0
initrd_end:     .quad 0
