// mmu.s - identity-mapped page tables, MMU and caches on (EL1, 4 KiB granule,
// 39-bit addresses).
//
//   0x00000000  page 0: not mapped, so a null pointer faults. (It holds the
//               spin table: release cores 1-3 before calling mmu_on.)
//   first 2 MiB 4 KiB pages: code read-only + executable, constants
//               read-only, everything else read-write, never executable
//   ..0x3F000000  RAM: normal memory, write-back cacheable, inner shareable
//   0x3F000000  peripherals, and 0x40000000 (1 GiB) the per-core ones: device
//   above       not mapped
//
// SCTLR_EL1.WXN is on: nothing is both writable and executable.

    .include "bm.inc"

    .equ MAIR,      0x000000000044FF04          // 0: device nGnRE, 1: normal write-back, 2: normal non-cacheable
    // T0SZ 25 (39 bits), walks write-back + inner shareable, no TTBR1, 32-bit PA
    .equ TCR,       (25 | (1 << 8) | (1 << 10) | (3 << 12) | (1 << 23))
    // RES1 bits + M, C, SA, I, WXN
    .equ SCTLR,     (0x30d00800 | 1 | (1 << 2) | (1 << 3) | (1 << 12) | (1 << 19))

    .equ D_BLOCK,   1
    .equ D_TABLE,   3
    .equ D_PAGE,    3
    .equ D_NX,      (3 << 53)                   // UXN | PXN
    .equ D_UXN,     (1 << 54)
    .equ D_RO,      (1 << 7)
    .equ D_DEVICE,  ((1 << 10) | D_NX)                      // AF, attr 0
    .equ D_NORMAL,  ((1 << 10) | (3 << 8) | (1 << 2))       // AF, inner shareable, attr 1
    .equ D_NORMAL_NC, ((1 << 10) | (3 << 8) | (2 << 2))     // attr 2

    .equ PERIPH_L2, (PERIPH_BASE >> 21)         // first 2 MiB block of peripherals

    .text
// ---------------------------------------------------------------------------
// mmu_on(): build the tables, then turn on the MMU and both caches.
// Call once per core with the MMU off, after .bss is cleared. Leaf.
// ---------------------------------------------------------------------------
    .global mmu_on
mmu_on:
    // level 1: 1 GiB entries
    LA      x0, l1_table
    LA      x1, l2_table
    orr     x2, x1, #D_TABLE
    str     x2, [x0]
    ldr     x2, =(0x40000000 | D_DEVICE | D_BLOCK)
    str     x2, [x0, #8]

    // level 2: 2 MiB blocks; the first is a table of pages
    LA      x3, l3_table
    orr     x2, x3, #D_TABLE
    str     x2, [x1]
    ldr     x4, =(D_NORMAL | D_NX | D_BLOCK)
    ldr     x5, =(D_DEVICE | D_BLOCK)
    mov     x6, #1
1:  cmp     x6, #PERIPH_L2
    csel    x7, x4, x5, lo
    orr     x7, x7, x6, lsl #21
    str     x7, [x1, x6, lsl #3]
    add     x6, x6, #1
    cmp     x6, #512
    b.lo    1b

    // level 3: 4 KiB pages of the first 2 MiB (entry 0 stays invalid)
    LA      x8, __text_start
    LA      x9, __text_end
    LA      x10, __rodata_end
    ldr     x4, =(D_NORMAL | D_NX | D_PAGE)                 // read-write
    ldr     x5, =(D_NORMAL | D_NX | D_RO | D_PAGE)          // constants
    ldr     x11, =(D_NORMAL | D_UXN | D_RO | D_PAGE)        // code
    mov     x6, #1
2:  lsl     x12, x6, #12                        // address
    mov     x7, x4
    cmp     x12, x8
    b.lo    3f
    cmp     x12, x10
    b.hs    3f
    cmp     x12, x9
    csel    x7, x11, x5, lo
3:  orr     x7, x7, x12
    str     x7, [x3, x6, lsl #3]
    add     x6, x6, #1
    cmp     x6, #512
    b.lo    2b

    // The tables were written with the caches off: drop any stale lines
    // before the (cacheable) table walks can see them.
    dsb     sy
    mov     x2, x0                              // the three tables are contiguous
    add     x3, x0, #(3 * 4096)
4:  dc      ivac, x2
    add     x2, x2, #64
    cmp     x2, x3
    b.lo    4b
    dsb     sy

mmu_enable:                                     // x0 = the level 1 table
    ldr     x2, =MAIR
    msr     mair_el1, x2
    ldr     x2, =TCR
    msr     tcr_el1, x2
    msr     ttbr0_el1, x0
    isb
    ic      iallu
    tlbi    vmalle1
    dsb     sy
    isb
    ldr     x2, =SCTLR
    msr     sctlr_el1, x2
    isb
    ret

// mmu_secondary(): cores 1-3 turn on their MMU and caches with core 0's
// tables, as they are (smp_start waits until they are final). Leaf.
    .global mmu_secondary
mmu_secondary:
    LA      x0, l1_table
    b       mmu_enable
    .ltorg

// ---------------------------------------------------------------------------
// mmu_uncache(x0 = address, x1 = bytes): remap the 2 MiB blocks covering the
// range as normal non-cacheable memory (for the framebuffer, which the
// display reads behind the caches). Break-before-make: the entries go invalid
// and the TLB is flushed before the new ones are written. Not for the first
// 2 MiB (pages) or the peripherals. Leaf.
// ---------------------------------------------------------------------------
    .global mmu_uncache
mmu_uncache:
    LA      x2, l2_table
    add     x4, x0, x1
    add     x4, x4, #0x200, lsl #12
    sub     x4, x4, #1                          // + 2 MiB - 1
    lsr     x4, x4, #21                         // end block (exclusive)
    lsr     x3, x0, #21                         // first block
    cmp     x3, #1
    csinc   x3, x3, xzr, hs                     // not block 0
    mov     x5, #PERIPH_L2
    cmp     x4, x5
    csel    x4, x4, x5, lo
    cmp     x3, x4
    b.hs    9f
    mov     x5, x3
1:  str     xzr, [x2, x5, lsl #3]
    add     x5, x5, #1
    cmp     x5, x4
    b.lo    1b
    dsb     ishst
    tlbi    vmalle1is                           // every core's TLB
    dsb     ish
    isb
    ldr     x6, =(D_NORMAL_NC | D_NX | D_BLOCK)
2:  orr     x7, x6, x3, lsl #21
    str     x7, [x2, x3, lsl #3]
    add     x3, x3, #1
    cmp     x3, x4
    b.lo    2b
    dsb     ishst
    isb
9:  ret
    .ltorg

// ---------------------------------------------------------------------------
// Probes: try one access; x0 = 1 if it worked, 0 if it faulted. While
// fault_resume is set, the exception handler (boot.s) answers a memory fault
// by clearing it and continuing there, silently.
// ---------------------------------------------------------------------------
.macro ARM_PROBE
    LA      x9, 9f
    LA      x10, fault_resume
    str     x9, [x10]
    isb
.endm
.macro DISARM_PROBE
    dsb     sy
    isb
    str     xzr, [x10]
    mov     x0, #1
.endm

    .global probe_read
probe_read:                                     // x0 = address
    ARM_PROBE
    ldrb    w1, [x0]
    DISARM_PROBE
    ret
9:  mov     x0, #0
    ret

    .global probe_write
probe_write:                                    // x0 = address (its value is kept)
    ARM_PROBE
    ldrb    w1, [x0]
    strb    w1, [x0]
    DISARM_PROBE
    ret
9:  mov     x0, #0
    ret

    .global probe_exec
probe_exec:                                     // x0 = address of a RET instruction
    stp     x29, x30, [sp, #-16]!
    ARM_PROBE
    blr     x0
    DISARM_PROBE
    ldp     x29, x30, [sp], #16
    ret
9:  mov     x0, #0
    ldp     x29, x30, [sp], #16
    ret

// ---------------------------------------------------------------------------
// read_speed(x0 = address, x1 = bytes (multiple of 64), x2 = passes)
//   -> x0 = MB/s reading the range with NEON loads, x1 = timer Hz. Leaf.
// ---------------------------------------------------------------------------
    .global read_speed
read_speed:
    mul     x3, x1, x2                          // total bytes
    isb
    mrs     x4, cntpct_el0
1:  mov     x5, x0
    add     x6, x0, x1
2:  ldp     q0, q1, [x5]
    ldp     q2, q3, [x5, #32]
    add     x5, x5, #64
    cmp     x5, x6
    b.lo    2b
    subs    x2, x2, #1
    b.ne    1b
    dsb     sy
    isb
    mrs     x5, cntpct_el0
    sub     x5, x5, x4
    cmp     x5, #1
    csinc   x5, x5, xzr, hs                     // at least one tick
    mrs     x1, cntfrq_el0
    mul     x3, x3, x1
    udiv    x3, x3, x5                          // bytes per second
    ldr     x4, =1000000
    udiv    x0, x3, x4
    ret
    .ltorg

    .bss
    .balign 4096
l1_table:   .skip 4096                          // keep these three together
l2_table:   .skip 4096
l3_table:   .skip 4096
    .balign 8
    .global fault_resume
fault_resume:   .skip 8
