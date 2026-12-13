// boot.s - kernel8.img entry: exception level, FP/NEON, stack, .bss,
// exception vectors, MMU and caches (mmu.s), then kmain.
//
// The Pi 3 firmware (armstub8) and qemu's raspi3b board start core 0 at
// 0x80000 in EL2 (EL3 on some setups) and hold cores 1-3 on the spin table.
// We drop to EL1 (where the kernels and, later, the MMU setup run), with
// FP/SIMD untrapped at every level: the inference kernels are NEON code.
// Cores 1-3 come in at secondary_entry (released by smp_release, smp.s),
// take the same way down to EL1, and wait there for core 0's page tables.

    .include "bm.inc"

    .section .text.boot, "ax"
    .global _start
_start:
    mov     x21, x0                             // device tree from the firmware (or 0)
    mrs     x0, mpidr_el1
    and     x0, x0, #3
    cbnz    x0, park                            // only core 0 boots
    adr     x20, el1_entry                      // where the EL drop ends
    mrs     x0, CurrentEL
    lsr     x0, x0, #2
    LA      x1, boot_el                         // in .data: survives the .bss clear
    str     x0, [x1]
    LA      x1, boot_dtb
    str     x21, [x1]
    cmp     x0, #3
    b.eq    from_el3
    cmp     x0, #2
    b.eq    from_el2
    b       el1_entry

from_el3:
    mrs     x0, S3_1_C15_C2_1                   // CPUECTLR_EL1.SMPEN: the A53 needs it
    orr     x0, x0, #(1 << 6)                   // before its caches go on (armstub8 has
    msr     S3_1_C15_C2_1, x0                   // done this when we start in EL2)
    isb
    mov     x0, #0x5b1                          // NS, RW (lower ELs AArch64), HCE, SMD, RES1
    msr     scr_el3, x0
    mov     x0, #0x3c9                          // EL2h, DAIF masked
    msr     spsr_el3, x0
    adr     x0, from_el2
    msr     elr_el3, x0
    eret

from_el2:
    mov     x0, #(1 << 31)                      // HCR_EL2.RW: EL1 is AArch64
    msr     hcr_el2, x0
    mrs     x0, cnthctl_el2                     // EL1 may use the physical timer
    orr     x0, x0, #3
    msr     cnthctl_el2, x0
    msr     cntvoff_el2, xzr
    mov     x0, #0x33ff                         // CPTR_EL2: no FP/SIMD traps
    msr     cptr_el2, x0
    msr     hstr_el2, xzr
    MOV32   x0, 0x30d00800                      // SCTLR_EL1: RES1 bits, MMU and caches off
    msr     sctlr_el1, x0
    mov     x0, #0x3c5                          // EL1h, DAIF masked
    msr     spsr_el2, x0
    msr     elr_el2, x20                        // el1_entry or sec_el1
    eret

el1_entry:
    mov     x0, #(3 << 20)                      // CPACR_EL1.FPEN: no FP/SIMD traps
    msr     cpacr_el1, x0
    isb
    LA      x0, vectors
    msr     vbar_el1, x0
    // zero .bss (16-byte aligned by the linker script)
    LA      x0, __bss_start
    LA      x1, __bss_end
1:  cmp     x0, x1
    b.hs    2f
    stp     xzr, xzr, [x0], #16
    b       1b
2:  LA      x0, stacks
    add     x0, x0, #STACK_SIZE                 // core 0's stack top
    mov     sp, x0
    mov     x29, #0
    LA      x0, boot_dtb                        // read it while page 0 is still
    ldr     x0, [x0]                            // reachable (the MMU leaves it out)
    bl      fdt_initrd
    bl      smp_release                         // cores 1-3: to secondary_entry
    bl      mmu_on                              // MMU and caches
    bl      kmain
    .global halt
halt:
    wfe
    b       halt

park:
    wfe
    b       park

// Cores 1-3, from the spin table, MMU off.
    .global secondary_entry
secondary_entry:
    adr     x20, sec_el1
    mrs     x0, CurrentEL
    lsr     x0, x0, #2
    cmp     x0, #3
    b.eq    from_el3
    cmp     x0, #2
    b.eq    from_el2
sec_el1:
    mov     x0, #(3 << 20)                      // CPACR_EL1.FPEN
    msr     cpacr_el1, x0
    isb
    LA      x0, vectors
    msr     vbar_el1, x0
    mrs     x19, mpidr_el1
    and     x19, x19, #3
    LA      x0, stacks                          // stack: stacks + (core + 1) * size
    add     x1, x19, #1
    mov     x2, #STACK_SIZE
    madd    x0, x1, x2, x0
    mov     sp, x0
    mov     x29, #0
    LA      x1, smp_go                          // wait for core 0's page tables
1:  ldr     w0, [x1]                            // (caches off: straight from RAM)
    cbnz    w0, 2f
    wfe
    b       1b
2:  bl      mmu_secondary
    b       smp_worker

// ---------------------------------------------------------------------------
// Exception vectors: 16 entries of 0x80 bytes. Each saves x0/x1, puts its
// index in x0 and goes to exc_entry, which saves the rest and reports.
// A BRK in EL1 resumes after the instruction (a test of the whole path);
// so does a memory fault while a probe is armed (fault_resume, mmu.s), without
// a report; anything else is reported and the core halts.
// ---------------------------------------------------------------------------
    .equ FRAME, 256                             // x0..x30, ELR

.macro VENTRY idx
    .balign 0x80
    sub     sp, sp, #FRAME
    stp     x0, x1, [sp]
    mov     x0, #\idx
    b       exc_entry
.endm

    .text
    .balign 0x800
    .global vectors
vectors:
    VENTRY 0                                    // current EL, SP_EL0: sync, IRQ, FIQ, SError
    VENTRY 1
    VENTRY 2
    VENTRY 3
    VENTRY 4                                    // current EL, SP_ELx
    VENTRY 5
    VENTRY 6
    VENTRY 7
    VENTRY 8                                    // lower EL, AArch64
    VENTRY 9
    VENTRY 10
    VENTRY 11
    VENTRY 12                                   // lower EL, AArch32
    VENTRY 13
    VENTRY 14
    VENTRY 15

exc_entry:
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x6, x7, [sp, #48]
    stp     x8, x9, [sp, #64]
    stp     x10, x11, [sp, #80]
    stp     x12, x13, [sp, #96]
    stp     x14, x15, [sp, #112]
    stp     x16, x17, [sp, #128]
    stp     x18, x19, [sp, #144]
    stp     x20, x21, [sp, #160]
    stp     x22, x23, [sp, #176]
    stp     x24, x25, [sp, #192]
    stp     x26, x27, [sp, #208]
    stp     x28, x29, [sp, #224]
    str     x30, [sp, #240]
    mov     x19, x0                             // vector index
    cmp     x19, #4                             // an armed probe's memory fault?
    b.ne    1f
    mrs     x1, esr_el1
    lsr     x1, x1, #26
    cmp     x1, #0x25                           // data abort in EL1
    b.eq    2f
    cmp     x1, #0x21                           // instruction abort in EL1
    b.ne    1f
2:  LA      x1, fault_resume
    ldr     x2, [x1]
    cbz     x2, 1f
    str     xzr, [x1]
    msr     elr_el1, x2
    b       exc_return
1:  bl      fb_panic                            // on the screen even while booting
    mov     x0, x19
    bl      exc_report                          // (x0 = index)
    // resume only a synchronous BRK taken from EL1 itself
    cmp     x19, #4
    b.ne    9f
    mrs     x0, esr_el1
    lsr     x0, x0, #26                         // EC
    cmp     x0, #0x3c
    b.ne    9f
    mrs     x0, elr_el1
    add     x0, x0, #4
    msr     elr_el1, x0
exc_return:
    ldp     x2, x3, [sp, #16]
    ldp     x4, x5, [sp, #32]
    ldp     x6, x7, [sp, #48]
    ldp     x8, x9, [sp, #64]
    ldp     x10, x11, [sp, #80]
    ldp     x12, x13, [sp, #96]
    ldp     x14, x15, [sp, #112]
    ldp     x16, x17, [sp, #128]
    ldp     x18, x19, [sp, #144]
    ldp     x20, x21, [sp, #160]
    ldp     x22, x23, [sp, #176]
    ldp     x24, x25, [sp, #192]
    ldp     x26, x27, [sp, #208]
    ldp     x28, x29, [sp, #224]
    ldr     x30, [sp, #240]
    ldp     x0, x1, [sp]
    add     sp, sp, #FRAME
    eret
9:  LA      x0, s_halted
    bl      uart_puts
    b       halt

// exc_report(x0 = vector index): one line on the UART.
exc_report:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x0
    LA      x0, s_exc
    bl      uart_puts
    LA      x1, exc_kinds
    and     x2, x19, #3
    ldr     x0, [x1, x2, lsl #3]
    bl      uart_puts
    LA      x0, s_from
    bl      uart_puts
    LA      x1, exc_sources
    lsr     x2, x19, #2
    ldr     x0, [x1, x2, lsl #3]
    bl      uart_puts
    LA      x0, s_esr
    bl      uart_puts
    mrs     x0, esr_el1
    bl      uart_hex
    LA      x0, s_elr
    bl      uart_puts
    mrs     x0, elr_el1
    bl      uart_hex
    LA      x0, s_far
    bl      uart_puts
    mrs     x0, far_el1
    bl      uart_hex
    LA      x0, s_nl
    bl      uart_puts
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .section .rodata
    .balign 8
exc_kinds:      .quad s_sync, s_irq, s_fiq, s_serror
exc_sources:    .quad s_el1t, s_el1h, s_el0_64, s_el0_32
s_exc:      .asciz "\nexception: "
s_sync:     .asciz "synchronous"
s_irq:      .asciz "IRQ"
s_fiq:      .asciz "FIQ"
s_serror:   .asciz "SError"
s_from:     .asciz " from "
s_el1t:     .asciz "EL1 (SP_EL0)"
s_el1h:     .asciz "EL1"
s_el0_64:   .asciz "EL0 (AArch64)"
s_el0_32:   .asciz "EL0 (AArch32)"
s_esr:      .asciz ", ESR "
s_elr:      .asciz " ELR "
s_far:      .asciz " FAR "
s_nl:       .asciz "\n"
s_halted:   .asciz "halted.\n"

    .data
    .balign 8
    .global boot_el
boot_el:    .quad 0                             // exception level at entry
    .global boot_dtb
boot_dtb:   .quad 0                             // x0 at entry: the device tree

    .bss
    .balign 16
    .global stacks
stacks:     .skip STACK_SIZE * N_CORES
