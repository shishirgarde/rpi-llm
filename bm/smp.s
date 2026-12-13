// smp.s - cores 1-3 and the job pool that the engine's pool_run uses.
//
// Start: the firmware (armstub8; qemu's raspi3b board has the same stub)
// holds cores 1-3 in a WFE loop, each watching its spin-table word at 0xE0,
// 0xE8, 0xF0, and jumps to the address it finds there. smp_release writes
// secondary_entry (boot.s) to all three before core 0 turns its MMU on (the
// MMU leaves page 0 unmapped). The cores drop to EL1, take their own stack,
// and wait with their MMU off for smp_go; smp_start sets it once core 0's
// page tables are final (after the framebuffer remap), and each core turns
// on its MMU with those tables (mmu_secondary), then joins the pool.
//
// Pool: the same contract as src/threads.s on Linux. pool_run(fn) runs
// fn(id, n) on n cores, id = 0 (core 0, the caller) .. n-1, and returns when
// all are done. The jobs split their work by id, so results are the same for
// any n. Synchronisation (no LSE atomics on the A53: ldaxr/stlxr):
//   core 0:  job fields, done = 0 (plain)  ->  stlr gen+1 (release), SEV
//   worker:  ldaxr gen (acquire) sees it -> runs the job -> done += 1
//            (stlxr, release), SEV
//   core 0:  ldaxr done == n-1 (acquire) -> sees every output
// Waiting is WFE: a store to a line another core holds exclusive (the
// ldaxr) clears its monitor and wakes it, and the SEVs make sure. Workers
// whose id is >= n (fewer cores asked for with `cores N`) sit the job out.

    .include "bm.inc"

    .equ SPIN_TABLE, 0xE0                       // core 1's word; cores 2, 3 follow
    .equ START_MS,   200                        // how long cores get to check in

    .text
// ---------------------------------------------------------------------------
// smp_release(): point cores 1-3 at secondary_entry. MMU and caches off
// (core 0, from el1_entry, after .bss is cleared). Leaf.
// ---------------------------------------------------------------------------
    .global smp_release
smp_release:
    LA      x0, secondary_entry
    mov     x1, #SPIN_TABLE
    str     x0, [x1]
    str     x0, [x1, #8]
    str     x0, [x1, #16]
    dsb     sy
    sev
    ret

// ---------------------------------------------------------------------------
// smp_start(): let the cores turn on their MMUs and wait for them to check
// in; prints "cores: N running". Core 0, MMU on, page tables final.
// ---------------------------------------------------------------------------
    .global smp_start
smp_start:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    LA      x0, smp_go
    mov     w1, #1
    str     w1, [x0]
    dc      civac, x0                           // they read it with their caches off
    dsb     sy
    sev
    MOV32   x0, (START_MS * 1000)
    bl      deadline
    mov     x19, x0
    LA      x20, smp_online
1:  ldar    w0, [x20]
    cmp     w0, #(N_CORES - 1)
    b.hs    2f
    isb
    mrs     x1, cntpct_el0
    cmp     x1, x19
    b.lo    1b
2:  ldar    w0, [x20]
    add     x0, x0, #1
    LA      x1, smp_avail
    str     x0, [x1]
    LA      x1, pool_n
    str     x0, [x1]
    mov     x0, #0
    bl      cmd_cores
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ---------------------------------------------------------------------------
// smp_worker: cores 1-3 after mmu_secondary. Checks in, then runs jobs.
// Never returns.
// ---------------------------------------------------------------------------
    .global smp_worker
smp_worker:
    LA      x1, smp_online                      // pool id = order of checking in
1:  ldaxr   w2, [x1]
    add     w2, w2, #1
    stlxr   w3, w2, [x1]
    cbnz    w3, 1b
    mov     x19, x2
    sev
    LA      x21, pool_gen
    LA      x22, pool_done
    ldar    w20, [x21]                          // jobs from now on
2:  ldaxr   w0, [x21]
    cmp     w0, w20
    b.ne    3f
    wfe
    b       2b
3:  mov     w20, w0
    LA      x1, pool_n
    ldr     x1, [x1]
    cmp     x19, x1
    b.hs    2b                                  // not needed for this one
    LA      x9, pool_fn
    ldr     x9, [x9]
    mov     x0, x19
    blr     x9
4:  ldxr    w0, [x22]
    add     w0, w0, #1
    stlxr   w1, w0, [x22]
    cbnz    w1, 4b
    sev
    b       2b

// ---------------------------------------------------------------------------
// pool_run(x0 = fn): fn(x0 = id, x1 = n) on n cores; returns when all are
// done. fn follows AAPCS64. Core 0 only.
// ---------------------------------------------------------------------------
    .global pool_run
pool_run:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    LA      x20, pool_n
    ldr     x20, [x20]
    cmp     x20, #1
    b.hi    1f
    mov     x0, #0                              // one core: just call it
    mov     x1, #1
    blr     x19
    b       9f
1:  LA      x0, pool_fn
    str     x19, [x0]
    LA      x21, pool_done
    str     wzr, [x21]
    LA      x22, pool_gen
    ldr     w0, [x22]
    add     w0, w0, #1
    stlr    w0, [x22]                           // job and done = 0 before gen
    sev
    mov     x0, #0                              // core 0's share
    mov     x1, x20
    blr     x19
    sub     x20, x20, #1
2:  ldaxr   w0, [x21]
    cmp     w0, w20
    b.eq    3f
    wfe
    b       2b
3:  clrex
9:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ---------------------------------------------------------------------------
// cores [N]: how many cores the engine uses (1 .. the number running).
// x0 = the argument text, or 0. Also called by smp_start (x0 = 0).
// ---------------------------------------------------------------------------
    .global cmd_cores
cmd_cores:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    cbz     x0, 5f
    ldrb    w1, [x0]
    cbz     w1, 5f
    sub     w1, w1, #'0'                        // one digit
    ldrb    w2, [x0, #1]
    cbnz    w2, 8f
    cmp     w1, #1
    b.lo    8f
    LA      x2, smp_avail
    ldr     x2, [x2]
    cmp     x1, x2
    b.hi    8f
    LA      x2, pool_n
    str     x1, [x2]
5:  LA      x0, s_cores
    bl      uart_puts
    LA      x0, pool_n
    ldr     x0, [x0]
    bl      uart_dec
    LA      x0, s_of
    bl      uart_puts
    LA      x0, smp_avail
    ldr     x0, [x0]
    bl      uart_dec
    LA      x0, s_running
    bl      uart_puts
    b       9f
8:  LA      x0, s_usage
    bl      uart_puts
    LA      x0, smp_avail
    ldr     x0, [x0]
    bl      uart_dec
    LA      x0, s_nl1
    bl      uart_puts
9:  ldp     x29, x30, [sp], #16
    ret

    .section .rodata
s_cores:    .asciz "cores: using "
s_of:       .asciz " of "
s_running:  .asciz " running\n"
s_usage:    .asciz "usage: /cores [N], N from 1 to "
s_nl1:      .asciz "\n"

    .data
    .balign 8
    .global smp_avail, pool_n
smp_avail:  .quad 1                             // cores running (core 0 + those checked in)
pool_n:     .quad 1                             // cores the engine uses

    .bss
    .balign 64                                  // each on its own cache line
    .global smp_go
smp_go:     .skip 64                            // u32: 1 = page tables final, come in
smp_online: .skip 64                            // u32: cores 1-3 checked in
pool_gen:   .skip 64                            // u32: job generation
pool_done:  .skip 64                            // u32: workers finished with this job
pool_fn:    .skip 64
