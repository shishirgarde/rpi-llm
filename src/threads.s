// threads.s - a fixed pool of worker threads (clone + futex, no libc).
//
// pool_init(n) starts n - 1 workers; the calling (main) thread is worker 0.
// pool_run(fn) runs fn(id, n) on every worker at once, id = 0 .. n-1, and
// returns when all have finished. Jobs split their work by id (static
// partition by output rows or heads), so every output value is computed by
// one thread with the same instructions whatever n is: results are
// bit-identical for any thread count.
//
// Synchronisation (ARMv8.0: no LSE atomics on the Cortex-A53, so counters
// use ldaxr/stlxr loops):
//   main:   job fields (plain stores)  ->  stlr gen+1         (release)
//   worker: ldar gen (acquire) sees the new value -> reads the job, runs it,
//           writes its outputs (plain)  ->  done += 1 (stlxr, release)
//   main:   ldar done == n-1 (acquire)  ->  sees every output
// Waiting spins first (POOL_SPIN polls), then sleeps on a futex. A sleeper
// announces itself before its last check (Dekker): worker increments
// `sleepers` (stlxr) then re-reads gen (ldar); main stores gen (stlr) then
// reads `sleepers` (ldar). A store-release followed by a load-acquire is
// never reordered, so either main sees the sleeper and wakes it, or the
// worker sees the new gen and does not sleep. FUTEX_WAIT itself re-checks
// the value in the kernel. `main_wait` / done is the same pattern the other
// way.

    .include "sys.inc"

    .equ MAX_THREADS,   8
    .equ STACK_BYTES,   (64 * 1024)
    .equ POOL_SPIN,     20000
    .equ FUTEX_WAIT_PRIVATE, 128
    .equ FUTEX_WAKE_PRIVATE, 129
    // CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM
    .equ CLONE_THREAD_FLAGS, 0x50F00

    .bss
    .balign 64
pool_gen:       .skip 64        // u32 futex word: job generation
pool_done:      .skip 64        // u32 futex word: workers finished with this job
pool_sleepers:  .skip 64        // u32: workers asleep (or about to be) on pool_gen
pool_main_wait: .skip 64        // u32: 1 while main sleeps on pool_done
    .global g_nthreads
g_nthreads:     .skip 8
pool_fn:        .skip 8
pool_stacks:    .skip 8

    .text

// atomic add with acquire + release: \res = *\addr += \val (w regs)
.macro ATOMIC_ADD addr, val, res, st
99: ldaxr   \res, [\addr]
    add     \res, \res, \val
    stlxr   \st, \res, [\addr]
    cbnz    \st, 99b
.endm

// futex(x0 = addr, op, w2 = val), no timeout
.macro FUTEX op
    mov     x1, #\op
    mov     x3, #0
    mov     x4, #0
    mov     x5, #0
    SYSCALL SYS_futex
.endm

// ---------------------------------------------------------------------------
// cpu_count() -> x0 = CPUs this process may run on (sched_getaffinity), >= 1
// ---------------------------------------------------------------------------
    .global cpu_count
    .type   cpu_count, %function
cpu_count:
    sub     sp, sp, #128
    mov     x0, #0
    mov     x1, #128
    mov     x2, sp
    SYSCALL SYS_sched_getaffinity
    mov     x3, x0                      // bytes written, or -errno
    mov     x0, #1
    cmp     x3, #0
    b.le    2f
    mov     x0, #0
    mov     x1, #0
1:  ldrb    w2, [sp, x1]
    fmov    s0, w2
    cnt     v0.8b, v0.8b
    umov    w2, v0.b[0]
    add     x0, x0, x2
    add     x1, x1, #1
    cmp     x1, x3
    b.lo    1b
    cmp     x0, #1
    csinc   x0, x0, xzr, hs             // at least 1
2:  add     sp, sp, #128
    ret
    .size   cpu_count, . - cpu_count

// ---------------------------------------------------------------------------
// pool_init(x0 = threads, 0 = one per CPU) -> x0 = threads running (>= 1).
// At most MAX_THREADS. If a worker cannot be started, runs with fewer.
// Call once.
// ---------------------------------------------------------------------------
    .global pool_init
    .type   pool_init, %function
pool_init:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x20, x0
    cbnz    x20, 1f
    bl      cpu_count
    mov     x20, x0
1:  cmp     x20, #MAX_THREADS
    mov     x0, #MAX_THREADS
    csel    x20, x20, x0, ls
    mov     x0, #1
    LA      x21, g_nthreads
    str     x0, [x21]                   // 1 until the workers exist
    cmp     x20, #1
    b.ls    9f

    // stacks for workers 1 .. n-1
    mov     x0, #0
    sub     x1, x20, #1
    mov     x2, #STACK_BYTES
    mul     x1, x1, x2
    mov     x2, #PROT_RW
    mov     x3, #MAP_PRIV_ANON
    mov     x4, #-1
    mov     x5, #0
    SYSCALL SYS_mmap
    mov     x19, #1                     // threads running
    tbnz    x0, #63, 8f
    LA      x1, pool_stacks
    str     x0, [x1]
    mov     x22, x0                     // stack area

2:  cmp     x19, x20
    b.hs    8f
    // child stack top = area + id * STACK_BYTES (stack of worker id: the
    // STACK_BYTES below that address)
    mov     x1, #STACK_BYTES
    madd    x1, x19, x1, x22
    movz    x0, #(CLONE_THREAD_FLAGS & 0xFFFF)
    movk    x0, #(CLONE_THREAD_FLAGS >> 16), lsl #16
    mov     x2, #0
    mov     x3, #0
    mov     x4, #0
    SYSCALL SYS_clone                   // child: x0 = 0, sp = x1, x19 = its id
    cbz     x0, worker_main
    tbnz    x0, #63, 8f                 // failed: keep the ones running
    add     x19, x19, #1
    b       2b

8:  mov     x20, x19
9:  str     x20, [x21]
    mov     x0, x20
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
    .size   pool_init, . - pool_init

// ---------------------------------------------------------------------------
// Worker thread: x19 = id (inherited from pool_init at clone). Never returns.
// x20 = last generation seen, x21 = spin budget, x22..x24 = addresses
// ---------------------------------------------------------------------------
    .type   worker_main, %function
worker_main:
    mov     x29, #0
    mov     w20, #0
    LA      x22, pool_gen
    LA      x23, pool_sleepers
    LA      x24, pool_done
.Lw_wait:
    mov     x21, #POOL_SPIN
1:  ldar    w0, [x22]
    cmp     w0, w20
    b.ne    .Lw_job
    yield
    subs    x21, x21, #1
    b.ne    1b
    // sleep: announce, re-check, wait
    mov     w1, #1
    ATOMIC_ADD x23, w1, w2, w3
    ldar    w0, [x22]
    cmp     w0, w20
    b.ne    2f
    mov     x0, x22
    mov     w2, w20
    FUTEX   FUTEX_WAIT_PRIVATE
2:  mov     w1, #-1
    ATOMIC_ADD x23, w1, w2, w3
    b       .Lw_wait

.Lw_job:
    mov     w20, w0
    LA      x9, pool_fn
    ldr     x9, [x9]                    // ordered after the ldar of gen
    LA      x1, g_nthreads
    ldr     x1, [x1]
    mov     x0, x19
    blr     x9
    mov     w1, #1
    ATOMIC_ADD x24, w1, w2, w3          // done += 1, release: outputs first
    LA      x1, g_nthreads
    ldr     x1, [x1]
    sub     x1, x1, #1
    cmp     w2, w1
    b.ne    .Lw_wait                    // not the last one
    LA      x0, pool_main_wait
    ldar    w0, [x0]
    cbz     w0, .Lw_wait
    mov     x0, x24
    mov     w2, #1
    FUTEX   FUTEX_WAKE_PRIVATE
    b       .Lw_wait
    .size   worker_main, . - worker_main

// ---------------------------------------------------------------------------
// pool_run(x0 = fn): fn(x0 = id, x1 = n) on all n threads; returns when all
// are done. fn must follow AAPCS64. Main thread only.
// ---------------------------------------------------------------------------
    .global pool_run
    .type   pool_run, %function
pool_run:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    LA      x20, g_nthreads
    ldr     x20, [x20]
    cmp     x20, #1
    b.hi    1f
    mov     x0, #0                      // one thread: just call it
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
    stlr    w0, [x22]                   // publish: job and done = 0 before gen
    LA      x0, pool_sleepers
    ldar    w0, [x0]
    cbz     w0, 2f
    mov     x0, x22
    mov     w2, #0x7FFFFFFF
    FUTEX   FUTEX_WAKE_PRIVATE
2:  mov     x0, #0                      // main's share
    mov     x1, x20
    blr     x19

    sub     x20, x20, #1                // workers to wait for
    mov     x19, #POOL_SPIN
3:  ldar    w0, [x21]
    cmp     w0, w20
    b.eq    9f
    yield
    subs    x19, x19, #1
    b.ne    3b
    // sleep until the last worker wakes us
    LA      x19, pool_main_wait
    mov     w0, #1
    stlr    w0, [x19]
4:  ldar    w2, [x21]
    cmp     w2, w20
    b.eq    5f
    mov     x0, x21
    FUTEX   FUTEX_WAIT_PRIVATE
    b       4b
5:  stlr    wzr, [x19]
9:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
    .size   pool_run, . - pool_run
