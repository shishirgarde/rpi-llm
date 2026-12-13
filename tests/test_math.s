// test_math.s - harness that runs the math kernels on data from stdin.
//
// stdin is a list of records; each starts with a 16-byte header
//   u32 op, u32 n, f32 param, u32 aux
// followed by the op's input. Outputs are appended to stdout in order.
//
//   op 1 EXP        in f32[n]                    out f32[n]
//   op 2 SINCOS     in f32[n] (angles)           out sin f32[n], cos f32[n]
//   op 3 ROPE_FREQ  n = head_dim, param = theta  out f64[n/2]
//   op 4 ROPE_CS    n = head_dim, param = theta, aux = pos
//                                                out cos f32[n/2], sin f32[n/2]
//   op 5 ROPE_APPLY n = head_dim, aux = n_heads
//                   in cos f32[n/2], sin f32[n/2], vec f32[aux*n]   out vec
//   op 6 RMSNORM    param = eps, in x f32[n], w f32[n]               out f32[n]
//   op 7 SOFTMAX    in f32[n]                    out f32[n]
//   op 8 SILU_MUL   in gate f32[n], up f32[n]    out f32[n]
//   op 9 VADD       in a f32[n], b f32[n]        out a + b
//   op 10 QUANT_Q8  n = K; in x f32[K]           out int8[K], scales f32[K/32]
//   op 11 MATVEC_Q8 n = K, aux = rows | fp16 << 31
//                   in x f32[K], W rows*stride bytes     out f32[rows]
//                   (stride = K + K/16 for fp16 scales, K + K/8 for fp32)
//   op 12 DEQUANT   n = K, aux = fp16; in one row (stride bytes)   out f32[K]
//   op 13 POOL      n = jobs, aux = threads (thread pool stress test)
//                   out u64 threads, u64 mismatches, u64 counts[8], u64 total
//   op 14 MATVEC_Q4 n = K, aux = rows | q4k << 31
//                   in x f32[K], W rows*(K/2 + K/16) bytes   out f32[rows]
//   op 15 DEQUANT_Q4 n = K; in one Q4_0 row (K/2 + K/16 bytes)  out f32[K]
//   op 16 XSUM      n = K; in x f32[K]    out q8_block_sums f32[K/32]
//   op 17 SAMPLE    n = vocab, param = temperature
//                   in f32 top_p, u32 0, f64 u, logits f32[n]   out u64 token
//   op 18 RNG       n = count; in u64 seed   out u64[n], f64 uniforms[n]
//   op 19 JSTRING   n = bytes; in bytes (at a quote)
//                   out i64 consumed (-1 = error), u64 length, decoded bytes[n]
//   op 20 JESCAPE   n = bytes, aux = final; in bytes
//                   out u64 consumed, u64 written, bytes[6n]
//   op 21 JNUMBER   n = bytes; in bytes   out i64 consumed (-1 = error), f64 value
//   op 22 JSKIP     n = bytes; in bytes   out i64 consumed (-1 = error)
//   Byte inputs and outputs (ops 19..22) are padded to a multiple of 8.
//   op 0 end

    .include "sys.inc"

    .equ IN_CAP,  (8 << 20)
    .equ SYS_nanosleep,   101
    .equ POOL_NAP_EVERY,  64
    .equ POOL_NAP_NS,     5000000           // 5 ms
    .equ OUT_CAP, (8 << 20)

    .bss
    .balign 16
inbuf:      .skip IN_CAP
outbuf:     .skip OUT_CAP
freqbuf:    .skip 8192
qbuf:       .skip 65536                         // quantized activations
sbuf:       .skip 8192                          // their block scales
xsbuf:      .skip 8192                          // their block sums (Q4_K)
smpbuf:     .skip (4 << 20)                     // sample scratch
rngbuf:     .skip 8

    .text
    .global _start
_start:
    // read all of stdin
    LA      x19, inbuf
    mov     x20, #0                             // bytes read
1:  mov     x0, #0
    add     x1, x19, x20
    mov     x2, #IN_CAP
    sub     x2, x2, x20
    cbz     x2, .Ltoo_big
    SYSCALL SYS_read
    cmn     x0, #4
    b.eq    1b
    tbnz    x0, #63, .Lread_err
    add     x20, x20, x0
    cbnz    x0, 1b

    mov     x21, x19                            // input cursor
    add     x28, x19, x20                       // input end
    LA      x22, outbuf                         // output cursor

.Lnext:
    sub     x0, x28, x21
    cmp     x0, #16
    b.lo    .Ldone
    mov     x26, x21                            // record header
    ldr     w23, [x26, #0]                      // op
    ldr     w24, [x26, #4]                      // n
    ldr     w25, [x26, #12]                     // aux
    add     x21, x21, #16
    cbz     w23, .Ldone
    cmp     w23, #1
    b.eq    .Lexp
    cmp     w23, #2
    b.eq    .Lsincos
    cmp     w23, #3
    b.eq    .Lfreq
    cmp     w23, #4
    b.eq    .Lcs
    cmp     w23, #5
    b.eq    .Lapply
    cmp     w23, #6
    b.eq    .Lrms
    cmp     w23, #7
    b.eq    .Lsoftmax
    cmp     w23, #8
    b.eq    .Lsilu
    cmp     w23, #9
    b.eq    .Lvadd
    cmp     w23, #10
    b.eq    .Lquant
    cmp     w23, #11
    b.eq    .Lmatvec
    cmp     w23, #12
    b.eq    .Ldequant
    cmp     w23, #13
    b.eq    .Lpool
    cmp     w23, #14
    b.eq    .Lmatvec_q4
    cmp     w23, #15
    b.eq    .Ldequant_q4
    cmp     w23, #16
    b.eq    .Lxsum
    cmp     w23, #17
    b.eq    .Lsample
    cmp     w23, #18
    b.eq    .Lrng
    cmp     w23, #19
    b.eq    .Ljstring
    cmp     w23, #20
    b.eq    .Ljescape
    cmp     w23, #21
    b.eq    .Ljnumber
    cmp     w23, #22
    b.eq    .Ljskip
    LA      x0, s_bad_op
    mov     x1, #1
    b       fatal

.Lexp:
    mov     x0, x22
    mov     x1, x21
    mov     x2, x24
    bl      vexp
    add     x21, x21, x24, lsl #2
    add     x22, x22, x24, lsl #2
    b       .Lnext

.Lsincos:
    mov     x27, #0
1:  cmp     x27, x24
    b.hs    2f
    ldr     s0, [x21, x27, lsl #2]
    fcvt    d0, s0
    bl      sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x22, x27, lsl #2]
    add     x0, x22, x24, lsl #2
    str     s1, [x0, x27, lsl #2]
    add     x27, x27, #1
    b       1b
2:  add     x21, x21, x24, lsl #2
    add     x22, x22, x24, lsl #3
    b       .Lnext

.Lfreq:
    mov     x0, x22
    mov     x1, x24
    ldr     s0, [x26, #8]
    bl      rope_init
    add     x22, x22, x24, lsl #2               // (n/2) * 8 bytes
    b       .Lnext

.Lcs:
    LA      x0, freqbuf
    mov     x1, x24
    ldr     s0, [x26, #8]
    bl      rope_init
    mov     x0, x22                             // cos
    add     x1, x22, x24, lsl #1                // sin = cos + (n/2)*4
    LA      x2, freqbuf
    lsr     x3, x24, #1
    mov     x4, x25
    bl      rope_cs
    add     x22, x22, x24, lsl #2
    b       .Lnext

.Lapply:
    lsl     x27, x24, #1                        // half * 4 bytes
    mul     x2, x24, x25
    lsl     x2, x2, #2                          // vec bytes
    mov     x0, x22
    add     x1, x21, x27, lsl #1                // vec after cos and sin
    str     x2, [sp, #-16]!
    bl      mem_copy
    mov     x0, x22
    mov     x1, x21                             // cos
    add     x2, x21, x27                        // sin
    mov     x3, x25
    mov     x4, x24
    bl      rope_apply
    ldr     x2, [sp], #16
    add     x21, x21, x27, lsl #1
    add     x21, x21, x2
    add     x22, x22, x2
    b       .Lnext

.Lrms:
    mov     x0, x22
    mov     x1, x21
    add     x2, x21, x24, lsl #2
    mov     x3, x24
    ldr     s0, [x26, #8]
    bl      rmsnorm
    add     x21, x21, x24, lsl #3
    add     x22, x22, x24, lsl #2
    b       .Lnext

.Lsoftmax:
    mov     x0, x22
    mov     x1, x21
    lsl     x2, x24, #2
    bl      mem_copy
    mov     x0, x22
    mov     x1, x24
    bl      softmax
    add     x21, x21, x24, lsl #2
    add     x22, x22, x24, lsl #2
    b       .Lnext

.Lsilu:
    mov     x0, x22
    mov     x1, x21
    add     x2, x21, x24, lsl #2
    mov     x3, x24
    bl      silu_mul
    add     x21, x21, x24, lsl #3
    add     x22, x22, x24, lsl #2
    b       .Lnext

.Lvadd:
    mov     x0, x22
    mov     x1, x21
    lsl     x2, x24, #2
    bl      mem_copy
    mov     x0, x22
    add     x1, x21, x24, lsl #2
    mov     x2, x24
    bl      vadd
    add     x21, x21, x24, lsl #3
    add     x22, x22, x24, lsl #2
    b       .Lnext

.Lquant:
    mov     x0, x21
    mov     x1, x22                             // int8[K]
    add     x2, x22, x24                        // then scales
    mov     x3, x24
    bl      quantize_q8
    add     x21, x21, x24, lsl #2
    add     x22, x22, x24                       // K + K/32*4 = K + K/8 bytes
    add     x22, x22, x24, lsr #3
    b       .Lnext

.Lmatvec:
    and     x27, x25, #0x7FFFFFFF               // rows
    lsr     x25, x25, #31                       // fp16 flag
    mov     x0, x21
    LA      x1, qbuf
    LA      x2, sbuf
    mov     x3, x24
    bl      quantize_q8
    mov     x2, x24                             // stride = K + K/16 or K + K/8
    add     x2, x2, x24, lsr #3
    cbz     x25, 1f
    sub     x2, x2, x24, lsr #4
1:  str     x2, [sp, #-16]!
    mov     x0, x22
    add     x1, x21, x24, lsl #2                // W after x
    mov     x3, x27
    LA      x4, qbuf
    LA      x5, sbuf
    mov     x6, x24
    mov     x7, x25
    bl      matvec_q8
    ldr     x2, [sp], #16
    add     x21, x21, x24, lsl #2
    madd    x21, x2, x27, x21                   // + rows * stride
    add     x22, x22, x27, lsl #2
    b       .Lnext

.Ldequant:
    mov     x0, x22
    mov     x1, x21
    mov     x2, x24
    mov     x3, x25
    bl      dequant_row_q8
    add     x21, x21, x24                       // + stride
    add     x21, x21, x24, lsr #3
    cbz     x25, 1f
    sub     x21, x21, x24, lsr #4
1:  add     x22, x22, x24, lsl #2
    b       .Lnext

// quantize x (f32[K] at x21) into qbuf / sbuf and its block sums into xsbuf
.Lq8_with_sums:
    str     x30, [sp, #-16]!
    mov     x0, x21
    LA      x1, qbuf
    LA      x2, sbuf
    mov     x3, x24
    bl      quantize_q8
    LA      x0, qbuf
    LA      x1, sbuf
    LA      x2, xsbuf
    mov     x3, x24
    bl      q8_block_sums
    ldr     x30, [sp], #16
    ret

.Lmatvec_q4:
    and     x27, x25, #0x7FFFFFFF               // rows
    lsr     x25, x25, #31                       // 1 = Q4_K
    bl      .Lq8_with_sums
    lsr     x2, x24, #1                         // stride = K/2 + K/16
    add     x2, x2, x24, lsr #4
    str     x2, [sp, #-16]!
    mov     x0, x22
    add     x1, x21, x24, lsl #2                // W after x
    mov     x3, x27
    LA      x4, qbuf
    LA      x5, sbuf
    mov     x6, x24
    LA      x7, xsbuf
    cbnz    x25, 1f
    bl      matvec_q4_0
    b       2f
1:  bl      matvec_q4k
2:  ldr     x2, [sp], #16
    add     x21, x21, x24, lsl #2
    madd    x21, x2, x27, x21                   // + rows * stride
    add     x22, x22, x27, lsl #2
    b       .Lnext

.Ldequant_q4:
    mov     x0, x22
    mov     x1, x21
    mov     x2, x24
    bl      dequant_row_q4_0
    add     x21, x21, x24, lsr #1               // + K/2 + K/16
    add     x21, x21, x24, lsr #4
    add     x22, x22, x24, lsl #2
    b       .Lnext

.Lxsum:
    bl      .Lq8_with_sums
    LA      x0, xsbuf
    mov     x1, x22
    lsr     x2, x24, #5
1:  ldr     w3, [x0], #4
    str     w3, [x1], #4
    subs    x2, x2, #1
    b.ne    1b
    add     x21, x21, x24, lsl #2
    add     x22, x22, x24, lsr #3               // K/32 floats
    b       .Lnext

// op 17: sample(logits, n, smpbuf, temperature, top_p, u)
.Lsample:
    ldr     s1, [x21]                           // top_p
    ldr     d2, [x21, #8]                       // u
    ldr     s0, [x26, #8]                       // temperature
    add     x0, x21, #16
    mov     x1, x24
    LA      x2, smpbuf
    bl      sample
    str     x0, [x22], #8
    add     x21, x21, #16
    add     x21, x21, x24, lsl #2
    b       .Lnext

// op 18: n draws of rng_next from a seed
.Lrng:
    ldr     x0, [x21], #8
    LA      x27, rngbuf
    str     x0, [x27]
    mov     x26, #0
1:  cmp     x26, x24
    b.hs    2f
    mov     x0, x27
    bl      rng_next
    str     x0, [x22, x26, lsl #3]
    add     x1, x22, x24, lsl #3
    str     d0, [x1, x26, lsl #3]
    add     x26, x26, #1
    b       1b
2:  add     x22, x22, x24, lsl #4
    b       .Lnext

// x27 = n rounded up to 8
.Lpad8:
    add     x27, x24, #7
    and     x27, x27, #~7
    ret

// op 19: json_string into the output after (consumed, length)
.Ljstring:
    bl      .Lpad8
    mov     x0, x21
    add     x1, x21, x24
    add     x2, x22, #16
    mov     x3, x24
    bl      json_string
    mov     x2, #-1
    cbz     x0, 1f
    sub     x2, x0, x21
1:  stp     x2, x1, [x22], #16
    add     x22, x22, x27
    add     x21, x21, x27
    b       .Lnext

// op 20: json_escape(src, n, dst, final = aux)
.Ljescape:
    bl      .Lpad8
    mov     x0, x21
    mov     x1, x24
    add     x2, x22, #16
    mov     x3, x25
    bl      json_escape
    stp     x0, x1, [x22], #16
    mov     x0, #6
    mul     x0, x27, x0
    add     x22, x22, x0
    add     x21, x21, x27
    b       .Lnext

// op 21: json_number
.Ljnumber:
    bl      .Lpad8
    mov     x0, x21
    add     x1, x21, x24
    bl      json_number
    mov     x2, #-1
    cbz     x0, 1f
    sub     x2, x0, x21
1:  str     x2, [x22], #8
    str     d0, [x22], #8
    add     x21, x21, x27
    b       .Lnext

// op 22: json_skip from depth 0
.Ljskip:
    bl      .Lpad8
    mov     x0, x21
    add     x1, x21, x24
    mov     x2, #0
    bl      json_skip
    mov     x2, #-1
    cbz     x0, 1f
    sub     x2, x0, x21
1:  str     x2, [x22], #8
    add     x21, x21, x27
    b       .Lnext

// op 13: n jobs on the pool; aux = threads (pool_init on the first use).
// Every POOL_NAP_EVERY jobs main sleeps POOL_NAP_NS, long enough for the
// workers to stop spinning and sleep on the futex.
.Lpool:
    LA      x27, pool_started
    ldr     x0, [x27]
    cbnz    x0, 1f
    mov     x0, x25
    bl      pool_init
    str     x0, [x27]
1:  mov     x26, #0                             // job
    mov     x27, #0                             // mismatches seen right after a job
2:  cmp     x26, x24
    b.hs    5f
    LA      x0, stress_job
    bl      pool_run
    // every worker's count must already be visible: sum == (job + 1) * threads
    LA      x0, g_nthreads
    ldr     x1, [x0]
    LA      x2, stress_counts
    mov     x3, #0
    mov     x4, #0
3:  add     x5, x2, x3, lsl #6                // one 64-byte line per thread
    ldr     x5, [x5]
    add     x4, x4, x5
    add     x3, x3, #1
    cmp     x3, x1
    b.lo    3b
    add     x5, x26, #1
    mul     x5, x5, x1
    cmp     x4, x5
    cinc    x27, x27, ne
    add     x26, x26, #1
    mov     x0, #POOL_NAP_EVERY
    udiv    x1, x26, x0
    msub    x1, x1, x0, x26
    cbnz    x1, 2b
    stp     xzr, xzr, [sp, #-16]!               // timespec {0, POOL_NAP_NS}
    mov     x0, #(POOL_NAP_NS & 0xFFFF)
    movk    x0, #(POOL_NAP_NS >> 16), lsl #16
    str     x0, [sp, #8]
    mov     x0, sp
    mov     x1, #0
    SYSCALL SYS_nanosleep
    add     sp, sp, #16
    b       2b
5:  // out: u64 threads, u64 mismatches, u64 counts[8], u64 total
    LA      x0, g_nthreads
    ldr     x0, [x0]
    stp     x0, x27, [x22], #16
    LA      x2, stress_counts
    mov     x3, #0
6:  add     x5, x2, x3, lsl #6
    ldr     x5, [x5]
    str     x5, [x22], #8
    add     x3, x3, #1
    cmp     x3, #8
    b.lo    6b
    LA      x0, stress_total
    ldr     x0, [x0]
    str     x0, [x22], #8
    b       .Lnext

.Ldone:
    mov     x0, #STDOUT
    LA      x1, outbuf
    sub     x2, x22, x1
    bl      write_all
    tbnz    x0, #63, .Lwrite_err
    mov     x0, #0
    b       sys_exit

.Ltoo_big:
    LA      x0, s_too_big
    mov     x1, #1
    b       fatal
.Lread_err:
    LA      x0, s_read_err
    mov     x1, #1
    b       fatal
.Lwrite_err:
    LA      x0, s_write_err
    mov     x1, #1
    b       fatal

// stress_job(x0 = id, x1 = threads): count this job in the thread's own
// slot (plain store) and add id + 1 to a shared total (LL/SC).
stress_job:
    LA      x2, stress_counts
    add     x2, x2, x0, lsl #6
    ldr     x3, [x2]
    add     x3, x3, #1
    str     x3, [x2]
    LA      x2, stress_total
    add     x4, x0, #1
1:  ldaxr   x3, [x2]
    add     x3, x3, x4
    stlxr   w5, x3, [x2]
    cbnz    w5, 1b
    ret

    .bss
    .balign 64
stress_counts:  .skip 64 * 8
stress_total:   .skip 64
pool_started:   .skip 8
    .text

    .section .rodata
s_bad_op:       .asciz "test_math: unknown op"
s_too_big:      .asciz "test_math: input larger than 8 MiB"
s_read_err:     .asciz "test_math: read error"
s_write_err:    .asciz "test_math: write error"
