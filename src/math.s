// math.s - transformer math kernels for ARMv8.0-A NEON (Cortex-A53, Pi 3).
//
// Accuracy targets follow upstream llm.asm (shared/math.asm), whose
// algorithms and polynomial coefficients these are ported from (MIT):
//   exp f32: max relative error < 1e-6       sin/cos f32: abs error < 1e-6
//   RoPE inverse frequencies (f64): abs error < 1e-12
//
// Calling convention: AAPCS64. Every routine here is a leaf or only calls
// other routines in this file. Clobbers: x9..x15, v0..v7, v16..v31.
// v8..v15 (callee-saved) are not touched.

    .include "sys.inc"

// Byte offsets into f64_consts (end of file).
    .equ C64_INV_PIO2,  0
    .equ C64_PIO2_HI,   8
    .equ C64_PIO2_LO,   16
    .equ C64_SQRT2,     24
    .equ C64_LN2,       32
    .equ C64_LOG2E,     40
    .equ C64_LN2_HI,    48
    .equ C64_LN2_LO,    56
    .equ C64_SIN_S1,    64
    .equ C64_SIN_S2,    72
    .equ C64_SIN_S3,    80
    .equ C64_SIN_S4,    88
    .equ C64_SIN_S5,    96
    .equ C64_COS_C1,    104
    .equ C64_COS_C2,    112
    .equ C64_COS_C3,    120
    .equ C64_COS_C4,    128
    .equ C64_COS_C5,    136
    .equ C64_INV3,      144     // 1/3, 1/5, ..., 1/17 (8 values)
    .equ C64_INV17,     200
    .equ C64_INV_FACT2, 208     // 1/2!, 1/3!, ..., 1/13! (12 values)
    .equ C64_INV_FACT13, 296

// ---------------------------------------------------------------------------
// Vector exp, 4 x f32. Constants must be in v16..v27 (see EXP_CONSTS).
//   x >= 88.3762626647949 is clamped there (result ~2.4e38, not inf)
//   x <  -87.33654        gives exactly 0 (also NaN -> 0)
// Algorithm: n = round(x * log2(e)); r = x - n*ln2 (Cody-Waite, two parts);
// e^r by a degree-6 polynomial; result = p * 2^n, with 2^n built as a float
// so results that are subnormal are still correct.
// ---------------------------------------------------------------------------
.macro EXP_CONSTS
    LA      x9, exp_consts
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x9], #64
    ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x9], #64
    ld1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x9]
.endm

// EXP4 x, t1, t2, t3, mask: x = exp(x). All operands are v registers.
.macro EXP4 x, t1, t2, t3, mask
    fcmge   \mask\().4s, \x\().4s, v17.4s       // keep lanes with x >= lo
    fmin    \x\().4s, \x\().4s, v16.4s
    fmax    \x\().4s, \x\().4s, v17.4s
    fmul    \t1\().4s, \x\().4s, v18.4s
    frintn  \t1\().4s, \t1\().4s                // n (as float)
    fmls    \x\().4s, \t1\().4s, v19.4s         // r = x - n*ln2_hi
    fmls    \x\().4s, \t1\().4s, v20.4s         //     - n*ln2_lo
    mov     \t2\().16b, v22.16b
    fmla    \t2\().4s, v21.4s, \x\().4s         // c5 + c6 r
    mov     \t3\().16b, v23.16b
    fmla    \t3\().4s, \t2\().4s, \x\().4s      // c4 + r(...)
    mov     \t2\().16b, v24.16b
    fmla    \t2\().4s, \t3\().4s, \x\().4s      // c3 + r(...)
    mov     \t3\().16b, v25.16b
    fmla    \t3\().4s, \t2\().4s, \x\().4s      // c2 + r(...)
    mov     \t2\().16b, v26.16b
    fmla    \t2\().4s, \t3\().4s, \x\().4s      // 1 + r(...)
    mov     \t3\().16b, v26.16b
    fmla    \t3\().4s, \t2\().4s, \x\().4s      // 1 + r(...) = e^r
    fcvtzs  \t1\().4s, \t1\().4s                // n (int, -126..127)
    add     \t1\().4s, \t1\().4s, v27.4s        // + 127
    shl     \t1\().4s, \t1\().4s, #23           // bits of 2^n
    fmul    \x\().4s, \t3\().4s, \t1\().4s
    and     \x\().16b, \x\().16b, \mask\().16b
.endm

    .text

// vexp(x0 = dst f32[n], x1 = src f32[n], x2 = n). dst may equal src.
    .global vexp
    .type   vexp, %function
vexp:
    EXP_CONSTS
1:  cmp     x2, #4
    b.lo    2f
    ldr     q0, [x1], #16
    EXP4    v0, v1, v2, v3, v4
    str     q0, [x0], #16
    sub     x2, x2, #4
    b       1b
2:  cbz     x2, 3f
    ldr     s0, [x1], #4                        // one lane, others zero
    EXP4    v0, v1, v2, v3, v4
    str     s0, [x0], #4
    sub     x2, x2, #1
    b       2b
3:  ret
    .size   vexp, . - vexp

// ---------------------------------------------------------------------------
// sincos_f64(d0 = angle) -> d0 = sin, d1 = cos   (scalar f64)
// Cody-Waite reduction by pi/2 with fused multiply-subtract, then odd/even
// Taylor polynomials to degree 11/10 on |r| <= pi/4, then quadrant fix-up.
// Good to < 1e-13 for |angle| up to ~1e7 (RoPE angles are < max_seq_len).
// ---------------------------------------------------------------------------
    .global sincos_f64
    .type   sincos_f64, %function
sincos_f64:
    LA      x10, f64_consts
    ldr     d2, [x10, #C64_INV_PIO2]
    fmul    d1, d0, d2
    frintn  d1, d1                              // q (ties to even)
    fcvtzs  x9, d1
    ldr     d2, [x10, #C64_PIO2_HI]
    fmsub   d0, d1, d2, d0                      // x - q*pio2_hi (exact)
    ldr     d2, [x10, #C64_PIO2_LO]
    fmsub   d0, d1, d2, d0                      // r in [-pi/4, pi/4]
    fmul    d2, d0, d0                          // r^2

    // sin(r) = r * (1 + r2*(s1 + r2*(s2 + r2*(s3 + r2*(s4 + r2*s5)))))
    ldr     d3, [x10, #C64_SIN_S5]
    ldr     d4, [x10, #C64_SIN_S4]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x10, #C64_SIN_S3]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x10, #C64_SIN_S2]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x10, #C64_SIN_S1]
    fmadd   d3, d3, d2, d4
    fmov    d4, #1.0
    fmadd   d3, d3, d2, d4
    fmul    d3, d3, d0                          // d3 = sin(r)

    // cos(r) = 1 + r2*(c1 + r2*(c2 + r2*(c3 + r2*(c4 + r2*c5))))
    ldr     d5, [x10, #C64_COS_C5]
    ldr     d6, [x10, #C64_COS_C4]
    fmadd   d5, d5, d2, d6
    ldr     d6, [x10, #C64_COS_C3]
    fmadd   d5, d5, d2, d6
    ldr     d6, [x10, #C64_COS_C2]
    fmadd   d5, d5, d2, d6
    ldr     d6, [x10, #C64_COS_C1]
    fmadd   d5, d5, d2, d6
    fmadd   d5, d5, d2, d4                      // d5 = cos(r)

    and     x9, x9, #3
    cmp     x9, #1
    b.eq    1f
    cmp     x9, #2
    b.eq    2f
    cmp     x9, #3
    b.eq    3f
    fmov    d0, d3                              // q = 0: ( sin r,  cos r)
    fmov    d1, d5
    ret
1:  fmov    d0, d5                              // q = 1: ( cos r, -sin r)
    fneg    d1, d3
    ret
2:  fneg    d0, d3                              // q = 2: (-sin r, -cos r)
    fneg    d1, d5
    ret
3:  fneg    d0, d5                              // q = 3: (-cos r,  sin r)
    fmov    d1, d3
    ret
    .size   sincos_f64, . - sincos_f64

// ---------------------------------------------------------------------------
// log_f64(d0 = x > 0, normal) -> d0 = ln(x)
// x = m * 2^e with m in [sqrt(2)/2, sqrt(2)]; u = (m-1)/(m+1);
// ln(m) = 2u * (1 + u^2/3 + u^4/5 + ... + u^16/17).
// ---------------------------------------------------------------------------
    .global log_f64
    .type   log_f64, %function
log_f64:
    LA      x10, f64_consts
    fmov    x9, d0
    lsr     x11, x9, #52
    and     x11, x11, #0x7FF
    sub     x11, x11, #1023                     // e
    and     x9, x9, #0x000FFFFFFFFFFFFF
    orr     x9, x9, #0x3FF0000000000000         // m in [1, 2)
    fmov    d0, x9
    ldr     d1, [x10, #C64_SQRT2]
    fcmp    d0, d1
    b.le    1f
    fmov    d1, #0.5
    fmul    d0, d0, d1                          // m in [sqrt(2)/2, 1)
    add     x11, x11, #1
1:  fmov    d1, #1.0
    fsub    d2, d0, d1
    fadd    d3, d0, d1
    fdiv    d2, d2, d3                          // u
    fmul    d3, d2, d2                          // u^2
    add     x12, x10, #C64_INV17
    ldr     d4, [x12]                           // 1/17
    mov     x13, #7                             // then 1/15, 1/13 .. 1/3
2:  sub     x12, x12, #8
    ldr     d5, [x12]
    fmadd   d4, d4, d3, d5
    subs    x13, x13, #1
    b.ne    2b
    fmadd   d4, d4, d3, d1                      // 1 + u^2 * (...)
    fadd    d2, d2, d2                          // 2u
    fmul    d0, d2, d4                          // ln(m)
    scvtf   d1, x11
    ldr     d2, [x10, #C64_LN2]
    fmadd   d0, d1, d2, d0                      // + e * ln2
    ret
    .size   log_f64, . - log_f64

// ---------------------------------------------------------------------------
// exp_f64(d0 = x, -700 < x < 700) -> d0 = e^x
// n = round(x / ln2); r = x - n*ln2 (fdlibm hi/lo split); Taylor to r^13.
// ---------------------------------------------------------------------------
    .global exp_f64
    .type   exp_f64, %function
exp_f64:
    LA      x10, f64_consts
    ldr     d1, [x10, #C64_LOG2E]
    fmul    d1, d0, d1
    frintn  d1, d1                              // n
    ldr     d2, [x10, #C64_LN2_HI]
    fmsub   d0, d1, d2, d0
    ldr     d2, [x10, #C64_LN2_LO]
    fmsub   d0, d1, d2, d0                      // r
    add     x12, x10, #C64_INV_FACT13
    ldr     d3, [x12]                           // 1/13!
    mov     x13, #11                            // then 1/12! .. 1/2!
1:  sub     x12, x12, #8
    ldr     d4, [x12]
    fmadd   d3, d3, d0, d4
    subs    x13, x13, #1
    b.ne    1b
    fmov    d4, #1.0
    fmadd   d3, d3, d0, d4                      // 1 + r(...)
    fmadd   d3, d3, d0, d4                      // e^r
    fcvtzs  x9, d1
    add     x9, x9, #1023
    lsl     x9, x9, #52
    fmov    d1, x9                              // 2^n
    fmul    d0, d3, d1
    ret
    .size   exp_f64, . - exp_f64

// ---------------------------------------------------------------------------
// rope_init(x0 = out f64[head_dim/2], x1 = head_dim, s0 = rope_theta)
// out[i] = theta^(-2i/head_dim) = exp(-ln(theta) * 2i / head_dim)
// ---------------------------------------------------------------------------
    .global rope_init
    .type   rope_init, %function
rope_init:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    lsr     x20, x1, #1                         // half
    fcvt    d0, s0
    bl      log_f64
    lsl     x9, x20, #1
    scvtf   d1, x9
    fdiv    d0, d0, d1
    fneg    d0, d0
    str     d0, [sp, #40]                       // step = -ln(theta)/head_dim
    mov     x21, #0
1:  cmp     x21, x20
    b.hs    2f
    lsl     x9, x21, #1
    scvtf   d0, x9
    ldr     d1, [sp, #40]
    fmul    d0, d0, d1
    bl      exp_f64
    str     d0, [x19, x21, lsl #3]
    add     x21, x21, #1
    b       1b
2:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
    .size   rope_init, . - rope_init

// ---------------------------------------------------------------------------
// rope_cs(x0 = cos_out f32[half], x1 = sin_out f32[half],
//         x2 = inv_freq f64[half], x3 = half, x4 = pos)
// angle_i = pos * inv_freq[i], computed in f64.
// ---------------------------------------------------------------------------
    .global rope_cs
    .type   rope_cs, %function
rope_cs:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x24, #0
1:  cmp     x24, x22
    b.hs    2f
    ucvtf   d0, x23
    ldr     d1, [x21, x24, lsl #3]
    fmul    d0, d0, d1
    bl      sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x20, x24, lsl #2]
    str     s1, [x19, x24, lsl #2]
    add     x24, x24, #1
    b       1b
2:  ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
    .size   rope_cs, . - rope_cs

// ---------------------------------------------------------------------------
// rope_apply(x0 = vec f32[n_heads][head_dim], x1 = cos f32[half],
//            x2 = sin f32[half], x3 = n_heads, x4 = head_dim)
// Split-half (NeoX / Qwen3) rotation, in place; half must be a multiple of 4:
//   a' = a*cos - b*sin,  b' = b*cos + a*sin   (a = v[j], b = v[j + half])
// ---------------------------------------------------------------------------
    .global rope_apply
    .type   rope_apply, %function
rope_apply:
    lsl     x9, x4, #1                          // half * 4 bytes
    lsl     x10, x4, #2                         // head bytes
1:  cbz     x3, 3f
    mov     x11, #0                             // byte offset in the half
2:  ldr     q0, [x0, x11]                       // a
    add     x12, x0, x9
    ldr     q1, [x12, x11]                      // b
    ldr     q2, [x1, x11]                       // cos
    ldr     q3, [x2, x11]                       // sin
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s
    fmul    v5.4s, v1.4s, v2.4s
    fmla    v5.4s, v0.4s, v3.4s
    str     q4, [x0, x11]
    str     q5, [x12, x11]
    add     x11, x11, #16
    cmp     x11, x9
    b.lo    2b
    add     x0, x0, x10
    sub     x3, x3, #1
    b       1b
3:  ret
    .size   rope_apply, . - rope_apply

// ---------------------------------------------------------------------------
// rmsnorm(x0 = out f32[n], x1 = x f32[n], x2 = w f32[n], x3 = n, s0 = eps)
// out = (x * 1/sqrt(mean(x^2) + eps)) * w. n multiple of 4; out may equal x.
// ---------------------------------------------------------------------------
    .global rmsnorm
    .type   rmsnorm, %function
rmsnorm:
    movi    v1.16b, #0
    movi    v2.16b, #0
    movi    v3.16b, #0
    movi    v4.16b, #0
    mov     x9, x1
    mov     x10, x3
1:  cmp     x10, #16                            // 16 at a time, 4 accumulators
    b.lo    2f
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x9], #64
    fmla    v1.4s, v16.4s, v16.4s
    fmla    v2.4s, v17.4s, v17.4s
    fmla    v3.4s, v18.4s, v18.4s
    fmla    v4.4s, v19.4s, v19.4s
    sub     x10, x10, #16
    b       1b
2:  cbz     x10, 3f
    ldr     q16, [x9], #16
    fmla    v1.4s, v16.4s, v16.4s
    sub     x10, x10, #4
    b       2b
3:  fadd    v1.4s, v1.4s, v2.4s
    fadd    v3.4s, v3.4s, v4.4s
    fadd    v1.4s, v1.4s, v3.4s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s                           // sum of squares
    ucvtf   s2, x3
    fdiv    s1, s1, s2
    fadd    s1, s1, s0
    fsqrt   s1, s1
    fmov    s2, #1.0
    fdiv    s1, s2, s1                          // 1/rms
    dup     v1.4s, v1.s[0]
4:  cbz     x3, 5f
    ldr     q16, [x1], #16
    ldr     q17, [x2], #16
    fmul    v16.4s, v16.4s, v1.4s
    fmul    v16.4s, v16.4s, v17.4s
    str     q16, [x0], #16
    sub     x3, x3, #4
    b       4b
5:  ret
    .size   rmsnorm, . - rmsnorm

// ---------------------------------------------------------------------------
// softmax(x0 = x f32[n], x1 = n >= 1), in place. -inf entries become 0.
// ---------------------------------------------------------------------------
    .global softmax
    .type   softmax, %function
softmax:
    EXP_CONSTS
    // max
    movi    v5.4s, #0xFF, lsl #24
    orr     v5.4s, #0x80, lsl #16               // -inf in every lane
    mov     x9, x0
    mov     x10, x1
1:  cmp     x10, #4
    b.lo    2f
    ldr     q0, [x9], #16
    fmax    v5.4s, v5.4s, v0.4s
    sub     x10, x10, #4
    b       1b
2:  fmaxv   s6, v5.4s
3:  cbz     x10, 4f
    ldr     s0, [x9], #4
    fmax    s6, s6, s0
    sub     x10, x10, #1
    b       3b
4:  dup     v6.4s, v6.s[0]                      // max
    // exp(x - max), and the sum
    movi    v7.16b, #0
    mov     x9, x0
    mov     x10, x1
5:  cmp     x10, #4
    b.lo    6f
    ldr     q0, [x9]
    fsub    v0.4s, v0.4s, v6.4s
    EXP4    v0, v1, v2, v3, v4
    fadd    v7.4s, v7.4s, v0.4s
    str     q0, [x9], #16
    sub     x10, x10, #4
    b       5b
6:  faddp   v7.4s, v7.4s, v7.4s                 // reduce before the tail:
    faddp   s7, v7.2s                           // tail adds are scalar
61: cbz     x10, 7f
    ldr     s0, [x9]
    fsub    s0, s0, s6
    EXP4    v0, v1, v2, v3, v4                  // only lane 0 is used
    fadd    s7, s7, s0
    str     s0, [x9], #4
    sub     x10, x10, #1
    b       61b
7:  fmov    s1, #1.0
    fdiv    s7, s1, s7
    dup     v7.4s, v7.s[0]                      // 1/sum
    mov     x9, x0
    mov     x10, x1
8:  cmp     x10, #4
    b.lo    9f
    ldr     q0, [x9]
    fmul    v0.4s, v0.4s, v7.4s
    str     q0, [x9], #16
    sub     x10, x10, #4
    b       8b
9:  cbz     x10, 10f
    ldr     s0, [x9]
    fmul    s0, s0, s7
    str     s0, [x9], #4
    sub     x10, x10, #1
    b       9b
10: ret
    .size   softmax, . - softmax

// ---------------------------------------------------------------------------
// silu_mul(x0 = out f32[n], x1 = gate f32[n], x2 = up f32[n], x3 = n)
// out = gate * sigmoid(gate) * up = gate / (1 + exp(-gate)) * up.
// n multiple of 4; out may equal gate or up.
// ---------------------------------------------------------------------------
    .global silu_mul
    .type   silu_mul, %function
silu_mul:
    EXP_CONSTS
1:  cbz     x3, 2f
    ldr     q5, [x1], #16                       // g
    ldr     q6, [x2], #16                       // up
    fneg    v0.4s, v5.4s
    EXP4    v0, v1, v2, v3, v4                  // exp(-g)
    fadd    v0.4s, v0.4s, v26.4s                // 1 + exp(-g)
    fdiv    v5.4s, v5.4s, v0.4s
    fmul    v5.4s, v5.4s, v6.4s
    str     q5, [x0], #16
    sub     x3, x3, #4
    b       1b
2:  ret
    .size   silu_mul, . - silu_mul

// vadd(x0 = dst f32[n], x1 = src f32[n], x2 = n): dst += src. n multiple of 4.
    .global vadd
    .type   vadd, %function
vadd:
1:  cbz     x2, 2f
    ldr     q0, [x0]
    ldr     q1, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    sub     x2, x2, #4
    b       1b
2:  ret
    .size   vadd, . - vadd

// ---------------------------------------------------------------------------
    .section .rodata
    .balign 16
.macro SPLAT4 v
    .float  \v, \v, \v, \v
.endm
exp_consts:                         // order matches v16..v27 in EXP_CONSTS
    SPLAT4  88.3762626647949        // v16 hi clamp (n <= 127)
    SPLAT4  -87.33654               // v17 lo: below this the result is 0
    SPLAT4  1.4426950408889634      // v18 log2(e)
    SPLAT4  0.693359375             // v19 ln2 hi
    SPLAT4  -2.12194440e-4          // v20 ln2 lo
    SPLAT4  0.0013888889225199819   // v21 1/6!
    SPLAT4  0.008333333767950535    // v22 1/5!
    SPLAT4  0.0416666679084301      // v23 1/4!
    SPLAT4  0.1666666716337204      // v24 1/3!
    SPLAT4  0.5                     // v25 1/2!
    SPLAT4  1.0                     // v26
    .word   127, 127, 127, 127      // v27 float exponent bias

    .balign 8
f64_consts:                         // offsets: C64_* at the top of this file
    .double 0.63661977236758134308          // 2/pi
    .quad   0x3FF921FB54400000              // pi/2, high 33 bits (exact)
    .quad   0x3DD0B4611A626331              // pi/2 - pio2_hi
    .double 1.4142135623730951              // sqrt(2)
    .double 0.69314718055994530942          // ln 2
    .double 1.44269504088896340736          // log2(e)
    .quad   0x3FE62E42FEE00000              // ln2 hi (fdlibm)
    .quad   0x3DEA39EF35793C76              // ln2 lo
    .double -0.16666666666666666667         // sin: -1/3!
    .double  0.00833333333333333333         //       1/5!
    .double -0.00019841269841269841         //      -1/7!
    .double  0.00000275573192239859         //       1/9!
    .double -0.00000002505210838544         //      -1/11!
    .double -0.5                            // cos: -1/2!
    .double  0.04166666666666666667         //       1/4!
    .double -0.00138888888888888889         //      -1/6!
    .double  0.00002480158730158730         //       1/8!
    .double -0.00000027557319223986         //      -1/10!
    .double 0.33333333333333333333          // 1/3
    .double 0.2                             // 1/5
    .double 0.14285714285714285714          // 1/7
    .double 0.11111111111111111111          // 1/9
    .double 0.09090909090909090909          // 1/11
    .double 0.07692307692307692308          // 1/13
    .double 0.06666666666666666667          // 1/15
    .double 0.05882352941176470588          // 1/17
    .double 0.5                             // 1/2!
    .double 0.16666666666666666667          // 1/3!
    .double 0.04166666666666666667          // 1/4!
    .double 0.00833333333333333333          // 1/5!
    .double 0.00138888888888888889          // 1/6!
    .double 0.00019841269841269841          // 1/7!
    .double 0.0000248015873015873           // 1/8!
    .double 0.0000027557319223985891        // 1/9!
    .double 2.7557319223985891e-7           // 1/10!
    .double 2.5052108385441719e-8           // 1/11!
    .double 2.0876756987868099e-9           // 1/12!
    .double 1.6059043836821613e-10          // 1/13!
