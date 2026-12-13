// sample.s - next-token sampling: temperature, nucleus (top-p), and an RNG.
//
// sample() turns logits into probabilities p_i = exp((l_i - max) / T), so
// the largest is exactly 1, then keeps the nucleus: the most likely tokens
// whose probabilities add up to top_p of the total. Instead of sorting the
// vocabulary (152k entries), it finds the nucleus as a threshold: the largest
// tau with  sum(p_i >= tau) >= top_p * total,  by bisection on [0, 1]
// (32 steps, each one pass over the vocabulary). The token is then the first
// i, in vocabulary order, where the running sum of the kept p_i passes
// u * (their sum). Tokens tied at the threshold are all kept.
//
// AAPCS64. sample clobbers x0..x15, v0..v7, v16..v31 (and calls vexp).

    .include "sys.inc"

    .equ BISECT_STEPS,  32

// reg = a 64-bit constant
.macro MOV64 reg, val
    movz    \reg, #((\val) & 0xFFFF)
    movk    \reg, #(((\val) >> 16) & 0xFFFF), lsl #16
    movk    \reg, #(((\val) >> 32) & 0xFFFF), lsl #32
    movk    \reg, #(((\val) >> 48) & 0xFFFF), lsl #48
.endm

    .text

// ---------------------------------------------------------------------------
// rng_next(x0 = u64 state*) -> x0 = next u64, d0 = uniform double in [0, 1)
// splitmix64 (Steele, Lea, Flood 2014). Leaf.
// ---------------------------------------------------------------------------
    .global rng_next
    .type   rng_next, %function
rng_next:
    ldr     x1, [x0]
    MOV64   x2, 0x9E3779B97F4A7C15
    add     x1, x1, x2
    str     x1, [x0]
    eor     x3, x1, x1, lsr #30
    MOV64   x2, 0xBF58476D1CE4E5B9
    mul     x3, x3, x2
    eor     x3, x3, x3, lsr #27
    MOV64   x2, 0x94D049BB133111EB
    mul     x3, x3, x2
    eor     x0, x3, x3, lsr #31
    lsr     x4, x0, #11
    ucvtf   d0, x4, #53                         // top 53 bits * 2^-53
    ret
    .size   rng_next, . - rng_next

// mass(x0 = p f32[n], x1 = n, s0 = tau) -> s0 = sum of the p_i >= tau. Leaf;
// clobbers x0, x1, v1..v6.
mass:
    dup     v1.4s, v0.s[0]
    movi    v2.16b, #0
    movi    v3.16b, #0
1:  cmp     x1, #8
    b.lo    2f
    ld1     {v4.4s, v5.4s}, [x0], #32
    fcmge   v6.4s, v4.4s, v1.4s
    and     v4.16b, v4.16b, v6.16b
    fadd    v2.4s, v2.4s, v4.4s
    fcmge   v6.4s, v5.4s, v1.4s
    and     v5.16b, v5.16b, v6.16b
    fadd    v3.4s, v3.4s, v5.4s
    sub     x1, x1, #8
    b       1b
2:  fadd    v2.4s, v2.4s, v3.4s
    faddp   v2.4s, v2.4s, v2.4s
    faddp   s2, v2.2s
3:  cbz     x1, 4f
    ldr     s4, [x0], #4
    sub     x1, x1, #1
    fcmp    s4, s0
    b.lt    3b
    fadd    s2, s2, s4
    b       3b
4:  fmov    s0, s2
    ret

// ---------------------------------------------------------------------------
// sample(x0 = logits f32[n], x1 = n >= 1, x2 = scratch f32[n],
//        s0 = temperature, s1 = top_p, d2 = u in [0, 1)) -> x0 = token
// temperature <= 0 (or NaN) is greedy: the first largest logit.
// top_p >= 1 keeps every token; top_p <= 0 keeps only the most likely.
// ---------------------------------------------------------------------------
    .global sample
    .type   sample, %function
sample:
    fcmp    s0, #0.0
    b.gt    1f
    b       argmax                              // tail call: (x0, x1)
1:  stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     d8, d9, [sp, #48]
    stp     d10, d11, [sp, #64]
    stp     d12, d13, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    fmov    s8, s1                              // top_p
    fmov    d9, d2                              // u
    fmov    s3, #1.0
    fdiv    s10, s3, s0                         // 1 / T

    // max logit
    ldr     s1, [x19]
    mov     x3, #1
2:  cmp     x3, x20
    b.hs    3f
    ldr     s2, [x19, x3, lsl #2]
    fmax    s1, s1, s2
    add     x3, x3, #1
    b       2b
    // scratch = exp((l - max) / T)
3:  mov     x3, #0
4:  ldr     s2, [x19, x3, lsl #2]
    fsub    s2, s2, s1
    fmul    s2, s2, s10
    str     s2, [x21, x3, lsl #2]
    add     x3, x3, #1
    cmp     x3, x20
    b.lo    4b
    mov     x0, x21
    mov     x1, x21
    mov     x2, x20
    bl      vexp

    // nucleus threshold tau (s11): 0 keeps everything
    movi    d11, #0
    fmov    s3, #1.0
    fcmp    s8, s3
    b.ge    6f
    fmov    s0, wzr                             // total = mass(0)
    mov     x0, x21
    mov     x1, x20
    bl      mass
    fmax    s8, s8, s11                         // top_p < 0 -> 0
    fmul    s13, s0, s8                         // target mass
    fmov    s12, #1.0                           // hi; lo = s11 = 0
    mov     x22, #BISECT_STEPS
5:  fadd    s0, s11, s12
    fmov    s3, #0.5
    fmul    s0, s0, s3                          // mid
    fmov    s10, s0
    mov     x0, x21
    mov     x1, x20
    bl      mass
    fcmp    s0, s13
    fcsel   s11, s10, s11, ge                   // enough mass: lo = mid
    fcsel   s12, s12, s10, ge                   //          else hi = mid
    subs    x22, x22, #1
    b.ne    5b

    // pick: first i where the running sum of kept p passes u * kept mass
6:  fmov    s0, s11
    mov     x0, x21
    mov     x1, x20
    bl      mass
    fcvt    s9, d9
    fmul    s9, s9, s0                          // t
    movi    d2, #0                              // running sum
    mov     x0, #-1                             // last kept index
    mov     x3, #0
7:  cmp     x3, x20
    b.hs    9f
    ldr     s4, [x21, x3, lsl #2]
    fcmp    s4, s11
    b.lt    8f
    mov     x0, x3
    fadd    s2, s2, s4
    fcmp    s2, s9
    b.gt    9f
8:  add     x3, x3, #1
    b       7b
9:  ldp     d12, d13, [sp, #80]
    ldp     d10, d11, [sp, #64]
    ldp     d8, d9, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
    .size   sample, . - sample

// argmax(x0 = f32[n], x1 = n >= 1) -> x0 = index of the first largest value. Leaf.
    .global argmax
    .type   argmax, %function
argmax:
    ldr     s0, [x0]
    mov     x2, #0                          // best
    mov     x3, #1
1:  cmp     x3, x1
    b.hs    2f
    ldr     s1, [x0, x3, lsl #2]
    fcmp    s1, s0
    fcsel   s0, s1, s0, gt
    csel    x2, x3, x2, gt
    add     x3, x3, #1
    b       1b
2:  mov     x0, x2
    ret
    .size   argmax, . - argmax
