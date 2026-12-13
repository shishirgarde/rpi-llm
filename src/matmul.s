// matmul.s - Q8_0 matrix-vector kernels for ARMv8.0-A NEON (no SDOT on a Pi 3).
//
// Weight rows use upstream llm.asm's "per-row split" Q8_0 layout (block = 32):
//   [row + 0 .. row + K - 1]   K int8 weights in [-127, 127]
//   [row + K .. ]              K/32 block scales: fp16 (.asmbin v2/v4) or fp32 (v1)
//   row stride = K + K/16 (fp16 scales) or K + K/8 (fp32 scales)
//
// Activations are quantized the same way once per matvec (quantize_q8), so each
// block is an int8 x int8 dot product:
//   out[r] = sum_b  float(sum_i w[i] * x[i]) * (w_scale[b] * x_scale[b])
//
// The int8 dot uses smull/smull2 (8 x int16 products, |p| <= 127*127 fits)
// and saddlp/sadalp (pairwise widen and add to int32). The ARMv8.2 SDOT
// instruction would do this in one step, but the Cortex-A53 does not have it.
//
// AAPCS64. Clobbers x9..x15, v0..v7, v16..v31.

    .include "sys.inc"

    .text

// ---------------------------------------------------------------------------
// quantize_q8(x0 = x f32[K], x1 = dst int8[K], x2 = dst scales f32[K/32], x3 = K)
// Per block of 32: amax = max|x|; scale = amax * (1/127);
// q = clamp(round_to_nearest_even(x * (127/amax)), -127, 127); an all-zero
// block gets scale 0 and q = 0. K must be a multiple of 32.
// Matches upstream quantize_x_q8_0, so results are bit-identical.
// ---------------------------------------------------------------------------
    .global quantize_q8
    .type   quantize_q8, %function
quantize_q8:
    LA      x9, q8_consts
    ldp     s16, s17, [x9]                      // 1/127, 127
    movi    v18.16b, #0x81                      // int8 -127
1:  cbz     x3, 3f
    ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
    fabs    v20.4s, v0.4s
    fabs    v21.4s, v1.4s
    fabs    v22.4s, v2.4s
    fabs    v23.4s, v3.4s
    fabs    v24.4s, v4.4s
    fabs    v25.4s, v5.4s
    fabs    v26.4s, v6.4s
    fabs    v27.4s, v7.4s
    fmax    v20.4s, v20.4s, v21.4s
    fmax    v22.4s, v22.4s, v23.4s
    fmax    v24.4s, v24.4s, v25.4s
    fmax    v26.4s, v26.4s, v27.4s
    fmax    v20.4s, v20.4s, v22.4s
    fmax    v24.4s, v24.4s, v26.4s
    fmax    v20.4s, v20.4s, v24.4s
    fmaxv   s20, v20.4s                         // amax
    fmul    s21, s20, s16
    str     s21, [x2], #4                       // scale = amax / 127
    movi    d22, #0                             // inv = 0 for an all-zero block
    fcmp    s20, #0.0
    b.le    2f
    fdiv    s22, s17, s20                       // inv = 127 / amax
2:  fmul    v0.4s, v0.4s, v22.s[0]
    fmul    v1.4s, v1.4s, v22.s[0]
    fmul    v2.4s, v2.4s, v22.s[0]
    fmul    v3.4s, v3.4s, v22.s[0]
    fmul    v4.4s, v4.4s, v22.s[0]
    fmul    v5.4s, v5.4s, v22.s[0]
    fmul    v6.4s, v6.4s, v22.s[0]
    fmul    v7.4s, v7.4s, v22.s[0]
    fcvtns  v0.4s, v0.4s                        // round to nearest, ties to even
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    fcvtns  v6.4s, v6.4s
    fcvtns  v7.4s, v7.4s
    sqxtn   v0.4h, v0.4s                        // narrow with saturation
    sqxtn2  v0.8h, v1.4s
    sqxtn   v2.4h, v2.4s
    sqxtn2  v2.8h, v3.4s
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    sqxtn   v6.4h, v6.4s
    sqxtn2  v6.8h, v7.4s
    sqxtn   v0.8b, v0.8h
    sqxtn2  v0.16b, v2.8h
    sqxtn   v4.8b, v4.8h
    sqxtn2  v4.16b, v6.8h
    smax    v0.16b, v0.16b, v18.16b             // never -128
    smax    v4.16b, v4.16b, v18.16b
    stp     q0, q4, [x1], #32
    sub     x3, x3, #32
    b       1b
3:  ret
    .size   quantize_q8, . - quantize_q8

// ---------------------------------------------------------------------------
// Block dot product: int8 weights (two q regs) x int8 activations (two q regs)
// -> 4 x int32 partial sums in \acc (overwritten).
.macro DOT32 acc, w0, w1, x0, x1, p0, p1, p2, p3
    smull   \p0\().8h, \w0\().8b,  \x0\().8b
    smull2  \p1\().8h, \w0\().16b, \x0\().16b
    smull   \p2\().8h, \w1\().8b,  \x1\().8b
    smull2  \p3\().8h, \w1\().16b, \x1\().16b
    saddlp  \acc\().4s, \p0\().8h
    sadalp  \acc\().4s, \p1\().8h
    sadalp  \acc\().4s, \p2\().8h
    sadalp  \acc\().4s, \p3\().8h
.endm

// Load the next weight block scale into s\reg as f32 (FP16 = 1: fp16 storage).
.macro LOAD_WSCALE reg, fp16
.if \fp16
    ldr     h\reg, [x10], #2
    fcvt    s\reg, h\reg
.else
    ldr     s\reg, [x10], #4
.endif
.endm

// One matvec body for one scale type. Registers on entry:
//   x0 out, x1 W, x2 stride, x3 rows, x4 xq, x5 xs, x6 K
// Two blocks per iteration with independent dependency chains (the A53 is
// in-order), then at most one single block.
.macro MATVEC_BODY fp16
1:  cbz     x3, 9f
    mov     x9, x1                              // weights of this row
    add     x10, x1, x6                         // its block scales
    mov     x11, x4                             // xq
    mov     x12, x5                             // xs
    mov     x13, x6                             // K left
    movi    v30.16b, #0                         // two f32x4 accumulators
    movi    v31.16b, #0
2:  cmp     x13, #64
    b.lo    3f
    ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x9], #64   // w: 2 blocks
    ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64  // x: 2 blocks
    prfm    pldl1strm, [x9, #448]
    DOT32   v16, v0, v1, v4, v5, v20, v21, v22, v23
    DOT32   v17, v2, v3, v6, v7, v24, v25, v26, v27
    LOAD_WSCALE 18, \fp16
    LOAD_WSCALE 19, \fp16
    ldp     s28, s29, [x12], #8
    fmul    s18, s18, s28
    fmul    s19, s19, s29
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    fmla    v30.4s, v16.4s, v18.s[0]
    fmla    v31.4s, v17.4s, v19.s[0]
    sub     x13, x13, #64
    b       2b
3:  cbz     x13, 4f                             // one block of 32 left
    ld1     {v0.16b, v1.16b}, [x9]
    ld1     {v4.16b, v5.16b}, [x11]
    DOT32   v16, v0, v1, v4, v5, v20, v21, v22, v23
    LOAD_WSCALE 18, \fp16
    ldr     s28, [x12]
    fmul    s18, s18, s28
    scvtf   v16.4s, v16.4s
    fmla    v30.4s, v16.4s, v18.s[0]
4:  fadd    v30.4s, v30.4s, v31.4s
    faddp   v30.4s, v30.4s, v30.4s
    faddp   s30, v30.2s
    str     s30, [x0], #4
    add     x1, x1, x2
    sub     x3, x3, #1
    b       1b
9:  ret
.endm

// ---------------------------------------------------------------------------
// matvec_q8(x0 = out f32[rows], x1 = W (first row), x2 = row stride bytes,
//           x3 = rows, x4 = xq int8[K], x5 = xs f32[K/32], x6 = K,
//           x7 = 1 if the weight scales are fp16, 0 if fp32)
// out[r] = row r of W . x, with x already quantized by quantize_q8.
// K must be a multiple of 32. To split work between threads, call it on a
// range of rows: W + r0*stride, out + r0, rows = r1 - r0.
// ---------------------------------------------------------------------------
    .global matvec_q8
    .type   matvec_q8, %function
matvec_q8:
    cbz     x7, .Lmv_f32
    MATVEC_BODY 1
.Lmv_f32:
    MATVEC_BODY 0
    .size   matvec_q8, . - matvec_q8

// ---------------------------------------------------------------------------
// dequant_row_q8(x0 = out f32[K], x1 = row, x2 = K, x3 = 1 if fp16 scales)
// out[i] = float(w[i]) * scale[i/32]  (used for the token embedding lookup).
// ---------------------------------------------------------------------------
    .global dequant_row_q8
    .type   dequant_row_q8, %function
dequant_row_q8:
    add     x10, x1, x2                         // block scales
1:  cbz     x2, 4f
    cbz     x3, 2f
    ldr     h16, [x10], #2
    fcvt    s16, h16
    b       3f
2:  ldr     s16, [x10], #4
3:  ld1     {v0.16b, v1.16b}, [x1], #32
    sxtl    v2.8h, v0.8b
    sxtl2   v3.8h, v0.16b
    sxtl    v4.8h, v1.8b
    sxtl2   v5.8h, v1.16b
    sxtl    v20.4s, v2.4h
    sxtl2   v21.4s, v2.8h
    sxtl    v22.4s, v3.4h
    sxtl2   v23.4s, v3.8h
    sxtl    v24.4s, v4.4h
    sxtl2   v25.4s, v4.8h
    sxtl    v26.4s, v5.4h
    sxtl2   v27.4s, v5.8h
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmul    v20.4s, v20.4s, v16.s[0]
    fmul    v21.4s, v21.4s, v16.s[0]
    fmul    v22.4s, v22.4s, v16.s[0]
    fmul    v23.4s, v23.4s, v16.s[0]
    fmul    v24.4s, v24.4s, v16.s[0]
    fmul    v25.4s, v25.4s, v16.s[0]
    fmul    v26.4s, v26.4s, v16.s[0]
    fmul    v27.4s, v27.4s, v16.s[0]
    st1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x0], #64
    st1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x0], #64
    sub     x2, x2, #32
    b       1b
4:  ret
    .size   dequant_row_q8, . - dequant_row_q8

    .section .rodata
    .balign 8
q8_consts:
    .float  0.007874015748031496                // 1/127 (same constant as upstream)
    .float  127.0

    .text                                       // (was missing: the Q4 code sat in .rodata)

// ===========================================================================
// Q4 weights (.asmbin v4, fp16 scales). Both formats share the row layout
//   [K/2 packed bytes][K/16 bytes of scales]   row stride = K/2 + K/16
// and the packing: 64-weight groups of 32 bytes, byte j of group g holds
// weight 64g+j in its low nibble and weight 64g+32+j in its high nibble, so
// one 32-byte load gives two whole blocks of 32 in activation order.
//
// Q4_0: block of 32, code c in [0, 15], w = (c - 8) * d, K/32 fp16 d.
//   out = sum_b float(sum_i x[i] * (c[i] - 8)) * fl(d_b * xs_b)
// Q4_K: super-blocks of 256 = 8 sub-blocks of 32, one 16-byte header each:
//   fp16 d, fp16 dmin, 8 bytes (sc_lo | mn_lo << 4), u32 high bits
//   (bits 2j..2j+1 = sc_j >> 4, bits 16+2j..17+2j = mn_j >> 4);
//   w = q * (d * sc_j) - dmin * mn_j, q in [0, 15]. Then
//   out = sum_j T_j * fl(fl(d*sc_j) * xs_j) - sum_j fl(dmin*mn_j) * xsum_j
//   with T_j = sum x*q (int) and xsum_j = fl(float(sum_j xq) * xs_j)
//   from q8_block_sums: the same terms as upstream's matmul_q4k_range.
// ===========================================================================

// ---------------------------------------------------------------------------
// q8_block_sums(x0 = xq int8[K], x1 = xs f32[K/32], x2 = dst f32[K/32], x3 = K)
// dst[b] = float(sum of block b's int8 codes) * xs[b]  (the Q4_K min term)
// ---------------------------------------------------------------------------
    .global q8_block_sums
    .type   q8_block_sums, %function
q8_block_sums:
1:  cbz     x3, 2f
    ld1     {v0.16b, v1.16b}, [x0], #32
    saddlp  v2.8h, v0.16b
    sadalp  v2.8h, v1.16b
    saddlv  s2, v2.8h
    scvtf   s2, s2
    ldr     s3, [x1], #4
    fmul    s2, s2, s3
    str     s2, [x2], #4
    sub     x3, x3, #32
    b       1b
2:  ret
    .size   q8_block_sums, . - q8_block_sums

// Unpack the 32 packed bytes in \a, \b into two blocks of int8 codes:
// \a, \b <- high nibbles (second block), \la, \lb <- low nibbles (first).
.macro Q4_UNPACK la, lb, a, b, mask
    and     \la\().16b, \a\().16b, \mask\().16b
    and     \lb\().16b, \b\().16b, \mask\().16b
    ushr    \a\().16b, \a\().16b, #4
    ushr    \b\().16b, \b\().16b, #4
.endm

// ---------------------------------------------------------------------------
// matvec_q4_0(x0 = out f32[rows], x1 = W (first row), x2 = row stride bytes,
//             x3 = rows, x4 = xq int8[K], x5 = xs f32[K/32], x6 = K)
// Same contract as matvec_q8; K must be a multiple of 64.
// ---------------------------------------------------------------------------
    .global matvec_q4_0
    .type   matvec_q4_0, %function
matvec_q4_0:
    movi    v24.16b, #0x0F
    movi    v25.16b, #8
1:  cbz     x3, 9f
    mov     x9, x1                              // packed codes
    add     x10, x1, x6, lsr #1                 // fp16 block scales
    mov     x11, x4
    mov     x12, x5
    mov     x13, x6
    movi    v30.16b, #0
    movi    v31.16b, #0
2:  ld1     {v0.16b, v1.16b}, [x9], #32         // one group: 2 blocks
    ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
    prfm    pldl1strm, [x9, #224]
    Q4_UNPACK v2, v3, v0, v1, v24
    sub     v2.16b, v2.16b, v25.16b             // c - 8 in [-8, 7]
    sub     v3.16b, v3.16b, v25.16b
    sub     v0.16b, v0.16b, v25.16b
    sub     v1.16b, v1.16b, v25.16b
    DOT32   v16, v2, v3, v4, v5, v20, v21, v22, v23
    DOT32   v17, v0, v1, v6, v7, v26, v27, v28, v29
    ldr     s18, [x10], #4                      // d of both blocks
    fcvtl   v18.4s, v18.4h
    ldr     d19, [x12], #8                      // xs of both blocks
    fmul    v18.2s, v18.2s, v19.2s
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    fmla    v30.4s, v16.4s, v18.s[0]
    fmla    v31.4s, v17.4s, v18.s[1]
    subs    x13, x13, #64
    b.hi    2b
    fadd    v30.4s, v30.4s, v31.4s
    faddp   v30.4s, v30.4s, v30.4s
    faddp   s30, v30.2s
    str     s30, [x0], #4
    add     x1, x1, x2
    sub     x3, x3, #1
    b       1b
9:  ret
    .size   matvec_q4_0, . - matvec_q4_0

// One Q4_K group of 64 weights (sub-blocks 2g, 2g+1) into F (v30, v31):
// \s0 / \s1 = the two sub-blocks' S lanes (v18 = S0..3, v19 = S4..7).
.macro Q4K_GROUP s0, s1
    ld1     {v0.16b, v1.16b}, [x9], #32
    ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
    Q4_UNPACK v2, v3, v0, v1, v24
    DOT32   v16, v2, v3, v4, v5, v20, v21, v22, v23
    DOT32   v17, v0, v1, v6, v7, v20, v21, v22, v23
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    fmla    v30.4s, v16.4s, \s0
    fmla    v31.4s, v17.4s, \s1
.endm

// ---------------------------------------------------------------------------
// matvec_q4k(x0 = out, x1 = W, x2 = stride, x3 = rows, x4 = xq, x5 = xs,
//            x6 = K, x7 = xsum f32[K/32] from q8_block_sums)
// Same contract as matvec_q8; K must be a multiple of 256.
// ---------------------------------------------------------------------------
    .global matvec_q4k
    .type   matvec_q4k, %function
matvec_q4k:
    LA      x9, q4k_shifts
    ld1     {v26.4s, v27.4s}, [x9]              // header decode constants
    movi    v24.16b, #0x0F
    movi    v25.4s, #0x30
1:  cbz     x3, 9f
    mov     x9, x1                              // packed codes
    add     x10, x1, x6, lsr #1                 // super-block headers
    mov     x11, x4
    mov     x12, x5
    mov     x14, x7
    mov     x13, x6
    movi    v29.16b, #0                         // G: min term
    movi    v30.16b, #0                         // F
    movi    v31.16b, #0
2:  // --- header: S_j = fl(fl(d*sc_j)*xs_j), G += fl(dmin*mn_j) * xsum_j ---
    ldr     q0, [x10], #16
    ldr     w15, [x10, #-4]                     // high bits
    fcvtl   v1.4s, v0.4h                        // lanes 0, 1 = d, dmin
    ext     v2.16b, v0.16b, v0.16b, #4
    uxtl    v2.8h, v2.8b                        // 8 x (sc_lo | mn_lo << 4)
    and     v3.16b, v2.16b, v24.16b             // sc_lo
    ushr    v2.8h, v2.8h, #4                    // mn_lo
    dup     v4.4s, w15
    lsr     w15, w15, #16
    dup     v5.4s, w15
    ushl    v6.4s, v4.4s, v26.4s                // sc_hi j = 0..3, at bits 4..5
    ushl    v4.4s, v4.4s, v27.4s                //        j = 4..7
    ushl    v7.4s, v5.4s, v26.4s                // mn_hi j = 0..3
    ushl    v5.4s, v5.4s, v27.4s                //        j = 4..7
    and     v6.16b, v6.16b, v25.16b
    and     v4.16b, v4.16b, v25.16b
    and     v7.16b, v7.16b, v25.16b
    and     v5.16b, v5.16b, v25.16b
    uxtl    v16.4s, v3.4h
    uxtl2   v17.4s, v3.8h
    orr     v16.16b, v16.16b, v6.16b            // sc_0..3
    orr     v17.16b, v17.16b, v4.16b            // sc_4..7
    uxtl    v18.4s, v2.4h
    uxtl2   v19.4s, v2.8h
    orr     v18.16b, v18.16b, v7.16b            // mn_0..3
    orr     v19.16b, v19.16b, v5.16b            // mn_4..7
    ucvtf   v18.4s, v18.4s
    ucvtf   v19.4s, v19.4s
    fmul    v18.4s, v18.4s, v1.s[1]             // M_j
    fmul    v19.4s, v19.4s, v1.s[1]
    ld1     {v2.4s, v3.4s}, [x14], #32          // xsum
    fmla    v29.4s, v18.4s, v2.4s
    fmla    v29.4s, v19.4s, v3.4s
    ucvtf   v16.4s, v16.4s
    ucvtf   v17.4s, v17.4s
    fmul    v16.4s, v16.4s, v1.s[0]             // fl(d*sc_j)
    fmul    v17.4s, v17.4s, v1.s[0]
    ld1     {v2.4s, v3.4s}, [x12], #32          // xs
    fmul    v18.4s, v16.4s, v2.4s               // S_0..3
    fmul    v19.4s, v17.4s, v3.4s               // S_4..7
    prfm    pldl1strm, [x9, #256]
    // --- 4 groups of 64 weights ---
    Q4K_GROUP v18.s[0], v18.s[1]
    Q4K_GROUP v18.s[2], v18.s[3]
    Q4K_GROUP v19.s[0], v19.s[1]
    Q4K_GROUP v19.s[2], v19.s[3]
    subs    x13, x13, #256
    b.hi    2b
    fadd    v30.4s, v30.4s, v31.4s
    faddp   v30.4s, v30.4s, v30.4s
    faddp   s30, v30.2s
    faddp   v29.4s, v29.4s, v29.4s
    faddp   s29, v29.2s
    fsub    s30, s30, s29
    str     s30, [x0], #4
    add     x1, x1, x2
    sub     x3, x3, #1
    b       1b
9:  ret
    .size   matvec_q4k, . - matvec_q4k

// ---------------------------------------------------------------------------
// dequant_row_q4_0(x0 = out f32[K], x1 = row, x2 = K (multiple of 64))
// out[i] = float(c[i] - 8) * d[i/32]  (the Q4_0 token embedding lookup)
// ---------------------------------------------------------------------------
// 32 int8 codes in \a, \b -> 32 f32 * \s at [x0], x0 advanced
.macro DQ_BLOCK a, b, s
    sxtl    v20.8h, \a\().8b
    sxtl2   v21.8h, \a\().16b
    sxtl    v22.8h, \b\().8b
    sxtl2   v23.8h, \b\().16b
    sxtl    v4.4s, v20.4h
    sxtl2   v5.4s, v20.8h
    sxtl    v6.4s, v21.4h
    sxtl2   v7.4s, v21.8h
    sxtl    v26.4s, v22.4h
    sxtl2   v27.4s, v22.8h
    sxtl    v28.4s, v23.4h
    sxtl2   v29.4s, v23.8h
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    scvtf   v28.4s, v28.4s
    scvtf   v29.4s, v29.4s
    fmul    v4.4s, v4.4s, \s
    fmul    v5.4s, v5.4s, \s
    fmul    v6.4s, v6.4s, \s
    fmul    v7.4s, v7.4s, \s
    fmul    v26.4s, v26.4s, \s
    fmul    v27.4s, v27.4s, \s
    fmul    v28.4s, v28.4s, \s
    fmul    v29.4s, v29.4s, \s
    st1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
    st1     {v26.4s, v27.4s, v28.4s, v29.4s}, [x0], #64
.endm

    .global dequant_row_q4_0
    .type   dequant_row_q4_0, %function
dequant_row_q4_0:
    add     x10, x1, x2, lsr #1                 // fp16 block scales
    movi    v24.16b, #0x0F
    movi    v25.16b, #8
1:  cbz     x2, 3f
    ld1     {v0.16b, v1.16b}, [x1], #32
    ldr     s18, [x10], #4
    fcvtl   v18.4s, v18.4h
    Q4_UNPACK v2, v3, v0, v1, v24
    sub     v2.16b, v2.16b, v25.16b
    sub     v3.16b, v3.16b, v25.16b
    sub     v0.16b, v0.16b, v25.16b
    sub     v1.16b, v1.16b, v25.16b
    DQ_BLOCK v2, v3, v18.s[0]
    DQ_BLOCK v0, v1, v18.s[1]
    sub     x2, x2, #64
    b       1b
3:  ret
    .size   dequant_row_q4_0, . - dequant_row_q4_0

    .section .rodata
    .balign 16
q4k_shifts:                                     // ushl amounts: bits 2j..2j+1 -> 4..5
    .word   4, 2, 0, -2
    .word   -4, -6, -8, -10
