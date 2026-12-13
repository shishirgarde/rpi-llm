// transformer.s - Qwen3 forward pass, one token at a time, single thread.
//
// Per layer (same order and arithmetic as upstream llm.asm shared/transformer.asm):
//   xb = RMSNorm(x, in_norm);  q, k, v = Wq/Wk/Wv @ xb   (xb quantized once)
//   per-head RMSNorm of q and k (QK-norm), split-half RoPE on q and k
//   K/V cache[layer][kv_head][pos] = k, v
//   per head h: softmax(q_h . K[0..pos] / sqrt(head_dim)) @ V[0..pos]
//               (GQA: head h reads kv head h / (n_heads / n_kv_heads))
//   x += Wo @ att;  xb = RMSNorm(x, post_norm)
//   x += Wd @ (silu(Wg @ xb) * (Wu @ xb))
// then logits = LM_head @ RMSNorm(x, final_norm).
//
// Weights are Q8_0 (FP16 or FP32 scales), Q4_0 or Q4_K (.asmbin v4), chosen per
// tensor from the header. The KV cache is f32 in one anonymous mapping that
// the kernel backs with pages only as positions get used.
//
// The matvecs (by output rows) and attention (by heads) run on the thread
// pool (threads.s); norms, RoPE and the other vector steps stay on the main
// thread. Results do not depend on the number of threads.
//
// AAPCS64. tf_forward keeps its state in x19..x28; the kernels it calls
// clobber x9..x15, v0..v7, v16..v31 only.

    .include "sys.inc"
    .include "asmbin.inc"
    .include "tf.inc"

    // limits that keep every size computation far from 64-bit overflow
    .equ MAX_DIM,       16384
    .equ MAX_HIDDEN,    65536
    .equ MAX_HEAD_DIM,  512
    .equ MAX_LAYERS,    256
    .equ MAX_VOCAB,     (1 << 20)
    .equ MAX_CTX,       (1 << 20)

    .equ MVJ_E,         16      // mvj: count, K, then entries of MVJ_SZ bytes:
    .equ MVJ_SZ,        48      //   {out, W, stride, rows, weight type, -}

    .bss
    .balign 16
    .global g_tf
g_tf:   .skip TF_SIZE

    .text

// ---------------------------------------------------------------------------
// Helpers for tf_init (x19 = g_tf, x20 = header): field loads
// ---------------------------------------------------------------------------
.macro HDR32 reg, off                   // reg (x) = u32 header field
    ldr     w\reg, [x20, #\off]
.endm

// q8 row stride for K in xK -> xOut; x22 = 1 if fp16 scales
.macro QSTRIDE out, k
    lsr     \out, \k, #4                // K/16 = 2 bytes per block of 32
    cbnz    x22, 77f
    lsr     \out, \k, #3                // K/8  = 4 bytes per block
77: add     \out, \out, \k
.endm

// ---------------------------------------------------------------------------
// tf_init(x0 = requested context positions, 0 = default,
//         x1 = threads of the pool that will run tf_forward) -> x0 = MERR_*
// Needs model_open + model_validate. Reads the shape, finds every tensor,
// checks that all of them lie inside the file, and maps the work buffers and
// the KV cache. The context is capped at the model's max_seq_len.
// ---------------------------------------------------------------------------
    .global tf_init
    .type   tf_init, %function
tf_init:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x21, x0                         // requested ctx
    mov     x25, x1                         // threads
    cmp     x25, #1
    csinc   x25, x25, xzr, hs
    LA      x19, g_tf
    LA      x20, g_model_base
    ldr     x20, [x20]
    LA      x23, g_model_size
    ldr     x23, [x23]                      // file size

    // --- weight format: Q4 needs .asmbin v4 with fp16 scales ---
    mov     x0, #MERR_UNSUPPORTED
    HDR32   26, HDR_FLAGS                   // x26 = flags until the tensors are found
    ubfx    x22, x26, #2, #1                // HDR_FLAG_FP16_SCALES
    str     x22, [x19, #TF_FP16]
    tst     w26, #(HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4_EMBED | HDR_FLAG_Q4K)
    b.eq    1f
    cbz     x22, .Lti_ret
    HDR32   1, HDR_VERSION
    cmp     w1, #ASMBIN_V4
    b.ne    .Lti_ret
1:

    // --- shape; model_validate already checked non-zero and GQA divisibility ---
    HDR32   1, HDR_DIM
    tst     w1, #31
    b.ne    .Lti_ret
    cmp     w1, #MAX_DIM
    b.hi    .Lti_ret
    str     x1, [x19, #TF_DIM]
    HDR32   1, HDR_HIDDEN_DIM
    tst     w1, #31
    b.ne    .Lti_ret
    mov     w2, #MAX_HIDDEN
    cmp     w1, w2
    b.hi    .Lti_ret
    str     x1, [x19, #TF_HIDDEN]
    HDR32   1, HDR_N_LAYERS
    cmp     w1, #MAX_LAYERS
    b.hi    .Lti_ret
    str     x1, [x19, #TF_NLAYERS]
    HDR32   1, HDR_HEAD_DIM
    tst     w1, #7                          // rope_apply: half a multiple of 4
    b.ne    .Lti_ret
    cmp     w1, #MAX_HEAD_DIM
    b.hi    .Lti_ret
    str     x1, [x19, #TF_HD]
    HDR32   2, HDR_N_HEADS
    HDR32   3, HDR_N_KV_HEADS
    mul     x4, x2, x1                      // q_dim (both <= 2^32: no overflow)
    tst     x4, #31
    b.ne    .Lti_ret
    cmp     x4, #MAX_DIM
    b.hi    .Lti_ret
    str     x2, [x19, #TF_NHEADS]
    str     x3, [x19, #TF_NKV]
    str     x4, [x19, #TF_QDIM]
    mul     x5, x3, x1
    str     x5, [x19, #TF_KVDIM]
    udiv    x6, x2, x3
    str     x6, [x19, #TF_GQA]
    HDR32   1, HDR_VOCAB_SIZE
    mov     w2, #MAX_VOCAB
    cmp     w1, w2
    b.hi    .Lti_ret
    str     x1, [x19, #TF_VOCAB]
    ldr     s0, [x20, #HDR_RMS_EPS]
    str     s0, [x19, #TF_EPS]
    ldr     x1, [x19, #TF_HD]
    ucvtf   s0, x1
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    str     s0, [x19, #TF_SCALE]

    // context: requested (0 = default), at most max_seq_len and MAX_CTX
    cbnz    x21, 1f
    mov     x21, #TF_DEFAULT_CTX
1:  HDR32   1, HDR_MAX_SEQ_LEN
    cmp     x21, x1
    csel    x21, x21, x1, ls
    mov     x1, #MAX_CTX
    cmp     x21, x1
    csel    x21, x21, x1, ls
    str     x21, [x19, #TF_CTX]

    // row strides
    ldr     x1, [x19, #TF_DIM]
    QSTRIDE x2, x1
    str     x2, [x19, #TF_STR_DIM]
    ldr     x1, [x19, #TF_QDIM]
    QSTRIDE x2, x1
    str     x2, [x19, #TF_STR_Q]
    ldr     x1, [x19, #TF_HIDDEN]
    QSTRIDE x2, x1
    str     x2, [x19, #TF_STR_HID]

    // --- weight type and row stride of each projection: Q4 where the
    // header's mask says so (0 = all seven), Q4_0 or Q4_K by HDR_FLAG_Q4K;
    // a Q4 tensor needs K % 64 == 0 (Q4_0) or K % 256 == 0 (Q4_K) ---
    mov     x0, #MERR_UNSUPPORTED
    mov     x6, #0                          // Q4 mask
    tbz     w26, #3, 1f                     // HDR_FLAG_Q4_LAYERS
    HDR32   6, HDR_Q4_MASK
    and     w6, w6, #0x7F
    cbnz    w6, 1f
    mov     w6, #0x7F
1:  mov     x7, #WT_Q4_0
    mov     x8, #63                         // K alignment mask
    tbz     w26, #5, 2f                     // HDR_FLAG_Q4K
    mov     x7, #WT_Q4K
    mov     x8, #255
2:
.macro PROJ i, kf, q8strf
    mov     x1, #WT_Q8
    ldr     x2, [x19, #\q8strf]
    tbz     w6, #\i, 79f
    mov     x1, x7
    ldr     x3, [x19, #\kf]
    tst     x3, x8
    b.ne    .Lti_ret
    lsr     x2, x3, #1                      // K/2 + K/16
    add     x2, x2, x3, lsr #4
79: str     x1, [x19, #(TF_MT + 8 * \i)]
    str     x2, [x19, #(TF_MS + 8 * \i)]
.endm
    PROJ    0, TF_DIM, TF_STR_DIM           // q
    PROJ    1, TF_DIM, TF_STR_DIM           // k
    PROJ    2, TF_DIM, TF_STR_DIM           // v
    PROJ    3, TF_QDIM, TF_STR_Q            // o
    PROJ    4, TF_DIM, TF_STR_DIM           // gate
    PROJ    5, TF_DIM, TF_STR_DIM           // up
    PROJ    6, TF_HIDDEN, TF_STR_HID        // down

    // token embedding: Q4_0 with HDR_FLAG_Q4_EMBED (only valid when tied,
    // then it is the LM head too); an untied LM head is always Q8_0
    mov     x1, #WT_Q8
    ldr     x2, [x19, #TF_STR_DIM]
    tbz     w26, #4, 3f                     // HDR_FLAG_Q4_EMBED
    ldr     x3, [x20, #HDR_OFF_LM_HEAD]
    cbnz    x3, .Lti_ret
    ldr     x3, [x19, #TF_DIM]
    tst     x3, #63
    b.ne    .Lti_ret
    mov     x1, #WT_Q4_0
    lsr     x2, x3, #1
    add     x2, x2, x3, lsr #4
3:  str     x1, [x19, #TF_EMB_T]
    str     x2, [x19, #TF_EMB_STR]

    // --- tensors inside a layer: 4 f32 norms, then 7 matrices, each 64-aligned ---
    mov     x0, #MERR_OFFSETS
    ldr     x1, [x19, #TF_DIM]
    ldr     x2, [x19, #TF_HD]
    mov     x3, #0                          // running offset
    str     x3, [x19, #TF_O_INNORM]
    add     x3, x3, x1, lsl #2
    str     x3, [x19, #TF_O_QNORM]
    add     x3, x3, x2, lsl #2
    str     x3, [x19, #TF_O_KNORM]
    add     x3, x3, x2, lsl #2
    str     x3, [x19, #TF_O_POSTNORM]
    add     x3, x3, x1, lsl #2
.macro LAYER_MAT field, rows, strf
    add     x3, x3, #63
    and     x3, x3, #~63
    str     x3, [x19, #\field]
    ldr     x4, [x19, #\rows]
    ldr     x5, [x19, #\strf]
    madd    x3, x4, x5, x3
.endm
    LAYER_MAT TF_O_WQ, TF_QDIM, (TF_MS + 0)
    LAYER_MAT TF_O_WK, TF_KVDIM, (TF_MS + 8)
    LAYER_MAT TF_O_WV, TF_KVDIM, (TF_MS + 16)
    LAYER_MAT TF_O_WO, TF_DIM, (TF_MS + 24)
    LAYER_MAT TF_O_WG, TF_HIDDEN, (TF_MS + 32)
    LAYER_MAT TF_O_WU, TF_HIDDEN, (TF_MS + 40)
    LAYER_MAT TF_O_WD, TF_DIM, (TF_MS + 48)
    ldr     x4, [x20, #HDR_LAYER_STRIDE]    // validated: all layers fit the file
    cmp     x3, x4
    b.hi    .Lti_ret
    str     x4, [x19, #TF_LSTRIDE]
    ldr     x4, [x20, #HDR_OFF_LAYERS]
    add     x4, x20, x4
    str     x4, [x19, #TF_LAYERS]

    // --- embedding, LM head, final norm: offset + size <= file size ---
    ldr     x4, [x19, #TF_VOCAB]
    ldr     x5, [x19, #TF_EMB_STR]
    mul     x24, x4, x5                     // bytes of the [vocab, dim] embedding
    ldr     x1, [x20, #HDR_OFF_EMBED]
    sub     x2, x23, x1                     // validated: off < size
    cmp     x24, x2
    b.hi    .Lti_ret
    add     x1, x20, x1
    str     x1, [x19, #TF_EMB]
    str     x1, [x19, #TF_LMHEAD]
    ldr     x1, [x19, #TF_EMB_T]            // tied: the head is the embedding
    str     x1, [x19, #TF_HEAD_T]
    str     x5, [x19, #TF_HEAD_STR]
    ldr     x1, [x20, #HDR_OFF_LM_HEAD]
    cbz     x1, 2f                          // tied
    ldr     x5, [x19, #TF_STR_DIM]          // untied: Q8_0
    str     xzr, [x19, #TF_HEAD_T]
    str     x5, [x19, #TF_HEAD_STR]
    mul     x24, x4, x5
    sub     x2, x23, x1
    cmp     x24, x2
    b.hi    .Lti_ret
    add     x1, x20, x1
    str     x1, [x19, #TF_LMHEAD]
2:  ldr     x1, [x20, #HDR_OFF_FINAL_NORM]
    sub     x2, x23, x1
    ldr     x4, [x19, #TF_DIM]
    cmp     x2, x4, lsl #2
    b.lo    .Lti_ret
    add     x1, x20, x1
    str     x1, [x19, #TF_FNORM]

    // --- buffers: record offsets, then one mapping, then add its address ---
    mov     x3, #0                          // running size
.macro BUF field, bytes_reg
    str     x3, [x19, #\field]
    add     x3, x3, \bytes_reg
    add     x3, x3, #63
    and     x3, x3, #~63
.endm
    ldr     x1, [x19, #TF_DIM]
    lsl     x2, x1, #2
    BUF     TF_X, x2
    BUF     TF_XB, x2
    ldr     x1, [x19, #TF_QDIM]
    lsl     x2, x1, #2
    BUF     TF_Q, x2
    ldr     x1, [x19, #TF_KVDIM]
    lsl     x2, x1, #2
    BUF     TF_K, x2
    BUF     TF_V, x2
    ldr     x1, [x19, #TF_QDIM]
    lsl     x2, x1, #2
    BUF     TF_ATT, x2
    ldr     x1, [x19, #TF_HIDDEN]
    lsl     x2, x1, #2
    BUF     TF_GATE, x2
    BUF     TF_UP, x2
    // largest K: max(dim, q_dim, hidden)
    ldr     x1, [x19, #TF_DIM]
    ldr     x2, [x19, #TF_QDIM]
    cmp     x1, x2
    csel    x1, x1, x2, hs
    ldr     x2, [x19, #TF_HIDDEN]
    cmp     x1, x2
    csel    x1, x1, x2, hs
    BUF     TF_XQ, x1
    lsr     x2, x1, #3                      // K/32 floats
    BUF     TF_XS, x2
    lsl     x2, x21, #2
    mul     x2, x2, x25                     // one row per thread
    BUF     TF_SCORES, x2
    ldr     x1, [x19, #TF_VOCAB]
    lsl     x2, x1, #2
    BUF     TF_LOGITS, x2
    ldr     x1, [x19, #TF_HD]
    lsl     x2, x1, #1                      // half * 4
    BUF     TF_COS, x2
    BUF     TF_SIN, x2
    lsl     x2, x1, #2                      // half * 8
    BUF     TF_FREQ, x2
    // KV cache: strip = ctx * head_dim * 4; layer = n_kv strips
    mul     x2, x21, x1
    lsl     x2, x2, #2
    str     x2, [x19, #TF_KV_HEAD]
    ldr     x4, [x19, #TF_NKV]
    mul     x2, x2, x4
    str     x2, [x19, #TF_KV_LAYER]
    ldr     x4, [x19, #TF_NLAYERS]
    mul     x2, x2, x4
    BUF     TF_KCACHE, x2
    BUF     TF_VCACHE, x2
    ldr     x1, [x19, #TF_XS]               // same size as the block scales
    ldr     x2, [x19, #TF_SCORES]
    sub     x2, x2, x1
    BUF     TF_XSUM, x2
    str     x3, [x19, #TF_MAP_SIZE]

    mov     x0, #0
    mov     x1, x3
.ifdef BAREMETAL
    bl      bm_alloc                        // kernel8.img: bm/llm.s, from RAM above the model
.else
    mov     x2, #PROT_RW
    mov     x3, #(MAP_PRIV_ANON | MAP_NORESERVE)
    mov     x4, #-1
    mov     x5, #0
    SYSCALL SYS_mmap
.endif
    tbnz    x0, #63, .Lti_nomem
    add     x1, x19, #TF_X
    mov     x2, #TF_NBUF
3:  ldr     x3, [x1]
    add     x3, x3, x0
    str     x3, [x1], #8
    subs    x2, x2, #1
    b.ne    3b

    // RoPE inverse frequencies, once
    ldr     x0, [x19, #TF_FREQ]
    ldr     x1, [x19, #TF_HD]
    ldr     s0, [x20, #HDR_ROPE_THETA]
    bl      rope_init
    mov     x0, #MERR_OK
    b       .Lti_ret
.Lti_nomem:
    mov     x0, #MERR_NOMEM
.Lti_ret:
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
    .size   tf_init, . - tf_init

// ---------------------------------------------------------------------------
// tf_forward(x0 = token < vocab, x1 = pos < ctx, x2 = 1 to compute logits)
//   -> x0 = logits f32[vocab] (TF_LOGITS), or 0 when x2 = 0
// Positions must be fed in order 0, 1, 2, ...: position p attends to the
// cached keys and values of 0..p. Feeding p again overwrites its entry (and
// makes later entries stale), which is how a conversation is rewound.
// ---------------------------------------------------------------------------

// quantize f32[K] at buffer field `src` (K in field `kf`) into TF_XQ / TF_XS,
// and the block sums the Q4_K kernel needs into TF_XSUM (K/32 steps: cheap)
.macro QUANT src, kf
    ldr     x0, [x19, #\src]
    ldr     x1, [x19, #TF_XQ]
    ldr     x2, [x19, #TF_XS]
    ldr     x3, [x19, #\kf]
    bl      quantize_q8
    ldr     x0, [x19, #TF_XQ]
    ldr     x1, [x19, #TF_XS]
    ldr     x2, [x19, #TF_XSUM]
    ldr     x3, [x19, #\kf]
    bl      q8_block_sums
.endm

// Matvec job entry \i: buffer `out` = (layer tensor at offset field `woff`,
// projection \p: 0..6 = q, k, v, o, gate, up, down) @ the quantized
// activations; rows from a field, type and stride from TF_MT / TF_MS.
.macro MV_ENTRY i, out, woff, p, rowsf
    LA      x9, mvj
    ldr     x0, [x19, #\out]
    ldr     x1, [x19, #\woff]
    add     x1, x23, x1
    ldr     x2, [x19, #(TF_MS + 8 * \p)]
    ldr     x3, [x19, #\rowsf]
    ldr     x4, [x19, #(TF_MT + 8 * \p)]
    stp     x0, x1, [x9, #(MVJ_E + MVJ_SZ * \i)]
    stp     x2, x3, [x9, #(MVJ_E + MVJ_SZ * \i + 16)]
    str     x4, [x9, #(MVJ_E + MVJ_SZ * \i + 32)]
.endm

// Run the matvec job's first \count entries (K from field `kf`) on all threads.
.macro MV_RUN count, kf
    LA      x9, mvj
    mov     x0, #\count
    ldr     x1, [x19, #\kf]
    stp     x0, x1, [x9]
    LA      x0, mv_job
    bl      pool_run
.endm

// in-place RMSNorm of `count` heads of head_dim floats at buffer `buf`
// with the layer's norm weights at offset field `woff`
.macro HEAD_NORM buf, countf, woff
    ldr     x25, [x19, #\buf]
    ldr     x26, [x19, #\countf]
88: mov     x0, x25
    mov     x1, x25
    ldr     x2, [x19, #\woff]
    add     x2, x23, x2
    ldr     x3, [x19, #TF_HD]
    ldr     s0, [x19, #TF_EPS]
    bl      rmsnorm
    ldr     x0, [x19, #TF_HD]
    add     x25, x25, x0, lsl #2
    subs    x26, x26, #1
    b.ne    88b
.endm

// store the n_kv heads of buffer `src` into cache `cache` at position x20
.macro KV_STORE src, cache
    ldr     x9, [x19, #\cache]
    add     x9, x9, x24                     // this layer
    ldr     x10, [x19, #TF_HD]
    lsl     x10, x10, #2                    // head bytes
    madd    x9, x20, x10, x9                // + pos * head bytes
    ldr     x11, [x19, #\src]
    ldr     x12, [x19, #TF_NKV]
    ldr     x13, [x19, #TF_KV_HEAD]
89: mov     x14, x9
    mov     x15, x10
90: ld1     {v0.4s, v1.4s}, [x11], #32      // head_dim is a multiple of 8
    st1     {v0.4s, v1.4s}, [x14], #32
    subs    x15, x15, #32
    b.ne    90b
    add     x9, x9, x13                     // next kv head strip
    subs    x12, x12, #1
    b.ne    89b
.endm

    .global tf_forward
    .type   tf_forward, %function
tf_forward:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    LA      x19, g_tf
    mov     x20, x1                         // pos
    mov     x21, x2                         // want logits

    // x = embedding row of the token
    mov     w0, w0
    ldr     x1, [x19, #TF_EMB_STR]
    ldr     x2, [x19, #TF_EMB]
    madd    x1, x0, x1, x2
    ldr     x0, [x19, #TF_X]
    ldr     x2, [x19, #TF_DIM]
    ldr     x3, [x19, #TF_EMB_T]
    cbz     x3, 1f
    bl      dequant_row_q4_0
    b       2f
1:  ldr     x3, [x19, #TF_FP16]
    bl      dequant_row_q8
2:

    // RoPE cos/sin for this position, shared by all layers
    ldr     x0, [x19, #TF_COS]
    ldr     x1, [x19, #TF_SIN]
    ldr     x2, [x19, #TF_FREQ]
    ldr     x3, [x19, #TF_HD]
    lsr     x3, x3, #1
    mov     x4, x20
    bl      rope_cs

    mov     x22, #0                         // layer
    ldr     x23, [x19, #TF_LAYERS]          // layer weights
    mov     x24, #0                         // layer offset in the KV cache
.Lf_layer:
    ldr     x0, [x19, #TF_NLAYERS]
    cmp     x22, x0
    b.hs    .Lf_final

    // --- attention block ---
    ldr     x0, [x19, #TF_XB]
    ldr     x1, [x19, #TF_X]
    ldr     x2, [x19, #TF_O_INNORM]
    add     x2, x23, x2
    ldr     x3, [x19, #TF_DIM]
    ldr     s0, [x19, #TF_EPS]
    bl      rmsnorm
    QUANT   TF_XB, TF_DIM
    MV_ENTRY 0, TF_Q, TF_O_WQ, 0, TF_QDIM
    MV_ENTRY 1, TF_K, TF_O_WK, 1, TF_KVDIM
    MV_ENTRY 2, TF_V, TF_O_WV, 2, TF_KVDIM
    MV_RUN  3, TF_DIM
    HEAD_NORM TF_Q, TF_NHEADS, TF_O_QNORM
    HEAD_NORM TF_K, TF_NKV, TF_O_KNORM

    ldr     x0, [x19, #TF_Q]
    ldr     x1, [x19, #TF_COS]
    ldr     x2, [x19, #TF_SIN]
    ldr     x3, [x19, #TF_NHEADS]
    ldr     x4, [x19, #TF_HD]
    bl      rope_apply
    ldr     x0, [x19, #TF_K]
    ldr     x1, [x19, #TF_COS]
    ldr     x2, [x19, #TF_SIN]
    ldr     x3, [x19, #TF_NKV]
    ldr     x4, [x19, #TF_HD]
    bl      rope_apply

    KV_STORE TF_K, TF_KCACHE
    KV_STORE TF_V, TF_VCACHE

    // attention, heads split between the threads
    LA      x0, attj
    stp     x20, x24, [x0]                  // pos, layer offset in the KV cache
    LA      x0, att_job
    bl      pool_run

    QUANT   TF_ATT, TF_QDIM
    MV_ENTRY 0, TF_XB, TF_O_WO, 3, TF_DIM
    MV_RUN  1, TF_QDIM
    ldr     x0, [x19, #TF_X]
    ldr     x1, [x19, #TF_XB]
    ldr     x2, [x19, #TF_DIM]
    bl      vadd

    // --- MLP block ---
    ldr     x0, [x19, #TF_XB]
    ldr     x1, [x19, #TF_X]
    ldr     x2, [x19, #TF_O_POSTNORM]
    add     x2, x23, x2
    ldr     x3, [x19, #TF_DIM]
    ldr     s0, [x19, #TF_EPS]
    bl      rmsnorm
    QUANT   TF_XB, TF_DIM
    MV_ENTRY 0, TF_GATE, TF_O_WG, 4, TF_HIDDEN
    MV_ENTRY 1, TF_UP, TF_O_WU, 5, TF_HIDDEN
    MV_RUN  2, TF_DIM
    ldr     x0, [x19, #TF_GATE]
    mov     x1, x0
    ldr     x2, [x19, #TF_UP]
    ldr     x3, [x19, #TF_HIDDEN]
    bl      silu_mul
    QUANT   TF_GATE, TF_HIDDEN
    MV_ENTRY 0, TF_XB, TF_O_WD, 6, TF_DIM
    MV_RUN  1, TF_HIDDEN
    ldr     x0, [x19, #TF_X]
    ldr     x1, [x19, #TF_XB]
    ldr     x2, [x19, #TF_DIM]
    bl      vadd

    ldr     x0, [x19, #TF_LSTRIDE]
    add     x23, x23, x0
    ldr     x0, [x19, #TF_KV_LAYER]
    add     x24, x24, x0
    add     x22, x22, #1
    b       .Lf_layer

.Lf_final:
    mov     x0, #0
    cbz     x21, .Lf_ret
    ldr     x0, [x19, #TF_X]
    mov     x1, x0
    ldr     x2, [x19, #TF_FNORM]
    ldr     x3, [x19, #TF_DIM]
    ldr     s0, [x19, #TF_EPS]
    bl      rmsnorm
    QUANT   TF_X, TF_DIM
    LA      x9, mvj
    ldr     x0, [x19, #TF_LOGITS]
    ldr     x1, [x19, #TF_LMHEAD]
    ldr     x2, [x19, #TF_HEAD_STR]
    ldr     x3, [x19, #TF_VOCAB]
    ldr     x4, [x19, #TF_HEAD_T]
    stp     x0, x1, [x9, #MVJ_E]
    stp     x2, x3, [x9, #(MVJ_E + 16)]
    str     x4, [x9, #(MVJ_E + 32)]
    MV_RUN  1, TF_DIM
    ldr     x0, [x19, #TF_LOGITS]
.Lf_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
    .size   tf_forward, . - tf_forward

// ---------------------------------------------------------------------------
// Thread-pool jobs (threads.s): fn(x0 = thread id, x1 = threads).
// Each thread takes a contiguous range [n*id/T, n*(id+1)/T) of rows or heads,
// so each output is computed by one thread exactly as with one thread.
// ---------------------------------------------------------------------------

// mv_job: for each entry of mvj, out[r] = W[r] . (TF_XQ, TF_XS) for this
// thread's rows r, with the kernel for the entry's weight type.
    .type   mv_job, %function
mv_job:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0                         // id
    mov     x20, x1                         // threads
    LA      x21, mvj
    LA      x22, g_tf
    ldr     x23, [x21]                      // entries
    add     x24, x21, #MVJ_E
1:  cbz     x23, 9f
    ldr     x3, [x24, #24]                  // rows
    mul     x4, x3, x19
    udiv    x4, x4, x20                     // r0
    madd    x5, x3, x19, x3
    udiv    x5, x5, x20                     // r1
    subs    x3, x5, x4
    b.ls    8f
    ldp     x0, x1, [x24]                   // out, W
    ldr     x2, [x24, #16]                  // stride
    add     x0, x0, x4, lsl #2
    madd    x1, x4, x2, x1
    ldr     x4, [x22, #TF_XQ]
    ldr     x5, [x22, #TF_XS]
    ldr     x6, [x21, #8]                   // K
    ldr     x7, [x24, #32]                  // weight type
    cbz     x7, 2f
    cmp     x7, #WT_Q4_0
    b.ne    3f
    bl      matvec_q4_0
    b       8f
2:  ldr     x7, [x22, #TF_FP16]
    bl      matvec_q8
    b       8f
3:  ldr     x7, [x22, #TF_XSUM]
    bl      matvec_q4k
8:  add     x24, x24, #MVJ_SZ
    sub     x23, x23, #1
    b       1b
9:  ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
    .size   mv_job, . - mv_job

// att_job: attention for this thread's query heads at position attj.pos,
// layer offset attj.layer_off; each thread has its own scores row.
    .type   att_job, %function
att_job:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    LA      x19, g_tf
    ldr     x2, [x19, #TF_NHEADS]
    mul     x25, x2, x0
    udiv    x25, x25, x1                    // first head
    madd    x22, x2, x0, x2
    udiv    x22, x22, x1                    // end head
    ldr     x2, [x19, #TF_CTX]
    lsl     x2, x2, #2
    ldr     x27, [x19, #TF_SCORES]
    madd    x27, x2, x0, x27                // this thread's scores
    LA      x0, attj
    ldp     x20, x24, [x0]                  // pos, layer offset
    ldr     x21, [x19, #TF_HD]
    lsl     x21, x21, #2                    // head bytes
1:  cmp     x25, x22
    b.hs    9f
    ldr     x0, [x19, #TF_GQA]
    udiv    x28, x25, x0                    // kv head
    ldr     x0, [x19, #TF_KV_HEAD]
    madd    x28, x28, x0, x24               // strip offset in either cache
    ldr     x0, [x19, #TF_Q]
    madd    x0, x25, x21, x0
    ldr     x1, [x19, #TF_KCACHE]
    add     x1, x1, x28
    ldr     x2, [x19, #TF_VCACHE]
    add     x2, x2, x28
    add     x3, x20, #1                     // positions 0..pos
    lsr     x4, x21, #2
    mov     x5, x27
    ldr     x6, [x19, #TF_ATT]
    madd    x6, x25, x21, x6
    ldr     s0, [x19, #TF_SCALE]
    bl      attend
    add     x25, x25, #1
    b       1b
9:  ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
    .size   att_job, . - att_job

    .bss
    .balign 64
mvj:    .skip MVJ_E + 3 * MVJ_SZ
attj:   .skip 16                            // pos, KV layer offset
    .text

// ---------------------------------------------------------------------------
// attend(x0 = q f32[hd], x1 = K strip, x2 = V strip, x3 = n positions >= 1,
//        x4 = hd (multiple of 8), x5 = scores f32[n], x6 = out f32[hd],
//        s0 = scale)
// scores[t] = (q . K[t]) * scale; softmax; out = sum_t scores[t] * V[t].
// K[t] / V[t] are hd floats at strip + t * hd * 4.
// ---------------------------------------------------------------------------
    .type   attend, %function
attend:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x2                         // V strip
    mov     x20, x3                         // n
    mov     x21, x4                         // hd
    mov     x22, x5                         // scores
    mov     x23, x6                         // out
    dup     v20.4s, v0.s[0]                 // scale

    // scores: two accumulators per dot, 8 floats per step
    mov     x9, x1                          // K[t]
    mov     x10, #0                         // t
1:  mov     x11, x0
    mov     x13, x21
    movi    v16.4s, #0
    movi    v17.4s, #0
2:  ld1     {v0.4s, v1.4s}, [x11], #32
    ld1     {v2.4s, v3.4s}, [x9], #32
    fmla    v16.4s, v0.4s, v2.4s
    fmla    v17.4s, v1.4s, v3.4s
    subs    x13, x13, #8
    b.ne    2b
    fadd    v16.4s, v16.4s, v17.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    fmul    s16, s16, s20
    str     s16, [x22, x10, lsl #2]
    add     x10, x10, #1
    cmp     x10, x20
    b.lo    1b

    mov     x0, x22
    mov     x1, x20
    bl      softmax

    // out, 8 floats at a time: acc = sum_t p[t] * V[t][j..j+7]
    lsl     x24, x21, #2                    // V row bytes
    mov     x12, #0                         // byte offset j*4 in the row
3:  movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    add     x9, x19, x12                    // &V[0][j]
    mov     x10, #0
    mov     x11, x22                        // &p[0]
    // two positions per step: independent accumulators for the in-order A53
    subs    x13, x20, #1
    b.ls    5f
4:  ldp     s4, s5, [x11], #8
    ld1     {v0.4s, v1.4s}, [x9], x24
    ld1     {v2.4s, v3.4s}, [x9], x24
    fmla    v16.4s, v0.4s, v4.s[0]
    fmla    v17.4s, v1.4s, v4.s[0]
    fmla    v18.4s, v2.4s, v5.s[0]
    fmla    v19.4s, v3.4s, v5.s[0]
    add     x10, x10, #2
    sub     x13, x20, x10
    cmp     x13, #1
    b.hi    4b
5:  cmp     x10, x20                        // one position left?
    b.hs    6f
    ldr     s4, [x11]
    ld1     {v0.4s, v1.4s}, [x9]
    fmla    v16.4s, v0.4s, v4.s[0]
    fmla    v17.4s, v1.4s, v4.s[0]
6:  fadd    v16.4s, v16.4s, v18.4s
    fadd    v17.4s, v17.4s, v19.4s
    add     x14, x23, x12
    st1     {v16.4s, v17.4s}, [x14]
    add     x12, x12, #32
    cmp     x12, x24
    b.lo    3b

    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
    .size   attend, . - attend
