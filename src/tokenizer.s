// tokenizer.s - byte-level BPE encoder and decoder for Qwen3.
//
// Uses the tokenizer section of the .asmbin file directly from the mapping
// (layout by upstream llm.asm scripts/export_weights.py, build_tokenizer_blob):
//
//   section + 0   u64 offset of byte_to_tok   u32[256]    first token of each byte
//   section + 8   u64 offset of tok_offsets   u32[vocab+1] bytes of token i are
//   section + 16  u64 offset of tok_bytes     u8[]         tok_bytes[off[i] .. off[i+1])
//   section + 24  u64 offset of merge table   16-byte slots: u64 key = (a << 32) | b,
//                                             u32 merged id, u32 rank (0xFFFFFFFF = empty)
//   (offsets relative to the section; the table has HDR_HT_MASK + 1 slots and
//   is open-addressed with slot = (key * 0x9E3779B97F4A7C15) >> (64 - bits))
//
// Encoding: the text is cut into pieces by pretok_next (pretok.s); each piece
// starts as one token per byte and the adjacent pair with the lowest merge
// rank is merged until no pair is in the table. That is what Hugging Face's
// byte-level BPE gives for the same pieces.

    .include "sys.inc"
    .include "asmbin.inc"

    .equ TOKH_OFF_B2T,      0
    .equ TOKH_OFF_OFFSETS,  8
    .equ TOKH_OFF_BYTES,    16
    .equ TOKH_OFF_HT,       24
    .equ TOKH_BYTES,        64

    .equ HT_KEY,            0
    .equ HT_MERGED,         8
    .equ HT_RANK,           12

    .equ TOK_WORK_SLOTS,    65536       // longest piece (bytes) the encoder takes

    .bss
    .balign 8
    .global g_vocab
g_vocab:        .skip 8
g_tok_b2t:      .skip 8
g_tok_offs:     .skip 8
g_tok_bytes:    .skip 8
g_tok_ht:       .skip 8
g_tok_htmask:   .skip 8
g_tok_htshift:  .skip 8
    .balign 16
tok_work:       .skip TOK_WORK_SLOTS * 4

    .text

// ---------------------------------------------------------------------------
// tok_init() -> x0 = MERR_OK or MERR_TOKENIZER. Needs a validated model.
// Checks that every sub-section of the tokenizer lies inside it, in order,
// and that the merge table size is a power of two.
// ---------------------------------------------------------------------------
    .global tok_init
    .type   tok_init, %function
tok_init:
    LA      x0, g_model_base
    ldr     x9, [x0]                            // header
    ldr     x10, [x9, #HDR_OFF_TOKENIZER]
    add     x10, x9, x10                        // section base
    ldr     x11, [x9, #HDR_OFF_EMBED]
    ldr     x2, [x9, #HDR_OFF_TOKENIZER]
    subs    x11, x11, x2                        // section size (it ends where the embedding starts)
    b.ls    .Lti_bad
    ldr     w12, [x9, #HDR_VOCAB_SIZE]

    cmp     x11, #TOKH_BYTES
    b.lo    .Lti_bad
    ldr     x2, [x10, #TOKH_OFF_B2T]
    cmp     x2, #TOKH_BYTES
    b.lo    .Lti_bad
    cmp     x2, x11
    b.hs    .Lti_bad
    add     x3, x2, #1024                       // end of byte_to_tok
    ldr     x4, [x10, #TOKH_OFF_OFFSETS]
    cmp     x4, x3
    b.lo    .Lti_bad
    tst     x4, #3
    b.ne    .Lti_bad
    add     x5, x12, #1
    add     x5, x4, x5, lsl #2                  // end of tok_offsets
    cmp     x5, x11                             // tok_offsets must be readable
    b.hi    .Lti_bad
    ldr     x6, [x10, #TOKH_OFF_BYTES]
    cmp     x6, x5
    b.lo    .Lti_bad
    cmp     x6, x11
    b.hi    .Lti_bad
    add     x7, x10, x4
    ldr     w8, [x7, x12, lsl #2]               // tok_offsets[vocab] = bytes in the pool
    add     x8, x6, x8                          // end of tok_bytes
    ldr     x13, [x10, #TOKH_OFF_HT]
    cmp     x13, x8
    b.lo    .Lti_bad
    tst     x13, #15
    b.ne    .Lti_bad
    ldr     w14, [x9, #HDR_HT_MASK]
    add     x14, x14, #1                        // slots
    sub     x15, x14, #1
    tst     x14, x15
    b.ne    .Lti_bad                            // not a power of two
    cmp     x14, #2
    b.lo    .Lti_bad
    add     x15, x13, x14, lsl #4               // end of the table
    cmp     x15, x11
    b.hi    .Lti_bad

    LA      x0, g_vocab
    str     x12, [x0]
    add     x2, x10, x2
    LA      x0, g_tok_b2t
    str     x2, [x0]
    LA      x0, g_tok_offs
    str     x7, [x0]
    add     x6, x10, x6
    LA      x0, g_tok_bytes
    str     x6, [x0]
    add     x13, x10, x13
    LA      x0, g_tok_ht
    str     x13, [x0]
    sub     x15, x14, #1
    LA      x0, g_tok_htmask
    str     x15, [x0]
    clz     x14, x14
    add     x14, x14, #1                        // shift = 64 - log2(slots)
    LA      x0, g_tok_htshift
    str     x14, [x0]
    mov     x0, #MERR_OK
    ret
.Lti_bad:
    mov     x0, #MERR_TOKENIZER
    ret
    .size   tok_init, . - tok_init

// ---------------------------------------------------------------------------
// tok_piece(x0 = token id) -> x0 = pointer to its bytes, x1 = length
// (length 0 for an id >= vocab or a token with no bytes). Leaf.
// ---------------------------------------------------------------------------
    .global tok_piece
    .type   tok_piece, %function
tok_piece:
    LA      x2, g_vocab
    ldr     x2, [x2]
    mov     x1, #0
    cmp     x0, x2
    b.hs    1f
    LA      x2, g_tok_offs
    ldr     x2, [x2]
    add     x2, x2, x0, lsl #2
    ldp     w3, w4, [x2]                        // start, end
    subs    x1, x4, x3
    csel    x1, x1, xzr, hi                     // end <= start: empty
    LA      x2, g_tok_bytes
    ldr     x2, [x2]
    add     x0, x2, x3
1:  ret
    .size   tok_piece, . - tok_piece

// ---------------------------------------------------------------------------
// tok_find(x0 = bytes, x1 = len >= 1) -> x0 = the lowest token id whose bytes
// are exactly these, or -1. A linear scan of the vocabulary (used once per
// prompt, for the chat template's special tokens). Leaf.
// ---------------------------------------------------------------------------
    .global tok_find
    .type   tok_find, %function
tok_find:
    LA      x2, g_vocab
    ldr     x2, [x2]
    LA      x3, g_tok_offs
    ldr     x3, [x3]
    LA      x4, g_tok_bytes
    ldr     x4, [x4]
    mov     x5, #0                              // id
1:  cmp     x5, x2
    b.hs    4f
    add     x6, x3, x5, lsl #2
    ldp     w6, w7, [x6]                        // start, end
    sub     x7, x7, x6
    cmp     x7, x1
    b.ne    3f
    add     x6, x4, x6
    mov     x8, #0
2:  ldrb    w9, [x6, x8]
    ldrb    w10, [x0, x8]
    cmp     w9, w10
    b.ne    3f
    add     x8, x8, #1
    cmp     x8, x1
    b.lo    2b
    mov     x0, x5
    ret
3:  add     x5, x5, #1
    b       1b
4:  mov     x0, #-1
    ret
    .size   tok_find, . - tok_find

// ---------------------------------------------------------------------------
// bpe_piece(x0 = text, x1 = len, x2 = out u32*, x3 = room) -> x0 = tokens,
// or -1 when they do not fit in room or the piece is longer than
// TOK_WORK_SLOTS bytes. Merges in tok_work, then copies. Leaf.
//   x9 work, x10 n, x11 table, x12 mask, x13 shift, x14 Fibonacci multiplier
// ---------------------------------------------------------------------------
    .type   bpe_piece, %function
bpe_piece:
    cbz     x1, .Lbp_zero
    mov     x4, #TOK_WORK_SLOTS
    cmp     x1, x4
    b.hi    .Lbp_long
    stp     x2, x3, [sp, #-16]!                 // out, room: x0..x8 are scratch below
    LA      x9, tok_work
    mov     x10, x1
    LA      x4, g_tok_b2t
    ldr     x4, [x4]
    mov     x5, #0
1:  ldrb    w6, [x0, x5]                        // one token per byte
    ldr     w6, [x4, x6, lsl #2]
    str     w6, [x9, x5, lsl #2]
    add     x5, x5, #1
    cmp     x5, x10
    b.lo    1b

    LA      x11, g_tok_ht
    ldr     x11, [x11]
    LA      x12, g_tok_htmask
    ldr     x12, [x12]
    LA      x13, g_tok_htshift
    ldr     x13, [x13]
    movz    x14, #0x7C15
    movk    x14, #0x7F4A, lsl #16
    movk    x14, #0x79B9, lsl #32
    movk    x14, #0x9E37, lsl #48

.Lbp_round:                                     // one merge per round
    cmp     x10, #2
    b.lo    .Lbp_done
    mov     w15, #-1                            // best rank
    mov     x16, #-1                            // best index
    mov     w17, #0                             // best merged id
    mov     x5, #0                              // i
    sub     x6, x10, #1
.Lbp_scan:
    cmp     x5, x6
    b.hs    .Lbp_apply
    add     x7, x9, x5, lsl #2
    ldp     w0, w1, [x7]
    orr     x0, x1, x0, lsl #32                 // key
    mul     x7, x0, x14
    lsr     x7, x7, x13                         // slot
    add     x8, x12, #1                         // probe limit: every slot once
.Lbp_probe:
    add     x4, x11, x7, lsl #4
    ldr     w1, [x4, #HT_RANK]
    cmn     w1, #1
    b.eq    .Lbp_next                           // empty slot: not a merge
    ldr     x2, [x4, #HT_KEY]
    cmp     x2, x0
    b.eq    .Lbp_found
    add     x7, x7, #1
    and     x7, x7, x12
    subs    x8, x8, #1
    b.ne    .Lbp_probe
    b       .Lbp_next
.Lbp_found:
    cmp     w1, w15
    b.hs    .Lbp_next
    mov     w15, w1
    mov     x16, x5
    ldr     w17, [x4, #HT_MERGED]
.Lbp_next:
    add     x5, x5, #1
    b       .Lbp_scan
.Lbp_apply:
    tbnz    x16, #63, .Lbp_done                 // no mergeable pair
    str     w17, [x9, x16, lsl #2]
    add     x5, x16, #1                         // shift the tail left by one
    sub     x6, x10, #1
2:  cmp     x5, x6
    b.hs    3f
    add     x7, x9, x5, lsl #2
    ldr     w0, [x7, #4]
    str     w0, [x7]
    add     x5, x5, #1
    b       2b
3:  sub     x10, x10, #1
    b       .Lbp_round

.Lbp_done:
    ldp     x2, x3, [sp], #16
    cmp     x10, x3
    b.hi    .Lbp_long
    mov     x0, x10
    mov     x5, #0
4:  ldr     w6, [x9, x5, lsl #2]
    str     w6, [x2, x5, lsl #2]
    add     x5, x5, #1
    cmp     x5, x10
    b.lo    4b
    ret
.Lbp_zero:
    mov     x0, #0
    ret
.Lbp_long:
    mov     x0, #-1
    ret
    .size   bpe_piece, . - bpe_piece

// ---------------------------------------------------------------------------
// tok_encode(x0 = text, x1 = len, x2 = out u32*, x3 = max tokens)
//   -> x0 = number of tokens, or -1 when they do not fit (all or nothing).
// ---------------------------------------------------------------------------
    .global tok_encode
    .type   tok_encode, %function
tok_encode:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0                             // text
    mov     x20, x1                             // bytes left
    mov     x21, x2                             // out
    mov     x22, x3                             // max
    mov     x23, #0                             // tokens so far
1:  cbz     x20, 2f
    mov     x0, x19
    mov     x1, x20
    bl      pretok_next
    mov     x24, x0                             // piece bytes
    mov     x0, x19
    mov     x1, x24
    add     x2, x21, x23, lsl #2
    sub     x3, x22, x23
    bl      bpe_piece
    tbnz    x0, #63, 3f
    add     x23, x23, x0
    add     x19, x19, x24
    sub     x20, x20, x24
    b       1b
2:  mov     x0, x23
    b       4f
3:  mov     x0, #-1
4:  ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
    .size   tok_encode, . - tok_encode
