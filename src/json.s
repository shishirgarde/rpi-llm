// json.s - the small JSON reader and writer the HTTP server needs.
//
// Reader: cursor functions over [p, end); each returns the cursor after what
// it read, or 0 on a syntax error. Strict JSON (RFC 8259): no comments, no
// trailing commas, no raw control characters in strings. Nesting is limited
// to JSON_MAX_DEPTH so a hostile body cannot exhaust the stack.
//
// Writer: json_escape turns bytes into the inside of a JSON string, as valid
// UTF-8: malformed sequences become U+FFFD, and an incomplete sequence at the
// end can be held back (for streaming, where a token may end mid-character).
//
// AAPCS64. All functions are leaves except json_skip and json_string.

    .include "sys.inc"

    .equ JSON_MAX_DEPTH, 64

    .text

// json_ws(x0 = p, x1 = end) -> x0 = first non-whitespace (or end). Leaf.
    .global json_ws
    .type   json_ws, %function
json_ws:
1:  cmp     x0, x1
    b.hs    2f
    ldrb    w2, [x0]
    cmp     w2, #' '
    b.eq    3f
    cmp     w2, #'\t'
    b.eq    3f
    cmp     w2, #'\n'
    b.eq    3f
    cmp     w2, #'\r'
    b.ne    2f
3:  add     x0, x0, #1
    b       1b
2:  ret
    .size   json_ws, . - json_ws

// hex4: 4 hex digits at [x0, x1) -> w6 = value, x0 advanced; b.ne on error.
// Clobbers w7. Leaf (called by json_string).
hex4:
    add     x7, x0, #4
    cmp     x7, x1
    b.hi    9f
    mov     w6, #0
    mov     x9, #4
1:  ldrb    w7, [x0], #1
    sub     w8, w7, #'0'
    cmp     w8, #10
    b.lo    2f
    orr     w7, w7, #0x20                       // lower case
    sub     w8, w7, #'a'
    cmp     w8, #6
    b.hs    9f
    add     w8, w8, #10
2:  orr     w6, w8, w6, lsl #4
    subs    x9, x9, #1
    b.ne    1b
    cmp     w6, w6                              // Z = 1: ok
    ret
9:  cmp     x0, #0                              // x0 != 0: Z = 0, error
    ret

// put one decoded byte w4 (x2 = out or 0, x3 = cap, x5 = length so far)
.macro PUTB
    cbz     x2, 77f
    cmp     x5, x3
    b.hs    77f
    strb    w4, [x2, x5]
77: add     x5, x5, #1
.endm

// ---------------------------------------------------------------------------
// json_string(x0 = p at '"', x1 = end, x2 = out or 0, x3 = out capacity)
//   -> x0 = after the closing quote, or 0; x1 = decoded length in bytes
// Decodes escapes (\uXXXX with surrogate pairs to UTF-8; a lone surrogate
// becomes U+FFFD). Writes at most cap bytes; the length counts all of them.
// ---------------------------------------------------------------------------
    .global json_string
    .type   json_string, %function
json_string:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x5, #0
    cmp     x0, x1
    b.hs    .Ljs_err
    ldrb    w4, [x0], #1
    cmp     w4, #'"'
    b.ne    .Ljs_err
.Ljs_loop:
    cmp     x0, x1
    b.hs    .Ljs_err
    ldrb    w4, [x0], #1
    cmp     w4, #'"'
    b.eq    .Ljs_done
    cmp     w4, #'\\'
    b.eq    .Ljs_esc
    cmp     w4, #0x20
    b.lo    .Ljs_err
    PUTB
    b       .Ljs_loop
.Ljs_esc:
    cmp     x0, x1
    b.hs    .Ljs_err
    ldrb    w4, [x0], #1
    cmp     w4, #'"'
    b.eq    1f
    cmp     w4, #'\\'
    b.eq    1f
    cmp     w4, #'/'
    b.eq    1f
    mov     w6, #8
    cmp     w4, #'b'
    b.eq    2f
    mov     w6, #12
    cmp     w4, #'f'
    b.eq    2f
    mov     w6, #10
    cmp     w4, #'n'
    b.eq    2f
    mov     w6, #13
    cmp     w4, #'r'
    b.eq    2f
    mov     w6, #9
    cmp     w4, #'t'
    b.eq    2f
    cmp     w4, #'u'
    b.ne    .Ljs_err
    bl      hex4
    b.ne    .Ljs_err
    and     w7, w6, #0xF800
    mov     w13, #0xD800
    cmp     w7, w13
    b.ne    .Ljs_cp                             // not a surrogate
    mov     w13, #0xDC00
    cmp     w6, w13
    b.hs    .Ljs_bad_sur                        // a low surrogate first
    // high surrogate: a \uDC00..DFFF must follow
    add     x7, x0, #2
    cmp     x7, x1
    b.hi    .Ljs_bad_sur
    ldrb    w7, [x0]
    cmp     w7, #'\\'
    b.ne    .Ljs_bad_sur
    ldrb    w7, [x0, #1]
    cmp     w7, #'u'
    b.ne    .Ljs_bad_sur
    mov     w10, w6                             // high
    add     x11, x0, #2
    mov     x12, x0
    mov     x0, x11
    bl      hex4
    b.ne    .Ljs_err
    and     w7, w6, #0xFC00
    mov     w13, #0xDC00
    cmp     w7, w13
    b.eq    3f
    mov     x0, x12                             // not a low surrogate: re-read it
    b       .Ljs_bad_sur
3:  and     w10, w10, #0x3FF                    // high - 0xD800
    and     w6, w6, #0x3FF                      // low - 0xDC00
    orr     w6, w6, w10, lsl #10
    add     w6, w6, #0x10000
    b       .Ljs_cp
.Ljs_bad_sur:
    mov     w6, #0xFFFD
.Ljs_cp:                                        // code point w6 -> UTF-8
    cmp     w6, #0x80
    b.hs    4f
    mov     w4, w6
    PUTB
    b       .Ljs_loop
4:  cmp     w6, #0x800
    b.hs    5f
    lsr     w4, w6, #6
    orr     w4, w4, #0xC0
    PUTB
    b       7f
5:  cmp     w6, #0x10000
    b.hs    6f
    lsr     w4, w6, #12
    orr     w4, w4, #0xE0
    PUTB
    b       8f
6:  lsr     w4, w6, #18
    orr     w4, w4, #0xF0
    PUTB
    lsr     w4, w6, #12
    and     w4, w4, #0x3F
    orr     w4, w4, #0x80
    PUTB
8:  lsr     w4, w6, #6
    and     w4, w4, #0x3F
    orr     w4, w4, #0x80
    PUTB
7:  and     w4, w6, #0x3F
    orr     w4, w4, #0x80
    PUTB
    b       .Ljs_loop
1:  PUTB                                        // \" \\ \/
    b       .Ljs_loop
2:  mov     w4, w6
    PUTB
    b       .Ljs_loop
.Ljs_done:
    mov     x1, x5
    ldp     x29, x30, [sp], #16
    ret
.Ljs_err:
    mov     x0, #0
    mov     x1, #0
    ldp     x29, x30, [sp], #16
    ret
    .size   json_string, . - json_string

// ---------------------------------------------------------------------------
// json_number(x0 = p, x1 = end) -> x0 = after the number, or 0; d0 = value
// Decimal to double by digit accumulation and powers of ten: within a few
// ulp, which is plenty for request parameters. Leaf.
// ---------------------------------------------------------------------------
    .global json_number
    .type   json_number, %function
json_number:
    movi    d0, #0
    mov     x2, #0                              // negative
    mov     x3, #0                              // decimal exponent
    fmov    d1, #10.0
    cmp     x0, x1
    b.hs    .Ljn_err
    ldrb    w4, [x0]
    cmp     w4, #'-'
    b.ne    1f
    mov     x2, #1
    add     x0, x0, #1
1:  // integer part: 0 | [1-9][0-9]*
    cmp     x0, x1
    b.hs    .Ljn_err
    ldrb    w4, [x0]
    sub     w4, w4, #'0'
    cmp     w4, #9
    b.hi    .Ljn_err
    add     x0, x0, #1
    scvtf   d0, w4
    cbz     w4, 3f                              // a leading 0 stands alone
2:  cmp     x0, x1
    b.hs    3f
    ldrb    w4, [x0]
    sub     w4, w4, #'0'
    cmp     w4, #9
    b.hi    3f
    add     x0, x0, #1
    scvtf   d2, w4
    fmadd   d0, d0, d1, d2
    b       2b
3:  // fraction
    cmp     x0, x1
    b.hs    .Ljn_scale
    ldrb    w4, [x0]
    cmp     w4, #'.'
    b.ne    5f
    add     x0, x0, #1
    mov     x5, #0                              // digits
4:  cmp     x0, x1
    b.hs    41f
    ldrb    w4, [x0]
    sub     w4, w4, #'0'
    cmp     w4, #9
    b.hi    41f
    add     x0, x0, #1
    scvtf   d2, w4
    fmadd   d0, d0, d1, d2
    sub     x3, x3, #1
    add     x5, x5, #1
    b       4b
41: cbz     x5, .Ljn_err
5:  // exponent
    cmp     x0, x1
    b.hs    .Ljn_scale
    ldrb    w4, [x0]
    orr     w4, w4, #0x20
    cmp     w4, #'e'
    b.ne    .Ljn_scale
    add     x0, x0, #1
    mov     x6, #0                              // exponent sign
    cmp     x0, x1
    b.hs    .Ljn_err
    ldrb    w4, [x0]
    cmp     w4, #'+'
    b.eq    6f
    cmp     w4, #'-'
    b.ne    7f
    mov     x6, #1
6:  add     x0, x0, #1
7:  mov     x5, #0                              // digits
    mov     x7, #0                              // value, capped
8:  cmp     x0, x1
    b.hs    9f
    ldrb    w4, [x0]
    sub     w4, w4, #'0'
    cmp     w4, #9
    b.hi    9f
    add     x0, x0, #1
    add     x5, x5, #1
    mov     x8, #10
    madd    x7, x7, x8, x4
    mov     x8, #1000
    cmp     x7, x8
    csel    x7, x7, x8, lo
    b       8b
9:  cbz     x5, .Ljn_err
    cmp     x6, #0
    cneg    x7, x7, ne
    add     x3, x3, x7
.Ljn_scale:
    cmp     x3, #0
    b.eq    11f
    b.lt    10f
12: fmul    d0, d0, d1
    subs    x3, x3, #1
    b.ne    12b
    b       11f
10: fdiv    d0, d0, d1
    adds    x3, x3, #1
    b.ne    10b
11: cbz     x2, 13f
    fneg    d0, d0
13: ret
.Ljn_err:
    mov     x0, #0
    ret
    .size   json_number, . - json_number

// ---------------------------------------------------------------------------
// json_lit(x0 = p, x1 = end) -> x0 = after true / false / null, or 0;
//   x1 = 1 (true), 0 (false), 2 (null). Leaf.
// ---------------------------------------------------------------------------
    .global json_lit
    .type   json_lit, %function
json_lit:
    sub     x2, x1, x0
    cmp     x2, #4
    b.lo    9f
    ldr     w3, [x0]                            // unaligned is fine on AArch64 Linux
    movz    w4, #0x7274                         // "true"
    movk    w4, #0x6575, lsl #16
    cmp     w3, w4
    b.ne    1f
    add     x0, x0, #4
    mov     x1, #1
    ret
1:  movz    w4, #0x756E                         // "null"
    movk    w4, #0x6C6C, lsl #16
    cmp     w3, w4
    b.ne    2f
    add     x0, x0, #4
    mov     x1, #2
    ret
2:  movz    w4, #0x6166                         // "fals" + "e"
    movk    w4, #0x736C, lsl #16
    cmp     w3, w4
    b.ne    9f
    cmp     x2, #5
    b.lo    9f
    ldrb    w3, [x0, #4]
    cmp     w3, #'e'
    b.ne    9f
    add     x0, x0, #5
    mov     x1, #0
    ret
9:  mov     x0, #0
    ret
    .size   json_lit, . - json_lit

// ---------------------------------------------------------------------------
// json_skip(x0 = p, x1 = end, x2 = depth) -> x0 = after one value (leading
// whitespace allowed), or 0. Recursive, at most JSON_MAX_DEPTH levels.
// ---------------------------------------------------------------------------
    .global json_skip
    .type   json_skip, %function
json_skip:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x20, x1
    add     x21, x2, #1                         // depth inside a container
    cmp     x21, #JSON_MAX_DEPTH
    b.hi    .Lsk_err
    bl      json_ws
    cmp     x0, x20
    b.hs    .Lsk_err
    ldrb    w3, [x0]
    cmp     w3, #'"'
    b.ne    1f
    mov     x1, x20
    mov     x2, #0
    mov     x3, #0
    bl      json_string
    b       .Lsk_ret
1:  cmp     w3, #'{'
    b.eq    .Lsk_obj
    cmp     w3, #'['
    b.eq    .Lsk_arr
    cmp     w3, #'-'
    b.eq    2f
    sub     w4, w3, #'0'
    cmp     w4, #9
    b.hi    3f
2:  mov     x1, x20
    bl      json_number
    b       .Lsk_ret
3:  mov     x1, x20
    bl      json_lit
    b       .Lsk_ret
.Lsk_obj:
    add     x0, x0, #1
    mov     x1, x20
    bl      json_ws
    cmp     x0, x20
    b.hs    .Lsk_err
    ldrb    w3, [x0]
    cmp     w3, #'}'
    b.eq    .Lsk_close
4:  mov     x1, x20
    bl      json_ws
    mov     x1, x20
    mov     x2, #0
    mov     x3, #0
    bl      json_string                         // key
    cbz     x0, .Lsk_ret
    mov     x1, x20
    bl      json_ws
    cmp     x0, x20
    b.hs    .Lsk_err
    ldrb    w3, [x0]
    cmp     w3, #':'
    b.ne    .Lsk_err
    add     x0, x0, #1
    mov     x1, x20
    mov     x2, x21
    bl      json_skip
    cbz     x0, .Lsk_ret
    mov     x1, x20
    bl      json_ws
    cmp     x0, x20
    b.hs    .Lsk_err
    ldrb    w3, [x0]
    cmp     w3, #'}'
    b.eq    .Lsk_close
    cmp     w3, #','
    b.ne    .Lsk_err
    add     x0, x0, #1
    b       4b
.Lsk_arr:
    add     x0, x0, #1
    mov     x1, x20
    bl      json_ws
    cmp     x0, x20
    b.hs    .Lsk_err
    ldrb    w3, [x0]
    cmp     w3, #']'
    b.eq    .Lsk_close
5:  mov     x1, x20
    mov     x2, x21
    bl      json_skip
    cbz     x0, .Lsk_ret
    mov     x1, x20
    bl      json_ws
    cmp     x0, x20
    b.hs    .Lsk_err
    ldrb    w3, [x0]
    cmp     w3, #']'
    b.eq    .Lsk_close
    cmp     w3, #','
    b.ne    .Lsk_err
    add     x0, x0, #1
    b       5b
.Lsk_close:
    add     x0, x0, #1
    b       .Lsk_ret
.Lsk_err:
    mov     x0, #0
.Lsk_ret:
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
    .size   json_skip, . - json_skip

// ---------------------------------------------------------------------------
// json_escape(x0 = src, x1 = len, x2 = dst, x3 = final)
//   -> x0 = bytes of src consumed, x1 = bytes written to dst
// Writes src as the inside of a JSON string: " \ and control characters
// escaped, valid UTF-8 copied, each malformed byte as U+FFFD. When final is 0
// an incomplete (but so far valid) sequence at the end is left unconsumed;
// when 1 it becomes U+FFFD. dst needs 6 * len bytes. Leaf.
// ---------------------------------------------------------------------------
    .global json_escape
    .type   json_escape, %function
json_escape:
    mov     x4, #0                              // i
    mov     x5, #0                              // written
.Lje_loop:
    cmp     x4, x1
    b.hs    .Lje_done
    ldrb    w6, [x0, x4]
    cmp     w6, #0x80
    b.hs    .Lje_multi
    add     x4, x4, #1
    cmp     w6, #'"'
    b.eq    1f
    cmp     w6, #'\\'
    b.eq    1f
    cmp     w6, #0x20
    b.lo    2f
    strb    w6, [x2, x5]                        // plain ASCII
    add     x5, x5, #1
    b       .Lje_loop
1:  mov     w7, #'\\'                           // \" or \\
    strb    w7, [x2, x5]
    add     x5, x5, #1
    strb    w6, [x2, x5]
    add     x5, x5, #1
    b       .Lje_loop
2:  mov     w7, #'\\'                           // control character
    strb    w7, [x2, x5]
    add     x5, x5, #1
    mov     w7, #'n'
    cmp     w6, #'\n'
    b.eq    3f
    mov     w7, #'r'
    cmp     w6, #'\r'
    b.eq    3f
    mov     w7, #'t'
    cmp     w6, #'\t'
    b.eq    3f
    mov     w7, #'u'                            // \u00XX
    strb    w7, [x2, x5]
    add     x5, x5, #1
    mov     w7, #'0'
    strb    w7, [x2, x5]
    add     x5, x5, #1
    strb    w7, [x2, x5]
    add     x5, x5, #1
    lsr     w7, w6, #4
    add     w7, w7, #'0'
    strb    w7, [x2, x5]
    add     x5, x5, #1
    and     w7, w6, #15
    cmp     w7, #10
    add     w8, w7, #'0'
    add     w9, w7, #('a' - 10)
    csel    w7, w8, w9, lo
3:  strb    w7, [x2, x5]
    add     x5, x5, #1
    b       .Lje_loop

.Lje_multi:
    // sequence length x7 and the allowed range [w8, w9] of its second byte
    mov     w8, #0x80
    mov     w9, #0xBF
    cmp     w6, #0xC2
    b.lo    .Lje_bad
    mov     x7, #2
    cmp     w6, #0xDF
    b.ls    5f
    mov     x7, #3
    cmp     w6, #0xEF
    b.hi    4f
    cmp     w6, #0xE0
    b.ne    41f
    mov     w8, #0xA0                           // no overlong 3-byte forms
41: cmp     w6, #0xED
    b.ne    5f
    mov     w9, #0x9F                           // no UTF-16 surrogates
    b       5f
4:  mov     x7, #4
    cmp     w6, #0xF4
    b.hi    .Lje_bad
    cmp     w6, #0xF0
    b.ne    42f
    mov     w8, #0x90                           // no overlong 4-byte forms
42: cmp     w6, #0xF4
    b.ne    5f
    mov     w9, #0x8F                           // nothing above U+10FFFF
5:  // check the continuation bytes that are there
    mov     x10, #1
6:  cmp     x10, x7
    b.hs    8f                                  // complete and valid
    add     x11, x4, x10
    cmp     x11, x1
    b.hs    7f                                  // runs past the end
    ldrb    w12, [x0, x11]
    cmp     x10, #1
    b.ne    61f
    cmp     w12, w8
    b.lo    .Lje_bad
    cmp     w12, w9
    b.hi    .Lje_bad
    b       62f
61: and     w13, w12, #0xC0
    cmp     w13, #0x80
    b.ne    .Lje_bad
62: add     x10, x10, #1
    b       6b
7:  cbz     x3, .Lje_done                       // hold it back for later
    b       .Lje_bad
8:  ldrb    w12, [x0, x4]                       // copy the sequence
    strb    w12, [x2, x5]
    add     x4, x4, #1
    add     x5, x5, #1
    subs    x7, x7, #1
    b.ne    8b
    b       .Lje_loop
.Lje_bad:
    mov     w12, #0xEF                          // U+FFFD
    strb    w12, [x2, x5]
    mov     w12, #0xBF
    add     x5, x5, #1
    strb    w12, [x2, x5]
    mov     w12, #0xBD
    add     x5, x5, #1
    strb    w12, [x2, x5]
    add     x5, x5, #1
    add     x4, x4, #1
    b       .Lje_loop
.Lje_done:
    mov     x0, x4
    mov     x1, x5
    ret
    .size   json_escape, . - json_escape
