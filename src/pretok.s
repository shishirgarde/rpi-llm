// pretok.s - the pre-tokenizer of the Qwen tokenizers.
//
// Ported from upstream llm.asm shared/pretok.asm (MIT). Before byte-level BPE
// the reference tokenizer cuts text into pieces with this regular expression
// (tokenizer.json "pre_tokenizer"), and merges never cross a piece:
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
//   | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// Without it, digits, code and indentation get token ids the model never saw
// in training (Qwen splits every digit, for example).
//
//   pretok_next(x0 = text, x1 = length > 0) -> x0 = bytes of the first piece
//
// matches that expression at the start of the text: the alternatives in order,
// each as far as a backtracking matcher takes it. Every position matches some
// alternative, so the pieces tile the text. Character classes come from the
// reference's own tables (include/unicode.inc). Text is UTF-8; a byte that
// starts no valid sequence is a character of its own, in no class.
// Not done (as upstream): NFC normalization, special tokens inside the text.

    .include "sys.inc"

    .equ C_OTHER,   0
    .equ C_LETTER,  1
    .equ C_NUMBER,  2
    .equ C_SPACE,   3       // whitespace other than CR, LF
    .equ C_NL,      4       // CR, LF

    .text

// IN_TABLE tab, tab_end, found: branch to \found if code point w2 lies in a
// {first, last} range of the table. Binary search. Clobbers x3..x9.
.macro IN_TABLE tab, tab_end, found
    LA      x3, \tab
    LA      x4, \tab_end
    sub     x4, x4, x3
    lsr     x4, x4, #3                          // ranges [lo, hi)
    mov     x5, #0
1:  cmp     x5, x4
    b.hs    3f
    add     x6, x5, x4
    lsr     x6, x6, #1
    add     x7, x3, x6, lsl #3
    ldp     w8, w9, [x7]
    cmp     w2, w8
    b.lo    2f
    cmp     w2, w9
    b.ls    \found
    add     x5, x6, #1
    b       1b
2:  mov     x4, x6
    b       1b
3:
.endm

// pt_class(x0 = p, x1 = end; p < end) -> x0 = class of the character at p,
// x1 = its length in bytes. Leaf; clobbers x2..x9.
    .type   pt_class, %function
pt_class:
    ldrb    w2, [x0]
    sub     x6, x1, x0                          // bytes available
    mov     x1, #1
    cmp     w2, #0x80
    b.lo    .Lpc_ascii
    and     w3, w2, #0xE0
    cmp     w3, #0xC0
    b.ne    .Lpc_three
    cmp     x6, #2
    b.lo    .Lpc_other
    ldrb    w4, [x0, #1]
    and     w3, w4, #0xC0
    cmp     w3, #0x80
    b.ne    .Lpc_other
    and     w2, w2, #0x1F
    and     w4, w4, #0x3F
    orr     w2, w4, w2, lsl #6
    cmp     w2, #0x80                           // overlong
    b.lo    .Lpc_other
    mov     x1, #2
    b       .Lpc_tables
.Lpc_three:
    and     w3, w2, #0xF0
    cmp     w3, #0xE0
    b.ne    .Lpc_four
    cmp     x6, #3
    b.lo    .Lpc_other
    ldrb    w4, [x0, #1]
    ldrb    w5, [x0, #2]
    and     w3, w4, #0xC0
    cmp     w3, #0x80
    b.ne    .Lpc_other
    and     w3, w5, #0xC0
    cmp     w3, #0x80
    b.ne    .Lpc_other
    and     w2, w2, #0x0F
    and     w4, w4, #0x3F
    and     w5, w5, #0x3F
    orr     w2, w4, w2, lsl #6
    orr     w2, w5, w2, lsl #6
    cmp     w2, #0x800
    b.lo    .Lpc_other
    mov     x1, #3
    b       .Lpc_tables
.Lpc_four:
    and     w3, w2, #0xF8
    cmp     w3, #0xF0
    b.ne    .Lpc_other
    cmp     x6, #4
    b.lo    .Lpc_other
    ldrb    w4, [x0, #1]
    ldrb    w5, [x0, #2]
    ldrb    w6, [x0, #3]
    and     w3, w4, #0xC0
    cmp     w3, #0x80
    b.ne    .Lpc_other
    and     w3, w5, #0xC0
    cmp     w3, #0x80
    b.ne    .Lpc_other
    and     w3, w6, #0xC0
    cmp     w3, #0x80
    b.ne    .Lpc_other
    and     w2, w2, #0x07
    and     w4, w4, #0x3F
    and     w5, w5, #0x3F
    and     w6, w6, #0x3F
    orr     w2, w4, w2, lsl #6
    orr     w2, w5, w2, lsl #6
    orr     w2, w6, w2, lsl #6
    cmp     w2, #0x10, lsl #12                  // 0x10000: overlong below
    b.lo    .Lpc_other
    mov     x1, #4
    b       .Lpc_tables
.Lpc_ascii:
    cmp     w2, #10
    b.eq    .Lpc_nl
    cmp     w2, #13
    b.eq    .Lpc_nl
    sub     w3, w2, #9                          // \t \v \f (and \n \r, gone above)
    cmp     w3, #4
    b.ls    .Lpc_space
    cmp     w2, #' '
    b.eq    .Lpc_space
    orr     w3, w2, #0x20
    sub     w3, w3, #'a'
    cmp     w3, #25
    b.ls    .Lpc_letter
    sub     w3, w2, #'0'
    cmp     w3, #9
    b.ls    .Lpc_number
.Lpc_other:
    mov     x0, #C_OTHER
    ret
.Lpc_nl:
    mov     x0, #C_NL
    ret
.Lpc_space:
    mov     x0, #C_SPACE
    ret
.Lpc_letter:
    mov     x0, #C_LETTER
    ret
.Lpc_number:
    mov     x0, #C_NUMBER
    ret
.Lpc_tables:                                    // w2 = code point >= 0x80
    IN_TABLE uc_letter, uc_letter_end, .Lpc_letter
    IN_TABLE uc_number, uc_number_end, .Lpc_number
    IN_TABLE uc_space, uc_space_end, .Lpc_space
    b       .Lpc_other
    .size   pt_class, . - pt_class

// CLASS_AT reg: x0 = class, x1 = bytes of the character at \reg (< x20 = end)
.macro CLASS_AT reg
    mov     x0, \reg
    mov     x1, x20
    bl      pt_class
.endm

// ---------------------------------------------------------------------------
// pretok_next(x0 = text, x1 = length > 0) -> x0 = bytes of the first piece
// x19 text, x20 end, x21 class of the first character, x22 its bytes,
// x23 cursor, x24 scratch position.
// ---------------------------------------------------------------------------
    .global pretok_next
    .type   pretok_next, %function
pretok_next:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    add     x20, x0, x1

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    ldrb    w2, [x19]
    cmp     w2, #0x27
    b.ne    .Lp_word
    cmp     x1, #2
    b.lo    .Lp_word
    ldrb    w3, [x19, #1]
    orr     w3, w3, #0x20
    mov     x0, #2
    cmp     w3, #'s'
    b.eq    .Lp_ret
    cmp     w3, #'t'
    b.eq    .Lp_ret
    cmp     x1, #3
    b.lo    .Lp_c_m
    ldrb    w4, [x19, #2]
    orr     w4, w4, #0x20
    mov     x0, #3
    cmp     w3, #'r'
    b.ne    .Lp_c_v
    cmp     w4, #'e'
    b.eq    .Lp_ret
.Lp_c_v:
    cmp     w3, #'v'
    b.ne    .Lp_c_m
    cmp     w4, #'e'
    b.eq    .Lp_ret
.Lp_c_m:
    mov     x0, #2
    cmp     w3, #'m'
    b.eq    .Lp_ret
    cmp     x1, #3
    b.lo    .Lp_c_d
    mov     x0, #3
    cmp     w3, #'l'
    b.ne    .Lp_c_d
    cmp     w4, #'l'
    b.eq    .Lp_ret
.Lp_c_d:
    mov     x0, #2
    cmp     w3, #'d'
    b.eq    .Lp_ret

.Lp_word:
    CLASS_AT x19
    mov     x21, x0
    mov     x22, x1
    // [^\r\n\p{L}\p{N}]?\p{L}+
    mov     x23, x19
    cmp     x21, #C_LETTER
    b.eq    .Lp_letters
    cmp     x21, #C_OTHER
    b.eq    .Lp_lead
    cmp     x21, #C_SPACE
    b.ne    .Lp_number
.Lp_lead:
    add     x23, x19, x22                       // one leading non-letter, non-number, non-CR/LF
    cmp     x23, x20
    b.hs    .Lp_number
    CLASS_AT x23
    cmp     x0, #C_LETTER
    b.ne    .Lp_number
.Lp_letters:
    cmp     x23, x20
    b.hs    .Lp_letters_done
    CLASS_AT x23
    cmp     x0, #C_LETTER
    b.ne    .Lp_letters_done
    add     x23, x23, x1
    b       .Lp_letters
.Lp_letters_done:
    sub     x0, x23, x19
    b       .Lp_ret

.Lp_number:                                     // \p{N}
    mov     x0, x22
    cmp     x21, #C_NUMBER
    b.eq    .Lp_ret

    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    mov     x23, x19
    ldrb    w2, [x19]
    cmp     w2, #' '
    b.ne    .Lp_punct
    add     x23, x23, #1
.Lp_punct:
    mov     x24, x23                            // start of the run
.Lp_punct_lp:
    cmp     x23, x20
    b.hs    .Lp_punct_end
    CLASS_AT x23
    cbnz    x0, .Lp_punct_end
    add     x23, x23, x1
    b       .Lp_punct_lp
.Lp_punct_end:
    cmp     x23, x24
    b.eq    .Lp_space                           // no such character: not this alternative
.Lp_punct_nl:
    cmp     x23, x20
    b.hs    .Lp_punct_done
    ldrb    w2, [x23]
    cmp     w2, #10
    b.eq    1f
    cmp     w2, #13
    b.ne    .Lp_punct_done
1:  add     x23, x23, #1
    b       .Lp_punct_nl
.Lp_punct_done:
    sub     x0, x23, x19
    b       .Lp_ret

.Lp_space:
    // The first character is whitespace. Over the whole run of it:
    //   \s*[\r\n]+   up to the last CR / LF of the run, if it has one
    //   \s+(?!\S)    else all of it at the end of the text, or all but
    //                its last character when two or more
    //   \s+          else the one character
    mov     x23, x19
    mov     x24, #0                             // end of the last CR / LF
    mov     x21, #0                             // start of the last character
.Lp_space_lp:
    cmp     x23, x20
    b.hs    .Lp_space_end
    CLASS_AT x23
    cmp     x0, #C_SPACE
    b.lo    .Lp_space_end
    mov     x21, x23
    add     x23, x23, x1
    cmp     x0, #C_NL
    b.ne    .Lp_space_lp
    mov     x24, x23
    b       .Lp_space_lp
.Lp_space_end:
    sub     x0, x24, x19
    cbnz    x24, .Lp_ret
    sub     x0, x23, x19
    cmp     x23, x20
    b.hs    .Lp_ret
    cmp     x21, x19
    b.eq    .Lp_ret
    sub     x0, x21, x19

.Lp_ret:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
    .size   pretok_next, . - pretok_next

    .section .rodata
    .include "unicode.inc"
