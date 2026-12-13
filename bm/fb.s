// fb.s - the screen: a framebuffer from the GPU firmware (mailbox property
// channel), the 8x8 font in cells of 8x10 pixels times a scale (the largest
// with at least 640x400 pixels per scale: 1 at 640x480 or 1024x768, 2 at
// 1280x800 or 1920x1080), drawing primitives for ui.s, and the console.
//
// The console is a terminal in a rectangle of cells, the pane (the whole
// screen until ui.s draws its layout). Everything the UART sends is drawn
// there too (uart_putc ends in fbcon_putc), so it shows the same session as
// the serial port: printable ASCII; a UTF-8 character as '?' (the font is
// ASCII); CR, LF, BS; and ANSI colors (ESC [ n ; ... m, mapped to the
// palette, so a serial terminal shows the same colors). Lines wrap at word
// boundaries: when a word reaches the right edge it moves down whole (unless
// it fills the line). Backspace from column 0 goes back to the end of what
// the previous line holds, so line editing works across a wrapped line.
// While booting the console fills the whole screen and also keeps its
// output in bootlog; ui_start then clears the screen for the chat layout and
// replays that log in the chat box only if no model came up (fb_replay).
//
// The framebuffer lives in GPU memory at the top of RAM; mmu_uncache maps it
// normal non-cacheable, so the display sees every write without cache cleans.

    .include "bm.inc"
    .include "fb.inc"

    .equ MBOX_BASE,     0x3F00B880
    .equ MBOX_READ,     0x00
    .equ MBOX_STATUS,   0x18
    .equ MBOX_WRITE,    0x20
    .equ MBOX_CH_PROP,  8


    .text
// ---------------------------------------------------------------------------
// mbox_call(x0 = message, 64-byte aligned, size a multiple of 64)
//   -> x0 = 1 if the firmware answered "success", 0 otherwise. Leaf.
// The message is in cacheable RAM: clean it out before the GPU reads it,
// invalidate after it writes. The GPU gets its uncached bus alias (0xC...).
// ---------------------------------------------------------------------------
    .global mbox_call
mbox_call:
    ldr     w1, [x0]
    add     x1, x0, x1
    mov     x2, x0
1:  dc      civac, x2
    add     x2, x2, #64
    cmp     x2, x1
    b.lo    1b
    dsb     sy
    MOV32   x3, MBOX_BASE
    orr     w4, w0, #0xC0000000
    orr     w4, w4, #MBOX_CH_PROP
2:  ldr     w5, [x3, #MBOX_STATUS]
    tbnz    w5, #31, 2b                         // full
    str     w4, [x3, #MBOX_WRITE]
    MOV32   x6, 0x4000000                       // give up after a while: no firmware
3:  subs    x6, x6, #1
    b.eq    9f
    ldr     w5, [x3, #MBOX_STATUS]
    tbnz    w5, #30, 3b                         // empty
    ldr     w5, [x3, #MBOX_READ]
    and     w5, w5, #0xF
    cmp     w5, #MBOX_CH_PROP
    b.ne    3b
    dsb     sy
    mov     x2, x0
4:  dc      ivac, x2
    add     x2, x2, #64
    cmp     x2, x1
    b.lo    4b
    dsb     sy
    ldr     w5, [x0, #4]
    mov     w6, #0x80000000
    cmp     w5, w6
    cset    x0, eq
    ret
9:  mov     x0, #0
    ret

// copy_words(x0 = dst, x1 = src, x2 = count). Leaf.
copy_words:
1:  ldr     w3, [x1], #4
    str     w3, [x0], #4
    subs    x2, x2, #1
    b.ne    1b
    ret

// ---------------------------------------------------------------------------
// fb_init() -> x0 = 1 with the console on the screen, 0 if there is none.
// Asks for the display's own size (1024x768 if it reports none), 32 bits per
// pixel. Call after mmu_on.
// ---------------------------------------------------------------------------
    .global fb_init
fb_init:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    LA      x19, mbox_buf
    mov     x0, x19
    LA      x1, msg_size
    mov     x2, #(msg_size_end - msg_size) / 4
    bl      copy_words
    mov     x0, x19
    bl      mbox_call
    mov     w20, #0                             // width
    mov     w21, #0                             // height
    cbz     x0, 1f
    ldr     w20, [x19, #20]
    ldr     w21, [x19, #24]
1:  cmp     w20, #0
    ccmp    w21, #0, #4, ne                     // either 0: no display size
    b.ne    2f
    mov     w20, #1024
    mov     w21, #768
2:  mov     x0, x19
    LA      x1, msg_set
    mov     x2, #(msg_set_end - msg_set) / 4
    bl      copy_words
    str     w20, [x19, #20]
    str     w21, [x19, #24]
    str     w20, [x19, #40]
    str     w21, [x19, #44]
    mov     x0, x19
    bl      mbox_call
    cbz     x0, 9f
    ldr     w0, [x19, #60]                      // depth
    cmp     w0, #32
    b.ne    9f
    ldr     w0, [x19, #76]                      // the pixel order it took: 1 = RGB,
    cmp     w0, #1                              // bytes R, G, B: our 0xRRGGBB
    cset    x0, eq                              // colours need red and blue swapped
    LA      x1, fbs
    str     x0, [x1, #S_SWAP]
    ldr     w0, [x19, #92]                      // base (bus address)
    cbz     w0, 9f
    and     w0, w0, #0x3FFFFFFF
    LA      x20, fbs
    str     x0, [x20, #S_BASE]
    ldr     w1, [x19, #112]                     // pitch
    str     x1, [x20, #S_PITCH]
    ldr     w2, [x19, #40]                      // width
    str     x2, [x20, #S_W]
    ldr     w3, [x19, #44]                      // height
    str     x3, [x20, #S_H]
    mul     x4, x1, x3                          // bytes on screen
    mov     x1, x4
    bl      mmu_uncache                         // (x0 = base, x1 = bytes)
    ldr     x2, [x20, #S_W]
    ldr     x3, [x20, #S_H]
    mov     x5, #640
    udiv    x5, x2, x5                          // scale: min(w / 640, h / 400), >= 1
    mov     x6, #400
    udiv    x6, x3, x6
    cmp     x5, x6
    csel    x5, x5, x6, lo
    cmp     x5, #1
    csinc   x5, x5, xzr, hs
    str     x5, [x20, #S_SCALE]
    lsl     x6, x5, #3                          // cell width
    udiv    x7, x2, x6
    mov     x8, #PMAXC
    cmp     x7, x8
    csel    x7, x7, x8, lo
    str     x7, [x20, #S_COLS]
    add     x6, x6, x5, lsl #1                  // cell height = 10 * scale
    udiv    x7, x3, x6
    mov     x8, #PMAXR
    cmp     x7, x8
    csel    x7, x7, x8, lo
    str     x7, [x20, #S_ROWS]
    mov     x0, #1
    str     x0, [x20, #S_READY]
    str     x0, [x20, #S_QUIET]                 // keep a boot log until ui_start
    // clear the screen (the firmware's buffer may hold anything)
    mov     x0, #0
    mov     x1, #0
    ldr     x2, [x20, #S_W]
    ldr     x3, [x20, #S_H]
    MOV32   x4, C_BG
    bl      fill_px
    mov     x0, #0                              // the pane: the whole screen
    mov     x1, #0
    ldr     x2, [x20, #S_COLS]
    ldr     x3, [x20, #S_ROWS]
    bl      fb_pane
    bl      cursor_xor                          // the boot messages show as they come
    mov     x0, #1
    b       10f
9:  mov     x0, #0
10: ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// fb_info() -> x0 = width, x1 = height, x2 = columns, x3 = rows (all 0
// without a screen). Leaf.
    .global fb_info
fb_info:
    LA      x4, fbs
    ldr     x5, [x4, #S_READY]
    mov     x0, #0
    mov     x1, #0
    mov     x2, #0
    mov     x3, #0
    cbz     x5, 1f
    ldr     x0, [x4, #S_W]
    ldr     x1, [x4, #S_H]
    ldr     x2, [x4, #S_COLS]
    ldr     x3, [x4, #S_ROWS]
1:  ret

// fb_pane_info() -> x0 = column, x1 = row, x2 = columns, x3 = rows of the
// console pane (0s without a screen). Leaf.
    .global fb_pane_info
fb_pane_info:
    LA      x4, fbs
    ldr     x5, [x4, #S_READY]
    mov     x0, #0
    mov     x1, #0
    mov     x2, #0
    mov     x3, #0
    cbz     x5, 1f
    ldr     x0, [x4, #S_PX]
    ldr     x1, [x4, #S_PY]
    ldr     x2, [x4, #S_PC]
    ldr     x3, [x4, #S_PR]
1:  ret

// fb_pane(x0 = column, x1 = row, x2 = columns, x3 = rows): put the console
// there, empty, cursor at its top left. The caller has cleared the area.
    .global fb_pane
fb_pane:
    LA      x9, fbs
    stp     x0, x1, [x9, #S_PX]
    stp     x2, x3, [x9, #S_PC]
    stp     xzr, xzr, [x9, #S_CX]
    str     xzr, [x9, #S_FGI]
    str     xzr, [x9, #S_ESC]
    LA      x4, shadow                          // all spaces, colour 0
    mov     x5, #(PMAXC * PMAXR)
    mov     w6, #' '
1:  strb    w6, [x4], #1
    subs    x5, x5, #1
    b.ne    1b
    LA      x4, shadow_c
    mov     x5, #(PMAXC * PMAXR)
2:  strb    wzr, [x4], #1
    subs    x5, x5, #1
    b.ne    2b
    LA      x4, rowlen
    LA      x5, soft
    mov     x6, #0
3:  strb    wzr, [x4, x6]
    strb    wzr, [x5, x6]
    add     x6, x6, #1
    cmp     x6, #PMAXR
    b.lo    3b
    ret

// ---------------------------------------------------------------------------
// Drawing primitives (pixels and cells of the whole screen). AAPCS64.
// ---------------------------------------------------------------------------

// fill_px(x0 = x, x1 = y, x2 = width, x3 = height, w4 = colour). Leaf.
    .global fill_px
fill_px:
    LA      x9, fbs
    ldr     x5, [x9, #S_READY]
    cbz     x5, 9f
    ldr     x5, [x9, #S_SWAP]
    cbz     x5, 10f
    rev     w4, w4                              // 0x00RRGGBB -> 0x00BBGGRR
    lsr     w4, w4, #8
10: ldr     x5, [x9, #S_BASE]
    ldr     x6, [x9, #S_PITCH]
    madd    x5, x1, x6, x5
    add     x5, x5, x0, lsl #2                  // top-left pixel
    dup     v0.4s, w4
1:  cbz     x3, 9f
    mov     x7, x5
    mov     x8, x2
2:  cmp     x8, #4
    b.lo    3f
    str     q0, [x7], #16
    sub     x8, x8, #4
    b       2b
3:  cbz     x8, 4f
    str     w4, [x7], #4
    sub     x8, x8, #1
    b       3b
4:  add     x5, x5, x6
    sub     x3, x3, #1
    b       1b
9:  ret

// cell_xy(x0 = column, x1 = row) -> x0 = x, x1 = y of its top-left pixel,
// x2 = cell width, x3 = cell height, x4 = scale. Leaf.
    .global cell_xy
cell_xy:
    LA      x9, fbs
    ldr     x4, [x9, #S_SCALE]
    lsl     x2, x4, #3
    add     x3, x2, x4, lsl #1
    mul     x0, x0, x2
    mul     x1, x1, x3
    ret

// fill_cells(x0 = column, x1 = row, x2 = columns, x3 = rows, w4 = colour)
    .global fill_cells
fill_cells:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x2
    mov     x20, x3
    mov     w21, w4
    bl      cell_xy
    mul     x2, x19, x2
    mul     x3, x20, x3
    mov     w4, w21
    bl      fill_px
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// glyph(x0 = column, x1 = row, w2 = byte, w3 = fg, w4 = bg): one cell, the
// whole 8x10 of it. Bytes outside 0x20..0x7E draw '?'. Leaf.
    .global glyph
glyph:
    LA      x9, fbs
    ldr     x5, [x9, #S_READY]
    cbz     x5, 9f
    ldr     x5, [x9, #S_SWAP]
    cbz     x5, 10f
    rev     w3, w3                              // 0x00RRGGBB -> 0x00BBGGRR
    lsr     w3, w3, #8
    rev     w4, w4
    lsr     w4, w4, #8
10: ldr     x5, [x9, #S_SCALE]
    lsl     x6, x5, #3                          // cell width
    add     x7, x6, x5, lsl #1                  // cell height
    mul     x0, x0, x6
    mul     x1, x1, x7
    ldr     x6, [x9, #S_BASE]
    ldr     x7, [x9, #S_PITCH]
    madd    x6, x1, x7, x6
    add     x6, x6, x0, lsl #2                  // top-left pixel
    sub     w2, w2, #0x20
    cmp     w2, #0x5E
    b.ls    1f
    mov     w2, #('?' - 0x20)
1:  LA      x8, font8x8
    add     x8, x8, x2, lsl #3
    mov     x10, #0                             // glyph row 0..9 (8, 9: blank)
2:  mov     w11, #0
    cmp     x10, #8
    b.hs    3f
    ldrb    w11, [x8, x10]
3:  mov     x12, x5                             // scale pixel rows
4:  mov     x13, x6
    mov     x14, #0                             // column
5:  lsr     w15, w11, w14
    tst     w15, #1
    csel    w15, w3, w4, ne
    mov     x16, x5
6:  str     w15, [x13], #4
    subs    x16, x16, #1
    b.ne    6b
    add     x14, x14, #1
    cmp     x14, #8
    b.lo    5b
    add     x6, x6, x7
    subs    x12, x12, #1
    b.ne    4b
    add     x10, x10, #1
    cmp     x10, #10
    b.lo    2b
9:  ret

// text(x0 = column, x1 = row, x2 = NUL-terminated string, x3 = width in
// cells (padded with spaces; 0: just the string), w4 = fg, w5 = bg)
// -> x0 = the column after it.
    .global text
text:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    add     x22, x0, x3                         // end column (if a width)
    cmp     x3, #0
    csel    x22, xzr, x22, eq
    mov     w23, w4
    mov     w24, w5
1:  ldrb    w2, [x21]
    cbz     w2, 3f
    add     x21, x21, #1
    cbz     x22, 2f
    cmp     x19, x22
    b.hs    1b                                  // cut at the width
2:  mov     x0, x19
    mov     x1, x20
    mov     w3, w23
    mov     w4, w24
    bl      glyph
    add     x19, x19, #1
    b       1b
3:  cbz     x22, 9f                             // pad
    cmp     x19, x22
    b.hs    9f
    mov     x0, x19
    mov     x1, x20
    mov     w2, #' '
    mov     w3, w23
    mov     w4, w24
    bl      glyph
    add     x19, x19, #1
    b       3b
9:  mov     x0, x19
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// pal_rgb(x0 = palette index) -> w0 = colour. Leaf.
    .global pal_rgb
pal_rgb:
    LA      x1, palette
    ldr     w0, [x1, x0, lsl #2]
    ret

// ---------------------------------------------------------------------------
// The console. fbcon_putc(w0 = byte): see the top of the file. Does nothing
// without a screen. AAPCS64 (uart_putc ends in it).
// ---------------------------------------------------------------------------
    .global fbcon_putc
fbcon_putc:
    LA      x9, fbs
    ldr     x10, [x9, #S_READY]
    cbz     x10, 99f
    ldr     x10, [x9, #S_QUIET]
    cbz     x10, 1f
    ldr     x10, [x9, #S_LOGN]                  // booting: keep it for fb_replay too
    cmp     x10, #LOGCAP
    b.hs    1f
    LA      x11, bootlog
    strb    w0, [x11, x10]
    add     x10, x10, #1
    str     x10, [x9, #S_LOGN]
    b       1f
99: ret
1:  stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    and     w19, w0, #0xFF
    mov     x20, x9
    // ANSI colour sequences
    ldr     x0, [x20, #S_ESC]
    cbz     x0, 20f
    cmp     x0, #1
    b.ne    12f
    cmp     w19, #'['                           // after ESC
    cset    x0, eq
    lsl     x0, x0, #1                          // 2, or 0: not ours, dropped
    str     x0, [x20, #S_ESC]
    str     xzr, [x20, #S_PARAM]
    b       90f
12: sub     w0, w19, #'0'                       // ESC [ ...
    cmp     w0, #9
    b.hi    13f
    ldr     x1, [x20, #S_PARAM]
    mov     x2, #10
    madd    x1, x1, x2, x0
    str     x1, [x20, #S_PARAM]
    b       90f
13: cmp     w19, #';'
    b.eq    14f
    cmp     w19, #'m'
    b.eq    14f
    cmp     w19, #0x40                          // another final byte: ends it
    b.lo    90f
    str     xzr, [x20, #S_ESC]
    b       90f
14: ldr     x0, [x20, #S_PARAM]
    bl      sgr
    str     xzr, [x20, #S_PARAM]
    cmp     w19, #'m'
    b.ne    90f
    str     xzr, [x20, #S_ESC]
    b       90f
20: cmp     w19, #27
    b.ne    21f
    mov     x0, #1
    str     x0, [x20, #S_ESC]
    b       90f
21: bl      cursor_xor                          // the cursor off
    cmp     w19, #'\n'
    b.eq    30f
    cmp     w19, #'\r'
    b.eq    31f
    cmp     w19, #8
    b.eq    32f
    cmp     w19, #0x20
    b.lo    89f
    cmp     w19, #0x7E
    b.ls    22f
    cmp     w19, #0xC0                          // UTF-8: a lead byte is a '?' cell,
    b.lo    89f                                 // the rest are nothing
    cmp     w19, #0xFF
    b.hs    89f
    mov     w19, #'?'
22: mov     w0, w19
    bl      put_char
    b       89f
30: ldp     x0, x1, [x20, #S_CX]                // LF: this line holds cx cells
    LA      x2, rowlen
    strb    w0, [x2, x1]
    mov     x0, #0
    bl      new_line
    b       89f
31: str     xzr, [x20, #S_CX]                   // CR
    b       89f
32: ldp     x0, x1, [x20, #S_CX]                // BS
    cbz     x0, 33f
    sub     x0, x0, #1
    str     x0, [x20, #S_CX]
    b       89f
33: cbz     x1, 89f
    sub     x1, x1, #1                          // the end of the line above
    LA      x2, rowlen
    ldrb    w0, [x2, x1]
    cmp     x0, #0
    csinc   x0, x0, xzr, ne                     // (an empty line: column 0)
    sub     x0, x0, #1
    stp     x0, x1, [x20, #S_CX]
89: bl      cursor_xor                          // and back on
90: ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// sgr(x0 = parameter): an ANSI colour code to the palette. Leaf.
sgr:
    LA      x9, fbs
    LA      x1, sgr_map
1:  ldrb    w2, [x1], #2
    cmp     w2, #0xFF
    b.eq    9f                                  // not one we know: no change
    cmp     x2, x0
    b.ne    1b
    ldrb    w2, [x1, #-1]
    str     x2, [x9, #S_FGI]
9:  ret

// pane_glyph(x0 = pane column, x1 = pane row, w2 = byte, x3 = palette index):
// draw it and remember it in the shadow.
pane_glyph:
    LA      x9, fbs
    ldr     x4, [x9, #S_PC]
    madd    x4, x1, x4, x0
    LA      x5, shadow
    strb    w2, [x5, x4]
    LA      x5, shadow_c
    strb    w3, [x5, x4]
    ldr     x4, [x9, #S_PX]
    add     x0, x0, x4
    ldr     x4, [x9, #S_PY]
    add     x1, x1, x4
    LA      x5, palette
    ldr     w3, [x5, x3, lsl #2]
    MOV32   x4, C_BG
    b       glyph

// put_char(w0 = printable byte) at the cursor, wrapping at word boundaries.
put_char:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     w19, w0
    LA      x20, fbs
    ldp     x21, x22, [x20, #S_CX]              // cx, cy
    ldr     x23, [x20, #S_PC]
    // the first character of a line the last one wrapped into, after a word
    // cut at the edge: bring the word down
    cbnz    x21, 5f
    cbz     x22, 5f
    cmp     w19, #' '
    b.eq    5f
    LA      x0, soft
    ldrb    w0, [x0, x22]
    cbz     w0, 5f
    sub     x24, x22, #1                        // the line above
    LA      x25, shadow
    madd    x25, x24, x23, x25                  // its cells
    sub     x0, x23, #1
    ldrb    w1, [x25, x0]
    cmp     w1, #' '
    b.eq    5f                                  // it ended with a space: no cut word
    mov     x26, x0                             // last space in it, from the right
1:  subs    x26, x26, #1
    b.ls    5f                                  // none (or only at column 0): leave it
    ldrb    w1, [x25, x26]
    cmp     w1, #' '
    b.ne    1b
    add     x26, x26, #1                        // the word: columns x26 .. pc-1
    mov     x21, #0
2:  cmp     x26, x23
    b.hs    3f
    ldrb    w2, [x25, x26]                      // move one character down
    LA      x0, shadow_c
    madd    x0, x24, x23, x0
    ldrb    w3, [x0, x26]
    mov     x0, x21
    mov     x1, x22
    bl      pane_glyph
    mov     x0, x26                             // and blank it above
    mov     x1, x24
    mov     w2, #' '
    mov     x3, #0
    bl      pane_glyph
    add     x21, x21, #1
    add     x26, x26, #1
    b       2b
3:  sub     x0, x23, x21                        // the line above now holds less
    LA      x1, rowlen
    strb    w0, [x1, x24]
5:  mov     x0, x21                             // the character
    mov     x1, x22
    mov     w2, w19
    ldr     x3, [x20, #S_FGI]
    bl      pane_glyph
    add     x21, x21, #1
    str     x21, [x20, #S_CX]
    cmp     x21, x23
    b.lo    9f
    LA      x0, rowlen                          // full: wrap
    strb    w21, [x0, x22]
    mov     x0, #1
    bl      new_line
9:  ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// new_line(x0 = 1 if a wrap, 0 if LF): cursor to the next line's start,
// scrolling the pane at the bottom.
new_line:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x0
    LA      x9, fbs
    str     xzr, [x9, #S_CX]
    ldr     x1, [x9, #S_CY]
    add     x1, x1, #1
    ldr     x2, [x9, #S_PR]
    cmp     x1, x2
    b.lo    1f
    sub     x1, x2, #1
    str     x1, [x9, #S_CY]
    bl      scroll
    LA      x9, fbs
    ldr     x1, [x9, #S_CY]
1:  str     x1, [x9, #S_CY]
    LA      x2, soft
    strb    w19, [x2, x1]
    LA      x2, rowlen
    strb    wzr, [x2, x1]
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// scroll: the pane's lines up one (pixels, shadow, line lengths), the last
// one cleared.
scroll:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    LA      x9, fbs
    ldp     x0, x1, [x9, #S_PX]
    bl      cell_xy                             // x0, x1 = top-left pixel; x3 = cell height
    LA      x9, fbs
    ldr     x5, [x9, #S_BASE]
    ldr     x6, [x9, #S_PITCH]
    madd    x5, x1, x6, x5
    add     x5, x5, x0, lsl #2                  // pane's first pixel
    ldr     x7, [x9, #S_PC]
    mul     x7, x7, x2                          // pane width in pixels
    lsl     x7, x7, #2                          // in bytes
    ldr     x8, [x9, #S_PR]
    sub     x8, x8, #1
    mul     x8, x8, x3                          // pixel rows to move
    mul     x10, x3, x6                         // one text line, in bytes
    mov     x19, x3                             // cell height (for the clear)
1:  cbz     x8, 3f
    add     x11, x5, x10                        // from one text line below
    mov     x12, x5
    mov     x13, x7
2:  cmp     x13, #32
    b.lo    21f
    ldp     q0, q1, [x11], #32
    stp     q0, q1, [x12], #32
    sub     x13, x13, #32
    b       2b
21: cbz     x13, 22f
    ldr     w14, [x11], #4
    str     w14, [x12], #4
    sub     x13, x13, #4
    b       21b
22: add     x5, x5, x6
    sub     x8, x8, #1
    b       1b
3:  LA      x9, fbs                             // clear the last line
    ldp     x0, x1, [x9, #S_PX]
    ldp     x2, x3, [x9, #S_PC]
    add     x1, x1, x3
    sub     x1, x1, #1
    mov     x3, #1
    MOV32   x4, C_BG
    bl      fill_cells
    LA      x9, fbs                             // the shadow, up one line
    ldp     x20, x21, [x9, #S_PC]               // cols, rows
    LA      x0, shadow
    LA      x1, shadow_c
    sub     x2, x21, #1
    mul     x2, x2, x20                         // cells to move
    mov     x3, #0
4:  cmp     x3, x2
    b.hs    5f
    add     x4, x3, x20
    ldrb    w5, [x0, x4]
    strb    w5, [x0, x3]
    ldrb    w5, [x1, x4]
    strb    w5, [x1, x3]
    add     x3, x3, #1
    b       4b
5:  mov     w5, #' '                            // the last line: blank
    add     x4, x2, x20
6:  cmp     x3, x4
    b.hs    7f
    strb    w5, [x0, x3]
    strb    wzr, [x1, x3]
    add     x3, x3, #1
    b       6b
7:  LA      x0, rowlen
    LA      x1, soft
    mov     x3, #0
    sub     x2, x21, #1
8:  cmp     x3, x2
    b.hs    9f
    add     x4, x3, #1
    ldrb    w5, [x0, x4]
    strb    w5, [x0, x3]
    ldrb    w5, [x1, x4]
    strb    w5, [x1, x3]
    add     x3, x3, #1
    b       8b
9:  strb    wzr, [x0, x2]
    strb    wzr, [x1, x2]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// cursor_xor: invert the bar (cell row 8, scale pixels high) under the
// cursor. Twice restores it. Leaf.
cursor_xor:
    LA      x9, fbs
    ldp     x0, x1, [x9, #S_CX]
    ldr     x2, [x9, #S_PC]                     // past the edge (a full line): last cell
    cmp     x0, x2
    b.lo    1f
    sub     x0, x2, #1
1:  ldr     x2, [x9, #S_PX]
    add     x0, x0, x2
    ldr     x2, [x9, #S_PY]
    add     x1, x1, x2
    ldr     x4, [x9, #S_SCALE]
    lsl     x2, x4, #3                          // cell width
    add     x3, x2, x4, lsl #1                  // cell height
    mul     x0, x0, x2
    mul     x1, x1, x3
    add     x1, x1, x4, lsl #3                  // glyph row 8
    ldr     x5, [x9, #S_BASE]
    ldr     x6, [x9, #S_PITCH]
    madd    x5, x1, x6, x5
    add     x5, x5, x0, lsl #2
    MOV32   x7, (C_TEXT ^ C_BG)
    ldr     x8, [x9, #S_SWAP]
    cbz     x8, 10f
    rev     w7, w7
    lsr     w7, w7, #8
10: mov     x8, x4                              // scale pixel rows
2:  mov     x10, x5
    mov     x11, x2
3:  ldr     w12, [x10]
    eor     w12, w12, w7
    str     w12, [x10], #4
    subs    x11, x11, #1
    b.ne    3b
    add     x5, x5, x6
    subs    x8, x8, #1
    b.ne    2b
    ret

// ---------------------------------------------------------------------------
// fb_quiet_off(): stop keeping the boot log. fb_cursor(): draw the cursor
// (ui_start, after it cleared the screen and set the chat pane).
// fb_panic(): an exception: stop the log (the screen already shows it, or
// the chat). fb_replay(): the boot log again, in the current pane.
// ---------------------------------------------------------------------------
    .global fb_quiet_off
    .global fb_panic
fb_quiet_off:
fb_panic:
    LA      x9, fbs
    str     xzr, [x9, #S_QUIET]
    ret

    .global fb_cursor
fb_cursor:
    LA      x9, fbs
    ldr     x0, [x9, #S_READY]
    cbz     x0, 9f
    b       cursor_xor
9:  ret

    .global fb_replay
fb_replay:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    bl      fb_quiet_off
    LA      x19, bootlog
    LA      x9, fbs
    ldr     x20, [x9, #S_LOGN]
    add     x20, x20, x19
1:  cmp     x19, x20
    b.hs    9f
    ldrb    w0, [x19], #1
    bl      fbcon_putc
    b       1b
9:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .section .rodata
    .balign 4
// Message 1: the display's physical size.
msg_size:
    .word   (msg_size_end - msg_size), 0
    .word   0x00040003, 8, 0, 0, 0              // get physical width/height
    .word   0
msg_size_end:
// Message 2: the framebuffer. Word offsets used above: 5/6 physical w/h,
// 10/11 virtual w/h, 15 depth, 23 base, 24 size, 28 pitch.
msg_set:
    .word   128, 0
    .word   0x00048003, 8, 0, 0, 0              // set physical width/height
    .word   0x00048004, 8, 0, 0, 0              // set virtual width/height
    .word   0x00048005, 4, 0, 32                // set depth
    .word   0x00048006, 4, 0, 1                 // set pixel order: RGB
    .word   0x00040001, 8, 0, 16, 0             // allocate the buffer
    .word   0x00040008, 4, 0, 0                 // get pitch
    .word   0
    .word   0, 0                                // (pad to 128 bytes)
msg_set_end:

// ANSI colour code -> palette index (pairs; 0xFF ends)
sgr_map:
    .byte   0, P_TEXT, 39, P_TEXT, 37, P_TEXT, 97, P_BRIGHT, 1, P_BRIGHT
    .byte   2, P_DIM, 90, P_DIM, 36, P_ACCENT, 96, P_ACCENT, 33, P_WARM, 93, P_WARM
    .byte   31, P_WARN, 91, P_WARN, 32, P_OK, 92, P_OK, 0xFF, 0
    .balign 4
palette:
    .word   C_TEXT, C_DIM, C_ACCENT, C_WARM, C_WARN, C_OK, C_BRIGHT, C_LINE, C_BG, C_BAR

    .bss
    .balign 64
mbox_buf:   .skip 128
    .balign 8
    .global fbs
fbs:        .skip S_SIZE
shadow:     .skip PMAXC * PMAXR                 // the pane's characters
shadow_c:   .skip PMAXC * PMAXR                 // and their colours
rowlen:     .skip PMAXR                         // cells each line holds
soft:       .skip PMAXR                         // 1: entered by wrapping
bootlog:    .skip LOGCAP
