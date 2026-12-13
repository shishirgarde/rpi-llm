// ui.s - the screen's layout around the console (fb.s):
//
//   +---------------------------------------------------------------+
//   | rpi-llm  Q4_K, 28 layers | 4/4 cores | ctx 48/2048 | 1.2 tok/s | header
//   |+- chat ---------------------------------+ +- pi 3 ------------+|
//   ||you> What is the capital of France?     | | temp    47.2 C    ||
//   ||qwen> The capital of France is Paris.   | | [######.......]   ||
//   ||[11 tok, 1.25 tok/s | read 19 ...]      | | clock   1200 MHz  ||
//   ||you> _                                  | +- memory ----------+|
//   ||                                        | | ...  speed, system||
//   |+----------------------------------------+ +-------------------+|
//   | Esc stop | /reset new chat | /max N | /gen | /cores N | /help    | footer
//   +---------------------------------------------------------------+
//
// The chat box holds the console pane; the side panel (when the screen has
// room: 72 columns and 30 rows) shows the Pi's temperature, clock and power
// state from the firmware, memory, speed (now, peak, the last replies) and
// the context in use. ui_tick redraws it once a second (from the input and
// generation loops), ui_reply_* keep the live speed. Screen only: the serial
// port gets just the console.

    .include "bm.inc"
    .include "fb.inc"

    .equ SIDE_W,    28                          // side panel columns
    .equ HIST,      24                          // replies in the speed graph
    .equ LBUF,      128
    .equ U_ON,     0
    .equ U_COLS,   8
    .equ U_ROWS,   16
    .equ U_SIDE,   24
    .equ U_CHATW,  32
    .equ U_NEXT,   40
    .equ U_LIVE,   48
    .equ U_LIVEN,  56
    .equ U_LIVET0, 64
    .equ U_LAST,   72
    .equ U_PEAK,   80
    .equ U_READ,   88
    .equ U_SIZE,   96


    .text
// ---------------------------------------------------------------------------
// ui_start(): clear the boot messages, draw the layout and open the console
// in the chat box. If no model came up, the boot log is replayed there (it
// says why).
// ---------------------------------------------------------------------------
    .global ui_start
ui_start:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    bl      fb_info
    cbz     x0, 9f
    mov     x19, x2                             // columns
    mov     x20, x3                             // rows
    LA      x9, ui
    stp     x19, x20, [x9, #U_COLS]
    mov     x21, #0                             // side panel width
    cmp     x19, #72
    b.lo    1f
    cmp     x20, #30
    b.lo    1f
    mov     x21, #SIDE_W
1:  sub     x22, x19, x21                       // chat box width
    stp     x21, x22, [x9, #U_SIDE]
    mov     x0, #1
    str     x0, [x9, #U_ON]
    bl      fb_info                             // clear the boot messages
    mov     x2, x0
    mov     x3, x1
    mov     x0, #0
    mov     x1, #0
    MOV32   x4, C_BG
    bl      fill_px
    // header and footer bars
    mov     x0, #0
    mov     x1, #0
    mov     x2, x19
    mov     x3, #1
    MOV32   x4, C_BAR
    bl      fill_cells
    mov     x0, #0
    sub     x1, x20, #1
    mov     x2, x19
    mov     x3, #1
    MOV32   x4, C_BAR
    bl      fill_cells
    mov     x0, #1
    sub     x1, x20, #1
    LA      x2, s_footer
    sub     x3, x19, #1
    MOV32   x4, C_DIM
    MOV32   x5, C_BAR
    bl      text
    // the chat box
    mov     x0, #0
    mov     x1, #1
    mov     x2, x22
    sub     x3, x20, #2
    LA      x4, s_t_chat
    bl      box
    mov     x0, #1
    mov     x1, #2
    sub     x2, x22, #2
    sub     x3, x20, #4
    bl      fb_pane
    bl      fb_cursor
    // the side panel
    cbz     x21, 3f
    mov     x0, x22
    mov     x1, #1
    mov     x2, x21
    mov     x3, #6
    LA      x4, s_t_pi
    bl      box
    mov     x0, x22
    mov     x1, #7
    mov     x2, x21
    mov     x3, #7
    LA      x4, s_t_mem
    bl      box
    mov     x0, x22
    mov     x1, #14
    mov     x2, x21
    mov     x3, #10
    LA      x4, s_t_speed
    bl      box
    mov     x0, x22
    mov     x1, #24
    mov     x2, x21
    sub     x3, x20, #25
    LA      x4, s_t_sys
    bl      box
3:  LA      x0, model_ok                        // the console, from now on
    ldr     x0, [x0]
    cbz     x0, 4f
    bl      fb_quiet_off
    b       5f
4:  bl      fb_replay                           // no model: show why
5:  bl      ui_refresh
9:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ---------------------------------------------------------------------------
// ui_tick(): ui_refresh if a second has passed since the last one. Cheap
// otherwise; called from the input and generation loops.
// ---------------------------------------------------------------------------
    .global ui_tick
ui_tick:
    LA      x9, ui
    ldr     x0, [x9, #U_ON]
    cbz     x0, 9f
    isb
    mrs     x1, cntpct_el0
    ldr     x2, [x9, #U_NEXT]
    cmp     x1, x2
    b.lo    9f
    mrs     x2, cntfrq_el0
    add     x1, x1, x2
    str     x1, [x9, #U_NEXT]
    b       ui_refresh
9:  ret

// ui_reply_start(), ui_reply_token(), ui_reply_end(x0 = tokens, x1 = ticks):
// the live speed while a reply is generated, then its rate into the graph.
    .global ui_reply_start
ui_reply_start:
    LA      x9, ui
    mov     x0, #1
    str     x0, [x9, #U_LIVE]
    str     xzr, [x9, #U_LIVEN]
    isb
    mrs     x0, cntpct_el0
    str     x0, [x9, #U_LIVET0]
    ret

    .global ui_reply_token
ui_reply_token:
    LA      x9, ui
    ldr     x0, [x9, #U_LIVEN]
    add     x0, x0, #1
    str     x0, [x9, #U_LIVEN]
    b       ui_tick

// ui_read_rate(x0 = tokens, x1 = ticks): how fast the last prompt was read.
    .global ui_read_rate
ui_read_rate:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      rate_c
    LA      x9, ui
    str     x0, [x9, #U_READ]
    ldp     x29, x30, [sp], #16
    ret

    .global ui_reply_end
ui_reply_end:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    LA      x9, ui
    str     xzr, [x9, #U_LIVE]
    cbz     x0, 8f                              // no tokens: no rate
    bl      rate_c                              // x0 = rate * 100
    LA      x9, ui
    str     x0, [x9, #U_LAST]
    ldr     x1, [x9, #U_PEAK]
    cmp     x0, x1
    csel    x1, x0, x1, hi
    str     x1, [x9, #U_PEAK]
    LA      x2, hist                            // shift the graph left, add it
    mov     x3, #0
1:  cmp     x3, #(HIST - 1)
    b.hs    2f
    add     x4, x3, #1
    ldr     w5, [x2, x4, lsl #2]
    str     w5, [x2, x3, lsl #2]
    mov     x3, x4
    b       1b
2:  str     w0, [x2, x3, lsl #2]
8:  bl      ui_refresh
    ldp     x29, x30, [sp], #16
    ret

// rate_c(x0 = count, x1 = ticks) -> x0 = count per second * 100. Leaf.
rate_c:
    mrs     x2, cntfrq_el0
    mov     x3, #100
    mul     x0, x0, x3
    mul     x0, x0, x2
    cmp     x1, #1
    csinc   x1, x1, xzr, hs
    udiv    x0, x0, x1
    ret

// ---------------------------------------------------------------------------
// ui_refresh(): the header and the side panel's values.
// ---------------------------------------------------------------------------
    .global ui_refresh
ui_refresh:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    LA      x9, ui
    ldr     x0, [x9, #U_ON]
    cbz     x0, 99f
    LA      x0, stats
    bl      llm_stats
    LA      x19, stats
    // the speed to show: live while replying, else the last reply's
    LA      x9, ui
    ldr     x23, [x9, #U_LAST]
    ldr     x0, [x9, #U_LIVE]
    cbz     x0, 1f
    ldr     x0, [x9, #U_LIVEN]
    cbz     x0, 1f
    isb
    mrs     x1, cntpct_el0
    ldr     x2, [x9, #U_LIVET0]
    sub     x1, x1, x2
    bl      rate_c
    mov     x23, x0
1:  // header: " rpi-llm " then the rest
    mov     x0, #0
    mov     x1, #0
    LA      x2, s_brand
    mov     x3, #0
    MOV32   x4, C_ACCENT
    MOV32   x5, C_BAR
    bl      text
    mov     x20, x0                             // column after it
    LA      x21, lbuf
    mov     x0, x21
    ldr     x1, [x19]
    cbnz    x1, 2f
    LA      x1, s_nomodel_h
    bl      s_cpy
    b       3f
2:  ldr     x1, [x19, #8]                       // "Q4_K, 28 layers"
    bl      s_cpy
    LA      x1, s_comma
    bl      s_cpy
    ldr     x1, [x19, #16]
    bl      s_num
    LA      x1, s_layers
    bl      s_cpy
    LA      x1, s_sep
    bl      s_cpy
    LA      x1, pool_n
    ldr     x1, [x1]
    bl      s_num
    mov     w1, #'/'
    strb    w1, [x0], #1
    LA      x1, smp_avail
    ldr     x1, [x1]
    bl      s_num
    LA      x1, s_cores
    bl      s_cpy
    LA      x1, s_sep_ctx
    bl      s_cpy
    ldr     x1, [x19, #72]
    bl      s_num
    mov     w1, #'/'
    strb    w1, [x0], #1
    ldr     x1, [x19, #64]
    bl      s_num
    cbz     x23, 3f
    LA      x1, s_sep
    bl      s_cpy
    mov     x1, x23
    bl      s_c2
    LA      x1, s_toks
    bl      s_cpy
3:  strb    wzr, [x0]
    mov     x0, x20
    mov     x1, #0
    mov     x2, x21
    LA      x9, ui
    ldr     x3, [x9, #U_COLS]
    sub     x3, x3, x20
    MOV32   x4, C_TEXT
    MOV32   x5, C_BAR
    bl      text

    LA      x9, ui
    ldr     x22, [x9, #U_SIDE]                  // no side panel: done
    cbz     x22, 99f
    ldr     x22, [x9, #U_CHATW]
    add     x22, x22, #2                        // the side panel's text column

    // --- pi 3: temperature, clock, power ---
    bl      sensors
    LA      x24, sens
    ldr     w20, [x24]                          // milli-degrees, or 0
    mov     x0, x21
    LA      x1, s_temp
    bl      s_cpy
    cbz     w20, 10f
    mov     x2, #1000
    udiv    x1, x20, x2
    msub    x3, x1, x2, x20
    str     x3, [sp, #64]
    bl      s_num
    mov     w1, #'.'
    strb    w1, [x0], #1
    ldr     x3, [sp, #64]
    mov     x2, #100
    udiv    x1, x3, x2
    bl      s_num
    LA      x1, s_deg
    bl      s_cpy
    b       11f
10: LA      x1, s_na
    bl      s_cpy
11: MOV32   x4, C_TEXT                          // colour by temperature
    MOV32   x1, 70000
    cmp     x20, x1
    b.lo    12f
    MOV32   x4, C_WARM
    MOV32   x1, 80000
    cmp     x20, x1
    b.lo    12f
    MOV32   x4, C_WARN
12: str     w4, [sp, #72]
    mov     x0, #2
    mov     w1, w4
    bl      side_line
    mov     x0, #3                              // gauge: 0 .. 85 C
    mov     x1, x20
    MOV32   x2, 85000
    ldr     w3, [sp, #72]
    bl      side_gauge
    mov     x0, x21
    LA      x1, s_clock
    bl      s_cpy
    ldr     w1, [x24, #4]                       // Hz, or 0
    cbz     w1, 13f
    MOV32   x2, 1000000
    udiv    x1, x1, x2
    bl      s_num
    LA      x1, s_mhz
    bl      s_cpy
    b       14f
13: LA      x1, s_na
    bl      s_cpy
14: mov     x0, #4
    MOV32   x1, C_TEXT
    bl      side_line
    mov     x0, x21                             // power / throttling
    LA      x1, s_power
    bl      s_cpy
    ldr     w2, [x24, #8]                       // throttled bits
    ldr     w3, [x24, #12]                      // 1: the firmware answered
    MOV32   x4, C_DIM
    LA      x1, s_na
    cbz     w3, 15f
    MOV32   x4, C_OK
    LA      x1, s_ok
    mov     w5, #0xF0000                        // earlier since boot
    tst     w2, w5
    b.eq    151f
    MOV32   x4, C_WARM
    LA      x1, s_earlier
151:tst     w2, #4                              // throttled now
    b.eq    152f
    MOV32   x4, C_WARN
    LA      x1, s_slowed
152:tst     w2, #1                              // under-voltage now
    b.eq    15f
    MOV32   x4, C_WARN
    LA      x1, s_undervolt
15: str     w4, [sp, #72]
    bl      s_cpy
    mov     x0, #5
    ldr     w1, [sp, #72]
    bl      side_line

    // --- memory ---
    mov     x0, x21
    LA      x1, s_model
    ldr     x2, [x19, #32]
    bl      s_mb
    mov     x0, #8
    MOV32   x1, C_TEXT
    bl      side_line
    mov     x0, x21
    LA      x1, s_cache
    ldr     x2, [x19, #40]
    bl      s_mb
    mov     x0, #9
    MOV32   x1, C_TEXT
    bl      side_line
    mov     x0, x21
    LA      x1, s_free
    ldr     x2, [x19, #56]
    bl      s_mb
    mov     x0, #10
    MOV32   x1, C_TEXT
    bl      side_line
    mov     x0, x21
    LA      x1, s_ram
    ldr     x2, [x19, #48]
    bl      s_mb
    mov     x0, #11
    MOV32   x1, C_DIM
    bl      side_line
    mov     x0, #12                             // gauge: in use / all
    ldr     x2, [x19, #48]
    ldr     x1, [x19, #56]
    sub     x1, x2, x1
    MOV32   x3, C_ACCENT
    bl      side_gauge

    // --- speed ---
    mov     x0, x21
    LA      x1, s_now
    bl      s_cpy
    mov     x1, x23
    bl      s_c2
    LA      x1, s_toks
    bl      s_cpy
    mov     x0, #15
    MOV32   x1, C_TEXT
    LA      x9, ui
    ldr     x2, [x9, #U_LIVE]
    cbz     x2, 20f
    MOV32   x1, C_ACCENT                        // replying: highlighted
20: bl      side_line
    mov     x0, x21
    LA      x1, s_peak
    bl      s_cpy
    LA      x9, ui
    ldr     x1, [x9, #U_PEAK]
    bl      s_c2
    LA      x1, s_toks
    bl      s_cpy
    mov     x0, #16
    MOV32   x1, C_DIM
    bl      side_line
    bl      graph                               // rows 17-19
    mov     x0, x21
    LA      x1, s_read
    bl      s_cpy
    LA      x9, ui
    ldr     x1, [x9, #U_READ]
    bl      s_c2
    LA      x1, s_toks
    bl      s_cpy
    mov     x0, #20
    MOV32   x1, C_DIM
    bl      side_line
    mov     x0, x21
    LA      x1, s_ctx
    bl      s_cpy
    ldr     x1, [x19, #72]
    bl      s_num
    LA      x1, s_of
    bl      s_cpy
    ldr     x1, [x19, #64]
    bl      s_num
    mov     x0, #21
    MOV32   x1, C_TEXT
    bl      side_line
    mov     x0, #22
    ldr     x1, [x19, #72]
    ldr     x2, [x19, #64]
    MOV32   x3, C_ACCENT
    bl      side_gauge

    // --- system ---
    mov     x0, x21
    LA      x1, s_cores_l
    bl      s_cpy
    LA      x1, pool_n
    ldr     x1, [x1]
    bl      s_num
    LA      x1, s_of
    bl      s_cpy
    LA      x1, smp_avail
    ldr     x1, [x1]
    bl      s_num
    mov     x0, #25
    MOV32   x1, C_TEXT
    bl      side_line
    mov     x0, x21                             // up h:mm:ss
    LA      x1, s_up
    bl      s_cpy
    isb
    mrs     x1, cntpct_el0
    mrs     x2, cntfrq_el0
    udiv    x20, x1, x2                         // seconds
    mov     x2, #3600
    udiv    x1, x20, x2
    msub    x20, x1, x2, x20
    bl      s_num
    mov     x2, #60
    udiv    x1, x20, x2
    msub    x20, x1, x2, x20
    bl      s_2d
    mov     x1, x20
    bl      s_2d
    mov     x0, #26
    MOV32   x1, C_TEXT
    bl      side_line
    mov     x0, x21                             // screen WxH
    LA      x1, s_screen
    bl      s_cpy
    mov     x20, x0
    bl      fb_info
    mov     x2, x0
    mov     x3, x1
    mov     x0, x20
    mov     x1, x2
    str     x3, [sp, #64]
    bl      s_num
    mov     w1, #'x'
    strb    w1, [x0], #1
    ldr     x1, [sp, #64]
    bl      s_num
    mov     x0, #27
    MOV32   x1, C_TEXT
    bl      side_line
    mov     x0, x21                             // usb devices
    LA      x1, s_usb
    bl      s_cpy
    LA      x1, usb_count
    ldr     x1, [x1]
    bl      s_num
    LA      x1, s_devices
    bl      s_cpy
    mov     x0, #28
    MOV32   x1, C_TEXT
    bl      side_line
    mov     x0, x21
    LA      x1, s_el1
    bl      s_cpy
    mov     x0, #29
    MOV32   x1, C_DIM
    bl      side_line
99: ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// side_line(x0 = row, w1 = colour): lbuf (the s_* helpers leave it
// terminated) in the side panel's text column, padded to its width. Rows
// below the last box's inside are skipped.
side_line:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    LA      x9, ui
    ldr     x2, [x9, #U_ROWS]
    sub     x2, x2, #2                          // inside the last box
    cmp     x0, x2
    b.hs    9f
    mov     x4, x1
    mov     x1, x0
    ldr     x0, [x9, #U_CHATW]
    add     x0, x0, #2
    LA      x2, lbuf
    mov     x3, #(SIDE_W - 4)
    MOV32   x5, C_BG
    bl      text
9:  ldp     x29, x30, [sp], #16
    ret

// side_gauge(x0 = row, x1 = value, x2 = full scale, w3 = colour): a bar
// across the side panel's text width, half a cell high.
side_gauge:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x1
    mov     x20, x2
    mov     w21, w3
    mov     x1, x0
    LA      x9, ui
    ldr     x0, [x9, #U_CHATW]
    add     x0, x0, #2
    bl      cell_xy                             // x0, x1; x2 cell w; x3 cell h
    mov     x22, x0
    lsr     x4, x3, #2
    add     x23, x1, x4                         // a quarter down
    lsr     x24, x3, #1                         // half a cell high
    mov     x4, #(SIDE_W - 4)
    mul     x2, x2, x4                          // width in pixels
    str     x2, [sp, #64]
    mov     x0, x22                             // the empty bar
    mov     x1, x23
    mov     x3, x24
    MOV32   x4, C_BAR
    bl      fill_px
    cbz     x20, 9f                             // the filled part
    ldr     x2, [sp, #64]
    cmp     x19, x20
    csel    x19, x19, x20, ls
    mul     x2, x2, x19
    udiv    x2, x2, x20
    cbz     x2, 9f
    mov     x0, x22
    mov     x1, x23
    mov     x3, x24
    mov     w4, w21
    bl      fill_px
9:  ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// graph: the last HIST replies' speeds as bars, rows 17-19 of the side
// panel, scaled to the peak.
graph:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    LA      x9, ui
    ldr     x0, [x9, #U_CHATW]
    add     x0, x0, #2
    mov     x1, #17
    bl      cell_xy
    mov     x19, x0                             // left
    mov     x20, x1                             // top
    mov     x21, x2                             // cell width = one bar
    add     x22, x3, x3, lsl #1                 // 3 rows high
    mov     x0, x19                             // clear it
    mov     x1, x20
    mov     x2, #HIST
    mul     x2, x2, x21
    mov     x3, x22
    MOV32   x4, C_BG
    bl      fill_px
    LA      x9, ui
    ldr     x23, [x9, #U_PEAK]
    cbz     x23, 9f
    mov     x24, #0
1:  cmp     x24, #HIST
    b.hs    9f
    LA      x0, hist
    ldr     w25, [x0, x24, lsl #2]
    cbz     w25, 2f
    mul     x3, x25, x22
    udiv    x3, x3, x23                         // bar height
    cmp     x3, #1
    csinc   x3, x3, xzr, hs
    madd    x0, x24, x21, x19
    add     x1, x20, x22
    sub     x1, x1, x3
    sub     x2, x21, #1                         // a pixel gap between bars
    cmp     x2, #1
    csinc   x2, x2, xzr, hs
    MOV32   x4, C_ACCENT
    bl      fill_px
2:  add     x24, x24, #1
    b       1b
9:  ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// box(x0 = column, x1 = row, x2 = columns, x3 = rows, x4 = title): lines
// through the middle of its edge cells, the title on the top one.
box:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    str     x27, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    bl      cell_xy                             // top-left pixel; x2 w, x3 h, x4 scale
    lsr     x5, x2, #1
    add     x24, x0, x5                         // left line x
    lsr     x5, x3, #1
    add     x25, x1, x5                         // top line y
    sub     x6, x21, #1
    madd    x26, x6, x2, x24                    // right line x
    sub     x6, x22, #1
    madd    x27, x6, x3, x25                    // bottom line y
    str     x4, [sp, #88]                       // scale: line thickness
    mov     x0, x24                             // top
    mov     x1, x25
    sub     x2, x26, x24
    add     x2, x2, x4
    mov     x3, x4
    MOV32   x4, C_LINE
    bl      fill_px
    ldr     x4, [sp, #88]                       // bottom
    mov     x0, x24
    mov     x1, x27
    sub     x2, x26, x24
    add     x2, x2, x4
    mov     x3, x4
    MOV32   x4, C_LINE
    bl      fill_px
    ldr     x4, [sp, #88]                       // left
    mov     x0, x24
    mov     x1, x25
    mov     x2, x4
    sub     x3, x27, x25
    MOV32   x4, C_LINE
    bl      fill_px
    ldr     x4, [sp, #88]                       // right
    mov     x0, x26
    mov     x1, x25
    mov     x2, x4
    sub     x3, x27, x25
    MOV32   x4, C_LINE
    bl      fill_px
    add     x0, x19, #2                         // title
    mov     x1, x20
    mov     x2, x23
    mov     x3, #0
    MOV32   x4, C_ACCENT
    MOV32   x5, C_BG
    bl      text
    ldr     x27, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// ---------------------------------------------------------------------------
// sensors(): from the firmware into sens: +0 temperature (milli-degrees C),
// +4 ARM clock (Hz), +8 throttled bits, +12 1 if that one answered (each 0
// if the firmware did not answer it).
// ---------------------------------------------------------------------------
sensors:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    LA      x19, mbox_sens
    mov     x0, x19                             // the request
    LA      x1, msg_sens
    mov     x2, #0
1:  ldr     w3, [x1, x2, lsl #2]
    str     w3, [x0, x2, lsl #2]
    add     x2, x2, #1
    cmp     x2, #32
    b.lo    1b
    mov     x0, x19
    bl      mbox_call
    LA      x9, sens
    stp     xzr, xzr, [x9]
    cbz     x0, 9f
    ldr     w1, [x19, #16]                      // temperature: answered?
    tbz     w1, #31, 2f
    ldr     w1, [x19, #24]
    str     w1, [x9]
2:  ldr     w1, [x19, #36]                      // measured clock
    tbz     w1, #31, 3f
    ldr     w1, [x19, #44]
    cbz     w1, 3f
    str     w1, [x9, #4]
    b       4f
3:  ldr     w1, [x19, #72]                      // or the set clock
    tbz     w1, #31, 4f
    ldr     w1, [x19, #80]
    str     w1, [x9, #4]
4:  ldr     w1, [x19, #56]                      // throttled
    tbz     w1, #31, 9f
    ldr     w1, [x19, #60]
    str     w1, [x9, #8]
    mov     w1, #1
    str     w1, [x9, #12]
9:  ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ---------------------------------------------------------------------------
// String helpers: x0 = where to write; each returns x0 = the end and writes
// a NUL there. Leaf.
// ---------------------------------------------------------------------------
// s_cpy(x0, x1 = string)
s_cpy:
1:  ldrb    w2, [x1], #1
    cbz     w2, 2f
    strb    w2, [x0], #1
    b       1b
2:  strb    wzr, [x0]
    ret

// s_num(x0, x1 = unsigned decimal)
s_num:
    sub     sp, sp, #32
    mov     x2, sp                              // digits, backwards
    mov     x3, #10
1:  udiv    x4, x1, x3
    msub    x5, x4, x3, x1
    add     w5, w5, #'0'
    strb    w5, [x2], #1
    mov     x1, x4
    cbnz    x1, 1b
2:  ldrb    w5, [x2, #-1]!
    strb    w5, [x0], #1
    mov     x6, sp
    cmp     x2, x6
    b.hi    2b
    strb    wzr, [x0]
    add     sp, sp, #32
    ret

// s_2d(x0, x1 = 0..99): ":NN"
s_2d:
    mov     w2, #':'
    strb    w2, [x0], #1
    mov     x3, #10
    udiv    x4, x1, x3
    msub    x5, x4, x3, x1
    add     w4, w4, #'0'
    add     w5, w5, #'0'
    strb    w4, [x0], #1
    strb    w5, [x0], #1
    strb    wzr, [x0]
    ret

// s_c2(x0, x1 = hundredths): "R.RR"
s_c2:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    mov     x3, #100
    udiv    x4, x1, x3
    msub    x5, x4, x3, x1
    str     x5, [sp, #16]
    mov     x1, x4
    bl      s_num
    mov     w2, #'.'
    strb    w2, [x0], #1
    ldr     x5, [sp, #16]
    mov     x3, #10
    udiv    x4, x5, x3
    msub    x5, x4, x3, x5
    add     w4, w4, #'0'
    add     w5, w5, #'0'
    strb    w4, [x0], #1
    strb    w5, [x0], #1
    strb    wzr, [x0]
    ldp     x29, x30, [sp], #32
    ret

// s_mb(x0, x1 = label, x2 = bytes): label + "N MB"
s_mb:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x2, [sp, #16]
    bl      s_cpy
    ldr     x1, [sp, #16]
    lsr     x1, x1, #20
    bl      s_num
    LA      x1, s_mbs
    bl      s_cpy
    ldp     x29, x30, [sp], #32
    ret

    .section .rodata
    .balign 4
// the side panel's firmware request: temperature, measured ARM clock,
// throttled, set ARM clock (word offsets: answers at 4, 9, 14, 19)
msg_sens:
    .word   128, 0
    .word   0x00030006, 8, 0, 0, 0              // temperature (id 0)
    .word   0x00030047, 8, 0, 3, 0              // measured clock rate (ARM)
    .word   0x00030046, 4, 0, 0                 // throttled
    .word   0x00030002, 8, 0, 3, 0              // clock rate (ARM)
    .word   0
    .word   0, 0, 0, 0, 0, 0, 0, 0, 0, 0
s_brand:    .asciz " rpi-llm  "
s_nomodel_h: .asciz "no model"
s_comma:    .asciz ", "
s_layers:   .asciz " layers"
s_sep:      .asciz "  |  "
s_sep_ctx:  .asciz "  |  ctx "
s_cores:    .asciz " cores"
s_toks:     .asciz " tok/s"
s_footer:   .asciz "Esc stop  |  /reset new chat  |  /max N  |  /gen  |  /cores N  |  /help"
s_t_chat:   .asciz " chat "
s_t_pi:     .asciz " pi 3 "
s_t_mem:    .asciz " memory "
s_t_speed:  .asciz " speed "
s_t_sys:    .asciz " system "
s_temp:     .asciz "temp    "
s_deg:      .asciz " C"
s_na:       .asciz "n/a"
s_clock:    .asciz "clock   "
s_mhz:      .asciz " MHz"
s_power:    .asciz "power   "
s_ok:       .asciz "ok"
s_earlier:  .asciz "ok (low earlier)"
s_slowed:   .asciz "slowed down"
s_undervolt: .asciz "UNDER-VOLTAGE"
s_model:    .asciz "model   "
s_cache:    .asciz "cache   "
s_free:     .asciz "free    "
s_ram:      .asciz "ram     "
s_mbs:      .asciz " MB"
s_now:      .asciz "now     "
s_peak:     .asciz "peak    "
s_read:     .asciz "read    "
s_ctx:      .asciz "ctx     "
s_of:       .asciz " of "
s_cores_l:  .asciz "cores   "
s_up:       .asciz "up      "
s_screen:   .asciz "screen  "
s_usb:      .asciz "usb     "
s_devices:  .asciz " devices"
s_el1:      .asciz "EL1, MMU on, no OS"

    .bss
    .balign 64
mbox_sens:  .skip 128
    .balign 8
ui:         .skip U_SIZE
stats:      .skip 80
sens:       .skip 16
hist:       .skip HIST * 4
lbuf:       .skip LBUF
