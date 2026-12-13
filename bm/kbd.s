// kbd.s - USB keyboards (HID boot protocol) as console input, next to the
// serial port. Each keyboard found by usb.s is switched to the boot protocol
// (8-byte reports: modifiers, reserved, up to 6 key codes) and polled on its
// interrupt IN endpoint about every 8 ms. Newly pressed keys become ASCII
// (US layout, Shift, Caps Lock, Ctrl+letter as control codes, number pad as
// with Num Lock on); the last key held repeats after 500 ms, every 33 ms.
// Caps Lock's light is not driven.

    .include "bm.inc"
    .include "usb.inc"

    .equ KSIZE,     16                          // per-device state:
    .equ K_ACTIVE,  0                           //   a keyboard we poll
    .equ K_TOGGLE,  1                           //   next data PID
    .equ K_PREV,    8                           //   last report (8 bytes)

    .equ QSIZE,     32                          // typed-ahead characters

    .equ POLL_US,   8000
    .equ DELAY_US,  500000
    .equ RATE_US,   33000

    .text
// ---------------------------------------------------------------------------
// kbd_init(): boot protocol and no idle reports on every keyboard found.
// ---------------------------------------------------------------------------
    .global kbd_init
kbd_init:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x21, #1
1:  cmp     x21, #MAXDEV
    b.hs    9f
    mov     x0, x21
    bl      usb_device
    mov     x19, x0
    ldrb    w0, [x19, #D_ADDR]
    cbz     w0, 8f
    ldrb    w0, [x19, #D_CLASS]
    cmp     w0, #3
    b.ne    8f
    ldrb    w0, [x19, #D_SUB]
    cmp     w0, #1
    b.ne    8f
    ldrb    w0, [x19, #D_PROTO]
    cmp     w0, #1
    b.ne    8f
    ldrb    w0, [x19, #D_EPIN]
    cbz     w0, 8f
    mov     x0, x19                             // SET_PROTOCOL(boot)
    MOV32   x1, (0x21 | (0x0B << 8) | (0 << 16))
    ldrb    w2, [x19, #D_IFNUM]
    LA      x3, report
    bl      usb_control
    mov     x0, x19                             // SET_IDLE(0): report changes only
    MOV32   x1, (0x21 | (0x0A << 8) | (0 << 16))
    ldrb    w2, [x19, #D_IFNUM]
    LA      x3, report
    bl      usb_control                         // (may stall: optional)
    LA      x20, kstate
    add     x20, x20, x21, lsl #4
    stp     xzr, xzr, [x20]
    mov     w0, #1
    strb    w0, [x20, #K_ACTIVE]
    LA      x0, s_ready
    bl      uart_puts
    mov     x0, x21
    bl      uart_dec
    LA      x0, s_ready2
    bl      uart_puts
8:  add     x21, x21, #1
    b       1b
9:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ---------------------------------------------------------------------------
// con_getc() -> w0 = the next character from the serial port or a keyboard
// (waits).
// ---------------------------------------------------------------------------
    .global con_getc
con_getc:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
1:  MOV32   x1, UART0_BASE
    ldr     w2, [x1, #UART_FR]
    tbnz    w2, #4, 2f                          // nothing on the serial port
    ldr     w0, [x1, #UART_DR]
    and     w0, w0, #0xFF
    b       9f
2:  bl      kbd_getc
    tbz     x0, #63, 9f
    bl      ui_tick                             // nothing typed: the side panel's clock
    b       1b
9:  ldp     x29, x30, [sp], #16
    ret

// kbd_getc() -> x0 = a character, or -1 if none yet. Polls when due.
kbd_getc:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    bl      q_pop
    tbz     x0, #63, 9f
    bl      kbd_poll_due
    b       5f
9:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
5:  LA      x2, rep_char                        // repeat the key held
    ldr     x0, [x2]
    cbz     x0, 6f
    isb
    mrs     x19, cntpct_el0
    LA      x2, rep_due
    ldr     x1, [x2]
    cmp     x19, x1
    b.lo    6f
    mov     x0, #RATE_US
    bl      ticks
    add     x0, x0, x19
    LA      x2, rep_due
    str     x0, [x2]
    LA      x2, rep_char
    ldr     x0, [x2]
    bl      q_push
6:  bl      q_pop
    b       9b

// kbd_poll_due(): poll every keyboard if POLL_US has passed since the last
// time (new keys go into the queue).
kbd_poll_due:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    isb
    mrs     x19, cntpct_el0
    LA      x20, next_poll
    ldr     x0, [x20]
    cmp     x19, x0
    b.lo    5f
    mov     x0, #POLL_US
    bl      ticks
    add     x0, x0, x19
    str     x0, [x20]
    mov     x20, #1                             // poll every active keyboard
1:  cmp     x20, #MAXDEV
    b.hs    5f
    LA      x0, kstate
    add     x0, x0, x20, lsl #4
    ldrb    w1, [x0, #K_ACTIVE]
    cbz     w1, 2f
    mov     x0, x20
    bl      kbd_poll
2:  add     x20, x20, #1
    b       1b
5:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ---------------------------------------------------------------------------
// con_break() -> x0 = 1 if Esc or Ctrl-C has been typed (serial port or a
// keyboard) since the last look: then everything typed meanwhile is dropped
// and key repeat stops. Otherwise typed keys stay queued for the prompt.
// Cheap enough to call between tokens.
// ---------------------------------------------------------------------------
    .global con_break
con_break:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, #0
1:  MOV32   x1, UART0_BASE                      // serial: take what has come
    ldr     w2, [x1, #UART_FR]
    tbnz    w2, #4, 3f
    ldr     w0, [x1, #UART_DR]
    and     w0, w0, #0xFF
    cmp     w0, #3
    b.eq    2f
    cmp     w0, #27
    b.eq    2f
    bl      q_push
    b       1b
2:  mov     x19, #1
    b       1b
3:  bl      kbd_poll_due                        // keyboards
    bl      ui_tick                             // (and the side panel, once a second)
    LA      x1, q_head
    ldp     x2, x3, [x1]                        // head, tail
    LA      x5, queue
4:  cmp     x3, x2
    b.eq    5f
    ldrb    w0, [x5, x3]
    add     x3, x3, #1
    and     x3, x3, #(QSIZE - 1)
    cmp     w0, #3
    b.eq    41f
    cmp     w0, #27
    b.ne    4b
41: mov     x19, #1
    b       4b
5:  cbz     x19, 9f
    str     x2, [x1, #8]                        // drop the queue
    LA      x0, rep_char
    str     xzr, [x0]
9:  mov     x0, x19
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ticks(x0 = microseconds) -> x0 = counter ticks. Leaf.
ticks:
    mrs     x1, cntfrq_el0
    mul     x0, x0, x1
    MOV32   x1, 1000000
    udiv    x0, x0, x1
    ret

// kbd_poll(x0 = address): read a report if there is one, queue new keys.
kbd_poll:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x21, x0
    bl      usb_device
    mov     x19, x0
    LA      x20, kstate
    add     x20, x20, x21, lsl #4
    ldrb    w1, [x19, #D_EPIN]
    mov     w2, #T_INTR
    mov     w3, #1
    ldrb    w4, [x20, #K_TOGGLE]
    LA      x5, report
    ldrh    w7, [x19, #D_EPMPS]
    mov     w6, #8
    cmp     w7, w6
    csel    w6, w7, w6, lo
    bl      usb_packet
    tbnz    x0, #63, 9f                         // NAK (no change) or an error
    ldrb    w1, [x20, #K_TOGGLE]
    eor     w1, w1, #PID_DATA1
    strb    w1, [x20, #K_TOGGLE]
    cmp     x0, #3
    b.lo    9f
    LA      x22, report
    ldrb    w0, [x22, #2]
    cmp     w0, #1                              // too many keys at once: ignore
    b.eq    9f
    mov     x23, #2                             // each key code in the report ...
1:  cmp     x23, #8
    b.hs    4f
    ldrb    w24, [x22, x23]
    cbz     w24, 3f
    mov     x1, #2                              // ... that was not down before
2:  cmp     x1, #8
    b.hs    21f
    add     x2, x20, #K_PREV
    ldrb    w2, [x2, x1]
    cmp     w2, w24
    b.eq    3f
    add     x1, x1, #1
    b       2b
21: mov     w0, w24
    ldrb    w1, [x22]
    mov     x2, x21
    bl      key_down
3:  add     x23, x23, #1
    b       1b
4:  // has the repeating key (if it is this keyboard's) been let go?
    LA      x0, rep_dev
    ldr     x0, [x0]
    cmp     x0, x21
    b.ne    6f
    LA      x0, rep_usage
    ldr     x0, [x0]
    mov     x1, #2
5:  cmp     x1, #8
    b.hs    51f
    ldrb    w2, [x22, x1]
    cmp     x2, x0
    b.eq    6f                                  // still down
    add     x1, x1, #1
    b       5b
51: LA      x0, rep_char
    str     xzr, [x0]
6:  ldr     x0, [x22]
    str     x0, [x20, #K_PREV]
9:  ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// key_down(w0 = usage, w1 = modifiers, x2 = keyboard address)
key_down:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     w19, w0
    mov     x21, x2
    cmp     w19, #0x39                          // Caps Lock
    b.ne    1f
    LA      x0, caps
    ldr     x1, [x0]
    eor     x1, x1, #1
    str     x1, [x0]
    b       9f
1:  cmp     w19, #0x64
    b.hs    9f
    mov     w6, #0x22
    tst     w1, w6                           // either Shift
    cset    w3, ne
    sub     w4, w19, #4                         // a letter: Caps Lock flips Shift
    cmp     w4, #26
    b.hs    2f
    LA      x5, caps
    ldr     x5, [x5]
    eor     w3, w3, w5
2:  LA      x4, keymap_lo
    LA      x5, keymap_hi
    cmp     w3, #0
    csel    x4, x5, x4, ne
    ldrb    w20, [x4, x19]
    cbz     w20, 9f
    mov     w6, #0x11
    tst     w1, w6                           // either Ctrl: letters give 1..26
    b.eq    3f
    sub     w4, w19, #4
    cmp     w4, #26
    b.hs    3f
    and     w20, w20, #0x1F
3:  mov     x0, x20
    bl      q_push
    LA      x0, rep_char                        // start repeating it
    str     x20, [x0]
    LA      x0, rep_usage
    str     x19, [x0]
    LA      x0, rep_dev
    str     x21, [x0]
    MOV32   x0, DELAY_US
    bl      ticks
    isb
    mrs     x1, cntpct_el0
    add     x0, x0, x1
    LA      x1, rep_due
    str     x0, [x1]
9:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// q_push(w0): queue a character (dropped if full). Leaf.
q_push:
    LA      x1, q_head
    ldp     x2, x3, [x1]                        // head (next write), tail (next read)
    add     x4, x2, #1
    and     x4, x4, #(QSIZE - 1)
    cmp     x4, x3
    b.eq    1f
    LA      x5, queue
    strb    w0, [x5, x2]
    str     x4, [x1]
1:  ret

// q_pop() -> x0 = a character, or -1. Leaf.
q_pop:
    LA      x1, q_head
    ldp     x2, x3, [x1]
    cmp     x2, x3
    b.eq    1f
    LA      x5, queue
    ldrb    w0, [x5, x3]
    add     x3, x3, #1
    and     x3, x3, #(QSIZE - 1)
    str     x3, [x1, #8]
    ret
1:  mov     x0, #-1
    ret

    .section .rodata
// HID usage -> ASCII, US layout, without and with Shift (0: no character)
keymap_lo:
    .byte   0x00, 0x00, 0x00, 0x00, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x6b, 0x6c   // 0x00
    .byte   0x6d, 0x6e, 0x6f, 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x31, 0x32   // 0x10
    .byte   0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x30, 0x0d, 0x1b, 0x7f, 0x09, 0x20, 0x2d, 0x3d, 0x5b   // 0x20
    .byte   0x5d, 0x5c, 0x23, 0x3b, 0x27, 0x60, 0x2c, 0x2e, 0x2f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00   // 0x30
    .byte   0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00   // 0x40
    .byte   0x00, 0x00, 0x00, 0x00, 0x2f, 0x2a, 0x2d, 0x2b, 0x0d, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37   // 0x50
    .byte   0x38, 0x39, 0x30, 0x2e   // 0x60
keymap_hi:
    .byte   0x00, 0x00, 0x00, 0x00, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c   // 0x00
    .byte   0x4d, 0x4e, 0x4f, 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x21, 0x40   // 0x10
    .byte   0x23, 0x24, 0x25, 0x5e, 0x26, 0x2a, 0x28, 0x29, 0x0d, 0x1b, 0x7f, 0x09, 0x20, 0x5f, 0x2b, 0x7b   // 0x20
    .byte   0x7d, 0x7c, 0x7e, 0x3a, 0x22, 0x7e, 0x3c, 0x3e, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00   // 0x30
    .byte   0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00   // 0x40
    .byte   0x00, 0x00, 0x00, 0x00, 0x2f, 0x2a, 0x2d, 0x2b, 0x0d, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37   // 0x50
    .byte   0x38, 0x39, 0x30, 0x2e   // 0x60

s_ready:    .asciz "usb: keyboard at address "
s_ready2:   .asciz " is ready for typing\n"

    .bss
    .balign 8
kstate:     .skip MAXDEV * KSIZE
report:     .skip 16
q_head:     .skip 8
q_tail:     .skip 8
queue:      .skip QSIZE
    .balign 8
next_poll:  .skip 8
rep_char:   .skip 8
rep_usage:  .skip 8
rep_dev:    .skip 8
rep_due:    .skip 8
caps:       .skip 8
