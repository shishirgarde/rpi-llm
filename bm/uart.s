// uart.s - PL011 UART0 on GPIO 14 (TX) / 15 (RX), 115200 8N1.
//
// On a real Pi 3 the PL011 drives Bluetooth unless config.txt has
// dtoverlay=disable-bt; with enable_uart=1 the firmware runs its clock at
// 48 MHz, so 115200 baud is IBRD 26, FBRD 3 (48e6 / (16 * 115200) = 26.04).
// qemu's raspi3b connects its first -serial to this UART.
//
// AAPCS64 functions; uart_putc may clobber any of x0-x17.

    .include "bm.inc"

    .text

// uart_init(): pins to ALT0, no pull resistors, 115200 8N1, FIFOs on.
    .global uart_init
uart_init:
    MOV32   x1, UART0_BASE
    str     wzr, [x1, #UART_CR]                 // disable while configuring
    MOV32   x2, GPIO_BASE
    ldr     w3, [x2, #GPFSEL1]
    and     w3, w3, #~(0x3F << 12)              // GPIO 14, 15: bits 12..17
    MOV32   x4, ((4 << 12) | (4 << 15))         // ALT0 = 0b100 for both
    orr     w3, w3, w4
    str     w3, [x2, #GPFSEL1]
    str     wzr, [x2, #GPPUD]                   // pull: none
    mov     x5, #150
1:  subs    x5, x5, #1
    b.ne    1b
    mov     w3, #(1 << 14) | (1 << 15)
    str     w3, [x2, #GPPUDCLK0]
    mov     x5, #150
2:  subs    x5, x5, #1
    b.ne    2b
    str     wzr, [x2, #GPPUDCLK0]
    mov     w3, #0x7FF
    str     w3, [x1, #UART_ICR]                 // clear interrupts
    mov     w3, #26
    str     w3, [x1, #UART_IBRD]
    mov     w3, #3
    str     w3, [x1, #UART_FBRD]
    mov     w3, #0x70                           // 8 bits, FIFO enable
    str     w3, [x1, #UART_LCRH]
    str     wzr, [x1, #UART_IMSC]               // no interrupts
    mov     w3, #0x301                          // UARTEN, TXE, RXE
    str     w3, [x1, #UART_CR]
    ret

// uart_putc(w0 = byte): to the UART, then the screen. Uses x0-x17 (fbcon_putc).
    .global uart_putc
uart_putc:
    MOV32   x1, UART0_BASE
1:  ldr     w2, [x1, #UART_FR]
    tbnz    w2, #5, 1b                          // TX FIFO full
    str     w0, [x1, #UART_DR]
    b       fbcon_putc                          // and on the screen (fb.s)

// uart_getc() -> w0 = byte (waits)
    .global uart_getc
uart_getc:
    MOV32   x1, UART0_BASE
1:  ldr     w2, [x1, #UART_FR]
    tbnz    w2, #4, 1b                          // RX FIFO empty
    ldr     w0, [x1, #UART_DR]
    and     w0, w0, #0xFF
    ret

// uart_puts(x0 = NUL-terminated string); "\n" goes out as "\r\n".
    .global uart_puts
uart_puts:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x0
1:  ldrb    w0, [x19], #1
    cbz     w0, 3f
    cmp     w0, #'\n'
    b.ne    2f
    mov     w0, #'\r'
    bl      uart_putc
    mov     w0, #'\n'
2:  bl      uart_putc
    b       1b
3:  ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// uart_hex(x0): "0x" and the value in hex, without leading zeros.
    .global uart_hex
uart_hex:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     w0, #'0'
    bl      uart_putc
    mov     w0, #'x'
    bl      uart_putc
    mov     x20, #0                             // shift of the first digit shown
    cbz     x19, 1f                             // 0 is "0x0"
    clz     x0, x19
    lsr     x0, x0, #2                          // leading zero digits
    mov     x20, #60
    sub     x20, x20, x0, lsl #2
1:  lsr     x0, x19, x20
    and     w0, w0, #15
    cmp     w0, #10
    add     w1, w0, #'0'
    add     w2, w0, #('a' - 10)
    csel    w0, w1, w2, lo
    bl      uart_putc
    subs    x20, x20, #4
    b.ge    1b
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// uart_dec(x0): unsigned decimal.
    .global uart_dec
uart_dec:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    add     x19, sp, #64                        // up to 20 digits, in [sp+44, sp+64)
    mov     x20, #0
    mov     x2, #10
1:  udiv    x3, x0, x2
    msub    x4, x3, x2, x0
    add     w4, w4, #'0'
    sub     x19, x19, #1
    strb    w4, [x19]
    add     x20, x20, #1
    mov     x0, x3
    cbnz    x0, 1b
2:  ldrb    w0, [x19], #1
    bl      uart_putc
    subs    x20, x20, #1
    b.ne    2b
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
