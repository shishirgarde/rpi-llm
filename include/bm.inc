// bm.inc - bare-metal Raspberry Pi 3 (BCM2837): addresses and helper macros.
//
// Peripherals as the ARM cores see them (bus address 0x7Exxxxxx).

    .equ PERIPH_BASE,   0x3F000000

    // GPIO
    .equ GPIO_BASE,     0x3F200000
    .equ GPFSEL1,       0x04            // function select, GPIO 10..19
    .equ GPPUD,         0x94            // pull-up/down control
    .equ GPPUDCLK0,     0x98            // pull-up/down clock, GPIO 0..31

    // PL011 UART0 (on GPIO 14/15 with dtoverlay=disable-bt; qemu's serial 0)
    .equ UART0_BASE,    0x3F201000
    .equ UART_DR,       0x00
    .equ UART_FR,       0x18
    .equ UART_IBRD,     0x24
    .equ UART_FBRD,     0x28
    .equ UART_LCRH,     0x2C
    .equ UART_CR,       0x30
    .equ UART_IMSC,     0x38
    .equ UART_ICR,      0x44
    .equ FR_RXFE,       (1 << 4)        // receive FIFO empty
    .equ FR_TXFF,       (1 << 5)        // transmit FIFO full

    // stacks: one per core, in .bss
    .equ STACK_SIZE,    (64 * 1024)
    .equ N_CORES,       4

// Load the address of a symbol (PC-relative, +-4 GiB).
.macro LA reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
.endm

// reg = a 32-bit constant
.macro MOV32 reg, val
    movz    \reg, #((\val) & 0xFFFF)
    movk    \reg, #(((\val) >> 16) & 0xFFFF), lsl #16
.endm
