// usb.s - USB host on the Pi 3's DWC2 (Synopsys DesignWare OTG) controller:
// power-up through the firmware, core reset, host mode with DMA, the root
// port, and enumeration of every device behind it, hubs included (the Pi 3B's
// root device is its LAN9514: a high-speed hub plus the Ethernet chip).
//
// Polled, no interrupts, one transaction at a time on channel 0, one packet
// per channel enable. Low/full-speed devices behind a high-speed hub are
// reached with split transactions through that hub's transaction translator
// (the keyboard on a real Pi); qemu's hub is full speed, so qemu never splits
// and that path is untested until it runs on the board.
//
// DMA buffers live in cacheable RAM: cleaned before the controller reads them,
// invalidated after it writes. The controller is given the uncached bus alias.

    .include "bm.inc"
    .include "usb.inc"

    .equ USB_BASE,  0x3F980000
    .equ GAHBCFG,   0x008
    .equ GUSBCFG,   0x00C
    .equ GRSTCTL,   0x010
    .equ GRXFSIZ,   0x024
    .equ GNPTXFSIZ, 0x028
    .equ GSNPSID,   0x040
    .equ GHWCFG2,   0x048
    .equ HPTXFSIZ,  0x100
    .equ HCFG,      0x400
    .equ HFNUM,     0x408
    .equ HPRT,      0x440
    .equ HCCHAR,    0x500                       // channel 0
    .equ HCSPLT,    0x504
    .equ HCINT,     0x508
    .equ HCINTMSK,  0x50C
    .equ HCTSIZ,    0x510
    .equ HCDMA,     0x514
    .equ PCGCCTL,   0xE00

    .equ HPRT_W1C,  0x2E                        // write-1-to-clear bits: never write them back

    // HCINT
    .equ I_DONE,    0
    .equ I_HALT,    1
    .equ I_STALL,   3
    .equ I_NAK,     4
    .equ I_ACK,     5
    .equ I_NYET,    6


    .equ MAXDEPTH,  5
    .equ CFG_CAP,   256                         // configuration descriptor bytes read

    .text
// ---------------------------------------------------------------------------
// delay_us(x0 = microseconds). Leaf, x0-x2.
// ---------------------------------------------------------------------------
    .global delay_us
delay_us:
    mrs     x1, cntfrq_el0
    mul     x0, x0, x1
    MOV32   x2, 1000000
    udiv    x0, x0, x2
    isb
    mrs     x1, cntpct_el0
    add     x0, x0, x1
1:  isb
    mrs     x1, cntpct_el0
    cmp     x1, x0
    b.lo    1b
    ret

// deadline(x0 = microseconds from now) -> x0 = counter value then. Leaf.
    .global deadline
deadline:
    mrs     x1, cntfrq_el0
    mul     x0, x0, x1
    MOV32   x2, 1000000
    udiv    x0, x0, x2
    isb
    mrs     x1, cntpct_el0
    add     x0, x0, x1
    ret

// past(x0 = deadline) -> flags: hs when it has passed. Leaf, x1.
.macro PAST reg
    isb
    mrs     x1, cntpct_el0
    cmp     x1, \reg
.endm

.macro DELAY_MS ms
    MOV32   x0, (\ms * 1000)
    bl      delay_us
.endm

// wait_clear(x0 = register address, w1 = bit mask, x2 = microseconds)
//   -> x0 = 1 if all mask bits cleared in time. Leaf.
wait_clear:
    mov     x3, x0
    mov     w4, w1
    mov     x0, x2
    mrs     x5, cntfrq_el0
    mul     x0, x0, x5
    MOV32   x5, 1000000
    udiv    x0, x0, x5
    isb
    mrs     x5, cntpct_el0
    add     x5, x5, x0
1:  ldr     w0, [x3]
    tst     w0, w4
    b.eq    2f
    isb
    mrs     x6, cntpct_el0
    cmp     x6, x5
    b.lo    1b
    mov     x0, #0
    ret
2:  mov     x0, #1
    ret

// ---------------------------------------------------------------------------
// usb_init() -> x0 = number of devices found (prints what it finds).
// ---------------------------------------------------------------------------
    .global usb_init
usb_init:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    // power on the USB controller (firmware device 3)
    LA      x0, mbox_usb
    LA      x1, msg_power
    mov     x2, #8
1:  ldr     w3, [x1], #4
    str     w3, [x0], #4
    subs    x2, x2, #1
    b.ne    1b
    LA      x0, mbox_usb
    bl      mbox_call
    cbz     x0, 80f
    LA      x0, mbox_usb
    ldr     w1, [x0, #24]
    tbz     w1, #0, 80f                         // not on
    tbnz    w1, #1, 80f                         // no such device
    MOV32   x19, USB_BASE
    ldr     w0, [x19, #GSNPSID]
    lsr     w0, w0, #16
    mov     w1, #0x4F54                         // "OT": a DWC2 core
    cmp     w0, w1
    b.ne    81f
    // core setup
    ldr     w0, [x19, #GAHBCFG]
    bic     w0, w0, #1                          // global interrupt off
    str     w0, [x19, #GAHBCFG]
    ldr     w0, [x19, #GUSBCFG]
    bic     w0, w0, #(1 << 20)                  // ULPI external VBUS drive off
    bic     w0, w0, #(1 << 22)                  // TermSel DL pulse off
    str     w0, [x19, #GUSBCFG]
    bl      core_reset
    cbz     x0, 82f
    ldr     w0, [x19, #GUSBCFG]
    bic     w0, w0, #(1 << 4)                   // UTMI+ PHY ...
    bic     w0, w0, #(1 << 3)                   // ... 8 bits wide
    bic     w0, w0, #(3 << 8)                   // no HNP / SRP
    str     w0, [x19, #GUSBCFG]
    ldr     w0, [x19, #GAHBCFG]
    orr     w0, w0, #(1 << 5)                   // DMA
    str     w0, [x19, #GAHBCFG]
    // host
    str     wzr, [x19, #PCGCCTL]
    ldr     w0, [x19, #HCFG]
    bic     w0, w0, #3                          // PHY clock 30/60 MHz
    str     w0, [x19, #HCFG]
    mov     w0, #1024
    str     w0, [x19, #GRXFSIZ]
    MOV32   x0, ((1024 << 16) | 1024)
    str     w0, [x19, #GNPTXFSIZ]
    MOV32   x0, ((1024 << 16) | 2048)
    str     w0, [x19, #HPTXFSIZ]
    mov     w0, #((0x10 << 6) | (1 << 5))       // flush all TX FIFOs
    str     w0, [x19, #GRSTCTL]
    add     x0, x19, #GRSTCTL
    mov     w1, #(1 << 5)
    mov     x2, #10000
    bl      wait_clear
    mov     w0, #(1 << 4)                       // flush the RX FIFO
    str     w0, [x19, #GRSTCTL]
    add     x0, x19, #GRSTCTL
    mov     w1, #(1 << 4)
    mov     x2, #10000
    bl      wait_clear
    bl      halt_channels
    // port power
    ldr     w0, [x19, #HPRT]
    tbnz    w0, #12, 2f
    mov     w1, #HPRT_W1C
    bic     w0, w0, w1
    orr     w0, w0, #(1 << 12)
    str     w0, [x19, #HPRT]
2:  // wait up to 1 s for a device on the root port
    MOV32   x0, 1000000
    bl      deadline
    mov     x20, x0
3:  ldr     w0, [x19, #HPRT]
    tbnz    w0, #0, 4f
    PAST    x20
    b.lo    3b
    LA      x0, s_nothing
    bl      uart_puts
    mov     x0, #0
    b       90f
4:  DELAY_MS 100                                // debounce
    ldr     w0, [x19, #HPRT]                    // reset the port: 50 ms
    mov     w1, #HPRT_W1C
    bic     w0, w0, w1
    orr     w0, w0, #(1 << 8)
    str     w0, [x19, #HPRT]
    DELAY_MS 50
    ldr     w0, [x19, #HPRT]
    mov     w1, #HPRT_W1C
    bic     w0, w0, w1
    bic     w0, w0, #(1 << 8)
    str     w0, [x19, #HPRT]
    DELAY_MS 20
    ldr     w0, [x19, #HPRT]
    tbz     w0, #2, 83f                         // not enabled
    ubfx    w2, w0, #17, #2                     // speed
    LA      x0, usb_next
    mov     w1, #1
    str     w1, [x0]
    mov     x0, #0                              // parent: root port
    mov     x1, #0
    mov     x3, #0                              // no split
    mov     x4, #0
    mov     x5, #0                              // depth
    bl      enumerate
    tbz     x0, #63, 5f
    mov     x1, x0
    mov     x0, #0
    mov     x2, #0
    bl      report_fail
5:  bl      usb_list
    LA      x0, usb_count
    ldr     x0, [x0]
    b       90f
80: LA      x0, s_nopower
    b       89f
81: LA      x0, s_nocore
    b       89f
82: LA      x0, s_noreset
    b       89f
83: LA      x0, s_noport
89: bl      uart_puts
    mov     x0, #0
90: ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// core_reset() -> x0 = 1 if done. Uses x19 = USB_BASE.
core_reset:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    MOV32   x0, 100000                          // AHB master idle
    bl      deadline
    mov     x2, x0
1:  ldr     w0, [x19, #GRSTCTL]
    tbnz    w0, #31, 2f
    PAST    x2
    b.lo    1b
    mov     x0, #0
    b       9f
2:  orr     w0, w0, #1                          // soft reset
    str     w0, [x19, #GRSTCTL]
    add     x0, x19, #GRSTCTL
    mov     w1, #1
    MOV32   x2, 100000
    bl      wait_clear
    cbz     x0, 9f
    DELAY_MS 100
    mov     x0, #1
9:  ldp     x29, x30, [sp], #16
    ret

// halt_channels(): disable every host channel (they may be left running).
halt_channels:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x20, [sp, #16]
    ldr     w0, [x19, #GHWCFG2]
    ubfx    w20, w0, #14, #4
    add     w20, w20, #1                        // channels
    mov     x3, #0
1:  add     x4, x19, #HCCHAR
    add     x4, x4, x3, lsl #5
    ldr     w0, [x4]
    bic     w0, w0, #(1 << 31)
    bic     w0, w0, #(1 << 15)
    orr     w0, w0, #(1 << 30)
    str     w0, [x4]
    add     x3, x3, #1
    cmp     x3, x20
    b.lo    1b
    mov     x3, #0
2:  add     x4, x19, #HCCHAR
    add     x4, x4, x3, lsl #5
    ldr     w0, [x4]
    bic     w0, w0, #(1 << 15)
    orr     w0, w0, #(3 << 30)
    str     w0, [x4]
    str     x3, [sp, #24]
    mov     x0, x4
    mov     w1, #(1 << 31)
    mov     x2, #10000
    bl      wait_clear
    ldr     x3, [sp, #24]
    add     x3, x3, #1
    cmp     x3, x20
    b.lo    2b
    ldr     x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ---------------------------------------------------------------------------
// usb_packet(x0 = device record, w1 = endpoint, w2 = type, w3 = direction
// (1 = IN), w4 = PID, x5 = buffer, w6 = length (<= max packet), w7 = max
// packet) -> x0 = bytes moved, or an error (E_*).
// One packet; NAKs are retried for up to a second (except interrupt IN).
// ---------------------------------------------------------------------------
    .global usb_packet
usb_packet:
    stp     x29, x30, [sp, #-128]!             // locals at 96, 104, 112
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     w20, w1
    mov     w21, w2
    mov     w22, w3
    mov     w23, w4
    mov     x24, x5
    mov     w25, w6
    MOV32   x27, USB_BASE
    // OUT: into the DMA buffer
    LA      x0, dma_buf
    cbnz    w22, 2f
    mov     x1, #0
1:  cmp     w1, w25
    b.hs    2f
    ldrb    w2, [x24, x1]
    strb    w2, [x0, x1]
    add     x1, x1, #1
    b       1b
2:  mov     x1, #0                              // clean + invalidate its lines
3:  add     x2, x0, x1
    dc      civac, x2
    add     x1, x1, #64
    cmp     x1, #512
    b.lo    3b
    dsb     sy
    // HCCHAR (enable added later)
    and     w26, w7, #0x7FF
    orr     w26, w26, w20, lsl #11
    orr     w26, w26, w22, lsl #15
    ldrb    w0, [x19, #D_SPEED]
    cmp     w0, #SP_LOW
    b.ne    4f
    orr     w26, w26, #(1 << 17)
4:  orr     w26, w26, w21, lsl #18
    orr     w26, w26, #(1 << 20)                // one transaction per frame
    ldrb    w0, [x19, #D_ADDR]
    orr     w26, w26, w0, lsl #22
    // HCSPLT
    mov     w28, #0
    ldrb    w0, [x19, #D_TTHUB]
    cbz     w0, 5f
    ldrb    w1, [x19, #D_TTPORT]
    orr     w28, w1, w0, lsl #7
    orr     w28, w28, #(3 << 14)                // all of the payload
    orr     w28, w28, #(1 << 31)
5:  MOV32   x0, 1000000                         // NAK patience
    bl      deadline
    str     x0, [sp, #96]
    str     xzr, [sp, #104]                     // error retries
start:                                          // (start split, or the only stage)
    bic     w28, w28, #(1 << 16)
    mov     x0, #0
    str     x0, [sp, #112]                      // complete-split NYETs
again:
    mov     w0, #0x7FF
    str     w0, [x27, #HCINT]
    str     w0, [x27, #HCINTMSK]
    mov     w0, w25
    orr     w0, w0, #(1 << 19)                  // one packet
    orr     w0, w0, w23, lsl #29
    str     w0, [x27, #HCTSIZ]
    LA      x0, dma_buf
    orr     w0, w0, #0xC0000000
    str     w0, [x27, #HCDMA]
    str     w28, [x27, #HCSPLT]
    mov     w0, w26
    cmp     w21, #T_INTR
    b.ne    6f
    ldr     w1, [x27, #HFNUM]
    tbnz    w1, #0, 6f
    orr     w0, w0, #(1 << 29)                  // send in the next (odd) frame
6:  orr     w0, w0, #(1 << 31)
    str     w0, [x27, #HCCHAR]
    MOV32   x0, 100000                          // wait for the halt
    bl      deadline
    mov     x2, x0
7:  ldr     w0, [x27, #HCINT]
    tbnz    w0, #I_HALT, 8f
    PAST    x2
    b.lo    7b
    ldr     w0, [x27, #HCCHAR]                  // stuck: disable it
    orr     w0, w0, #(3 << 30)
    str     w0, [x27, #HCCHAR]
    mov     x0, #E_XACT
    b       99f
8:  // w0 = HCINT
    tbz     w28, #31, 10f                       // no split
    tbnz    w28, #16, 10f                       // complete split: as normal
    tbnz    w0, #I_ACK, 9f
    tbnz    w0, #I_NAK, 30f
    tbnz    w0, #I_STALL, 20f
    b       40f
9:  orr     w28, w28, #(1 << 16)                // start split taken: now complete it
    cmp     w21, #T_INTR
    b.ne    again
    mov     x0, #125                            // periodic: not before the next microframe
    bl      delay_us
    b       again
10: tbnz    w0, #I_DONE, 50f
    tbnz    w0, #I_STALL, 20f
    tbz     w28, #16, 11f
    tbz     w0, #I_NYET, 11f
    ldr     x1, [sp, #112]                      // NYET: the hub is not done; ask again
    add     x1, x1, #1
    str     x1, [sp, #112]
    cmp     x1, #50
    b.hs    30f                                 // too many: treat it as a NAK
    mov     x0, #125
    bl      delay_us
    b       again
11: tbnz    w0, #I_NAK, 30f
    b       40f
20: mov     x0, #E_STALL
    b       99f
30: cmp     w21, #T_INTR                        // NAK
    b.ne    31f
    mov     x0, #E_NAK
    b       99f
31: ldr     x0, [sp, #96]
    PAST    x0
    b.hs    32f
    mov     x0, #100
    bl      delay_us
    b       start
32: mov     x0, #E_TIMEOUT
    b       99f
40: ldr     x1, [sp, #104]                      // transaction error: retry a few times
    add     x1, x1, #1
    str     x1, [sp, #104]
    cmp     x1, #3
    b.hs    41f
    mov     x0, #1000
    bl      delay_us
    b       start
41: mov     x0, #E_XACT
    b       99f
50: mov     x0, x25                             // done
    cbz     w22, 99f
    ldr     w1, [x27, #HCTSIZ]
    and     w1, w1, #0x7FFFF                    // bytes not received
    sub     w25, w25, w1
    LA      x0, dma_buf
    mov     x1, #0
51: add     x2, x0, x1
    dc      ivac, x2
    add     x1, x1, #64
    cmp     x1, #512
    b.lo    51b
    dsb     sy
    mov     x1, #0
52: cmp     w1, w25
    b.hs    53f
    ldrb    w2, [x0, x1]
    strb    w2, [x24, x1]
    add     x1, x1, #1
    b       52b
53: mov     x0, x25
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #128
    ret

// ---------------------------------------------------------------------------
// usb_control(x0 = device record, w1 = bmRequestType | bRequest << 8 |
// wValue << 16, w2 = wIndex | wLength << 16, x3 = data buffer)
//   -> x0 = data bytes moved, or an error.
// ---------------------------------------------------------------------------
    .global usb_control
usb_control:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    str     x25, [sp, #64]
    mov     x19, x0
    mov     x20, x3
    lsr     w21, w2, #16                        // wLength
    ubfx    w22, w1, #7, #1                     // direction of the data stage
    LA      x5, setup_pkt
    str     w1, [x5]
    str     w2, [x5, #4]
    mov     w1, #0                              // SETUP
    mov     w2, #T_CTRL
    mov     w3, #0
    mov     w4, #PID_SETUP
    mov     w6, #8
    ldrh    w7, [x19, #D_MPS0]
    bl      usb_packet
    tbnz    x0, #63, 9f
    mov     w23, #0                             // done
    mov     w24, #PID_DATA1
1:  cmp     w23, w21                            // DATA stage
    b.hs    3f
    sub     w6, w21, w23
    ldrh    w7, [x19, #D_MPS0]
    cmp     w6, w7
    csel    w6, w6, w7, lo
    mov     w25, w6
    mov     x0, x19
    mov     w1, #0
    mov     w2, #T_CTRL
    mov     w3, w22
    mov     w4, w24
    add     x5, x20, x23
    bl      usb_packet
    tbnz    x0, #63, 9f
    add     w23, w23, w0
    eor     w24, w24, #PID_DATA1
    cmp     w0, w25
    b.lo    3f                                  // short packet: the end
    b       1b
3:  cmp     w21, #0                             // STATUS stage: the other way, empty, DATA1
    eor     w3, w22, #1
    mov     w4, #1
    csel    w3, w4, w3, eq
    mov     x0, x19
    mov     w1, #0
    mov     w2, #T_CTRL
    mov     w4, #PID_DATA1
    mov     x5, x20
    mov     w6, #0
    ldrh    w7, [x19, #D_MPS0]
    bl      usb_packet
    tbnz    x0, #63, 9f
    mov     x0, x23
9:  ldr     x25, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// dev_rec(x0 = address) -> x0 = its record. Leaf.
    .global usb_device
usb_device:
    LA      x1, devices
    add     x0, x1, x0, lsl #5
    ret

// ---------------------------------------------------------------------------
// enumerate(x0 = parent hub address (0: root port), x1 = port, x2 = speed,
// x3 = split hub, x4 = split port, x5 = depth) -> x0 = new address, or an
// error. Gives the device an address, reads its descriptors, configures it,
// and sets up hubs (which enumerate their own ports: recursion).
// ---------------------------------------------------------------------------
enumerate:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x21, x0                             // parent
    mov     x22, x1                             // port
    mov     x23, x5                             // depth
    LA      x19, devices                        // record 0: address 0
    stp     xzr, xzr, [x19]
    stp     xzr, xzr, [x19, #16]
    strb    w2, [x19, #D_SPEED]
    strb    w3, [x19, #D_TTHUB]
    strb    w4, [x19, #D_TTPORT]
    mov     w0, #8
    strh    w0, [x19, #D_MPS0]
    // first 8 bytes of the device descriptor: the control packet size
    mov     x0, x19
    MOV32   x1, (0x80 | (6 << 8) | (0x0100 << 16))
    MOV32   x2, (8 << 16)
    LA      x3, desc_buf
    bl      usb_control
    tbnz    x0, #63, 98f
    cmp     x0, #8
    b.lo    97f
    LA      x3, desc_buf
    ldrb    w0, [x3, #7]
    cmp     w0, #8
    b.lo    97f
    strh    w0, [x19, #D_MPS0]
    // an address
    LA      x0, usb_next
    ldr     w20, [x0]
    cmp     w20, #MAXDEV
    b.hs    96f
    add     w1, w20, #1
    str     w1, [x0]
    mov     x0, x19
    mov     w1, #(5 << 8)                       // SET_ADDRESS
    orr     w1, w1, w20, lsl #16
    mov     w2, #0
    LA      x3, desc_buf
    bl      usb_control
    tbnz    x0, #63, 98f
    DELAY_MS 10
    mov     x0, x20                             // the record from now on
    bl      usb_device
    ldp     x1, x2, [x19]
    stp     x1, x2, [x0]
    ldp     x1, x2, [x19, #16]
    stp     x1, x2, [x0, #16]
    mov     x19, x0
    strb    w20, [x19, #D_ADDR]
    strb    w21, [x19, #D_PARENT]
    strb    w22, [x19, #D_PORT]
    strb    w23, [x19, #D_DEPTH]
    // the whole device descriptor
    mov     x0, x19
    MOV32   x1, (0x80 | (6 << 8) | (0x0100 << 16))
    MOV32   x2, (18 << 16)
    LA      x3, desc_buf
    bl      usb_control
    tbnz    x0, #63, 98f
    cmp     x0, #18
    b.lo    97f
    LA      x3, desc_buf
    ldrh    w0, [x3, #8]
    strh    w0, [x19, #D_VID]
    ldrh    w0, [x3, #10]
    strh    w0, [x19, #D_PID]
    ldrb    w0, [x3, #4]
    strb    w0, [x19, #D_CLASS]
    ldrb    w0, [x3, #5]
    strb    w0, [x19, #D_SUB]
    ldrb    w0, [x3, #6]
    strb    w0, [x19, #D_PROTO]
    // configuration descriptor: header, then all of it (up to CFG_CAP)
    mov     x0, x19
    MOV32   x1, (0x80 | (6 << 8) | (0x0200 << 16))
    MOV32   x2, (9 << 16)
    LA      x3, desc_buf
    bl      usb_control
    tbnz    x0, #63, 98f
    cmp     x0, #9
    b.lo    97f
    LA      x3, desc_buf
    ldrh    w24, [x3, #2]
    cmp     w24, #CFG_CAP
    mov     w0, #CFG_CAP
    csel    w24, w24, w0, ls
    mov     x0, x19
    MOV32   x1, (0x80 | (6 << 8) | (0x0200 << 16))
    lsl     w2, w24, #16
    LA      x3, desc_buf
    bl      usb_control
    tbnz    x0, #63, 98f
    mov     w24, w0                             // bytes we have
    LA      x3, desc_buf
    ldrb    w0, [x3, #5]
    strb    w0, [x19, #D_CONFIG]
    // walk it: first interface's class and interrupt IN endpoint
    mov     x4, #0                              // offset
    mov     w5, #0                              // 0: before, 1: in, 2: after the first interface
1:  add     x6, x4, #2
    cmp     x6, x24
    b.hi    4f
    ldrb    w6, [x3, x4]                        // bLength
    cbz     w6, 4f
    add     x7, x3, x4
    ldrb    w8, [x7, #1]                        // bDescriptorType
    cmp     w8, #4
    b.ne    2f
    add     w5, w5, #1                          // interface
    cmp     w5, #1
    b.ne    3f
    ldrb    w9, [x7, #2]
    strb    w9, [x19, #D_IFNUM]
    ldrb    w9, [x19, #D_CLASS]
    cbnz    w9, 3f                              // the device's own class wins
    ldrb    w9, [x7, #5]
    strb    w9, [x19, #D_CLASS]
    ldrb    w9, [x7, #6]
    strb    w9, [x19, #D_SUB]
    ldrb    w9, [x7, #7]
    strb    w9, [x19, #D_PROTO]
    b       3f
2:  cmp     w8, #5                              // endpoint of the first interface
    b.ne    3f
    cmp     w5, #1
    b.ne    3f
    ldrb    w9, [x19, #D_EPIN]
    cbnz    w9, 3f
    ldrb    w9, [x7, #2]                        // bEndpointAddress
    tbz     w9, #7, 3f                          // IN only
    ldrb    w10, [x7, #3]
    and     w10, w10, #3
    cmp     w10, #3                             // interrupt
    b.ne    3f
    and     w9, w9, #0xF
    strb    w9, [x19, #D_EPIN]
    ldrb    w9, [x7, #4]
    ldrb    w10, [x7, #5]
    orr     w9, w9, w10, lsl #8
    and     w9, w9, #0x7FF
    strh    w9, [x19, #D_EPMPS]
    ldrb    w9, [x7, #6]
    strb    w9, [x19, #D_INTERVAL]
3:  add     x4, x4, x6
    b       1b
4:  // SET_CONFIGURATION
    mov     x0, x19
    ldrb    w1, [x19, #D_CONFIG]
    lsl     w1, w1, #16
    mov     w2, #(9 << 8)
    orr     w1, w1, w2
    mov     w2, #0
    LA      x3, desc_buf
    bl      usb_control
    tbnz    x0, #63, 98f
    LA      x0, usb_count
    ldr     x1, [x0]
    add     x1, x1, #1
    str     x1, [x0]
    ldrb    w0, [x19, #D_CLASS]
    cmp     w0, #9
    b.ne    5f
    mov     x0, x19
    bl      hub_setup
5:  mov     x0, x20
    b       99f
96: mov     x0, #-5                             // out of addresses
    b       99f
97: mov     x0, #-6                             // short or bad descriptor
    b       99f
98: // x0 = error from a transfer
99: ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// ---------------------------------------------------------------------------
// hub_setup(x0 = hub record): power its ports, then reset and enumerate
// each port with something on it.
// ---------------------------------------------------------------------------
hub_setup:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    ldrb    w20, [x19, #D_ADDR]
    ldrb    w0, [x19, #D_DEPTH]
    cmp     w0, #MAXDEPTH
    b.hs    90f
    mov     x0, x19                             // hub descriptor
    MOV32   x1, (0xA0 | (6 << 8) | (0x2900 << 16))
    MOV32   x2, (71 << 16)
    LA      x3, desc_buf
    bl      usb_control
    tbnz    x0, #63, 90f
    cmp     x0, #7
    b.lo    90f
    LA      x3, desc_buf
    ldrb    w21, [x3, #2]                       // ports
    strb    w21, [x19, #D_NPORTS]
    ldrb    w23, [x3, #5]                       // power-on to power-good, 2 ms units
    mov     w22, #1
1:  cmp     w22, w21                            // SET_FEATURE(PORT_POWER) on each
    b.hi    2f
    mov     x0, x19
    MOV32   x1, (0x23 | (3 << 8) | (8 << 16))
    mov     w2, w22
    LA      x3, desc_buf
    bl      usb_control
    add     w22, w22, #1
    b       1b
2:  mov     w0, #2000
    mul     x0, x23, x0
    MOV32   x1, 100000
    add     x0, x0, x1
    bl      delay_us
    mov     w22, #1
3:  cmp     w22, w21
    b.hi    90f
    mov     w0, w22
    bl      port_status
    tbz     w0, #0, 8f                          // nothing connected
    mov     x0, x19                             // CLEAR_FEATURE(C_PORT_CONNECTION)
    MOV32   x1, (0x23 | (1 << 8) | (16 << 16))
    mov     w2, w22
    LA      x3, desc_buf
    bl      usb_control
    mov     x0, x19                             // SET_FEATURE(PORT_RESET)
    MOV32   x1, (0x23 | (3 << 8) | (4 << 16))
    mov     w2, w22
    LA      x3, desc_buf
    bl      usb_control
    mov     w24, #50                            // up to 500 ms
4:  DELAY_MS 10
    mov     w0, w22
    bl      port_status
    tbnz    w0, #4, 5f                          // still resetting
    tbnz    w0, #20, 6f                         // reset change: done
5:  subs    w24, w24, #1
    b.ne    4b
6:  mov     x0, x19                             // CLEAR_FEATURE(C_PORT_RESET)
    MOV32   x1, (0x23 | (1 << 8) | (20 << 16))
    mov     w2, w22
    LA      x3, desc_buf
    bl      usb_control
    DELAY_MS 10
    mov     w0, w22
    bl      port_status
    tbnz    w0, #1, 7f
    mov     x0, x20                             // not enabled
    mov     x1, x22
    bl      report_disabled
    b       8f
7:  mov     w2, #SP_FULL                        // speed
    mov     w3, #SP_LOW
    tst     w0, #(1 << 9)
    csel    w2, w3, w2, ne
    mov     w3, #SP_HIGH
    tst     w0, #(1 << 10)
    csel    w2, w3, w2, ne
    // split route: none for a high-speed device; else through this hub if
    // it is high speed, else through whatever this hub goes through
    mov     w3, #0
    mov     w4, #0
    cmp     w2, #SP_HIGH
    b.eq    71f
    ldrb    w5, [x19, #D_SPEED]
    cmp     w5, #SP_HIGH
    b.ne    70f
    mov     w3, w20
    mov     w4, w22
    b       71f
70: ldrb    w3, [x19, #D_TTHUB]
    ldrb    w4, [x19, #D_TTPORT]
71: mov     x0, x20
    mov     x1, x22
    ldrb    w5, [x19, #D_DEPTH]
    add     x5, x5, #1
    bl      enumerate
    tbz     x0, #63, 8f
    mov     x1, x0
    mov     x0, x20
    mov     x2, x22
    bl      report_fail_port
8:  add     w22, w22, #1
    b       3b
90: ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// port_status(w0 = port) -> w0 = wPortStatus | wPortChange << 16 of hub x19
// (0 if the request fails).
port_status:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     w2, w0
    orr     w2, w2, #(4 << 16)
    mov     x0, x19
    MOV32   x1, (0xA3 | (0 << 8) | (0 << 16))
    LA      x3, desc_buf
    bl      usb_control
    cmp     x0, #4
    mov     w0, #0
    b.ne    1f
    LA      x3, desc_buf
    ldr     w0, [x3]
1:  ldp     x29, x30, [sp], #16
    ret

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

// report_fail(x0 = hub (0: root port), x1 = error, x2 = port)
report_fail:
report_fail_port:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x1
    mov     x20, x0
    mov     x21, x2
    LA      x0, s_fail
    LA      x1, s_toomany
    cmp     x19, #-5
    csel    x0, x1, x0, eq
    bl      uart_puts
    mov     x0, x20
    mov     x1, x21
    bl      print_where
    LA      x0, s_error
    bl      uart_puts
    neg     x0, x19
    bl      uart_dec
    LA      x0, s_close
    bl      uart_puts
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// report_disabled(x0 = hub, x1 = port)
report_disabled:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    LA      x0, s_disabled
    bl      uart_puts
    mov     x0, x19
    mov     x1, x20
    bl      print_where
    LA      x0, s_nl
    bl      uart_puts
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// print_where(x0 = hub, x1 = port): "root port" or "hub N port P"
print_where:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    cbnz    x19, 1f
    LA      x0, s_root
    bl      uart_puts
    b       2f
1:  LA      x0, s_hub
    bl      uart_puts
    mov     x0, x19
    bl      uart_dec
    LA      x0, s_port
    bl      uart_puts
    mov     x0, x20
    bl      uart_dec
2:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// hex4(w0): four hex digits
hex4:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     w19, w0
    mov     w20, #12
1:  lsr     w0, w19, w20
    and     w0, w0, #15
    cmp     w0, #10
    add     w1, w0, #'0'
    add     w2, w0, #('a' - 10)
    csel    w0, w1, w2, lo
    bl      uart_putc
    subs    w20, w20, #4
    b.ge    1b
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ---------------------------------------------------------------------------
// usb_list(): "usb: N devices", then one line each:
//   "  2:   hub 1 port 1: 0627:0001 full speed, keyboard"
// ---------------------------------------------------------------------------
    .global usb_list
usb_list:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    LA      x0, usb_count
    ldr     x20, [x0]
    cbnz    x20, 1f
    LA      x0, s_nothing
    bl      uart_puts
    b       9f
1:  LA      x0, s_usb
    bl      uart_puts
    mov     x0, x20
    bl      uart_dec
    LA      x0, s_devices
    cmp     x20, #1
    LA      x1, s_device
    csel    x0, x1, x0, eq
    bl      uart_puts
    mov     x21, #1
2:  cmp     x21, #MAXDEV
    b.hs    9f
    mov     x0, x21
    bl      usb_device
    mov     x19, x0
    ldrb    w0, [x19, #D_ADDR]
    cbz     w0, 8f                              // unused
    LA      x0, s_indent
    bl      uart_puts
    mov     x0, x21
    bl      uart_dec
    mov     w0, #':'
    bl      uart_putc
    ldrb    w20, [x19, #D_DEPTH]                // two spaces per level
3:  mov     w0, #' '
    bl      uart_putc
    mov     w0, #' '
    bl      uart_putc
    subs    w20, w20, #1
    b.ge    3b
    ldrb    w0, [x19, #D_PARENT]
    ldrb    w1, [x19, #D_PORT]
    bl      print_where
    LA      x0, s_colon
    bl      uart_puts
    ldrh    w0, [x19, #D_VID]
    bl      hex4
    mov     w0, #':'
    bl      uart_putc
    ldrh    w0, [x19, #D_PID]
    bl      hex4
    mov     w0, #' '
    bl      uart_putc
    LA      x1, speed_names
    ldrb    w0, [x19, #D_SPEED]
    and     w0, w0, #3
    ldr     x0, [x1, x0, lsl #3]
    bl      uart_puts
    LA      x0, s_speed
    bl      uart_puts
    ldrb    w0, [x19, #D_CLASS]
    cmp     w0, #9
    b.ne    4f
    LA      x0, s_hubdesc
    bl      uart_puts
    ldrb    w0, [x19, #D_NPORTS]
    bl      uart_dec
    LA      x0, s_ports
    bl      uart_puts
    b       7f
4:  cmp     w0, #3
    b.ne    6f
    ldrb    w1, [x19, #D_SUB]
    ldrb    w2, [x19, #D_PROTO]
    LA      x0, s_hid
    cmp     w1, #1                              // boot interface
    b.ne    5f
    cmp     w2, #1
    LA      x3, s_keyboard
    csel    x0, x3, x0, eq
    cmp     w2, #2
    LA      x3, s_mouse
    csel    x0, x3, x0, eq
5:  bl      uart_puts
    b       7f
6:  cmp     w0, #8
    b.ne    61f
    LA      x0, s_storage
    bl      uart_puts
    b       7f
61: LA      x0, s_class
    bl      uart_puts
    ldrb    w0, [x19, #D_CLASS]
    bl      uart_hex
7:  LA      x0, s_nl
    bl      uart_puts
8:  add     x21, x21, #1
    b       2b
9:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

    .section .rodata
    .balign 4
msg_power:                                      // firmware: power on device 3 (USB), wait
    .word   32, 0, 0x00028001, 8, 0, 3, 3, 0
    .balign 8
speed_names: .quad s_high, s_full, s_low, s_full
s_high:     .asciz "high"
s_full:     .asciz "full"
s_low:      .asciz "low"
s_speed:    .asciz " speed, "
s_nothing:  .asciz "usb: nothing connected\n"
s_nopower:  .asciz "usb: the firmware did not power the controller\n"
s_nocore:   .asciz "usb: no DWC2 controller\n"
s_noreset:  .asciz "usb: the controller did not reset\n"
s_noport:   .asciz "usb: the root port did not enable\n"
s_fail:     .asciz "usb: no answer from the device on "
s_toomany:  .asciz "usb: out of addresses, skipped the device on "
s_disabled: .asciz "usb: port not enabled after reset: "
s_error:    .asciz " (error -"
s_close:    .asciz ")\n"
s_root:     .asciz "root port"
s_hub:      .asciz "hub "
s_port:     .asciz " port "
s_usb:      .asciz "usb: "
s_devices:  .asciz " devices\n"
s_device:   .asciz " device\n"
s_indent:   .asciz "  "
s_colon:    .asciz ": "
s_hubdesc:  .asciz "hub, "
s_ports:    .asciz " ports"
s_keyboard: .asciz "keyboard"
s_mouse:    .asciz "mouse"
s_hid:      .asciz "HID"
s_storage:  .asciz "storage"
s_class:    .asciz "class "
s_nl:       .asciz "\n"

    .bss
    .balign 64
dma_buf:    .skip 512                           // whole cache lines only
mbox_usb:   .skip 64
desc_buf:   .skip CFG_CAP
setup_pkt:  .skip 8
    .balign 8
usb_next:   .skip 8                             // next free address
    .global usb_count
usb_count:  .skip 8
devices:    .skip MAXDEV * DSIZE
