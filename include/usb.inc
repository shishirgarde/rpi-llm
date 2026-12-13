// usb.inc - USB host (bm/usb.s) definitions shared with bm/kbd.s.

    // endpoint types, PIDs
    .equ T_CTRL,    0
    .equ T_INTR,    3
    .equ PID_DATA0, 0
    .equ PID_DATA1, 2
    .equ PID_SETUP, 3

    // speeds (HPRT encoding)
    .equ SP_HIGH,   0
    .equ SP_FULL,   1
    .equ SP_LOW,    2

    // errors
    .equ E_STALL,   -1
    .equ E_XACT,    -2                          // transaction errors, or no halt
    .equ E_NAK,     -3                          // interrupt IN: no data now
    .equ E_TIMEOUT, -4                          // NAKed for too long

    // device records, indexed by address (0 = the one being enumerated)
    .equ MAXDEV,    16
    .equ DSIZE,     32
    .equ D_ADDR,    0
    .equ D_SPEED,   1
    .equ D_MPS0,    2                           // half
    .equ D_TTHUB,   4                           // split through this hub (0: none)
    .equ D_TTPORT,  5
    .equ D_PARENT,  6                           // 0: on the root port
    .equ D_PORT,    7
    .equ D_DEPTH,   8
    .equ D_NPORTS,  9
    .equ D_CLASS,   10                          // the device's, or its first interface's
    .equ D_SUB,     11
    .equ D_PROTO,   12
    .equ D_CONFIG,  13
    .equ D_EPIN,    14                          // first interface's interrupt IN endpoint
    .equ D_INTERVAL, 15
    .equ D_VID,     16                          // half
    .equ D_PID,     18                          // half
    .equ D_EPMPS,   20                          // half
    .equ D_IFNUM,   22
