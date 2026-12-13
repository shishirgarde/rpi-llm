// fb.inc - the screen's state (fbs, fb.s) and palette, for fb.s and ui.s.

    // fbs fields, 8 bytes each
    .equ S_BASE,  0                             // framebuffer address
    .equ S_PITCH, 8                             // bytes per pixel row
    .equ S_W,     16                            // pixels
    .equ S_H,     24
    .equ S_COLS,  32                            // the whole screen, in cells
    .equ S_ROWS,  40
    .equ S_SCALE, 48                            // cell = 8x10 pixels times this
    .equ S_READY, 56                            // 1: there is a screen
    .equ S_PX,    64                            // the console pane: origin (cells)
    .equ S_PY,    72
    .equ S_PC,    80                            // and size
    .equ S_PR,    88
    .equ S_CX,    96                            // cursor, in the pane
    .equ S_CY,    104
    .equ S_FGI,   112                           // current color (palette index)
    .equ S_ESC,   120                           // 0, 1 after ESC, 2 in ESC [ ...
    .equ S_PARAM, 128                           // the number being read
    .equ S_QUIET, 136                           // 1: console output goes to bootlog
    .equ S_LOGN,  144                           // bytes in bootlog
    .equ S_SWAP,  152                           // 1: the buffer is R, G, B in memory
    .equ S_SIZE,  160

    .equ PMAXC,   240                           // pane limits (1920 / 8)
    .equ PMAXR,   108                           // (1080 / 10)
    .equ LOGCAP,  4096

    // palette (0x00RRGGBB): calm, one accent
    .equ C_BG,     0x00141619                   // background
    .equ C_BAR,    0x0022262b                   // header, footer, empty gauges
    .equ C_LINE,   0x00353a41                   // borders
    .equ C_TEXT,   0x00c9cdd2
    .equ C_BRIGHT, 0x00eceef0
    .equ C_DIM,    0x007c828a
    .equ C_ACCENT, 0x007fb5ae                   // soft teal
    .equ C_WARM,   0x00d2b06c                   // muted amber
    .equ C_WARN,   0x00cf7d6c                   // soft red
    .equ C_OK,     0x008db97f                   // soft green

    // palette indices (pal_rgb in fb.s)
    .equ P_TEXT,   0
    .equ P_DIM,    1
    .equ P_ACCENT, 2
    .equ P_WARM,   3
    .equ P_WARN,   4
    .equ P_OK,     5
    .equ P_BRIGHT, 6
    .equ P_LINE,   7
    .equ P_BG,     8
    .equ P_BAR,    9
