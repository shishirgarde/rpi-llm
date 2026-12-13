// main.s - kmain: banner, then a small console on the UART.
//
// Everything printed goes to the serial port and the HDMI console; typing
// comes from the serial port or a USB keyboard. A line that starts with '/'
// is a command (the table below; /help lists them); any other line is a
// message to the model (chat_turn, llm.s).

    .include "bm.inc"

    .equ LINE_CAP, 256
    .equ SPEED_BUF, 0x1000000                   // 16 MiB up: free RAM, read only

    .text
    .global kmain
kmain:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      uart_init
    bl      fb_init                             // HDMI console, if there is a screen
    LA      x0, s_banner
    bl      uart_puts
    bl      cmd_el
    bl      print_mmu
    bl      smp_start                           // cores 1-3 (after fb_init's remap)
    bl      cmd_screen
    bl      usb_init                            // finds and lists the USB devices
    bl      kbd_init                            // and gets keyboards ready
    bl      model_setup                         // the model, from the initramfs
    bl      ui_start                            // the screen's layout: the chat box
    bl      chat_hello
1:  LA      x0, s_prompt
    bl      uart_puts
    LA      x0, line
    mov     x1, #LINE_CAP
    bl      read_line
    LA      x0, line
    ldrb    w1, [x0]
    cbz     w1, 1b                              // empty line
    cmp     w1, #'/'
    b.eq    11f
    bl      chat_turn                           // anything else: to the model
    bl      ui_refresh
    b       1b
11: LA      x19, commands
2:  ldp     x20, x21, [x19], #16                // name, handler
    cbz     x20, 3f
    LA      x0, line + 1
    mov     x1, x20
    bl      str_word
    cbz     x0, 2b
    blr     x21                                 // (x0 = the rest of the line)
    bl      ui_refresh
    b       1b
3:  LA      x0, s_unknown
    bl      uart_puts
    LA      x0, line
    bl      uart_puts
    LA      x0, s_try_help
    bl      uart_puts
    b       1b

// read_line(x0 = buf, x1 = cap): echo while typing; Enter (CR or LF) ends
// the line, Backspace / DEL removes a character (all of a UTF-8 one).
// NUL-terminated.
read_line:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    sub     x20, x1, #1                         // room for the NUL
    mov     x21, #0                             // length
1:  bl      con_getc                            // serial or USB keyboard
    cmp     w0, #'\r'
    b.eq    4f
    cmp     w0, #'\n'
    b.eq    4f
    cmp     w0, #0x7F
    b.eq    2f
    cmp     w0, #8
    b.eq    2f
    cmp     w0, #0x20                           // other control characters: ignored
    b.lo    1b                                  // (bytes from 0x80 up: UTF-8, kept)
    cmp     x21, x20
    b.hs    1b                                  // full
    strb    w0, [x19, x21]
    add     x21, x21, #1
    bl      uart_putc
    b       1b
2:  cbz     x21, 1b
21: sub     x21, x21, #1                        // a whole UTF-8 character
    ldrb    w1, [x19, x21]
    and     w1, w1, #0xC0
    cmp     w1, #0x80                           // a continuation byte: go on
    b.ne    22f
    cbnz    x21, 21b
22: LA      x0, s_rubout
    bl      uart_puts
    b       1b
4:  strb    wzr, [x19, x21]
    LA      x0, s_nl
    bl      uart_puts
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// str_eq(x0, x1) -> x0 = 1 if the NUL-terminated strings are equal. Leaf.
str_eq:
1:  ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    2f
    cbnz    w2, 1b
    mov     x0, #1
    ret
2:  mov     x0, #0
    ret

// str_word(x0 = line, x1 = command name) -> x0 = the arguments (after the
// name and one space; may be empty) if the line starts with that word, else 0.
// Leaf.
str_word:
1:  ldrb    w3, [x1], #1
    ldrb    w2, [x0]
    cbz     w3, 2f
    cmp     w2, w3
    b.ne    3f
    add     x0, x0, #1
    b       1b
2:  cbz     w2, 4f                              // just the word
    cmp     w2, #' '
    b.ne    3f
    add     x0, x0, #1
4:  ret
3:  mov     x0, #0
    ret

code_ret:
    ret

// --- commands ---------------------------------------------------------------

cmd_help:
    LA      x0, s_help
    b       uart_puts

cmd_el:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    LA      x0, s_el
    bl      uart_puts
    mrs     x0, CurrentEL
    lsr     x0, x0, #2
    bl      uart_dec
    LA      x0, s_started
    bl      uart_puts
    LA      x0, boot_el
    ldr     x0, [x0]
    bl      uart_dec
    LA      x0, s_core
    bl      uart_puts
    mrs     x0, mpidr_el1
    and     x0, x0, #0xFF
    bl      uart_dec
    LA      x0, s_nl
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    ret

// what SCTLR_EL1 says is on
print_mmu:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    LA      x0, s_mmu_off
    mrs     x1, sctlr_el1
    mov     x2, #0x1005                         // M, C and I
    and     x1, x1, x2
    cmp     x1, x2
    LA      x1, s_mmu_on
    csel    x0, x1, x0, eq
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    ret

cmd_mem:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    LA      x0, s_image
    bl      uart_puts
    LA      x0, _start
    bl      uart_hex
    LA      x0, s_dots
    bl      uart_puts
    LA      x0, __end
    bl      uart_hex
    LA      x0, s_open
    bl      uart_puts
    LA      x0, __end
    LA      x1, _start
    sub     x0, x0, x1
    bl      uart_dec
    LA      x0, s_bytes
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    ret

// Each line of prot_table: try an access, compare with what must happen.
cmd_prot:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    LA      x19, prot_table
1:  ldp     x20, x21, [x19], #32                // description, probe
    cbz     x20, 2f
    LA      x0, s_indent
    bl      uart_puts
    mov     x0, x20
    bl      uart_puts
    ldur    x0, [x19, #-16]                     // address
    blr     x21
    mov     x20, x0
    ldur    x21, [x19, #-8]                     // expected result
    LA      x0, s_blocked
    LA      x1, s_allowed
    cmp     x20, #0
    csel    x0, x0, x1, eq
    bl      uart_puts
    LA      x0, s_ok
    LA      x1, s_wrong
    cmp     x20, x21
    csel    x0, x0, x1, eq
    bl      uart_puts
    b       1b
2:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

cmd_speed:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    LA      x0, s_sp_small
    bl      uart_puts
    mov     x0, #SPEED_BUF
    mov     x1, #(16 << 10)
    mov     x2, #1024
    bl      read_speed
    bl      uart_dec
    LA      x0, s_sp_large
    bl      uart_puts
    mov     x0, #SPEED_BUF
    mov     x1, #(8 << 20)
    mov     x2, #2
    bl      read_speed
    bl      uart_dec
    LA      x0, s_sp_end
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    ret

// screen: "screen 640x480, 80x48 characters" or "screen: none"
cmd_screen:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    bl      fb_info
    stp     x2, x3, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    cbnz    x0, 1f
    LA      x0, s_noscreen
    bl      uart_puts
    b       2f
1:  LA      x0, s_screen
    bl      uart_puts
    mov     x0, x19
    bl      uart_dec
    mov     w0, #'x'
    bl      uart_putc
    mov     x0, x20
    bl      uart_dec
    LA      x0, s_comma
    bl      uart_puts
    ldr     x0, [sp, #32]
    bl      uart_dec
    mov     w0, #'x'
    bl      uart_putc
    ldr     x0, [sp, #40]
    bl      uart_dec
    LA      x0, s_chars
    bl      uart_puts
2:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

cmd_brk:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    brk     #0x42
    LA      x0, s_back
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    ret

    .section .rodata
    .balign 8
commands:
    .quad s_c_help, cmd_help
    .quad s_c_el, cmd_el
    .quad s_c_mem, cmd_mem
    .quad s_c_screen, cmd_screen
    .quad s_c_usb, usb_list
    .quad s_c_model, cmd_model
    .quad s_c_gen, cmd_gen
    .quad s_c_cores, cmd_cores
    .quad s_c_reset, cmd_reset
    .quad s_c_max, cmd_max
    .quad s_c_verbose, cmd_verbose
    .quad s_c_prot, cmd_prot
    .quad s_c_speed, cmd_speed
    .quad s_c_brk, cmd_brk
    .quad 0, 0
prot_table:                                     // description, probe, address, 1 = must work
    .quad s_p_null, probe_read, 0, 0
    .quad s_p_past, probe_read, 0x80000000, 0
    .quad s_p_wcode, probe_write, kmain, 0
    .quad s_p_wconst, probe_write, s_banner, 0
    .quad s_p_xdata, probe_exec, data_ret, 0
    .quad s_p_xconst, probe_exec, const_ret, 0
    .quad s_p_rcode, probe_read, kmain, 1
    .quad s_p_wdata, probe_write, data_ret, 1
    .quad s_p_xcode, probe_exec, code_ret, 1
    .quad 0, 0, 0, 0
const_ret:  .inst 0xd65f03c0                    // RET, where it must not run
s_p_null:   .asciz "read address 0"
s_p_past:   .asciz "read past the end of memory"
s_p_wcode:  .asciz "write to code"
s_p_wconst: .asciz "write to constants"
s_p_xdata:  .asciz "run data as code"
s_p_xconst: .asciz "run constants as code"
s_p_rcode:  .asciz "read code"
s_p_wdata:  .asciz "write to data"
s_p_xcode:  .asciz "run code"
s_indent:   .asciz "  "
s_blocked:  .asciz ": blocked"
s_allowed:  .asciz ": allowed"
s_ok:       .asciz " (ok)\n"
s_wrong:    .asciz " (WRONG)\n"
s_sp_small: .asciz "reading 16 KB (fits the cache): "
s_sp_large: .asciz " MB/s, 8 MB (does not): "
s_sp_end:   .asciz " MB/s\n"
s_c_prot:   .asciz "prot"
s_c_screen: .asciz "screen"
s_c_usb:    .asciz "usb"
s_c_cores:  .asciz "cores"
s_c_reset:  .asciz "reset"
s_c_max:    .asciz "max"
s_c_verbose: .asciz "verbose"
s_c_model:  .asciz "model"
s_c_gen:    .asciz "gen"
s_screen:   .asciz "screen "
s_noscreen: .asciz "screen: none\n"
s_comma:    .asciz ", "
s_chars:    .asciz " characters\n"
s_c_speed:  .asciz "speed"
s_c_help:   .asciz "help"
s_c_el:     .asciz "el"
s_c_mem:    .asciz "mem"
s_c_brk:    .asciz "brk"
s_banner:   .asciz "\nrpi-llm bare metal (Raspberry Pi 3, AArch64)\n"
s_prompt:   .asciz "\033[36myou>\033[0m "
s_unknown:  .asciz "unknown command: "
s_try_help: .asciz " (try /help)\n"
s_help:
    .ascii  "Type a message to chat with the model (Esc or Ctrl-C stops a reply).\n"
    .ascii  "Commands:\n"
    .ascii  "  /reset      start a new conversation\n"
    .ascii  "  /max [N]    the longest reply, in tokens (512 at boot)\n"
    .ascii  "  /verbose    token ids after each reply (on / off)\n"
    .ascii  "  /gen [-n N] [-v] <text>  continue a text, no chat template\n"
    .ascii  "  /model      the model loaded\n"
    .ascii  "  /cores [N]  how many cores the model uses\n"
    .ascii  "  /help       this list\n"
    .ascii  "  /el /mem /screen /usb /prot /speed /brk   system checks\n"
    .asciz  ""
s_el:       .asciz "running at EL"
s_mmu_on:   .asciz "MMU and caches on\n"
s_mmu_off:  .asciz "MMU or caches OFF\n"
s_started:  .asciz " (entered at EL"
s_core:     .asciz "), core "
s_image:    .asciz "kernel image "
s_dots:     .asciz " .. "
s_open:     .asciz " ("
s_bytes:    .asciz " bytes with .bss and stacks)\n"
s_back:     .asciz "back from the exception handler\n"
s_rubout:   .asciz "\b \b"
s_nl:       .asciz "\n"

    .data
    .balign 4
data_ret:   .inst 0xd65f03c0                    // RET, where it must not run

    .bss
    .balign 16
line:       .skip LINE_CAP
