// io.s - string and output helpers (no libc).
// Calling convention: AAPCS64. x0..x7 args/results, x19..x28 callee-saved.

    .include "sys.inc"

    .text

// str_len(x0 = NUL-terminated string) -> x0 = length in bytes
    .global str_len
    .type   str_len, %function
str_len:
    mov     x1, x0
1:  ldrb    w2, [x1], #1
    cbnz    w2, 1b
    sub     x0, x1, x0
    sub     x0, x0, #1
    ret
    .size   str_len, . - str_len

// str_eq(x0 = a, x1 = b) -> x0 = 1 if the strings are equal, else 0
    .global str_eq
    .type   str_eq, %function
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
    .size   str_eq, . - str_eq

// write_all(x0 = fd, x1 = buf, x2 = len) -> x0 = 0, or a negative errno.
// Retries short writes and EINTR.
    .global write_all
    .type   write_all, %function
write_all:
    mov     x3, x0                  // fd
    mov     x4, x1                  // cursor
    mov     x5, x2                  // bytes left
1:  cbz     x5, 3f
    mov     x0, x3
    mov     x1, x4
    mov     x2, x5
    SYSCALL SYS_write
    cmn     x0, #4                  // -EINTR: try again
    b.eq    1b
    tbnz    x0, #63, 4f             // other error: return it
    cbz     x0, 2f                  // wrote nothing: treat as -EIO
    add     x4, x4, x0
    sub     x5, x5, x0
    b       1b
2:  mov     x0, #-5
    ret
3:  mov     x0, #0
4:  ret
    .size   write_all, . - write_all

// write_str(x0 = fd, x1 = NUL-terminated string) -> x0 as write_all
    .global write_str
    .type   write_str, %function
write_str:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x0, x1
    bl      str_len
    mov     x2, x0
    mov     x0, x19
    mov     x1, x20
    bl      write_all
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
    .size   write_str, . - write_str

// u64_to_dec(x0 = value, x1 = out buffer, at least 20 bytes) -> x0 = digits written.
// No NUL terminator.
    .global u64_to_dec
    .type   u64_to_dec, %function
u64_to_dec:
    sub     sp, sp, #32
    add     x2, sp, #32             // digits are built backwards from here
    mov     x3, #10
1:  udiv    x4, x0, x3
    msub    x5, x4, x3, x0          // x5 = value % 10
    add     w5, w5, #'0'
    strb    w5, [x2, #-1]!
    mov     x0, x4
    cbnz    x0, 1b
    add     x4, sp, #32
    sub     x0, x4, x2              // length
    mov     x6, #0
2:  ldrb    w5, [x2, x6]
    strb    w5, [x1, x6]
    add     x6, x6, #1
    cmp     x6, x0
    b.lo    2b
    add     sp, sp, #32
    ret
    .size   u64_to_dec, . - u64_to_dec

// print_kv(x0 = label, x1 = value): writes "label=value\n" to stdout.
    .global print_kv
    .type   print_kv, %function
print_kv:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x1
    mov     x1, x0
    mov     x0, #STDOUT
    bl      write_str
    // buffer at sp+24 .. sp+47: '=' + up to 20 digits + '\n'
    mov     w2, #'='
    strb    w2, [sp, #24]
    mov     x0, x19
    add     x1, sp, #25
    bl      u64_to_dec
    add     x2, sp, #25
    mov     w3, #10
    strb    w3, [x2, x0]
    add     x2, x0, #2
    add     x1, sp, #24
    mov     x0, #STDOUT
    bl      write_all
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
    .size   print_kv, . - print_kv

// print_ks(x0 = label, x1 = string value): writes "label=value\n" to stdout.
    .global print_ks
    .type   print_ks, %function
print_ks:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x1
    mov     x1, x0
    mov     x0, #STDOUT
    bl      write_str
    mov     x0, #STDOUT
    LA      x1, s_eq
    bl      write_str
    mov     x0, #STDOUT
    mov     x1, x19
    bl      write_str
    mov     x0, #STDOUT
    LA      x1, s_nl
    bl      write_str
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
    .size   print_ks, . - print_ks

// fatal(x0 = message, x1 = exit status): "rpi-llm: <message>\n" to stderr, then exit.
    .global fatal
    .type   fatal, %function
fatal:
    mov     x19, x0                 // never returns, so no need to save
    mov     x20, x1
    mov     x0, #STDERR
    LA      x1, s_prefix
    bl      write_str
    mov     x0, #STDERR
    mov     x1, x19
    bl      write_str
    mov     x0, #STDERR
    LA      x1, s_nl
    bl      write_str
    mov     x0, x20
    b       sys_exit
    .size   fatal, . - fatal

// parse_u32(x0 = string) -> x0 = value, x1 = pointer after the digits,
// x2 = 1 if 1..10 decimal digits were read and the value fits in 32 bits, else 0.
    .global parse_u32
    .type   parse_u32, %function
parse_u32:
    mov     x3, x0
    mov     x0, #0
    mov     x4, #0                              // digits
    mov     x6, #10
1:  ldrb    w5, [x3]
    sub     w5, w5, #'0'
    cmp     w5, #9
    b.hi    2f
    madd    x0, x0, x6, x5
    add     x4, x4, #1
    add     x3, x3, #1
    cmp     x4, #10
    b.ls    1b                                  // stop growing after 11 digits
2:  mov     x1, x3
    mov     x2, #0
    cbz     x4, 3f
    cmp     x4, #10
    b.hi    3f
    lsr     x5, x0, #32
    cbnz    x5, 3f
    mov     x2, #1
3:  ret
    .size   parse_u32, . - parse_u32

// read_fd_all(x0 = fd, x1 = buf, x2 = capacity) -> x0 = bytes read, or -1 on
// a read error or when the input is larger than the capacity.
    .global read_fd_all
    .type   read_fd_all, %function
read_fd_all:
    mov     x3, x0                              // fd
    mov     x4, x1                              // buf
    mov     x5, x2                              // capacity
    mov     x6, #0                              // bytes read
1:  mov     x0, x3
    add     x1, x4, x6
    sub     x2, x5, x6
    cbz     x2, 3f                              // full: anything more is too much
    SYSCALL SYS_read
    cmn     x0, #4
    b.eq    1b                                  // EINTR
    tbnz    x0, #63, 4f
    cbz     x0, 2f                              // end of input
    add     x6, x6, x0
    b       1b
2:  mov     x0, x6
    ret
3:  sub     sp, sp, #16                         // probe for one more byte
    mov     x0, x3
    mov     x1, sp
    mov     x2, #1
    SYSCALL SYS_read
    add     sp, sp, #16
    cbz     x0, 2b                              // exactly full
4:  mov     x0, #-1
    ret
    .size   read_fd_all, . - read_fd_all

// mem_copy(x0 = dst, x1 = src, x2 = bytes). Regions must not overlap.
    .global mem_copy
    .type   mem_copy, %function
mem_copy:
1:  cmp     x2, #16
    b.lo    2f
    ldr     q0, [x1], #16
    str     q0, [x0], #16
    sub     x2, x2, #16
    b       1b
2:  cbz     x2, 3f
    ldrb    w3, [x1], #1
    strb    w3, [x0], #1
    sub     x2, x2, #1
    b       2b
3:  ret
    .size   mem_copy, . - mem_copy

// sys_exit(x0 = status): never returns.
    .global sys_exit
    .type   sys_exit, %function
sys_exit:
    SYSCALL SYS_exit_group
    b       sys_exit
    .size   sys_exit, . - sys_exit

    .section .rodata
s_prefix:   .asciz "rpi-llm: "
s_eq:       .asciz "="
    .global s_nl
s_nl:       .asciz "\n"
