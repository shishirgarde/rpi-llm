// sys.inc - Linux AArch64 syscall numbers, constants and helper macros.
// Numbers are from the generic syscall table (include/uapi/asm-generic/unistd.h).

    .equ SYS_fcntl,             25
    .equ SYS_openat,            56
    .equ SYS_close,             57
    .equ SYS_read,              63
    .equ SYS_write,             64
    .equ SYS_ppoll,             73
    .equ SYS_fstat,             80
    .equ SYS_exit_group,        94
    .equ SYS_futex,             98
    .equ SYS_clock_gettime,     113
    .equ SYS_sched_getaffinity, 123
    .equ SYS_sched_yield,       124
    .equ SYS_rt_sigaction,      134
    .equ SYS_socket,            198
    .equ SYS_bind,              200
    .equ SYS_listen,            201
    .equ SYS_accept,            202
    .equ SYS_sendto,            206
    .equ SYS_recvfrom,          207
    .equ SYS_setsockopt,        208
    .equ SYS_shutdown,          210
    .equ SYS_munmap,            215
    .equ SYS_clone,             220
    .equ SYS_mmap,              222
    .equ SYS_madvise,           233
    .equ SYS_accept4,           242
    .equ SYS_getrandom,         278

    .equ AT_FDCWD,              -100
    .equ O_RDONLY,              0
    .equ PROT_READ,             1
    .equ PROT_RW,               3
    .equ MAP_PRIVATE,           2
    .equ MAP_PRIV_ANON,         0x22
    .equ MAP_NORESERVE,         0x4000

    // sockets and polling
    .equ AF_INET,               2
    .equ SOCK_STREAM,           1
    .equ SOCK_CLOEXEC,          0x80000
    .equ SOL_SOCKET,            1
    .equ SO_REUSEADDR,          2
    .equ SO_RCVTIMEO,           20
    .equ SO_SNDTIMEO,           21
    .equ MSG_DONTWAIT,          0x40
    .equ MSG_NOSIGNAL,          0x4000
    .equ SHUT_WR,               1
    .equ F_GETFL,               3
    .equ F_SETFL,               4
    .equ O_NONBLOCK,            0x800
    .equ POLLIN,                0x1
    .equ POLLERR,               0x8
    .equ POLLHUP,               0x10
    .equ POLLRDHUP,             0x2000
    .equ EINTR,                 4
    .equ EAGAIN,                11
    .equ CLOCK_REALTIME,        0

    .equ STDOUT,                1
    .equ STDERR,                2

    // struct stat (asm-generic, AArch64): st_size at offset 48, 128 bytes total
    .equ STAT_BYTES,            128
    .equ STAT_ST_SIZE,          48

// Load the address of a symbol (PC-relative, +-4 GiB).
.macro LA reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
.endm

// Make a Linux syscall: number in x8, args in x0..x5, result in x0.
// The kernel preserves every other register.
.macro SYSCALL nr
    mov     x8, #\nr
    svc     #0
.endm
