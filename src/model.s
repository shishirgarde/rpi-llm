// model.s - map a .asmbin model file read-only and check its header.

    .include "sys.inc"
    .include "asmbin.inc"

    .bss
    .balign 8
    .global g_model_base, g_model_size
g_model_base:   .skip 8         // address of the mapped file
g_model_size:   .skip 8         // file size in bytes

    .text

// model_open(x0 = path) -> x0 = MERR_OK or an MERR_* code.
// On success g_model_base / g_model_size describe a PROT_READ, MAP_PRIVATE
// mapping of the whole file. The fd is closed either way.
.ifndef BAREMETAL                      // kernel8.img: the model is in RAM already (bm/llm.s)
    .global model_open
    .type   model_open, %function
model_open:
    stp     x29, x30, [sp, #-176]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    // struct stat buffer at sp+48 .. sp+175

    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #O_RDONLY
    mov     x3, #0
    SYSCALL SYS_openat
    mov     x21, #MERR_OPEN
    tbnz    x0, #63, .Lmo_ret
    mov     x19, x0                 // fd

    add     x1, sp, #48
    SYSCALL SYS_fstat
    mov     x21, #MERR_STAT
    tbnz    x0, #63, .Lmo_close
    ldr     x20, [sp, #48 + STAT_ST_SIZE]
    mov     x21, #MERR_SMALL
    cmp     x20, #ASMBIN_HEADER_BYTES
    b.lo    .Lmo_close

    mov     x0, #0
    mov     x1, x20
    mov     x2, #PROT_READ
    mov     x3, #MAP_PRIVATE
    mov     x4, x19
    mov     x5, #0
    SYSCALL SYS_mmap
    mov     x21, #MERR_MMAP
    tbnz    x0, #63, .Lmo_close     // user addresses never have bit 63 set
    LA      x1, g_model_base
    str     x0, [x1]
    LA      x1, g_model_size
    str     x20, [x1]
    mov     x21, #MERR_OK

.Lmo_close:
    mov     x0, x19
    SYSCALL SYS_close
.Lmo_ret:
    mov     x0, x21
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #176
    ret
    .size   model_open, . - model_open
.endif

// check_off(x0 = offset, x1 = file size) -> flags: b.ne if the offset is bad.
// A section offset is good if it is non-zero, 64-byte aligned, and inside
// the file past the header. Leaf; clobbers x2.
    .type   check_off, %function
check_off:
    cmp     x0, #ASMBIN_HEADER_BYTES
    b.lo    1f
    cmp     x0, x1
    b.hs    1f
    tst     x0, #63
    ret                             // eq = aligned = good
1:  mov     x2, #1
    cmp     x2, #0                  // force ne
    ret
    .size   check_off, . - check_off

// model_validate() -> x0 = MERR_OK or an MERR_* code. Needs model_open first.
    .global model_validate
    .type   model_validate, %function
model_validate:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    LA      x0, g_model_base
    ldr     x19, [x0]               // x19 = header
    LA      x0, g_model_size
    ldr     x20, [x0]               // x20 = file size

    // magic
    ldr     w1, [x19, #HDR_MAGIC]
    mov     w2, #(ASMBIN_MAGIC & 0xFFFF)
    movk    w2, #(ASMBIN_MAGIC >> 16), lsl #16
    mov     x0, #MERR_MAGIC
    cmp     w1, w2
    b.ne    .Lmv_ret

    // version: 1, 2 or 4
    ldr     w1, [x19, #HDR_VERSION]
    mov     x0, #MERR_VERSION
    cmp     w1, #ASMBIN_V1
    b.eq    1f
    cmp     w1, #ASMBIN_V2
    b.eq    1f
    cmp     w1, #ASMBIN_V4
    b.ne    .Lmv_ret
1:
    // the size recorded by the exporter must match (catches truncated copies)
    ldr     x1, [x19, #HDR_FILE_SIZE]
    mov     x0, #MERR_SIZE
    cmp     x1, x20
    b.ne    .Lmv_ret

    // dimensions: all non-zero, heads divisible by kv heads, head_dim even
    mov     x0, #MERR_DIMS
    ldr     w1, [x19, #HDR_DIM]
    cbz     w1, .Lmv_ret
    ldr     w1, [x19, #HDR_HIDDEN_DIM]
    cbz     w1, .Lmv_ret
    ldr     w1, [x19, #HDR_N_LAYERS]
    cbz     w1, .Lmv_ret
    ldr     w1, [x19, #HDR_VOCAB_SIZE]
    cbz     w1, .Lmv_ret
    ldr     w1, [x19, #HDR_MAX_SEQ_LEN]
    cbz     w1, .Lmv_ret
    ldr     w1, [x19, #HDR_HEAD_DIM]
    cbz     w1, .Lmv_ret
    tbnz    w1, #0, .Lmv_ret
    ldr     w1, [x19, #HDR_N_HEADS]
    ldr     w2, [x19, #HDR_N_KV_HEADS]
    cbz     w1, .Lmv_ret
    cbz     w2, .Lmv_ret
    udiv    w3, w1, w2
    msub    w3, w3, w2, w1
    cbnz    w3, .Lmv_ret

    // section offsets
    mov     x1, x20
    ldr     x0, [x19, #HDR_OFF_TOKENIZER]
    bl      check_off
    b.ne    .Lmv_badoff
    ldr     x0, [x19, #HDR_OFF_EMBED]
    bl      check_off
    b.ne    .Lmv_badoff
    ldr     x0, [x19, #HDR_OFF_LAYERS]
    bl      check_off
    b.ne    .Lmv_badoff
    ldr     x0, [x19, #HDR_OFF_FINAL_NORM]
    bl      check_off
    b.ne    .Lmv_badoff
    ldr     x0, [x19, #HDR_OFF_LM_HEAD]
    cbz     x0, 2f                  // 0 = tied embeddings
    bl      check_off
    b.ne    .Lmv_badoff
2:
    // all layers must fit: off_layers + n_layers * stride <= size
    ldr     x2, [x19, #HDR_LAYER_STRIDE]
    cbz     x2, .Lmv_badoff
    tst     x2, #63
    b.ne    .Lmv_badoff
    ldr     w3, [x19, #HDR_N_LAYERS]
    umulh   x4, x2, x3
    cbnz    x4, .Lmv_badoff         // overflow
    mul     x4, x2, x3
    ldr     x5, [x19, #HDR_OFF_LAYERS]
    adds    x4, x4, x5
    b.cs    .Lmv_badoff
    cmp     x4, x20
    b.hi    .Lmv_badoff

    mov     x0, #MERR_OK
    b       .Lmv_ret
.Lmv_badoff:
    mov     x0, #MERR_OFFSETS
.Lmv_ret:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
    .size   model_validate, . - model_validate

// model_error_str(x0 = MERR_* code) -> x0 = message string
    .global model_error_str
    .type   model_error_str, %function
model_error_str:
    cmp     x0, #MERR_COUNT
    b.lo    1f
    mov     x0, #0
1:  LA      x1, model_errors
    ldr     x0, [x1, x0, lsl #3]
    ret
    .size   model_error_str, . - model_error_str

// model_weight_type() -> x0 = string naming the layer weight format
    .global model_weight_type
    .type   model_weight_type, %function
model_weight_type:
    LA      x0, g_model_base
    ldr     x0, [x0]
    ldr     w1, [x0, #HDR_VERSION]
    ldr     w2, [x0, #HDR_FLAGS]
    cmp     w1, #ASMBIN_V4
    b.ne    1f
    tbz     w2, #3, 1f              // HDR_FLAG_Q4_LAYERS
    LA      x0, s_q4_0
    tbz     w2, #5, 2f              // HDR_FLAG_Q4K
    LA      x0, s_q4_k
    ret
1:  LA      x0, s_q8_fp32
    tbz     w2, #2, 2f              // HDR_FLAG_FP16_SCALES
    LA      x0, s_q8_fp16
2:  ret
    .size   model_weight_type, . - model_weight_type

    .section .rodata
    .balign 8
model_errors:
    .quad   e_ok, e_open, e_stat, e_small, e_mmap, e_magic
    .quad   e_version, e_size, e_dims, e_offsets, e_tokenizer
    .quad   e_unsupported, e_nomem
e_ok:       .asciz "ok"
e_open:     .asciz "cannot open model file"
e_stat:     .asciz "cannot stat model file"
e_small:    .asciz "model file is smaller than the 128-byte header"
e_mmap:     .asciz "cannot map model file into memory"
e_magic:    .asciz "not an .asmbin file (bad magic)"
e_version:  .asciz "unsupported .asmbin version (need 1, 2 or 4)"
e_size:     .asciz "file size does not match the header (truncated or corrupt?)"
e_dims:     .asciz "invalid model dimensions in header"
e_offsets:  .asciz "invalid section offsets in header"
e_tokenizer: .asciz "invalid tokenizer section"
e_unsupported: .asciz "model not supported (a shape or weight format the kernels cannot run)"
e_nomem:    .asciz "cannot allocate the work buffers and KV cache"
s_q8_fp32:  .asciz "Q8_0 (FP32 scales)"
s_q8_fp16:  .asciz "Q8_0 (FP16 scales)"
s_q4_0:     .asciz "Q4_0"
s_q4_k:     .asciz "Q4_K"
