// run.s - commands that run the model.
//
//   rpi-llm logits <model> <ids> [-t N]   f32 logits of every position, raw, to stdout
//   rpi-llm run    <model> [options] [prompt]
//       -t N      threads, 1..8 (default: one per CPU)
//       -n N      generate at most N tokens (default 256)
//       --ctx N   KV cache positions (default 2048, at most the model's max_seq_len)
//       --raw     no chat template: the prompt is the whole input
//       --think   chat template with thinking on (default: off, like enable_thinking=False)
//       -v        print prompt and generated token ids to stderr
//   The prompt comes from the last argument, or from stdin when there is none.
//   Generation is greedy (argmax) and stops at an end-of-sequence token.
//
// The chat template is Qwen3's for a single user message:
//   <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
//   [+ <think>\n\n</think>\n\n when thinking is off]
// The text between special tokens is tokenized segment by segment, as
// Hugging Face tokenizers do; the special tokens are inserted as ids, found
// by their text in the model's vocabulary.

    .include "sys.inc"
    .include "asmbin.inc"
    .include "tf.inc"

    .equ TEXT_CAP,      (1 << 20)       // = main.s
    .equ IDS_CAP,       (1 << 20)       // entries of tok_buf
    .equ PROMPT_OFF,    16              // prompt text starts at text_buf + 16
    .equ DEFAULT_N,     256

    .equ RUN_RAW,       1
    .equ RUN_THINK,     2
    .equ RUN_VERBOSE,   4

    .equ CLOCK_MONOTONIC, 1
    .equ MAX_THREADS,   8               // = threads.s

// reg = a 32-bit constant
.macro MOV32 reg, val
    movz    \reg, #((\val) & 0xFFFF)
    movk    \reg, #((\val) >> 16), lsl #16
.endm

    .text

// rpi-llm logits <model> <id,id,...>
    .global cmd_logits
    .type   cmd_logits, %function
cmd_logits:
    bl      open_model_arg
    cmp     x19, #4
    b.lo    usage_error
    mov     x25, #4                         // options after the ids
1:  cmp     x25, x19
    b.hs    2f
    ldr     x0, [x20, x25, lsl #3]
    add     x25, x25, #1
    LA      x1, s_opt_t
    bl      str_eq
    cbz     x0, usage_error
    bl      opt_threads
    b       1b
2:  ldr     x0, [x20, #24]
    LA      x1, tok_buf
    mov     x2, #IDS_CAP
    bl      parse_ids
    mov     x25, x0                         // n
    LA      x0, s_err_empty
    cbz     x25, .Lrun_fatal2
    LA      x0, run_threads
    ldr     x0, [x0]
    bl      pool_init
    mov     x1, x0
    mov     x0, x25
    bl      tf_init
    cbnz    x0, .Lrun_model_err
    LA      x9, g_tf
    ldr     x9, [x9, #TF_CTX]
    LA      x0, s_err_ctx
    cmp     x25, x9
    b.hi    .Lrun_fatal1
    LA      x0, g_vocab
    ldr     x27, [x0]
    LA      x26, tok_buf
    mov     x24, #0                         // pos
1:  ldr     w0, [x26, x24, lsl #2]
    LA      x1, s_err_id
    cmp     x0, x27
    b.hs    2f
    mov     x1, x24
    mov     x2, #1
    bl      tf_forward
    mov     x1, x0
    mov     x0, #STDOUT
    lsl     x2, x27, #2
    bl      write_all
    add     x24, x24, #1
    cmp     x24, x25
    b.lo    1b
    mov     x0, #0
    b       sys_exit
2:  mov     x0, x1
    b       .Lrun_fatal2

// rpi-llm run <model> [options] [prompt]
    .global cmd_run
    .type   cmd_run, %function
cmd_run:
    bl      open_model_arg
    mov     x21, #DEFAULT_N
    mov     x22, #0                         // ctx request
    mov     x23, #0                         // flags
    mov     x24, #0                         // prompt (0 = stdin)
    mov     x25, #3                         // argv index
.Lopt:
    cmp     x25, x19
    b.hs    .Lopt_done
    ldr     x26, [x20, x25, lsl #3]
    add     x25, x25, #1
    mov     x0, x26
    LA      x1, s_opt_t
    bl      str_eq
    cbz     x0, 0f
    bl      opt_threads
    b       .Lopt
0:  mov     x0, x26
    LA      x1, s_opt_n
    bl      str_eq
    cbnz    x0, .Lopt_n
    mov     x0, x26
    LA      x1, s_opt_ctx
    bl      str_eq
    cbnz    x0, .Lopt_ctx
    mov     x0, x26
    LA      x1, s_opt_raw
    bl      str_eq
    cbz     x0, 1f
    orr     x23, x23, #RUN_RAW
    b       .Lopt
1:  mov     x0, x26
    LA      x1, s_opt_think
    bl      str_eq
    cbz     x0, 2f
    orr     x23, x23, #RUN_THINK
    b       .Lopt
2:  mov     x0, x26
    LA      x1, s_opt_v
    bl      str_eq
    cbz     x0, 3f
    orr     x23, x23, #RUN_VERBOSE
    b       .Lopt
3:  cbnz    x24, usage_error                // only one prompt
    mov     x24, x26
    b       .Lopt
.Lopt_n:
    bl      opt_number
    mov     x21, x0
    b       .Lopt
.Lopt_ctx:
    bl      opt_number
    mov     x22, x0
    cbz     x22, usage_error
    b       .Lopt
.Lopt_done:

    // prompt text -> text_buf + PROMPT_OFF, length x27
    LA      x26, text_buf
    cbnz    x24, 4f
    mov     x0, #0
    add     x1, x26, #PROMPT_OFF
    mov     x2, #(TEXT_CAP - PROMPT_OFF)
    bl      read_fd_all
    LA      x1, s_err_input
    tbnz    x0, #63, .Lrun_fatal1x
    mov     x27, x0
    b       5f
4:  mov     x0, x24
    bl      str_len
    mov     x27, x0
    LA      x0, s_err_input
    mov     x1, #(TEXT_CAP - PROMPT_OFF)
    cmp     x27, x1
    b.hi    .Lrun_fatal1
    add     x0, x26, #PROMPT_OFF
    mov     x1, x24
    mov     x2, x27
    bl      mem_copy
5:
    // token ids -> tok_buf, count in x28
    LA      x26, tok_buf
    mov     x28, #0
    tbz     x23, #0, 6f                     // RUN_RAW?
    LA      x0, text_buf
    add     x0, x0, #PROMPT_OFF
    mov     x1, x27
    bl      append_text
    b       .Lprompt_done
6:  LA      x0, s_im_start
    bl      append_special
    // "user\n" right before the prompt text: one segment, like HF
    LA      x0, text_buf
    add     x0, x0, #(PROMPT_OFF - 5)
    LA      x1, s_user_nl
    mov     x2, #5
    bl      mem_copy
    LA      x0, text_buf
    add     x0, x0, #(PROMPT_OFF - 5)
    add     x1, x27, #5
    bl      append_text
    LA      x0, s_im_end
    bl      append_special
    LA      x0, s_nl1
    mov     x1, #1
    bl      append_text
    LA      x0, s_im_start
    bl      append_special
    LA      x0, s_assistant_nl
    mov     x1, #10
    bl      append_text
    tbnz    x23, #1, .Lprompt_done          // RUN_THINK: no empty think block
    LA      x0, s_think
    bl      append_special
    LA      x0, s_nl2
    mov     x1, #2
    bl      append_text
    LA      x0, s_think_end
    bl      append_special
    LA      x0, s_nl2
    mov     x1, #2
    bl      append_text
.Lprompt_done:
    LA      x0, s_err_empty
    cbz     x28, .Lrun_fatal1
    tbz     x23, #2, 7f                     // RUN_VERBOSE
    LA      x0, s_k_prompt_ids
    mov     x1, x26
    mov     x2, x28
    bl      print_ids_err
7:
    LA      x0, run_threads
    ldr     x0, [x0]
    bl      pool_init
    mov     x27, x0
    mov     x1, x0
    mov     x0, x22
    bl      tf_init
    cbnz    x0, .Lrun_model_err
    LA      x0, s_k_threads                 // "threads:   N"
    mov     x1, x27
    mov     x2, #0
    bl      print_num_err
    LA      x9, g_tf
    ldr     x22, [x9, #TF_CTX]              // x22 = ctx from here on
    LA      x0, s_err_ctx
    cmp     x28, x22
    b.hi    .Lrun_fatal1

    // --- prefill: x24 = pos ---
    bl      now_us
    mov     x27, x0                         // t0
    mov     x24, #0
8:  ldr     w0, [x26, x24, lsl #2]
    mov     x1, x24
    sub     x2, x28, #1
    cmp     x24, x2
    cset    x2, eq                          // logits of the last prompt token only
    bl      tf_forward
    add     x24, x24, #1
    cmp     x24, x28
    b.lo    8b
    mov     x25, x0                         // logits
    bl      now_us
    sub     x1, x0, x27
    mov     x27, x0                         // t1
    LA      x0, s_k_prompt
    mov     x2, x1
    mov     x1, x28
    bl      print_rate

    // --- generation: x19 = generated count, x20 = token ---
    // (argc/argv are not needed any more)
    mov     x19, #0
9:  cmp     x19, x21
    b.hs    .Lgen_done
    mov     x0, x25
    LA      x9, g_tf
    ldr     x1, [x9, #TF_VOCAB]
    bl      argmax
    mov     x20, x0
    LA      x9, g_model_base
    ldr     x9, [x9]
    ldr     w1, [x9, #HDR_EOS_1]
    cmp     w20, w1
    b.eq    .Lgen_done
    ldr     w1, [x9, #HDR_EOS_2]
    cmp     w20, w1
    b.eq    .Lgen_done
    add     x1, x28, x19                    // keep it after the prompt ids
    mov     x2, #IDS_CAP
    cmp     x1, x2
    b.hs    10f
    str     w20, [x26, x1, lsl #2]
10: mov     x0, x20
    bl      tok_piece
    mov     x2, x1
    mov     x1, x0
    mov     x0, #STDOUT
    bl      write_all
    add     x19, x19, #1
    cmp     x19, x21
    b.hs    .Lgen_done
    cmp     x24, x22                        // context full?
    b.hs    .Lctx_full
    mov     x0, x20
    mov     x1, x24
    mov     x2, #1
    bl      tf_forward
    mov     x25, x0
    add     x24, x24, #1
    b       9b
.Lctx_full:
    mov     x0, #STDERR
    LA      x1, s_ctx_full
    bl      write_str
.Lgen_done:
    mov     x0, #STDOUT
    LA      x1, s_nl1
    bl      write_str
    bl      now_us
    sub     x2, x0, x27
    LA      x0, s_k_gen
    mov     x1, x19
    bl      print_rate
    tbz     x23, #2, 12f
    LA      x0, s_k_gen_ids
    add     x1, x26, x28, lsl #2
    mov     x2, x19
    mov     x3, #IDS_CAP
    sub     x3, x3, x28
    cmp     x2, x3
    csel    x2, x2, x3, ls
    bl      print_ids_err
12: mov     x0, #0
    b       sys_exit

.Lrun_model_err:
    bl      model_error_str
.Lrun_fatal1:                               // x0 = message
    mov     x1, #1
    b       fatal
.Lrun_fatal1x:                              // x1 = message
    mov     x0, x1
    b       .Lrun_fatal1
.Lrun_fatal2:
    mov     x1, #2
    b       fatal

// opt_threads: the next argument is a thread count 1..MAX_THREADS -> run_threads
    .global opt_threads
opt_threads:
    mov     x10, x30
    bl      opt_number
    mov     x30, x10                        // opt_number only touches x0..x9
    cbz     x0, usage_error
    cmp     x0, #MAX_THREADS
    b.hi    usage_error
    LA      x1, run_threads
    str     x0, [x1]
    ret

// opt_number: the next argument (argv[x25]) as a u32; usage error otherwise.
    .global opt_number
opt_number:
    cmp     x25, x19
    b.hs    usage_error
    ldr     x0, [x20, x25, lsl #3]
    add     x25, x25, #1
    mov     x9, x30
    bl      parse_u32
    mov     x30, x9                         // parse_u32 is a leaf: x9 survives
    cbz     x2, usage_error
    ldrb    w1, [x1]
    cbnz    w1, usage_error
    ret

// append_text(x0 = text, x1 = len): encode and append to tok_buf (x26, count x28)
append_text:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    add     x2, x26, x28, lsl #2
    mov     x3, #IDS_CAP
    sub     x3, x3, x28
    bl      tok_encode
    LA      x1, s_err_tokens
    tbnz    x0, #63, .Lrun_fatal1x
    add     x28, x28, x0
    ldp     x29, x30, [sp], #16
    ret

// append_special(x0 = NUL-terminated token text): append the id of the
// vocabulary entry with exactly these bytes (for Qwen3, <|im_start|> = 151644 ...)
append_special:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x0, [sp, #16]
    bl      str_len
    mov     x1, x0
    ldr     x0, [sp, #16]
    bl      tok_find
    LA      x1, s_err_chat
    tbnz    x0, #63, .Lrun_fatal1x
    ldp     x29, x30, [sp], #32
    b       append_id

// append_id(x0 = id)
append_id:
    mov     x1, #IDS_CAP
    cmp     x28, x1
    LA      x1, s_err_tokens
    b.hs    .Lrun_fatal1x
    str     w0, [x26, x28, lsl #2]
    add     x28, x28, #1
    ret

// ---------------------------------------------------------------------------
// parse_ids(x0 = "id,id,...", x1 = out u32*, x2 = capacity) -> x0 = count.
// Exits with status 2 on a malformed list. Ids are not range-checked here.
// ---------------------------------------------------------------------------
    .global parse_ids
    .type   parse_ids, %function
parse_ids:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, #0
    ldrb    w0, [x19]
    cbz     w0, 3f                          // empty list
1:  LA      x0, s_err_idlist
    cmp     x22, x21
    b.hs    .Lrun_fatal2
    mov     x0, x19
    bl      parse_u32
    mov     x19, x1
    LA      x3, s_err_idlist
    cbz     x2, 2f
    str     w0, [x20, x22, lsl #2]
    add     x22, x22, #1
    ldrb    w0, [x19]
    cbz     w0, 3f
    cmp     w0, #','
    b.ne    2f
    add     x19, x19, #1
    b       1b
2:  mov     x0, x3
    b       .Lrun_fatal2
3:  mov     x0, x22
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
    .size   parse_ids, . - parse_ids

// ---------------------------------------------------------------------------
// print_ids(x0 = fd, x1 = ids u32*, x2 = n): "a,b,c\n" (just "\n" for n = 0)
// ---------------------------------------------------------------------------
    .equ PI_BUF, 4096
    .global print_ids
    .type   print_ids, %function
print_ids:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    LA      x22, pi_buf
    mov     x23, #0                         // bytes in buffer
    mov     x24, #0                         // i
1:  cmp     x24, x21
    b.hs    3f
    cbz     x24, 2f
    mov     w0, #','
    strb    w0, [x22, x23]
    add     x23, x23, #1
2:  ldr     w0, [x20, x24, lsl #2]
    add     x1, x22, x23
    bl      u64_to_dec
    add     x23, x23, x0
    add     x24, x24, #1
    cmp     x23, #(PI_BUF - 32)
    b.lo    1b
    mov     x0, x19
    mov     x1, x22
    mov     x2, x23
    bl      write_all
    mov     x23, #0
    b       1b
3:  mov     w0, #10
    strb    w0, [x22, x23]
    add     x2, x23, #1
    mov     x0, x19
    mov     x1, x22
    bl      write_all
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
    .size   print_ids, . - print_ids

// print_ids_err(x0 = label, x1 = ids, x2 = n): "label" then the ids, to stderr
    .global print_ids_err
print_ids_err:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x1, x2, [sp, #16]
    mov     x1, x0
    mov     x0, #STDERR
    bl      write_str
    mov     x0, #STDERR
    ldp     x1, x2, [sp, #16]
    bl      print_ids
    ldp     x29, x30, [sp], #32
    ret

// now_us() -> x0 = monotonic clock in microseconds
    .global now_us
now_us:
    sub     sp, sp, #16
    mov     x0, #CLOCK_MONOTONIC
    mov     x1, sp
    SYSCALL SYS_clock_gettime
    ldp     x0, x1, [sp]                    // tv_sec, tv_nsec
    add     sp, sp, #16
    MOV32   x2, 1000000
    mov     x3, #1000
    udiv    x1, x1, x3
    madd    x0, x0, x2, x1
    ret

// print_num_err(x0 = label, x1 = value): "label<value>\n" to stderr
    .global print_num_err
print_num_err:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x1
    mov     x1, x0
    mov     x0, #STDERR
    bl      write_str
    mov     x0, x19
    LA      x1, pr_buf
    bl      u64_to_dec
    LA      x1, pr_buf
    mov     w2, #10
    strb    w2, [x1, x0]
    add     x2, x0, #1
    mov     x0, #STDERR
    bl      write_all
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// print_rate(x0 = label, x1 = tokens, x2 = microseconds):
// "label N tokens, R.RR tok/s\n" to stderr
    .global print_rate
print_rate:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x1
    mov     x20, x2
    mov     x1, x0
    mov     x0, #STDERR
    bl      write_str
    LA      x21, pr_buf
    mov     x0, x19
    mov     x1, x21
    bl      u64_to_dec
    mov     x22, x0
    LA      x1, s_tokens
    add     x0, x21, x22
    mov     x2, #9                          // " tokens, "
    bl      mem_copy
    add     x22, x22, #9
    // rate * 100 = tokens * 1e8 / us
    cmp     x20, #1
    csinc   x20, x20, xzr, hs               // at least 1 us
    mov     x0, #0xE100
    movk    x0, #0x05F5, lsl #16            // 100000000
    mul     x0, x19, x0
    udiv    x19, x0, x20
    mov     x1, #100
    udiv    x0, x19, x1
    msub    x20, x0, x1, x19                // hundredths
    add     x1, x21, x22
    bl      u64_to_dec
    add     x22, x22, x0
    mov     w0, #'.'
    strb    w0, [x21, x22]
    add     x22, x22, #1
    mov     x1, #10
    udiv    x0, x20, x1
    msub    x2, x0, x1, x20
    add     w0, w0, #'0'
    add     w2, w2, #'0'
    strb    w0, [x21, x22]
    add     x22, x22, #1
    strb    w2, [x21, x22]
    add     x22, x22, #1
    LA      x1, s_toks
    add     x0, x21, x22
    mov     x2, #7                          // " tok/s\n"
    bl      mem_copy
    add     x2, x22, #7
    mov     x0, #STDERR
    mov     x1, x21
    bl      write_all
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

    .bss
    .balign 16
pi_buf: .skip PI_BUF
pr_buf: .skip 64
    .global run_threads
run_threads: .skip 8                        // -t (0 = one per CPU)

    .section .rodata
s_opt_n:        .asciz "-n"
s_opt_ctx:      .asciz "--ctx"
s_opt_raw:      .asciz "--raw"
s_opt_think:    .asciz "--think"
s_opt_v:        .asciz "-v"
s_opt_t:        .asciz "-t"
s_k_threads:    .asciz "threads:   "
s_user_nl:      .ascii "user\n"
s_assistant_nl: .ascii "assistant\n"
s_nl1:          .asciz "\n"
s_nl2:          .asciz "\n\n"
s_tokens:       .ascii " tokens, "
s_toks:         .ascii " tok/s\n"
s_k_prompt:     .asciz "prompt:    "
s_k_gen:        .asciz "generated: "
s_k_prompt_ids: .asciz "prompt_ids="
s_k_gen_ids:    .asciz "gen_ids="
s_ctx_full:     .asciz "\nrpi-llm: context full, stopping\n"
s_err_empty:    .asciz "empty prompt"
s_err_ctx:      .asciz "prompt does not fit in the context (use --ctx)"
s_err_chat:     .asciz "model has no Qwen chat tokens (<|im_start|> ...); use --raw"
s_im_start:     .asciz "<|im_start|>"
s_im_end:       .asciz "<|im_end|>"
s_think:        .asciz "<think>"
s_think_end:    .asciz "</think>"
