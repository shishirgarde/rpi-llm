// llm.s - the Phase 1 engine without Linux: the model comes from the
// initramfs, the work buffers and KV cache from a heap above it, and
// pool_run shares the work between the cores (smp.s).
//
// The engine sources (src/math.s, matmul.s, transformer.s, tokenizer.s,
// pretok.s, sample.s, model.s) are assembled with BAREMETAL defined, which
// only swaps tf_init's mmap for bm_alloc and leaves model_open out.
//
//   gen [-n N] [-v] <text>   greedy continuation of raw text (as `rpi-llm run
//                            --raw`); -v also prints the token ids.
//                            Esc or Ctrl-C stops it.
//   model               what was loaded

    .include "bm.inc"
    .include "asmbin.inc"
    .include "tf.inc"

    .equ MODEL_ADDR,  0x08000000                // config.txt: initramfs <file> 0x08000000
    .equ RAM_DEFAULT, 0x3C000000                // if the firmware will not say
    .equ IDS_CAP,     1024
    .equ DEFAULT_N,   32

    .text
// ---------------------------------------------------------------------------
// bm_alloc(x0 = 0, x1 = bytes) -> x0 = address (64-byte aligned), or -1.
// Takes the place of tf_init's mmap, and like it hands out zeroed memory.
// Leaf.
// ---------------------------------------------------------------------------
    .global bm_alloc
bm_alloc:
    LA      x2, heap_ptr
    ldp     x3, x4, [x2]                        // next, end
    add     x5, x3, x1
    add     x5, x5, #63
    and     x5, x5, #~63
    cmp     x5, x4
    b.hi    2f
    str     x5, [x2]
    mov     x0, x3
1:  cmp     x3, x5                              // zero it
    b.hs    3f
    dc      zva, x3                             // 64 bytes on the A53
    add     x3, x3, #64
    b       1b
2:  mov     x0, #-1
3:  ret

// ---------------------------------------------------------------------------
// model_setup() -> x0 = 1 if a model is ready. Prints what it finds.
// ---------------------------------------------------------------------------
    .global model_setup
model_setup:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    LA      x0, initrd_start
    ldp     x19, x20, [x0]                      // from the device tree ...
    cbnz    x19, 1f
    MOV32   x19, MODEL_ADDR                     // ... or the agreed address
    mov     x20, #0
1:  ldr     w0, [x19, #HDR_MAGIC]
    MOV32   x1, ASMBIN_MAGIC
    cmp     w0, w1
    b.ne    80f
    ldr     x21, [x19, #HDR_FILE_SIZE]
    cbnz    x20, 11f
    LA      x0, s_nodt                          // nothing to check the length against
    bl      uart_puts
    b       2f
11: sub     x0, x20, x19
    cmp     x0, x21
    b.lo    81f                                 // the initramfs is shorter
2:  LA      x0, g_model_base
    str     x19, [x0]
    LA      x0, g_model_size
    str     x21, [x0]
    bl      model_validate
    cbnz    x0, 82f
    bl      tok_init
    cbnz    x0, 82f
    // heap: from the end of the model (1 MiB up) to the end of ARM memory
    bl      arm_ram_end
    add     x1, x19, x21
    MOV32   x2, 0xFFFFF
    add     x1, x1, x2
    bic     x1, x1, x2
    LA      x2, heap_base
    str     x1, [x2]
    LA      x2, heap_ptr
    stp     x1, x0, [x2]
    // the longest context that fits, up to the model's own limit
    mov     x22, #2048
3:  LA      x0, heap_base
    ldr     x0, [x0]
    LA      x2, heap_ptr
    str     x0, [x2]
    mov     x0, x22
    mov     x1, #N_CORES                        // a scores row per core
    bl      tf_init
    cbz     x0, 4f
    cmp     x0, #MERR_NOMEM
    b.ne    82f
    lsr     x22, x22, #1
    cmp     x22, #64
    b.hs    3b
    b       82f
4:  LA      x0, model_ok
    mov     x1, #1
    str     x1, [x0]
    bl      cmd_model
    bl      chat_setup
    mov     x0, #1
    b       90f
80: LA      x0, s_nomodel
    bl      uart_puts
    mov     x0, #0
    b       90f
81: LA      x0, s_short
    bl      uart_puts
    mov     x0, #0
    b       90f
82: mov     x19, x0
    LA      x0, s_bad
    bl      uart_puts
    mov     x0, x19
    bl      model_error_str
    bl      uart_puts
    LA      x0, s_nl
    bl      uart_puts
    mov     x0, #0
90: ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// arm_ram_end() -> x0 = end of the RAM the ARM cores own (firmware's word).
arm_ram_end:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    LA      x0, mbox_mem
    LA      x1, msg_mem
    ldp     x2, x3, [x1]
    stp     x2, x3, [x0]
    ldp     x2, x3, [x1, #16]
    stp     x2, x3, [x0, #16]
    bl      mbox_call
    MOV32   x1, RAM_DEFAULT
    cbz     x0, 1f
    LA      x0, mbox_mem
    ldp     w2, w3, [x0, #20]                   // base, size
    add     w2, w2, w3
    cmp     w3, #0
    csel    x1, x2, x1, ne
1:  mov     x0, x1
    ldp     x29, x30, [sp], #16
    ret

// ---------------------------------------------------------------------------
// model: "model: Q4_K, 28 layers, dim 1024, vocab 151936, 345 MB at 0x8000000"
//        "model: context 1024 tokens, 120 MB for the KV cache and buffers"
// ---------------------------------------------------------------------------
    .global cmd_model
cmd_model:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    LA      x0, model_ok
    ldr     x0, [x0]
    cbnz    x0, 1f
    LA      x0, s_nomodel
    bl      uart_puts
    b       9f
1:  LA      x19, g_model_base
    ldr     x19, [x19]
    LA      x0, s_model
    bl      uart_puts
    bl      model_weight_type
    bl      uart_puts
    LA      x0, s_comma
    bl      uart_puts
    ldr     w0, [x19, #HDR_N_LAYERS]
    bl      uart_dec
    LA      x0, s_layers
    bl      uart_puts
    ldr     w0, [x19, #HDR_DIM]
    bl      uart_dec
    LA      x0, s_vocab
    bl      uart_puts
    ldr     w0, [x19, #HDR_VOCAB_SIZE]
    bl      uart_dec
    LA      x0, s_comma
    bl      uart_puts
    LA      x0, g_model_size
    ldr     x0, [x0]
    lsr     x0, x0, #20
    bl      uart_dec
    LA      x0, s_mb_at
    bl      uart_puts
    mov     x0, x19
    bl      uart_hex
    LA      x0, s_ctx
    bl      uart_puts
    LA      x0, g_tf
    ldr     x0, [x0, #TF_CTX]
    bl      uart_dec
    LA      x0, s_tokens
    bl      uart_puts
    LA      x0, g_tf
    ldr     x0, [x0, #TF_MAP_SIZE]
    lsr     x0, x0, #20
    bl      uart_dec
    LA      x0, s_kv
    bl      uart_puts
9:  ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ---------------------------------------------------------------------------
// cmd_gen(x0 = the rest of the line): tokenize it raw, prefill, then greedy
// tokens until N, an end-of-sequence token or a full context. The same steps
// as `rpi-llm run --raw -n N`, so the same tokens come out.
// ---------------------------------------------------------------------------
    .global cmd_gen
cmd_gen:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    LA      x0, model_ok
    ldr     x0, [x0]
    cbnz    x0, 1f
    LA      x0, s_nomodel
    bl      uart_puts
    b       99f
1:  LA      x0, chat_kv                         // gen uses the KV cache: the chat
    str     xzr, [x0]                           // re-reads its conversation next time
    mov     x21, #DEFAULT_N
    str     xzr, [sp, #104]                     // -v
10: ldrb    w0, [x19]                           // options: "-n N ", "-v "
    cmp     w0, #'-'
    b.ne    3f
    ldrb    w1, [x19, #2]
    cmp     w1, #' '
    b.ne    3f
    ldrb    w0, [x19, #1]
    cmp     w0, #'v'
    b.ne    11f
    mov     x0, #1
    str     x0, [sp, #104]
    add     x19, x19, #3
    b       10b
11: cmp     w0, #'n'
    b.ne    3f
    add     x19, x19, #3
    mov     x21, #0
2:  ldrb    w0, [x19]
    sub     w1, w0, #'0'
    cmp     w1, #9
    b.hi    21f
    mov     x2, #10
    madd    x21, x21, x2, x1
    add     x19, x19, #1
    b       2b
21: cmp     w0, #' '
    b.ne    91f
    add     x19, x19, #1
    b       10b
3:  mov     x0, x19                             // tokens
    mov     x1, #0
4:  ldrb    w2, [x0, x1]
    cbz     w2, 5f
    add     x1, x1, #1
    b       4b
5:  cbz     x1, 91f
    LA      x2, ids
    mov     x3, #IDS_CAP
    bl      tok_encode
    cmp     x0, #1
    b.lt    92f
    mov     x28, x0                             // prompt tokens
    LA      x9, g_tf
    ldr     x22, [x9, #TF_CTX]
    cmp     x28, x22
    b.hi    92f
    LA      x26, ids
    isb
    mrs     x27, cntpct_el0                     // t0
    mov     x24, #0                             // pos
6:  ldr     w0, [x26, x24, lsl #2]
    mov     x1, x24
    sub     x2, x28, #1
    cmp     x24, x2
    cset    x2, eq                              // logits for the last one only
    bl      tf_forward
    mov     x25, x0                             // logits (of the last one)
    bl      con_break                           // Esc / Ctrl-C?
    cbnz    x0, 94f
    add     x24, x24, #1
    cmp     x24, x28
    b.lo    6b
    isb
    mrs     x0, cntpct_el0
    sub     x1, x0, x27
    str     x1, [sp, #96]                       // prefill ticks
    mov     x27, x0                             // t1
    mov     x20, #0                             // generated
7:  cmp     x20, x21
    b.hs    9f
    mov     x0, x25
    LA      x9, g_tf
    ldr     x1, [x9, #TF_VOCAB]
    bl      argmax
    mov     x23, x0
    LA      x9, g_model_base
    ldr     x9, [x9]
    ldr     w1, [x9, #HDR_EOS_1]
    cmp     w23, w1
    b.eq    9f
    ldr     w1, [x9, #HDR_EOS_2]
    cmp     w23, w1
    b.eq    9f
    add     x1, x28, x20                        // keep its id after the prompt's
    cmp     x1, #IDS_CAP
    b.hs    70f
    LA      x2, ids
    str     w23, [x2, x1, lsl #2]
70: mov     x0, x23                             // its bytes, as they are
    bl      tok_piece
    mov     x19, x0
    mov     x26, x1
71: cbz     x26, 72f
    ldrb    w0, [x19], #1
    bl      uart_putc
    sub     x26, x26, #1
    b       71b
72: add     x20, x20, #1
    cmp     x20, x21
    b.hs    9f
    cmp     x24, x22
    b.hs    8f
    mov     x0, x23
    mov     x1, x24
    mov     x2, #1
    bl      tf_forward
    mov     x25, x0
    add     x24, x24, #1
    bl      con_break                           // Esc / Ctrl-C?
    cbz     x0, 7b
    LA      x0, s_stopped
    bl      uart_puts
    b       9f
8:  LA      x0, s_full
    bl      uart_puts
9:  isb
    mrs     x0, cntpct_el0
    sub     x27, x0, x27                        // generation ticks
    LA      x0, s_nl
    bl      uart_puts
    LA      x0, s_prompt_rate
    bl      uart_puts
    mov     x0, x28
    ldr     x1, [sp, #96]
    bl      print_rate
    LA      x0, s_gen_rate
    bl      uart_puts
    mov     x0, x20
    mov     x1, x27
    bl      print_rate
    ldr     x0, [sp, #104]
    cbz     x0, 99f
    LA      x0, s_pids                          // -v: the token ids
    LA      x1, ids
    mov     x2, x28
    bl      print_ids
    LA      x0, s_gids
    LA      x1, ids
    add     x1, x1, x28, lsl #2
    mov     x2, #IDS_CAP
    sub     x2, x2, x28
    cmp     x20, x2
    csel    x2, x20, x2, lo
    bl      print_ids
    b       99f
94: LA      x0, s_stopped_pre                   // stopped while reading the prompt
    bl      uart_puts
    b       99f
91: LA      x0, s_gen_usage
    bl      uart_puts
    b       99f
92: LA      x0, s_toolong
    bl      uart_puts
99: ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret

// print_ids(x0 = label, x1 = u32 ids, x2 = count): "label1,2,3\n"
print_ids:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x1
    mov     x20, x2
    bl      uart_puts
1:  cbz     x20, 2f
    ldr     w0, [x19], #4
    bl      uart_dec
    subs    x20, x20, #1
    b.eq    2f
    mov     w0, #','
    bl      uart_putc
    b       1b
2:  LA      x0, s_nl
    bl      uart_puts
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// print_rate(x0 = count, x1 = timer ticks): "N tokens, R.RR tok/s\n"
print_rate:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    bl      uart_dec
    LA      x0, s_tokens_c
    bl      uart_puts
    mov     x0, x19
    mov     x1, x20
    bl      print_tps
    LA      x0, s_nl
    bl      uart_puts
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// print_tps(x0 = count, x1 = timer ticks): "R.RR tok/s"
print_tps:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mrs     x1, cntfrq_el0
    mov     x2, #100
    mul     x0, x19, x2
    mul     x0, x0, x1
    cmp     x20, #1
    csinc   x20, x20, xzr, hs
    udiv    x19, x0, x20                        // rate * 100
    mov     x2, #100
    udiv    x0, x19, x2
    msub    x19, x0, x2, x19
    bl      uart_dec
    mov     w0, #'.'
    bl      uart_putc
    mov     x2, #10
    udiv    x0, x19, x2
    msub    x19, x0, x2, x19
    bl      uart_dec
    mov     x0, x19
    bl      uart_dec
    LA      x0, s_toks
    bl      uart_puts
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .section .rodata
    .balign 4
msg_mem:                                        // firmware: ARM memory base and size
    .word   32, 0, 0x00010005, 8, 0, 0, 0, 0
s_nomodel:  .asciz "model: none (put one in the initramfs at 0x8000000)\n"
s_short:    .asciz "model: the initramfs is shorter than the model file says\n"
s_nodt:     .asciz "model: no device tree, so the length is taken from the file's header\n"
s_bad:      .asciz "model: "
s_model:    .asciz "model: "
s_comma:    .asciz ", "
s_layers:   .asciz " layers, dim "
s_vocab:    .asciz ", vocab "
s_mb_at:    .asciz " MB at "
s_ctx:      .asciz "\nmodel: context "
s_tokens:   .asciz " tokens, "
s_kv:       .asciz " MB for the KV cache and buffers\n"
s_full:     .asciz "\n[context full]"
s_stopped:  .asciz "\n[stopped]"
s_stopped_pre: .asciz "[stopped]\n"
s_prompt_rate: .asciz "prompt: "
s_gen_rate: .asciz "generated: "
s_tokens_c: .asciz " tokens, "
s_toks:     .asciz " tok/s"
s_gen_usage: .asciz "usage: /gen [-n N] [-v] <text>\n"
s_pids:     .asciz "prompt_ids="
s_gids:     .asciz "gen_ids="
s_toolong:  .asciz "gen: the text does not fit the context\n"
s_nl:       .asciz "\n"

    .bss
    .balign 64
mbox_mem:   .skip 64
    .balign 8
heap_base:  .skip 8
heap_ptr:   .skip 8                             // next free
heap_end:   .skip 8                             // (follows heap_ptr: ldp/stp)
    .global model_ok
model_ok:   .skip 8
ids:        .skip IDS_CAP * 4

// ===========================================================================
// Chat: a conversation with Qwen3's chat template, one turn per line.
//
// Each line typed (not a /command) becomes a user turn:
//   <|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n
//   <think>\n\n</think>\n\n
// tokenized segment by segment like `rpi-llm run` (so the first turn gives
// the same tokens), and the reply is generated greedily until <|im_end|>.
// The conversation's tokens stay in `conv`, and the KV cache keeps them: the
// next turn appends <|im_end|>\n and its own template, and only those new
// tokens are run. (Hugging Face's template would also drop the empty think
// block from earlier replies; following it would mean re-reading the last
// reply every turn, 10-20 s on the Pi, for a block the model put there
// itself.) /reset starts over; Esc or Ctrl-C stops a reply (it is kept) or
// a prompt (the turn is dropped).
// ===========================================================================
    .equ CONV_CAP,  4096                        // > any context (2048)
    .equ SEG_CAP,   (5 + 256)                   // "user\n" + a line
    .equ TURN_ROOM, 300                         // a line's template, at most

    .text
// chat_setup(): find the template's special tokens. After tok_init.
chat_setup:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    LA      x19, chat_specials
    LA      x20, chat_sp
    mov     x0, #1
    LA      x1, chat_ok
    str     x0, [x1]
1:  ldr     x0, [x19], #8                       // name (0 = end)
    cbz     x0, 9f
    mov     x1, #0
2:  ldrb    w2, [x0, x1]
    cbz     w2, 3f
    add     x1, x1, #1
    b       2b
3:  bl      tok_find
    str     x0, [x20], #8
    tbz     x0, #63, 1b
    LA      x1, chat_ok                         // missing: no chat
    str     xzr, [x1]
    b       1b
9:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// chat_hello(): the first line in the chat box: ready, or why not.
    .global chat_hello
chat_hello:
    LA      x0, model_ok
    ldr     x0, [x0]
    cbz     x0, 9f
    LA      x2, chat_ok
    ldr     x2, [x2]
    cmp     x2, #0
    LA      x1, s_chat_hi
    LA      x0, s_nochat
    csel    x0, x1, x0, ne
    b       uart_puts
9:  ret

// push_text(x0 = bytes, x1 = length): tokens onto conv (x26 base, x28 count).
// -> x0 < 0 if they do not fit. Uses the caller's x26 / x28.
push_text:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    add     x2, x26, x28, lsl #2
    mov     x3, #CONV_CAP
    sub     x3, x3, x28
    bl      tok_encode
    tbnz    x0, #63, 1f
    add     x28, x28, x0
1:  ldp     x29, x30, [sp], #16
    ret

// push_sp(x0 = index in chat_sp): a special token onto conv. Leaf.
push_sp:
    LA      x1, chat_sp
    ldr     x0, [x1, x0, lsl #3]
    str     w0, [x26, x28, lsl #2]
    add     x28, x28, #1
    ret

// ---------------------------------------------------------------------------
// chat_turn(x0 = the line): one user turn and the reply.
// ---------------------------------------------------------------------------
    .global chat_turn
chat_turn:
    stp     x29, x30, [sp, #-128]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    LA      x0, model_ok
    ldr     x0, [x0]
    cbnz    x0, 1f
    LA      x0, s_nomodel
    bl      uart_puts
    b       99f
1:  LA      x0, chat_ok
    ldr     x0, [x0]
    cbnz    x0, 2f
    LA      x0, s_nochat
    bl      uart_puts
    b       99f
2:  LA      x26, conv
    LA      x9, conv_n
    ldr     x28, [x9]
    mov     x21, x28                            // the turn starts here
    LA      x9, g_tf
    ldr     x22, [x9, #TF_CTX]
    mov     x0, #(CONV_CAP - TURN_ROOM)
    cmp     x28, x0
    b.hi    93f
    // the turn's template
    mov     x0, #SP_IM_START
    bl      push_sp
    LA      x0, seg                             // "user\n" + text: one segment
    LA      x1, s_user_nl
    ldr     w2, [x1]                            // "user"
    str     w2, [x0]
    ldrb    w2, [x1, #4]                        // "\n"
    strb    w2, [x0, #4]
    mov     x1, #5
3:  ldrb    w2, [x19], #1
    cbz     w2, 4f
    cmp     x1, #SEG_CAP
    b.hs    4f
    strb    w2, [x0, x1]
    add     x1, x1, #1
    b       3b
4:  bl      push_text
    tbnz    x0, #63, 93f
    mov     x0, #SP_IM_END
    bl      push_sp
    LA      x0, s_nl
    mov     x1, #1
    bl      push_text
    mov     x0, #SP_IM_START
    bl      push_sp
    LA      x0, s_assistant_nl
    mov     x1, #10
    bl      push_text
    mov     x0, #SP_THINK
    bl      push_sp
    LA      x0, s_nl2
    mov     x1, #2
    bl      push_text
    mov     x0, #SP_THINK_END
    bl      push_sp
    LA      x0, s_nl2
    mov     x1, #2
    bl      push_text
    tbnz    x0, #63, 93f
    cmp     x28, x22                            // the prompt must fit, and a reply token
    b.hs    93f

    // read what the KV cache does not have yet
    LA      x9, chat_kv
    ldr     x24, [x9]
    sub     x0, x28, x24
    str     x0, [sp, #104]                      // tokens read
    isb
    mrs     x27, cntpct_el0
5:  ldr     w0, [x26, x24, lsl #2]
    mov     x1, x24
    sub     x2, x28, #1
    cmp     x24, x2
    cset    x2, eq                              // logits for the last one only
    bl      tf_forward
    mov     x25, x0
    add     x24, x24, #1
    LA      x9, chat_kv
    str     x24, [x9]
    bl      con_break
    cbnz    x0, 94f
    cmp     x24, x28
    b.lo    5b
    isb
    mrs     x0, cntpct_el0
    sub     x1, x0, x27
    str     x1, [sp, #96]                       // prompt ticks
    mov     x27, x0
    str     x28, [sp, #112]                     // the reply starts here
    LA      x0, s_label                         // "qwen> "
    bl      uart_puts
    bl      ui_reply_start

    // the reply
    mov     x20, #0
7:  mov     x0, x25
    LA      x9, g_tf
    ldr     x1, [x9, #TF_VOCAB]
    bl      argmax
    mov     x23, x0
    LA      x9, g_model_base
    ldr     x9, [x9]
    ldr     w1, [x9, #HDR_EOS_1]
    cmp     w23, w1
    b.eq    9f
    ldr     w1, [x9, #HDR_EOS_2]
    cmp     w23, w1
    b.eq    9f
    mov     x0, #(CONV_CAP - 2)
    cmp     x28, x0
    b.hs    8f
    str     w23, [x26, x28, lsl #2]
    add     x28, x28, #1
    mov     x0, x23
    bl      tok_piece
    mov     x19, x0
    mov     x21, x1                             // (the turn start is not needed now)
71: cbz     x21, 72f
    ldrb    w0, [x19], #1
    bl      uart_putc
    sub     x21, x21, #1
    b       71b
72: add     x20, x20, #1
    bl      ui_reply_token
    LA      x9, chat_max
    ldr     x9, [x9]
    cmp     x20, x9
    b.hs    9f
    cmp     x24, x22
    b.hs    8f
    mov     x0, x23
    mov     x1, x24
    mov     x2, #1
    bl      tf_forward
    mov     x25, x0
    add     x24, x24, #1
    LA      x9, chat_kv
    str     x24, [x9]
    bl      con_break
    cbz     x0, 7b
    LA      x0, s_stopped
    bl      uart_puts
    b       9f
8:  LA      x0, s_chat_full
    bl      uart_puts
9:  isb
    mrs     x0, cntpct_el0
    sub     x27, x0, x27
    mov     x0, #(CONV_CAP - 2)                 // close the reply, for the next turn
    cmp     x28, x0
    b.hi    10f
    mov     x0, #SP_IM_END
    bl      push_sp
    LA      x0, s_nl
    mov     x1, #1
    bl      push_text
10: LA      x9, conv_n
    str     x28, [x9]
    ldr     x0, [sp, #104]                      // reading speed: the side panel
    ldr     x1, [sp, #96]
    bl      ui_read_rate
    mov     x0, x20
    mov     x1, x27
    bl      ui_reply_end
    // [12 tok, 1.16 tok/s | read 18 | ctx 48/2048], dim
    LA      x0, s_st_open
    bl      uart_puts
    mov     x0, x20
    bl      uart_dec
    LA      x0, s_tok_c
    bl      uart_puts
    mov     x0, x20
    mov     x1, x27
    bl      print_tps
    LA      x0, s_st_read
    bl      uart_puts
    ldr     x0, [sp, #104]
    bl      uart_dec
    LA      x0, s_st_ctx
    bl      uart_puts
    LA      x0, chat_kv
    ldr     x0, [x0]
    bl      uart_dec
    mov     w0, #'/'
    bl      uart_putc
    mov     x0, x22
    bl      uart_dec
    LA      x0, s_st_close
    bl      uart_puts
    LA      x0, chat_verbose
    ldr     x0, [x0]
    cbz     x0, 99f
    LA      x0, s_pids                          // the whole prompt, history included
    mov     x1, x26
    ldr     x2, [sp, #112]
    bl      print_ids
    LA      x0, s_gids
    ldr     x1, [sp, #112]
    add     x1, x26, x1, lsl #2
    mov     x2, x20
    bl      print_ids
    b       99f
93: LA      x0, s_chat_full                     // no room for this turn
    add     x0, x0, #1                          // (without the leading newline)
    bl      uart_puts
    LA      x0, s_nl
    bl      uart_puts
    b       95f
94: LA      x0, s_stopped_pre                   // stopped reading it: drop the turn
    bl      uart_puts
95: LA      x9, conv_n
    str     x21, [x9]
    LA      x9, chat_kv
    ldr     x0, [x9]
    cmp     x0, x21
    csel    x0, x0, x21, lo
    str     x0, [x9]
99: ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #128
    ret

// ---------------------------------------------------------------------------
// llm_stats(x0 = 80-byte record) for the screen's side panel: +0 model ready,
// +8 weight format (string), +16 layers, +24 dim, +32 model bytes, +40 KV
// cache and buffers (bytes), +48 end of ARM RAM, +56 free bytes, +64 context,
// +72 of it in use (the chat's KV cache).
// ---------------------------------------------------------------------------
    .global llm_stats
llm_stats:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x0
    mov     x0, x19                             // all zero first
    mov     x1, #10
1:  str     xzr, [x0], #8
    subs    x1, x1, #1
    b.ne    1b
    LA      x0, heap_ptr
    ldp     x1, x2, [x0]
    str     x2, [x19, #48]
    sub     x1, x2, x1
    str     x1, [x19, #56]
    LA      x0, model_ok
    ldr     x0, [x0]
    str     x0, [x19]
    cbz     x0, 9f
    bl      model_weight_type
    str     x0, [x19, #8]
    LA      x0, g_model_base
    ldr     x0, [x0]
    ldr     w1, [x0, #HDR_N_LAYERS]
    str     x1, [x19, #16]
    ldr     w1, [x0, #HDR_DIM]
    str     x1, [x19, #24]
    LA      x0, g_model_size
    ldr     x0, [x0]
    str     x0, [x19, #32]
    LA      x0, g_tf
    ldr     x1, [x0, #TF_MAP_SIZE]
    str     x1, [x19, #40]
    ldr     x1, [x0, #TF_CTX]
    str     x1, [x19, #64]
    LA      x0, chat_kv
    ldr     x0, [x0]
    str     x0, [x19, #72]
9:  ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// /reset: forget the conversation.
    .global cmd_reset
cmd_reset:
    LA      x0, conv_n
    str     xzr, [x0]
    LA      x0, chat_kv
    str     xzr, [x0]
    LA      x0, s_reset
    b       uart_puts

// /max [N]: the longest reply, in tokens (1 .. 65535).
    .global cmd_max
cmd_max:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldrb    w1, [x0]
    cbz     w1, 5f
    mov     x2, #0
1:  ldrb    w1, [x0], #1
    cbz     w1, 2f
    sub     w1, w1, #'0'
    cmp     w1, #9
    b.hi    8f
    mov     x3, #10
    madd    x2, x2, x3, x1
    mov     x3, #0xFFFF
    cmp     x2, x3
    b.hi    8f
    b       1b
2:  cbz     x2, 8f
    LA      x1, chat_max
    str     x2, [x1]
5:  LA      x0, s_max
    bl      uart_puts
    LA      x0, chat_max
    ldr     x0, [x0]
    bl      uart_dec
    LA      x0, s_tokens_nl
    bl      uart_puts
    b       9f
8:  LA      x0, s_max_usage
    bl      uart_puts
9:  ldp     x29, x30, [sp], #16
    ret

// /verbose: token ids after each reply, on or off.
    .global cmd_verbose
cmd_verbose:
    LA      x1, chat_verbose
    ldr     x0, [x1]
    eor     x0, x0, #1
    str     x0, [x1]
    LA      x1, s_verb_on
    LA      x2, s_verb_off
    cmp     x0, #0
    csel    x0, x1, x2, ne
    b       uart_puts

    .section .rodata
    .equ SP_IM_START, 0
    .equ SP_IM_END, 1
    .equ SP_THINK, 2
    .equ SP_THINK_END, 3
    .balign 8
chat_specials:
    .quad s_im_start, s_im_end, s_think, s_think_end, 0
s_im_start: .asciz "<|im_start|>"
s_im_end:   .asciz "<|im_end|>"
s_think:    .asciz "<think>"
s_think_end: .asciz "</think>"
s_user_nl:  .ascii "user\n"
s_assistant_nl: .ascii "assistant\n"
s_nl2:      .ascii "\n\n"
s_nochat:   .asciz "model: no Qwen chat tokens (<|im_start|> ...): only /gen works\n"
s_chat_full: .asciz "\n[context full: /reset starts a new conversation]"
s_reset:    .asciz "conversation cleared\n"
s_label:    .asciz "\033[33mqwen>\033[0m "
s_st_open:  .asciz "\n\033[90m["
s_tok_c:    .asciz " tok, "
s_st_read:  .asciz " | read "
s_st_ctx:   .asciz " | ctx "
s_st_close: .asciz "]\033[0m\n"
s_max:      .asciz "replies: at most "
s_tokens_nl: .asciz " tokens\n"
s_max_usage: .asciz "usage: /max [N], N from 1 to 65535\n"
s_chat_hi:  .asciz "chat: type a message (/help for commands)\n"
s_verb_on:  .asciz "verbose: on (token ids after each reply)\n"
s_verb_off: .asciz "verbose: off\n"

    .bss
    .balign 8
chat_ok:    .skip 8
    .data
    .balign 8
chat_max:   .quad 512                           // tokens in a reply, at most
    .bss
chat_verbose: .skip 8
chat_sp:    .skip 4 * 8
conv_n:     .skip 8                             // tokens in the conversation
chat_kv:    .skip 8                             // of them, in the KV cache
seg:        .skip SEG_CAP + 3
    .balign 4
conv:       .skip CONV_CAP * 4
