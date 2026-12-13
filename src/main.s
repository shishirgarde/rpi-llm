// main.s - entry point and command dispatch for rpi-llm.
//
//   rpi-llm info       <model.asmbin>         check a model file and print its header
//   rpi-llm tokenize   <model.asmbin> [text]  token ids (text from stdin if omitted)
//   rpi-llm detokenize <model.asmbin> <ids>   bytes of comma-separated token ids
//   rpi-llm run        <model.asmbin> [opts] [prompt]   answer a prompt, greedy (run.s)
//   rpi-llm logits     <model.asmbin> <ids>   raw f32 logits of every position (run.s)
//   rpi-llm serve      <model.asmbin> [opts]  OpenAI-style HTTP server (serve.s)
//   rpi-llm --help

    .include "sys.inc"
    .include "asmbin.inc"

    .equ TEXT_CAP, (1 << 20)            // tokenize: largest input (bytes)

    .text
    .global _start
    .type   _start, %function
_start:
    // Linux entry: [sp] = argc, [sp+8] = argv[0], ...
    ldr     x19, [sp]               // argc
    add     x20, sp, #8             // argv
    mov     x29, #0                 // end of frame chain
    cmp     x19, #2
    b.lo    usage_error

    ldr     x21, [x20, #8]          // argv[1]
    mov     x0, x21
    LA      x1, s_cmd_info
    bl      str_eq
    cbnz    x0, cmd_info
    mov     x0, x21
    LA      x1, s_cmd_serve
    bl      str_eq
    cbnz    x0, cmd_serve
    mov     x0, x21
    LA      x1, s_cmd_run
    bl      str_eq
    cbnz    x0, cmd_run
    mov     x0, x21
    LA      x1, s_cmd_logits
    bl      str_eq
    cbnz    x0, cmd_logits
    mov     x0, x21
    LA      x1, s_cmd_tokenize
    bl      str_eq
    cbnz    x0, cmd_tokenize
    mov     x0, x21
    LA      x1, s_cmd_detokenize
    bl      str_eq
    cbnz    x0, cmd_detokenize
    mov     x0, x21
    LA      x1, s_opt_help
    bl      str_eq
    cbnz    x0, cmd_help
    mov     x0, x21
    LA      x1, s_opt_h
    bl      str_eq
    cbnz    x0, cmd_help
    b       usage_error
    .size   _start, . - _start

cmd_help:
    mov     x0, #STDOUT
    LA      x1, s_usage
    bl      write_str
    mov     x0, #0
    b       sys_exit

    .global usage_error
usage_error:
    mov     x0, #STDERR
    LA      x1, s_usage
    bl      write_str
    mov     x0, #2
    b       sys_exit

// Open and validate argv[2]; exits with status 1 and a message on failure.
// Expects x19 = argc, x20 = argv.
    .global open_model_arg
open_model_arg:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    cmp     x19, #3
    b.lo    usage_error
    ldr     x0, [x20, #16]          // argv[2]
    bl      model_open
    cbnz    x0, 1f
    bl      model_validate
    cbnz    x0, 1f
    bl      tok_init
    cbnz    x0, 1f
    ldp     x29, x30, [sp], #16
    ret
1:  bl      model_error_str
    mov     x1, #1
    b       fatal

cmd_info:
    bl      open_model_arg
    LA      x22, g_model_base
    ldr     x22, [x22]              // x22 = header

    LA      x0, s_k_ok
    LA      x1, s_v_yes
    bl      print_ks
    bl      model_weight_type
    mov     x1, x0
    LA      x0, s_k_weights
    bl      print_ks

    // u32 header fields, printed as key=value in table order
    LA      x23, info_u32_table
1:  ldr     x0, [x23], #8           // label (0 ends the table)
    cbz     x0, 2f
    ldr     x1, [x23], #8           // header offset
    ldr     w1, [x22, x1]
    bl      print_kv
    b       1b
2:
    // u64 header fields
    LA      x23, info_u64_table
3:  ldr     x0, [x23], #8
    cbz     x0, 4f
    ldr     x1, [x23], #8
    ldr     x1, [x22, x1]
    bl      print_kv
    b       3b
4:
    LA      x0, s_k_mapped
    LA      x1, g_model_size
    ldr     x1, [x1]
    bl      print_kv
    mov     x0, #0
    b       sys_exit


// rpi-llm tokenize <model> [text]: token ids of the text (or of stdin),
// comma-separated on one line. No chat template, no special tokens.
cmd_tokenize:
    bl      open_model_arg
    cmp     x19, #4
    b.hs    1f
    mov     x0, #0                              // no text argument: read stdin
    LA      x1, text_buf
    mov     x2, #TEXT_CAP
    bl      read_fd_all
    LA      x1, s_err_input
    tbnz    x0, #63, .Lfatal1
    mov     x24, x0
    LA      x23, text_buf
    b       2f
1:  ldr     x23, [x20, #24]                     // argv[3]
    mov     x0, x23
    bl      str_len
    mov     x24, x0
2:  mov     x0, x23
    mov     x1, x24
    LA      x2, tok_buf
    mov     x3, #TEXT_CAP                       // never fewer tokens than bytes
    bl      tok_encode
    LA      x1, s_err_tokens
    tbnz    x0, #63, .Lfatal1
    mov     x2, x0                              // tokens
    mov     x0, #STDOUT
    LA      x1, tok_buf
    bl      print_ids
    mov     x0, #0
    b       sys_exit

// rpi-llm detokenize <model> <id,id,...>: the bytes of those tokens to stdout.
cmd_detokenize:
    bl      open_model_arg
    cmp     x19, #4
    b.lo    usage_error
    ldr     x23, [x20, #24]                     // argv[3]
    ldrb    w0, [x23]
    cbz     w0, 3f                              // empty list: nothing to write
    LA      x24, g_vocab
    ldr     x24, [x24]
1:  mov     x0, x23
    bl      parse_u32
    LA      x3, s_err_idlist
    cbz     x2, .Lfatal2
    mov     x23, x1
    LA      x3, s_err_id
    cmp     x0, x24
    b.hs    .Lfatal2
    bl      tok_piece
    mov     x2, x1
    mov     x1, x0
    mov     x0, #STDOUT
    bl      write_all
    ldrb    w0, [x23]
    cbz     w0, 3f
    LA      x3, s_err_idlist
    cmp     w0, #','
    b.ne    .Lfatal2
    add     x23, x23, #1
    b       1b
3:  mov     x0, #0
    b       sys_exit

.Lfatal1:                                       // x1 = message, exit 1
    mov     x0, x1
    mov     x1, #1
    b       fatal
.Lfatal2:                                       // x3 = message, exit 2
    mov     x0, x3
    mov     x1, #2
    b       fatal

    .bss
    .balign 16
    .global text_buf, tok_buf
text_buf:   .skip TEXT_CAP
tok_buf:    .skip TEXT_CAP * 4
    .text

    .section .rodata
    .balign 8
info_u32_table:
    .quad   s_k_version,    HDR_VERSION
    .quad   s_k_flags,      HDR_FLAGS
    .quad   s_k_dim,        HDR_DIM
    .quad   s_k_hidden,     HDR_HIDDEN_DIM
    .quad   s_k_layers,     HDR_N_LAYERS
    .quad   s_k_heads,      HDR_N_HEADS
    .quad   s_k_kv_heads,   HDR_N_KV_HEADS
    .quad   s_k_head_dim,   HDR_HEAD_DIM
    .quad   s_k_vocab,      HDR_VOCAB_SIZE
    .quad   s_k_max_seq,    HDR_MAX_SEQ_LEN
    .quad   s_k_eps_bits,   HDR_RMS_EPS
    .quad   s_k_theta_bits, HDR_ROPE_THETA
    .quad   s_k_eos1,       HDR_EOS_1
    .quad   s_k_eos2,       HDR_EOS_2
    .quad   s_k_ht_mask,    HDR_HT_MASK
    .quad   s_k_q4_mask,    HDR_Q4_MASK
    .quad   0
info_u64_table:
    .quad   s_k_off_tok,    HDR_OFF_TOKENIZER
    .quad   s_k_off_embed,  HDR_OFF_EMBED
    .quad   s_k_off_layers, HDR_OFF_LAYERS
    .quad   s_k_stride,     HDR_LAYER_STRIDE
    .quad   s_k_off_norm,   HDR_OFF_FINAL_NORM
    .quad   s_k_off_lm,     HDR_OFF_LM_HEAD
    .quad   s_k_file_size,  HDR_FILE_SIZE
    .quad   0

s_cmd_info:     .asciz "info"
s_cmd_serve:    .asciz "serve"
s_cmd_tokenize: .asciz "tokenize"
s_cmd_detokenize: .asciz "detokenize"
s_cmd_run:      .asciz "run"
s_cmd_logits:   .asciz "logits"
    .global s_err_input, s_err_tokens, s_err_idlist, s_err_id
s_err_input:    .asciz "cannot read input, or it is larger than 1 MiB"
s_err_tokens:   .asciz "text cannot be tokenized (a piece longer than 64 KiB?)"
s_err_idlist:   .asciz "token list must be comma-separated decimal ids"
s_err_id:       .asciz "token id out of range for this model"
s_opt_help:     .asciz "--help"
s_opt_h:        .asciz "-h"
s_k_ok:         .asciz "model_ok"
s_v_yes:        .asciz "yes"
s_k_weights:    .asciz "weights"
s_k_version:    .asciz "version"
s_k_flags:      .asciz "flags"
s_k_dim:        .asciz "dim"
s_k_hidden:     .asciz "hidden_dim"
s_k_layers:     .asciz "n_layers"
s_k_heads:      .asciz "n_heads"
s_k_kv_heads:   .asciz "n_kv_heads"
s_k_head_dim:   .asciz "head_dim"
s_k_vocab:      .asciz "vocab_size"
s_k_max_seq:    .asciz "max_seq_len"
s_k_eps_bits:   .asciz "rms_eps_f32bits"
s_k_theta_bits: .asciz "rope_theta_f32bits"
s_k_eos1:       .asciz "eos_1"
s_k_eos2:       .asciz "eos_2"
s_k_ht_mask:    .asciz "ht_mask"
s_k_q4_mask:    .asciz "q4_mask"
s_k_off_tok:    .asciz "off_tokenizer"
s_k_off_embed:  .asciz "off_embed"
s_k_off_layers: .asciz "off_layers"
s_k_stride:     .asciz "layer_stride"
s_k_off_norm:   .asciz "off_final_norm"
s_k_off_lm:     .asciz "off_lm_head"
s_k_file_size:  .asciz "file_size"
s_k_mapped:     .asciz "mapped_bytes"
s_usage:
    .ascii  "usage: rpi-llm <command> [args]\n"
    .ascii  "  info       <model.asmbin>          check a model file and print its header\n"
    .ascii  "  tokenize   <model.asmbin> [text]   token ids of the text (default: stdin)\n"
    .ascii  "  detokenize <model.asmbin> <ids>    text of comma-separated token ids\n"
    .ascii  "  run        <model.asmbin> [options] [prompt]\n"
    .ascii  "                                     answer a prompt (default: stdin), greedy\n"
    .ascii  "      -n N       at most N new tokens (default 256)\n"
    .ascii  "      --ctx N    context positions (default 2048, at most the model's)\n"
    .ascii  "      --raw      no chat template     --think   thinking on\n"
    .ascii  "      -t N       threads, 1..8 (default: one per CPU)\n"
    .ascii  "      -v         print token ids to stderr\n"
    .ascii  "  logits     <model.asmbin> <ids> [-t N]\n"
    .ascii  "                                     raw f32 logits of every position\n"
    .ascii  "  serve      <model.asmbin> [options]  OpenAI-style HTTP server\n"
    .ascii  "      --host IP  listen address (default 127.0.0.1)   --port N (default 8080)\n"
    .ascii  "      --ctx N, -t N as for run   --max-tokens N  cap per request\n"
    .ascii  "      --temp T   default temperature (0.7)   --top-p P  default top_p (0.8)\n"
    .ascii  "      --api-key-file F   require Authorization: Bearer <key>\n"
    .ascii  "      -v         log token ids to stderr\n"
    .asciz  "  --help                             show this help\n"
