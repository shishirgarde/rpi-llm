// asmbin.inc - .asmbin model file header layout.
// The format is upstream llm.asm's (https://github.com/alesha-pro/llm.asm,
// shared/constants.inc), so files from its scripts/export_weights.py load
// unchanged. 128-byte header, little-endian, sections 64-byte aligned.

    .equ ASMBIN_MAGIC,          0x4C4D5341      // "ASML"
    .equ ASMBIN_HEADER_BYTES,   128

    // Accepted versions: 1 (Q8_0, FP32 scales), 2 (Q8_0, FP16 scales),
    // 4 (v2 + Q4_0/Q4_K tensors). 3 is Qwen3.5 hybrid and is rejected.
    .equ ASMBIN_V1,             1
    .equ ASMBIN_V2,             2
    .equ ASMBIN_V4,             4

    .equ HDR_FLAG_TIED_EMB,     1
    .equ HDR_FLAG_QK_NORM,      2
    .equ HDR_FLAG_FP16_SCALES,  4
    .equ HDR_FLAG_Q4_LAYERS,    8
    .equ HDR_FLAG_Q4_EMBED,     16
    .equ HDR_FLAG_Q4K,          32

    // u32 fields
    .equ HDR_MAGIC,             0
    .equ HDR_VERSION,           4
    .equ HDR_DIM,               8
    .equ HDR_HIDDEN_DIM,        12
    .equ HDR_N_LAYERS,          16
    .equ HDR_N_HEADS,           20
    .equ HDR_N_KV_HEADS,        24
    .equ HDR_HEAD_DIM,          28
    .equ HDR_VOCAB_SIZE,        32
    .equ HDR_MAX_SEQ_LEN,       36
    .equ HDR_RMS_EPS,           40      // f32
    .equ HDR_ROPE_THETA,        44      // f32
    .equ HDR_EOS_1,             48
    .equ HDR_EOS_2,             52
    .equ HDR_HT_MASK,           56
    .equ HDR_FLAGS,             60
    // u64 fields
    .equ HDR_OFF_TOKENIZER,     64
    .equ HDR_OFF_EMBED,         72
    .equ HDR_OFF_LAYERS,        80
    .equ HDR_LAYER_STRIDE,      88
    .equ HDR_OFF_FINAL_NORM,    96
    .equ HDR_FILE_SIZE,         104
    .equ HDR_OFF_LM_HEAD,       112     // 0 = tied to the embedding
    // u32
    .equ HDR_Q4_MASK,           120     // v4: bit i = projection i is Q4

    // model_open / model_validate error codes (index into model_errors)
    .equ MERR_OK,               0
    .equ MERR_OPEN,             1
    .equ MERR_STAT,             2
    .equ MERR_SMALL,            3
    .equ MERR_MMAP,             4
    .equ MERR_MAGIC,            5
    .equ MERR_VERSION,          6
    .equ MERR_SIZE,             7
    .equ MERR_DIMS,             8
    .equ MERR_OFFSETS,          9
    .equ MERR_TOKENIZER,        10
    .equ MERR_UNSUPPORTED,      11      // tf_init: a shape or weight format the kernels cannot run
    .equ MERR_NOMEM,            12      // tf_init: work buffers / KV cache
    .equ MERR_COUNT,            13
