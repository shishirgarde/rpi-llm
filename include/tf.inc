// tf.inc - layout of g_tf, the transformer state filled in by tf_init.
// Every field is 8 bytes (f32 fields use the low 4).

    // shape (from the header)
    .equ TF_DIM,        0
    .equ TF_HIDDEN,     8
    .equ TF_NLAYERS,    16
    .equ TF_NHEADS,     24
    .equ TF_NKV,        32
    .equ TF_HD,         40       // head_dim
    .equ TF_VOCAB,      48
    .equ TF_QDIM,       56       // n_heads * head_dim
    .equ TF_KVDIM,      64       // n_kv_heads * head_dim
    .equ TF_CTX,        72       // positions the KV cache holds
    .equ TF_FP16,       80       // 1 = fp16 weight scales, 0 = fp32
    .equ TF_EPS,        88       // f32 RMSNorm epsilon
    .equ TF_SCALE,      92       // f32 1/sqrt(head_dim)
    .equ TF_GQA,        96       // n_heads / n_kv_heads
    // Q8_0 row strides (bytes) for K = dim, q_dim, hidden (Q8_0 tensors)
    .equ TF_STR_DIM,    104
    .equ TF_STR_Q,      112
    .equ TF_STR_HID,    120
    // weights (absolute addresses in the mapped file)
    .equ TF_EMB,        128
    .equ TF_LMHEAD,     136      // = TF_EMB when the embeddings are tied
    .equ TF_FNORM,      144
    .equ TF_LAYERS,     152      // layer 0
    .equ TF_LSTRIDE,    160
    // tensor offsets inside a layer (export_weights.py order)
    .equ TF_O_INNORM,   168
    .equ TF_O_QNORM,    176
    .equ TF_O_KNORM,    184
    .equ TF_O_POSTNORM, 192
    .equ TF_O_WQ,       200
    .equ TF_O_WK,       208
    .equ TF_O_WV,       216
    .equ TF_O_WO,       224
    .equ TF_O_WG,       232
    .equ TF_O_WU,       240
    .equ TF_O_WD,       248
    // work buffers (one anonymous mapping; TF_X .. TF_VCACHE, TF_XSUM are consecutive)
    .equ TF_X,          256      // f32[dim]     residual stream
    .equ TF_XB,         264      // f32[dim]     normed input / projection output
    .equ TF_Q,          272      // f32[q_dim]
    .equ TF_K,          280      // f32[kv_dim]
    .equ TF_V,          288      // f32[kv_dim]
    .equ TF_ATT,        296      // f32[q_dim]   attention output
    .equ TF_GATE,       304      // f32[hidden]
    .equ TF_UP,         312      // f32[hidden]
    .equ TF_XQ,         320      // int8[max K]  quantized activations
    .equ TF_XS,         328      // f32[max K / 32] their block scales
    .equ TF_SCORES,     336      // f32[ctx]     attention weights of one head
    .equ TF_LOGITS,     344      // f32[vocab]
    .equ TF_COS,        352      // f32[head_dim / 2]
    .equ TF_SIN,        360      // f32[head_dim / 2]
    .equ TF_FREQ,       368      // f64[head_dim / 2] RoPE inverse frequencies
    .equ TF_KCACHE,     376      // f32[layer][kv_head][ctx][head_dim]
    .equ TF_VCACHE,     384      // same shape
    .equ TF_XSUM,       392      // f32[max K / 32] activation block sums (Q4_K)
    .equ TF_NBUF,       18       // buffers TF_X .. TF_XSUM
    .equ TF_KV_HEAD,    400      // bytes of one (layer, kv_head) strip = ctx * head_dim * 4
    .equ TF_KV_LAYER,   408      // bytes of one layer = n_kv_heads * TF_KV_HEAD
    .equ TF_MAP_SIZE,   416      // size of the buffer mapping
    // weight types: WT_Q8 / WT_Q4_0 / WT_Q4K, and row strides in bytes
    .equ TF_EMB_T,      424      // token embedding
    .equ TF_EMB_STR,    432
    .equ TF_HEAD_T,     440      // LM head
    .equ TF_HEAD_STR,   448
    .equ TF_MT,         456      // 7 x type:   q, k, v, o, gate, up, down
    .equ TF_MS,         512      // 7 x stride, same order
    .equ TF_SIZE,       568

    .equ WT_Q8,         0
    .equ WT_Q4_0,       1
    .equ WT_Q4K,        2

    .equ TF_DEFAULT_CTX, 2048    // positions when the caller asks for 0
