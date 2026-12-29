// Paged attention over Legion's KV block pool: attention that reads every sequence's K/V
// blocks in place through its block table, instead of gathering them into a contiguous span.
// The graph side (inputs, layouts, the CPU reference) is src/model/core/paged.rs.
//
// Layouts (ggml order, dim 0 fastest):
// - q:      F32 [d, n_head, n_tok, n_seqs], any byte strides (a view of the RoPE output)
// - K, V:   F16 pools [d * n_head_kv, cells]; cell = block * 64 + offset
// - table:  I32 [table_width, n_seqs]: each sequence's blocks in order; with `ring` > 0 a
//           ring of `ring` blocks (a sliding-window layer's cache): position p sits in entry
//           (p / 64) % ring, which the caller keeps covering the window it reads
// - n_past: I32 [n_seqs]: token t of sequence s is at position n_past[s] + t and sees keys
//           0..=n_past[s] + t (causal); with a sliding window w > 0 only the last w of them,
//           n_past[s] + t - w + 1.. (sliding-window attention layers)
// - dst:    F32 [d, n_head, n_tok, n_seqs], contiguous
//
// Three kernels:
// - decode (n_tok == 1): flash-decoding. One CTA per (kv head, sequence, split); a split is a
//   run of whole blocks, a sequence uses min(max_split, its block count) splits, so short and
//   long sequences of one batch both spread over the GPU. The GQA query heads of a kv head share
//   every K/V load. F32 math throughout (F16 K/V converted on load), online softmax per split,
//   then a combine kernel merges the splits' (max, sum, output) in F32. F16 caches on
//   compute capability 12.x, 8.9 and 7.0 take paged_decode_f16, the same kernel with its loads
//   batched (#1482, decode_batched), on 7.0 with as many splits as fill the GPU
//   (launch_decode_filled).
// - prefill (n_tok > 1) on sm_80+: flash attention on mma.sync, one pass with an online
//   softmax (paged_prefill_mma, described where it is defined). Given a split scratch
//   (max_split > 1, --paged-verify-split: small groups such as speculative verify steps), the
//   same kernel split over the key blocks as decode is, and a combine kernel (#697).
// - prefill with LEGION_PREFILL_M884 (opt-in; meant for sm_70): one pass with an online softmax
//   on mma.sync m8n8k4 (paged_prefill_m884, described where it is defined); over a q8_0 / q4_0
//   cache (with --paged-quant-prefill) it dequantizes each chunk to F16 on its way into shared
//   memory (#1398).
// - prefill with LEGION_PREFILL_FFMA (opt-in; meant for Turing without tensor cores): one pass
//   with an online softmax on FP32 FMAs (paged_prefill_ffma, described where it is defined).
// - prefill on sm_70 and sm_75 otherwise: tensor cores through the portable WMMA API. A CTA takes 64
//   query rows (64 / G tokens times the G query heads of one kv head) and walks the key blocks
//   twice: first for each row's softmax max and sum, then to accumulate exp(s - max) / sum
//   times V. Recomputing Q K^T costs 1.5x the flops of a one-pass online softmax but needs no
//   per-row rescaling of WMMA accumulators, whose element layout the API does not expose.
//   Given a split scratch (an MTP head's take-in pass, whose last rows alone are read), the
//   last token's rows of the same kernel come split over the key blocks instead, the same bits
//   (sm70/paged_split.cuh); given one for all rows (vsplit_chunk > 0: speculative verify steps
//   and other groups of 2 to 16 tokens per sequence), every row of the same kernel split over the
//   key blocks, the same bits (sm70/paged_vsplit.cuh, #1211). Over a q8_0 / q4_0 cache
//   (--paged-quant-prefill, #1398) its staged variant: each key block's K and V dequantized to
//   F16 in shared memory 128 dims at a time, then the same WMMA steps (launch_staged).
//
// Both prefill kernels round Q and P to F16 for the MMA (as cuBLAS does for the plain mul_mat
// path); scores, softmax and the output accumulate in F32. On Volta, Turing and consumer
// Blackwell (sm_12x: GB10 measured, relative bias -4.7e-5 over 8K keys) the tensor cores
// truncate (round toward zero) when they add into the accumulator, which biases a long
// accumulator chain toward zero: the WMMA kernel starts every 16-wide K step's MMA from a fresh
// zero fragment and adds it to the running total with ordinary (round-to-nearest) F32 adds; the
// mma.sync kernel keeps its chains to 16 K steps or fewer the same way.
//
// The per-architecture prefill kernels live in sm80/paged_attn.cuh (paged_prefill_mma) and
// sm70/paged_attn.cuh (paged_prefill_m884) and sm75/paged_attn.cuh (paged_prefill_ffma), included below; `launch` picks one per device at run
// time. Decode and the WMMA prefill are portable and stay here, the tiered-pool pieces in
// dispatch.cu.
//
// Files (#955: one nvcc process per head size, so they build in parallel): this header (the
// kernels and their launch code, launch_d), d64.cu, d128.cu, d256.cu, d512.cu (launch_dim<D>, the
// kernels of that head size compiled there), d512_compact.cu (the compact cache's) and dispatch.cu
// (the extern "C" entry points, the prefill kernel choice and the tiered-pool pieces).
//
// The launch goes on the stream of ggml's CUDA backend (legion_cuda_stream in shim.cu),
// between the ggml graph segments before and after it, so no synchronization is needed.

#pragma once

#include "ggml-cuda/common.cuh"
#include "../device_cache.cuh"

#include <mma.h>

#include <cstdint>

extern "C" {

struct legion_paged_attn {
    const float * q;
    int64_t q_nb1, q_nb2, q_nb3;  // bytes
    const half * k;  // F16, or the bytes of a quantized cache (k_type)
    const half * v;
    int64_t kv_row;  // elements per cell: d * n_head_kv
    const int32_t * table;
    int32_t table_width;
    const int32_t * n_past;
    float * dst;
    float * scratch;  // decode with max_split > 1: [d + 2, max_split, n_head, n_seqs]; a
                      // multi-token group on sm_80+ with max_split > 1 (--paged-verify-split):
                      // [d + 2, max_split, n_head, n_tok * n_seqs] (sm80/paged_attn.cuh)
    int32_t max_split;
    int32_t d, n_head, n_head_kv, n_tok, n_seqs;
    float scale;
    int32_t window;  // 0: none
    int32_t ring;    // table entries in a ring, 0: none (see the header)
    int32_t k_type, v_type;  // LEGION_KV_F16 / _Q8_0 / _Q4_0
    int64_t k_cell, v_cell;  // bytes per cell (row) of K and V
    // Prefill over a pool with a host tier (#352): one piece of the key blocks, made by
    // legion_paged_attn_piece. All null / 0: every block through `table`.
    const int32_t * piece_blk;  // [table_width, n_seqs]: per sequence, the piece's blocks (positions / 64), ascending
    const int32_t * piece_ent;  // [table_width, n_seqs]: their pool blocks; e < 0: staging slot -1 - e
    const int32_t * piece_n;    // [n_seqs]: blocks per sequence
    const int32_t * piece_cnt;  // [1]: blocks staged
    const char * k_stage;       // staging slots, laid out as pool blocks
    const char * v_stage;
    float * ml;                 // [2, n_head, n_tok, n_seqs]: each row's running (max, sum); null: none
    int32_t piece;              // 0: write dst (and ml); > 0: merge into dst and ml
    // Non-null (prefill, n_tok > 1): only the last token's rows of each sequence are read
    // afterwards, and the WMMA kernel's result for them is computed split over the key blocks in
    // this scratch (sm70/paged_split.cuh; its size is paged::split_floats on the Rust side);
    // other rows of dst are left as they are.
    float * split;
    int32_t split_seqs;  // sequences the split scratch holds (> 0 with it)
    // Gemma 4's compact global KV cache (#551), read only by the kernels instantiated for it
    // (template parameter C): K and V are views of the same cells, kv heads head_stride
    // elements apart (kv_row = head_stride * n_head_kv), and a piece stages K's cells only
    // (v_stage points into k_stage at V's offset). 0 for every other cache.
    int32_t compact;
    int64_t head_stride;
    // > 0 with `split` (2 to 16 tokens per sequence): every row of the group comes split over
    // the key blocks instead of the last token's (sm70/paged_vsplit.cuh, #1211), the WMMA
    // kernel's bits, with the weights of this many key blocks at a time in the scratch (its size
    // is paged::wmma_split_plan on the Rust side).
    int32_t vsplit_chunk;
    // Heads of 512 at 8 query heads a kv head, not compact, on sm_80+ without a split (Gemma 4's
    // global layers, #1181): 1, 2 or 4 runs the group on paged_prefill_pair (sm80/paged_attn_pair.cuh,
    // each column's output over a warp pair) with that many tokens a CTA (#1161) instead of
    // paged_prefill_mma; the same bits. Picked on the Rust side (paged::d512_pair_tokens) for small
    // groups.
    int32_t d512_pair;
    // Heads of 256 at 6 query heads a kv head, not compact, on sm_80+ without a split (Qwen3.8-27B's
    // attention layers, #689): 1 runs the group on paged_prefill_grid (sm80/paged_attn_grid.cuh,
    // groups of 8 query columns on warp pairs over more CTAs), 2 on paged_prefill_quad (a group on
    // 4 warps, a CTA each) instead of paged_prefill_mma; the same bits. Picked on the Rust side
    // (paged::verify_grid_kind) for small groups.
    int32_t verify_grid;
    // 1: paged_prefill_pair's CTAs prefetch the first line of every K and V block of their keys
    // into L2 at the start (prefetch_walk below, #689), so the keys' pages are translated before
    // the loop reaches them. The same bits either way. Picked on the Rust side
    // (paged::d512_prefetch_for). The quad kernel's prefetch is its own (verify_grid 2 / 3).
    int32_t prefetch;
    // Non-null (a prefill group with images, on a sliding-window layer of a model whose image
    // tokens see each other both ways, Gemma 4, #1217): [n_tok, n_seqs], each token's last
    // visible key when that is past its own position (an image token: its image's last token),
    // else at most its position. Only paged_prefill and paged_prefill_mma read it (the launcher
    // takes them for such a group); the window still starts from the token's own position.
    const int32_t * span;
    // Tokens of the sequence's step before this launch's first (a later part of a prefill group
    // run in two launches, legion_paged_attn_launch_part): its token t is at position
    // n_past[seq] + q_off + t. Only paged_prefill_mma and paged_prefill_qm read it; 0 for every
    // other launch.
    int32_t q_off;
    // > 0 with max_split > 1 (sm_80+, --paged-verify-split-keys, #1133): a 2-16-token group's
    // split over the key blocks at fixed places, every this many blocks from block 0, instead of
    // max_split even runs of each tile's blocks. A row whose visible keys lie in one such run is
    // written as without a split; a row's other runs go to scratch slot run (key block / this)
    // and paged_fixed_combine merges them in run order. Which kernel computes a run, and the
    // other sequences of the batch, do not change a row's bits (sm80/paged_attn.cuh).
    int32_t split_fixed;
    // Non-null (a prompt group whose output feeds a Q4_0 prompt matmul, Gemma 4 QAT's o-proj,
    // src/model/q40_mm.rs): paged_prefill_qm and paged_prefill_mma's plain (one-launch, no
    // pieces, no split) writes put the output's q40_mm quantization here instead of dst, column
    // seq * n_tok + t of d * n_head values (layout 1 of src/cuda/q40_mm.cu: blocks at oq, scales
    // at od, oq_npad columns), the bytes q40_mm's own quantization writes from dst; such a
    // launch counts in legion_paged_attn_oq_launches. Every other kernel ignores it.
    int32_t * oq;
    float * od;
    int32_t oq_npad;
    // Splits per sequence `scratch` has room for (n_tok == 1), at least max_split: the V100's
    // one-token kernel picks its own count up to it (launch_decode_filled). Everything else uses
    // max_split.
    int32_t split_room;
};

enum { LEGION_KV_F16 = 0, LEGION_KV_Q8_0 = 1, LEGION_KV_Q4_0 = 2 };

// Whether the current device's paged kernels read quantized caches by default (the sm_80+
// prefill kernel; on sm_70 / sm_75 the WMMA kernel's staged variant reads them, opt-in:
// legion_paged_attn_wmma_quant_ok).
int legion_paged_attn_quant_ok(void);

// Prefill kernel choice: LEGION_PREFILL_AUTO (sm_80+: paged_prefill_mma; sm_70/75: the WMMA
// kernel), LEGION_PREFILL_M884 (the m8n8k4 one-pass kernel, F16 caches) or LEGION_PREFILL_FFMA
// (the FP32 FMA one-pass kernel, F16 caches, prefill launches without a split scratch). Set
// for all threads (`this_thread` 0), M884 applies on sm_70 devices only, FFMA on sm_75 ones
// only (the caller sets it for those without tensor cores), AUTO elsewhere (sm_75 lacks M884's
// shared memory, sm_80+ would run m8n8k4 emulated). Set for the calling thread (`this_thread`
// 1, tests), it applies on any GPU from sm_70. `this_thread` 2 (tests of the all-threads
// choice): the calling thread reads `kernel` in place of the all-threads choice, with its
// per-architecture limits, and the other threads keep theirs (-1 ends it).
//
// LEGION_PREFILL_WMMA (tests and the LEGION_DEBUG_PAGED_WMMA debug switch): sm_70 / sm_75's
// default kernels (the WMMA kernel, and for q8_0 / q4_0 caches its staged variant) on any GPU
// from sm_70, so their code can be checked on newer GPUs; for all threads too.
enum { LEGION_PREFILL_AUTO = 0, LEGION_PREFILL_M884 = 1, LEGION_PREFILL_FFMA = 2, LEGION_PREFILL_WMMA = 3 };
void legion_paged_attn_set_prefill(int kernel, int this_thread);

// Whether the current device runs the WMMA prefill kernel's variant over q8_0 / q4_0 caches
// (sm_70+; #1398): it stages each key block's K and V dequantized to F16 in shared memory.
int legion_paged_attn_wmma_quant_ok(void);

// Prefill launches over a q8_0 / q4_0 cache through the WMMA kernel's staged variant or the
// FP32 FMA kernel (#1398) from the calling thread so far (tests).
int64_t legion_paged_attn_wq_launches(void);

// Prefill launches of the m8n8k4 kernel from the calling thread so far (tests).
int64_t legion_paged_attn_m884_launches(void);

// Prefill launches of the FP32 FMA kernel from the calling thread so far (tests).
int64_t legion_paged_attn_ffma_launches(void);

// One-token launches over F16 caches from the calling thread: 1 paged_decode_f16 with max_split
// splits, 0 paged_decode, -1 the device's default (a V100: launch_decode_filled); and
// paged_decode_f16's launches from it so far (tests).
void legion_paged_attn_set_decode_f16(int on);
int64_t legion_paged_attn_decode_f16_launches(void);

// The V100 one-token kernel's splits per sequence (fill_splits; tests).
int legion_paged_attn_fill_splits(int slots, int units, int room, int blocks);

// Launches of the WMMA kernel's all-row split (vsplit, #1211) from the calling thread so far.
int64_t legion_paged_attn_vsplit_launches(void);

// Whether prefill groups on compute capability 12.x take the queries-as-M kernel
// (sm80/paged_attn_qm.cuh, the same bits as paged_prefill_mma) where it covers them and its grid
// is faster (fa_qm::pays): `on` 1 (the default) or 0, or 2 (benches) for every group it covers,
// for all threads (`this_thread` 0) or for the calling thread only (`this_thread` 1, tests and
// benches; -1 ends it). Plus 256 times a variant of the kernel (the same bits): 0 the default, 1
// without the ping-pong at 6 query heads a kv head, 2 (benches) with it at 4 and 8 too
// (fa_qm::launch).
void legion_paged_attn_set_qm(int on, int this_thread);

// Launches of the queries-as-M kernel from the calling thread so far.
int64_t legion_paged_attn_qm_launches(void);

// Launches from the calling thread so far that wrote the quantized output (oq) in place of dst.
int64_t legion_paged_attn_oq_launches(void);

// Whether prefill launches on the current device take the WMMA kernel, which a split scratch
// (legion_paged_attn::split) replaces for the last token's rows: sm_70 / sm_75 without the
// m8n8k4 opt-in.
int legion_paged_attn_split_ok(void);

// 0 on success; 1 for an unsupported shape (head size, GQA ratio); 2 for a CUDA launch error.
int legion_paged_attn_launch(const legion_paged_attn * p, void * stream);

// Part `part` (1 or 2) of a prefill group of one sequence (p's whole group, q_off 0) in two
// launches with the bits of one (#1133): the group's kernel picked once from p, the cut at the
// first multiple of its tokens per CTA from `n0` on (at most p->n_tok), part 1 its tokens before
// the cut and part 2 the rest (nothing if none), each through the CTAs the one launch runs for
// them. Where the group would not take paged_prefill_mma or paged_prefill_qm whole (a split,
// pieces, spans, the variants for small groups, another kernel choice), part 1 is the one launch
// and part 2 nothing. Returns as legion_paged_attn_launch.
int legion_paged_attn_launch_part(const legion_paged_attn * p, int32_t n0, int32_t part, void * stream);

// Parts launched as parts (legion_paged_attn_launch_part, not the one launch) from the calling
// thread so far (tests).
int64_t legion_paged_attn_part_launches(void);

// What the calling thread's last legion_paged_attn_launch_part of a part 1 did, into out[3]:
// out[0] 0 if the group ran as parts, else why it ran as the one launch (LEGION_PART_*);
// out[1] the parts' kernel (0 paged_prefill_mma, 1 paged_prefill_qm, 2 its ping-pong); out[2]
// the cut. For the log.
void legion_paged_attn_part_info(int32_t * out);

enum {
    LEGION_PART_COMPACT = 1,
    LEGION_PART_ONE_TOKEN,
    LEGION_PART_SEQS,
    LEGION_PART_Q_OFF,
    LEGION_PART_NO_MMA,
    LEGION_PART_M884,
    LEGION_PART_FFMA,
    LEGION_PART_KV_SPLIT,
    LEGION_PART_SPANS,
    LEGION_PART_PIECES,
    LEGION_PART_SPLIT_SCRATCH,
    LEGION_PART_GRID,
    LEGION_PART_PAIR,
    LEGION_PART_HEADS,
};

// Piece `piece` of a prefill over a pool whose blocks from `hbm_blocks` on are in host memory
// (#352): the device blocks (piece 0) and the host blocks `piece * cap ..` (in the order of the
// sequences and their positions) up to `cap` of them, the host ones copied once into p's
// staging slots. Fills p's piece_* arrays (which must point to device memory for them) and
// `src` ([cap] ints of scratch), on `stream`. 0 on success, 2 for a CUDA launch error.
int legion_paged_attn_piece(const legion_paged_attn * p, int32_t hbm_blocks, int32_t cap, int32_t piece,
                            int32_t * src, void * stream);

}  // extern "C"

// The prefill kernel choice and the m8n8k4 and FFMA launch counts (legion_paged_attn_set_prefill),
// one copy for every translation unit: defined in dispatch.cu.
namespace legion_paged {
extern int g_prefill;
extern thread_local int t_prefill;
extern thread_local int t_prefill_all;
extern thread_local int64_t t_m884_launches;
extern thread_local int64_t t_ffma_launches;
extern thread_local int64_t t_vsplit_launches;
extern thread_local int64_t t_wq_launches;
extern int g_qm;
extern thread_local int t_qm;
extern thread_local int64_t t_qm_launches;
extern thread_local int t_decode_f16;
extern thread_local int64_t t_decode_f16_launches;
extern thread_local int64_t t_oq_launches;
extern thread_local int64_t t_part_launches;
extern thread_local int32_t t_part_info[3];
}  // namespace legion_paged

namespace {

constexpr int BLK = 64;  // positions per KV block (KV_BLOCK on the Rust side)

using legion_paged::g_prefill;
using legion_paged::t_prefill;
using legion_paged::t_prefill_all;
using legion_paged::t_m884_launches;
using legion_paged::t_ffma_launches;
using legion_paged::t_vsplit_launches;
using legion_paged::t_wq_launches;
using legion_paged::t_qm_launches;
using legion_paged::t_decode_f16;
using legion_paged::t_decode_f16_launches;
using legion_paged::t_oq_launches;
using legion_paged::t_part_launches;
using legion_paged::t_part_info;

// The queries-as-M prefill kernel's setting for the calling thread (legion_paged_attn_set_qm):
// the mode in the low byte, the variant above it.
int qm_setting() {
    return legion_paged::t_qm >= 0 ? legion_paged::t_qm : __atomic_load_n(&legion_paged::g_qm, __ATOMIC_RELAXED);
}

// The mode: 0 off, 1 on where it takes the op, 2+ (benches) on for every group it covers.
int qm_mode() {
    return qm_setting() & 0xff;
}

// The kernel's variant: 0 the default, 1 without the ping-pong, 2 (benches) with it at 4, 6 and 8
// query heads a kv head (fa_qm::launch), the same bits.
int qm_variant() {
    return qm_setting() >> 8;
}

// Whether the current device is sm_70 (cached per device).
bool device_is_sm70() {
    return legion_device::compute_capability() == 70;
}

// Whether one-token launches over F16 caches of head size d take paged_decode_f16: where it was
// measured faster, 12.x (a GB10), 7.0 (a V100) and 8.9 (an L40S, heads of 128 and 256 only).
bool decode_batched(int d) {
    if (t_decode_f16 >= 0) {
        return t_decode_f16 == 1;
    }
    const int cc = legion_device::compute_capability();
    return cc / 10 == 12 || cc == 70 || (cc == 89 && d <= 256);
}

// The all-threads prefill choice as the calling thread reads it (see
// legion_paged_attn_set_prefill).
int prefill_for_all() {
    return t_prefill_all >= 0 ? t_prefill_all : __atomic_load_n(&g_prefill, __ATOMIC_RELAXED);
}

// Whether prefill launches take the m8n8k4 kernel (see legion_paged_attn_set_prefill).
bool use_m884() {
    if (t_prefill >= 0) {
        return t_prefill == LEGION_PREFILL_M884;
    }
    return prefill_for_all() == LEGION_PREFILL_M884 && device_is_sm70();
}

// Whether prefill launches take the FP32 FMA kernel (see legion_paged_attn_set_prefill).
bool use_ffma() {
    if (t_prefill >= 0) {
        return t_prefill == LEGION_PREFILL_FFMA;
    }
    return prefill_for_all() == LEGION_PREFILL_FFMA && legion_device::compute_capability() == 75;
}

// Whether prefill launches take sm_70 / sm_75's default kernels on a GPU that has the sm_80+
// one (LEGION_PREFILL_WMMA, see legion_paged_attn_set_prefill).
bool use_wmma() {
    if (t_prefill >= 0) {
        return t_prefill == LEGION_PREFILL_WMMA;
    }
    return prefill_for_all() == LEGION_PREFILL_WMMA;
}

// The first cell of the block holding positions b * BLK .. of a sequence whose table is `tab`.
__device__ __forceinline__ int64_t block_cell(const int32_t * tab, int b, int ring) {
    return (int64_t) tab[ring > 0 ? b % ring : b] * BLK;
}

// The key blocks a prefill CTA walks: blocks [b_first, b_last] of its sequence, or (a piece
// of a tiered pool) those of them in the piece. Walk entries i0 .. i1 - 1.
struct Walk {
    const int32_t * blk;  // null: entry i is block i
    const int32_t * ent;  // the sequence's table, or the piece's entries
    int ring, i0, i1;

    __device__ __forceinline__ int block(int i) const { return blk ? blk[i] : i; }

    // The first byte of entry i's block in `base` (a pool), or in `stage` for a staged one.
    __device__ __forceinline__ const char * cells(const void * base, const char * stage, int i, int64_t cell_bytes) const {
        const int e = blk ? ent[i] : ent[ring > 0 ? i % ring : i];
        return e >= 0 ? (const char *) base + (int64_t) e * BLK * cell_bytes
                      : stage + (int64_t) (-1 - e) * BLK * cell_bytes;
    }
};

// The first of the n ascending values at v that is >= x (n if none).
__device__ __forceinline__ int lower_bound(const int32_t * v, int n, int x) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (v[mid] < x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ Walk walk(const legion_paged_attn & p, int seq, int b_first, int b_last) {
    const int64_t row = (int64_t) seq * p.table_width;
    if (!p.piece_blk) {
        return {nullptr, p.table + row, p.ring, b_first, b_last + 1};
    }
    const int32_t * blk = p.piece_blk + row;
    const int n = p.piece_n[seq];
    return {blk, p.piece_ent + row, 0, lower_bound(blk, n, b_first), lower_bound(blk, n, b_last + 1)};
}

// Whether a prefill CTA of a later piece has nothing to add (its rows keep their output).
__device__ __forceinline__ bool piece_idle(const legion_paged_attn & p, const Walk & w) {
    return p.piece > 0 && (*p.piece_cnt == 0 || w.i0 >= w.i1);
}

// With p.prefetch (#689; paged_prefill_quad's prefetch for the other kernels): one
// prefetch.global.L2 of the first line of every K and V block of walk entries [w.i0, w.i1), the
// CTA's `nt` threads in turn, issued right after the kernel's first loads. In a model each call
// comes after other layers' traffic and meets its keys' page translations cold; this has them
// translated before the loop gets there. Reads nothing into registers and writes nothing: the
// same bits.
__device__ __forceinline__ void prefetch_walk(const legion_paged_attn & p, const Walk & w, int nt) {
    if (!p.prefetch) {
        return;
    }
    const int n = (w.i1 - w.i0) * 2;
    for (int x = threadIdx.x; x < n; x += nt) {
        const int    i = w.i0 + x / 2;
        const char * a = x % 2 == 0 ? w.cells(p.k, p.k_stage, i, p.k_cell) : w.cells(p.v, p.v_stage, i, p.v_cell);
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(a));
    }
}

// The first element of kv head kvh in a cell: kvh * D, or in Gemma 4's compact cache (C, #551)
// kvh * p.head_stride. Only the C instantiations read p.head_stride.
template <int D, bool C>
__device__ __forceinline__ int head_at(const legion_paged_attn & p, int kvh) {
    if constexpr (C) {
        return (int) (kvh * p.head_stride);
    } else {
        return kvh * D;
    }
}

// Merging a row into the earlier pieces' result (#352): with this launch's (m, l) (natural or
// log2 units, LOG2) and the earlier pieces' (m0, l0) in p.ml at `row`: (fa, fb, m', l'), the
// weights of the old and this launch's normalized outputs and the row's new running (max, sum).
// Piece 0: (0, 1, m, l).
template <bool LOG2>
__device__ __forceinline__ float4 merge_row(const legion_paged_attn & p, int64_t row, float m, float l) {
    if (p.piece == 0) {
        return make_float4(0.0f, 1.0f, m, l);
    }
    const int64_t rows = (int64_t) p.n_head * p.n_tok * p.n_seqs;
    const float m0 = p.ml[row], l0 = p.ml[rows + row];
    const float mx = fmaxf(m0, m);
    if (mx == -INFINITY) {
        return make_float4(1.0f, 0.0f, m0, l0);
    }
    const float a = l0 * (LOG2 ? exp2f(m0 - mx) : expf(m0 - mx));
    const float b = l * (LOG2 ? exp2f(m - mx) : expf(m - mx));
    return make_float4(a / (a + b), b / (a + b), mx, a + b);
}

__device__ __forceinline__ void store_ml(const legion_paged_attn & p, int64_t row, float4 f) {
    const int64_t rows = (int64_t) p.n_head * p.n_tok * p.n_seqs;
    p.ml[row] = f.z;
    p.ml[rows + row] = f.w;
}

// The quantized output (p.oq): q40_quant4's expressions (src/cuda/q40_mm.cu) under the same
// flags, so the bytes q40_mm's quantization writes from the F32 output. A block's scale inverse
// from its largest |x|.
__device__ __forceinline__ float oq_dinv(float amax) {
    return 127.0f / amax;
}

// Value x's quant as the byte q40_quant4 stores.
__device__ __forceinline__ uint32_t oq_byte(float x, float d_inv) {
    const signed char q = roundf(x * d_inv);
    return (uint8_t) q;
}

// Layout 1's place of column col's block kb (q40_quant4's): its tile, and the column in it.
__device__ __forceinline__ int64_t oq_tile(const legion_paged_attn & p, int64_t col, int kb) {
    return (int64_t) kb * p.oq_npad + (col & ~(int64_t) 127);
}

// Word `s` (values 4s .. 4s + 3, the first in the low byte) of column col's block kb.
__device__ __forceinline__ void oq_word(const legion_paged_attn & p, int64_t col, int kb, int s, uint32_t word) {
    const int w = s < 4 ? 2 * s : 2 * (s - 4) + 1;
    const int c = (int) (col & 127), nt = c / 8, g = c % 8;
    p.oq[oq_tile(p, col, kb) * 8 + ((nt / 2 * 8 + g) * 4 + w / 2) * 4 + nt % 2 * 2 + w % 2] = (int32_t) word;
}

// The scale of column col's block kb.
__device__ __forceinline__ void oq_scale(const legion_paged_attn & p, int64_t col, int kb, float d_inv) {
    const int c = (int) (col & 127), nt = c / 8, g = c % 8;
    const float d = 1.0f / d_inv;
    p.od[oq_tile(p, col, kb) + (g / 2) * 32 + 2 * nt + g % 2] = __half2float(__float2half(d));
}

template <int N>
__device__ __forceinline__ void load_halves(const half * src, float * out);

// Quantized caches (ggml's block formats, 32 values per block): q8_0 = F16 scale + 32 int8;
// q4_0 = F16 scale + 16 bytes of nibbles (values 0..15 low, 16..31 high, minus 8).
constexpr int QK = 32;

// Values e .. e + N - 1 (N a power of two up to 8 or 16, within one block for N <= 32 and
// aligned to N) of the row at `row` (bytes) of a cache of type `ty`, as floats; F16 rows read
// `row` as halves.
template <int N>
__device__ __forceinline__ void load_row(const char * row, int ty, int e, float * out);

template <int N>
__device__ __forceinline__ void load_quant(const char * row, int ty, int e, float * out) {
    if (ty == LEGION_KV_Q8_0) {
        const char * blk = row + (e / QK) * 34;
        const float d = __half2float(*(const half *) blk);
        const int8_t * q = (const int8_t *) (blk + 2) + e % QK;
#pragma unroll
        for (int i = 0; i < N; i++) {
            out[i] = d * q[i];
        }
    } else {
        const char * blk = row + (e / QK) * 18;
        const float d = __half2float(*(const half *) blk);
        const int i0 = e % QK;
        const uint8_t * q = (const uint8_t *) (blk + 2) + i0 % 16;
        const int shift = i0 < 16 ? 0 : 4;
#pragma unroll
        for (int i = 0; i < N; i++) {
            out[i] = d * (float) ((int) ((q[i] >> shift) & 15) - 8);
        }
    }
}

template <int N>
__device__ __forceinline__ void load_row(const char * row, int ty, int e, float * out) {
    if (ty == LEGION_KV_F16) {
        load_halves<N>((const half *) row + e, out);
    } else if constexpr (N > 16) {
        load_quant<16>(row, ty, e, out);
        load_quant<16>(row, ty, e + 16, out + 16);
    } else {
        load_quant<N>(row, ty, e, out);
    }
}

// The staged prefill kernels (#1398) dequantize q8_0 / q4_0 caches to F16 on their way into
// shared memory: d * q rounded to F16 once, the values an F16 copy of the cache holds.
//
// A whole q8_0 / q4_0 block in aligned 4-byte words (#1398 follow-up: a block a thread, about a
// third of the registers and loads of 8-value pieces in 2-byte loads). A row's blocks are
// 2-byte aligned, so the window starts at the word at or just below the block (qw: 9 words for
// q8_0, 5 for q4_0; the rest zero) and stays inside the row's 4-byte words. Returns 2 when the
// block starts 2 bytes into qw[0] (its scale is then qw[0]'s upper half and its quants start at
// qw[1]), else 0.
__device__ __forceinline__ uint32_t qblock_words(const char * blk, bool q8, uint32_t qw[9]) {
    const uint32_t * w = (const uint32_t *) ((uintptr_t) blk & ~(uintptr_t) 3);
#pragma unroll
    for (int k = 0; k < 9; k++) {
        qw[k] = k < 5 || q8 ? w[k] : 0;
    }
    return (uint32_t) ((uintptr_t) blk & 2);
}

// qblock_words' block (s: its return value) as 32 F16 values in order (o16: 16 F16 pairs), d * q
// rounded to F16 once: q is an exact F16 integer (0x6400 | byte,
// minus 1024 + the bias) and the F16 product of d and q is that rounding (d * q is exact in
// F32), so a tile of them holds the bits an F16 copy of the cache would (quant_tests checks it
// bit for bit).
//
// qblock_pair: bytes sel picks from x (0x4140: bytes 0, 1; 0x4342: bytes 2, 3), each an
// unsigned quant plus `bias`, as the F16 pair (d * q, d * q').
__device__ __forceinline__ uint32_t qblock_pair(uint32_t x, uint32_t sel, float bias, half2 d2) {
    const uint32_t h = __byte_perm(x, 0x64646464u, sel);
    const half2 v = __hmul2_rn(__hsub2(*(const half2 *) &h, __float2half2_rn(bias)), d2);
    return *(const uint32_t *) &v;
}

__device__ __forceinline__ void qblock_f16(const uint32_t qw[9], uint32_t s, bool q8, uint32_t o16[16]) {
    const half d = __ushort_as_half((unsigned short) (qw[0] >> (8 * s)));
    const half2 d2 = __halves2half2(d, d);
    // Quant word k: bytes 4k .. 4k + 3 of the block's quants.
    auto qword = [&](int k) { return __funnelshift_rc(qw[k], qw[k + 1], 16 + 8 * s); };
    auto pair = [&](uint32_t x, uint32_t sel, float bias) { return qblock_pair(x, sel, bias, d2); };
    if (q8) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t x = qword(k) ^ 0x80808080u;
            o16[2 * k]     = pair(x, 0x4140, 1152.0f);
            o16[2 * k + 1] = pair(x, 0x4342, 1152.0f);
        }
    } else {
        // q4_0: byte k holds value k (low nibble) and value k + 16 (high nibble).
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t x = qword(k), lo = x & 0x0f0f0f0fu, hi = x >> 4 & 0x0f0f0f0fu;
            o16[2 * k]         = pair(lo, 0x4140, 1032.0f);
            o16[2 * k + 1]     = pair(lo, 0x4342, 1032.0f);
            o16[8 + 2 * k]     = pair(hi, 0x4140, 1032.0f);
            o16[8 + 2 * k + 1] = pair(hi, 0x4342, 1032.0f);
        }
    }
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, o);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o));
    }
    return x;
}

// N consecutive halves (N * 2 bytes, aligned to that) as floats.
template <int N>
__device__ __forceinline__ void load_halves(const half * src, float * out) {
    static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 16, "unsupported vector width");
    if constexpr (N == 8) {
        const uint4 raw = *(const uint4 *) src;
        const half2 * h = (const half2 *) &raw;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __half22float2(h[i]);
            out[2 * i]     = f.x;
            out[2 * i + 1] = f.y;
        }
    } else if constexpr (N == 16) {
        load_halves<8>(src, out);
        load_halves<8>(src + 8, out + 8);
    } else if constexpr (N == 4) {
        const uint2 raw = *(const uint2 *) src;
        const half2 * h = (const half2 *) &raw;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const float2 f = __half22float2(h[i]);
            out[2 * i]     = f.x;
            out[2 * i + 1] = f.y;
        }
    } else if constexpr (N == 2) {
        const float2 f = __half22float2(*(const half2 *) src);
        out[0] = f.x;
        out[1] = f.y;
    } else {
        out[0] = __half2float(*src);
    }
}

// Splits of a sequence with `nblk` blocks, and the blocks of split `s`.
__device__ __forceinline__ int n_splits(int max_split, int nblk) {
    return min(max_split, nblk);
}

// The first key position a query at `pos` sees.
__device__ __forceinline__ int first_key(int pos, int window) {
    return window > 0 ? max(0, pos - window + 1) : 0;
}

// The last key position token t (at `pos`) of sequence seq sees: `pos`, or its image's last
// token through p.span (Gemma 4's image tokens on sliding-window layers, #1217).
__device__ __forceinline__ int span_limit(const legion_paged_attn & p, int seq, int t, int pos) {
    return p.span ? max(pos, p.span[(int64_t) seq * p.n_tok + min(t, p.n_tok - 1)]) : pos;
}

// Decode: the blocks [*b_first, *b_end) holding the keys of a sequence of `len` positions.
__device__ __forceinline__ void decode_blocks(int len, int window, int * b_first, int * b_end) {
    *b_first = first_key(len - 1, window) / BLK;
    *b_end   = (len + BLK - 1) / BLK;
}

// HS > 1: the G query heads of a kv head split over HS CTAs of G / HS heads each (blockIdx.x =
// kv head * HS + part), for launches with few kv heads and sequences (NemoChonk's one kv head of
// 16 query heads at 1 user: one CTA per key block left most SMs idle). Each head's sums are the
// same either way, so are the bits.
//
// Threads of a one-token CTA: 4 warps, 2 at heads of 64, so that a thread has at least one
// output dim.
template <int D>
constexpr int DECODE_THREADS = D < 128 ? 64 : 128;

template <int D, int G, bool C = false, int HS = 1>
__global__ void __launch_bounds__(DECODE_THREADS<D>) paged_decode(const legion_paged_attn p) {
    static_assert(G % HS == 0, "the heads split evenly");
    constexpr int GH = G / HS;          // query heads per CTA
    constexpr int NW = DECODE_THREADS<D> / 32;  // warps
    constexpr int E  = D / 32;          // K elements per lane
    constexpr int VE = D / (32 * NW);   // V elements (output dims) per thread
    const int kvh = blockIdx.x / HS, seq = blockIdx.y, split = blockIdx.z;
    const int h0 = kvh * G + (blockIdx.x % HS) * GH;  // this CTA's first query head
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

    const int len   = p.n_past[seq] + 1;
    const int first = first_key(len - 1, p.window);
    int bf, be;
    decode_blocks(len, p.window, &bf, &be);
    const int nblk = be - bf;
    const int ns   = n_splits(p.max_split, nblk);
    if (split >= ns) {
        return;
    }
    const int b0 = bf + split * nblk / ns, b1 = bf + (split + 1) * nblk / ns;

    __shared__ float s[GH][BLK];
    __shared__ float alpha[GH], stat_m[GH], stat_l[GH];

    float qr[GH][E];
#pragma unroll
    for (int g = 0; g < GH; g++) {
        const float * qh = (const float *) ((const char *) p.q + seq * p.q_nb3 + (h0 + g) * p.q_nb1);
#pragma unroll
        for (int e = 0; e < E; e++) {
            qr[g][e] = qh[lane * E + e] * p.scale;
        }
    }
    if (threadIdx.x < GH) {
        stat_m[threadIdx.x] = -INFINITY;
        stat_l[threadIdx.x] = 0.0f;
    }
    float acc[GH][VE];
#pragma unroll
    for (int g = 0; g < GH; g++) {
#pragma unroll
        for (int e = 0; e < VE; e++) {
            acc[g][e] = 0.0f;
        }
    }
    const int32_t * tab = p.table + (int64_t) seq * p.table_width;
    __syncthreads();

    for (int b = b0; b < b1; b++) {
        const int64_t cell0 = block_cell(tab, b, p.ring);
        const int npos = min(BLK, len - b * BLK);
        // Positions before the window's first key (in its first block) weigh nothing.
        const int skip = max(0, first - b * BLK);

        // Scores: warp w takes positions w, w + NW, ...
        for (int j = warp; j < BLK; j += NW) {
            float dot[GH];
#pragma unroll
            for (int g = 0; g < GH; g++) {
                dot[g] = 0.0f;
            }
            if (j < npos && j >= skip) {
                float kf[E];
                load_row<E>((const char *) p.k + (cell0 + j) * p.k_cell, p.k_type, head_at<D, C>(p, kvh) + lane * E, kf);
#pragma unroll
                for (int e = 0; e < E; e++) {
#pragma unroll
                    for (int g = 0; g < GH; g++) {
                        dot[g] += qr[g][e] * kf[e];
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GH; g++) {
                dot[g] = warp_sum(dot[g]);
            }
            if (lane == 0) {
#pragma unroll
                for (int g = 0; g < GH; g++) {
                    s[g][j] = j < npos && j >= skip ? dot[g] : -INFINITY;
                }
            }
        }
        __syncthreads();

        // Online softmax: new max, rescale factor, running sum; scores become weights.
        for (int g = warp; g < GH; g += NW) {
            const float a = s[g][lane], c = s[g][lane + 32];
            const float m_old = stat_m[g];
            const float m_new = fmaxf(m_old, warp_max(fmaxf(a, c)));
            const float ea = expf(a - m_new), ec = expf(c - m_new);
            s[g][lane]      = ea;
            s[g][lane + 32] = ec;
            const float sum = warp_sum(ea + ec);
            if (lane == 0) {
                const float al = expf(m_old - m_new);
                alpha[g]  = al;
                stat_l[g] = stat_l[g] * al + sum;
                stat_m[g] = m_new;
            }
        }
        __syncthreads();

        float al[GH];
#pragma unroll
        for (int g = 0; g < GH; g++) {
            al[g] = alpha[g];
#pragma unroll
            for (int e = 0; e < VE; e++) {
                acc[g][e] *= al[g];
            }
        }
        const char * vb = (const char *) p.v + cell0 * p.v_cell;
        const int ve0 = head_at<D, C>(p, kvh) + threadIdx.x * VE;
        // load_row branches on the cache type for every row, so nvcc keeps the loads of the
        // unrolled rows apart: one row in flight at a time (paged_decode_f16 batches them).
#pragma unroll 8
        for (int j = skip; j < npos; j++) {
            float vf[VE];
            load_row<VE>(vb + j * p.v_cell, p.v_type, ve0, vf);
#pragma unroll
            for (int g = 0; g < GH; g++) {
                const float w = s[g][j];
#pragma unroll
                for (int e = 0; e < VE; e++) {
                    acc[g][e] += w * vf[e];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < GH; g++) {
        const int h = h0 + g;
        if (ns == 1) {
            const float inv = 1.0f / stat_l[g];
            float * o = p.dst + ((int64_t) seq * p.n_head + h) * D + threadIdx.x * VE;
#pragma unroll
            for (int e = 0; e < VE; e++) {
                o[e] = acc[g][e] * inv;
            }
        } else {
            float * part = p.scratch + (((int64_t) seq * p.n_head + h) * p.max_split + split) * (D + 2);
            if (threadIdx.x == 0) {
                part[0] = stat_m[g];
                part[1] = stat_l[g];
            }
#pragma unroll
            for (int e = 0; e < VE; e++) {
                part[2 + threadIdx.x * VE + e] = acc[g][e];
            }
        }
    }
}

// N (2, 4, 8, 16) consecutive halves as they are.
template <int N>
__device__ __forceinline__ void raw_halves(const half * src, half2 * out) {
    if constexpr (N == 2) {
        out[0] = *(const half2 *) src;
    } else if constexpr (N == 4) {
        *(uint2 *) out = *(const uint2 *) src;
    } else {
#pragma unroll
        for (int i = 0; i < N / 8; i++) {
            *(uint4 *) (out + 4 * i) = *(const uint4 *) (src + 8 * i);
        }
    }
}

// paged_decode for F16 caches, the same bits for the same splits: a warp loads the K rows of KB
// positions, then multiplies; a thread loads its elements of VB V rows, then adds them, so a CTA waits for
// memory once a batch and not at every row. Rows past the last position load that one again and
// are left out of the sums. Every load has the address and the width it has in paged_decode.
template <int D, int G, bool C = false, int HS = 1>
__global__ void __launch_bounds__(DECODE_THREADS<D>) paged_decode_f16(const legion_paged_attn p) {
    static_assert(G % HS == 0, "the heads split evenly");
    constexpr int GH = G / HS;          // query heads per CTA
    constexpr int NW = DECODE_THREADS<D> / 32;  // warps
    constexpr int E  = D / 32;          // K elements per lane
    constexpr int VE = D / (32 * NW);   // V elements (output dims) per thread
    constexpr int KB = 4, VB = 16;      // K rows per warp and V rows in flight
    const int kvh = blockIdx.x / HS, seq = blockIdx.y, split = blockIdx.z;
    const int h0 = kvh * G + (blockIdx.x % HS) * GH;  // this CTA's first query head
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

    const int len   = p.n_past[seq] + 1;
    const int first = first_key(len - 1, p.window);
    int bf, be;
    decode_blocks(len, p.window, &bf, &be);
    const int nblk = be - bf;
    const int ns   = n_splits(p.max_split, nblk);
    if (split >= ns) {
        return;
    }
    const int b0 = bf + split * nblk / ns, b1 = bf + (split + 1) * nblk / ns;

    __shared__ float s[GH][BLK];
    __shared__ float alpha[GH], stat_m[GH], stat_l[GH];

    float qr[GH][E];
#pragma unroll
    for (int g = 0; g < GH; g++) {
        const float * qh = (const float *) ((const char *) p.q + seq * p.q_nb3 + (h0 + g) * p.q_nb1);
#pragma unroll
        for (int e = 0; e < E; e++) {
            qr[g][e] = qh[lane * E + e] * p.scale;
        }
    }
    if (threadIdx.x < GH) {
        stat_m[threadIdx.x] = -INFINITY;
        stat_l[threadIdx.x] = 0.0f;
    }
    float acc[GH][VE];
#pragma unroll
    for (int g = 0; g < GH; g++) {
#pragma unroll
        for (int e = 0; e < VE; e++) {
            acc[g][e] = 0.0f;
        }
    }
    const int32_t * tab = p.table + (int64_t) seq * p.table_width;
    __syncthreads();

    for (int b = b0; b < b1; b++) {
        const int64_t cell0 = block_cell(tab, b, p.ring);
        const int npos = min(BLK, len - b * BLK);
        // Positions before the window's first key (in its first block) weigh nothing.
        const int skip = max(0, first - b * BLK);

        // Scores: warp w takes positions w, w + NW, ..., KB of them in flight at once.
        for (int j0 = warp; j0 < BLK; j0 += NW * KB) {
            __align__(16) half2 kr[KB][E / 2];
#pragma unroll
            for (int u = 0; u < KB; u++) {
                const int j = min(j0 + u * NW, npos - 1);
                raw_halves<E>((const half *) ((const char *) p.k + (cell0 + j) * p.k_cell) + head_at<D, C>(p, kvh) + lane * E, kr[u]);
            }
#pragma unroll
            for (int u = 0; u < KB; u++) {
                const int j = j0 + u * NW;
                float dot[GH];
#pragma unroll
                for (int g = 0; g < GH; g++) {
                    dot[g] = 0.0f;
                }
#pragma unroll
                for (int e = 0; e < E / 2; e++) {
                    const float2 f = __half22float2(kr[u][e]);
#pragma unroll
                    for (int g = 0; g < GH; g++) {
                        dot[g] += qr[g][2 * e] * f.x;
                    }
#pragma unroll
                    for (int g = 0; g < GH; g++) {
                        dot[g] += qr[g][2 * e + 1] * f.y;
                    }
                }
#pragma unroll
                for (int g = 0; g < GH; g++) {
                    dot[g] = warp_sum(dot[g]);
                }
                if (lane == 0) {
#pragma unroll
                    for (int g = 0; g < GH; g++) {
                        s[g][j] = j < npos && j >= skip ? dot[g] : -INFINITY;
                    }
                }
            }
        }
        __syncthreads();

        // Online softmax: new max, rescale factor, running sum; scores become weights.
        for (int g = warp; g < GH; g += NW) {
            const float a = s[g][lane], c = s[g][lane + 32];
            const float m_old = stat_m[g];
            const float m_new = fmaxf(m_old, warp_max(fmaxf(a, c)));
            const float ea = expf(a - m_new), ec = expf(c - m_new);
            s[g][lane]      = ea;
            s[g][lane + 32] = ec;
            const float sum = warp_sum(ea + ec);
            if (lane == 0) {
                const float al = expf(m_old - m_new);
                alpha[g]  = al;
                stat_l[g] = stat_l[g] * al + sum;
                stat_m[g] = m_new;
            }
        }
        __syncthreads();

        float al[GH];
#pragma unroll
        for (int g = 0; g < GH; g++) {
            al[g] = alpha[g];
#pragma unroll
            for (int e = 0; e < VE; e++) {
                acc[g][e] *= al[g];
            }
        }
        const half * vb = (const half *) ((const char *) p.v + cell0 * p.v_cell) + head_at<D, C>(p, kvh) + threadIdx.x * VE;
        // VB rows in flight at once; the sums keep their order.
        for (int j0 = skip; j0 < npos; j0 += VB) {
            __align__(8) half vr[VB][VE];
#pragma unroll
            for (int u = 0; u < VB; u++) {
                const half * src = (const half *) ((const char *) vb + min(j0 + u, npos - 1) * p.v_cell);
                if constexpr (VE == 1) {
                    vr[u][0] = *src;
                } else {
                    raw_halves<VE>(src, (half2 *) vr[u]);
                }
            }
#pragma unroll
            for (int u = 0; u < VB; u++) {
                const int j = j0 + u;
                if (j < npos) {
#pragma unroll
                    for (int g = 0; g < GH; g++) {
                        const float w = s[g][j];
#pragma unroll
                        for (int e = 0; e < VE; e++) {
                            acc[g][e] += w * __half2float(vr[u][e]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < GH; g++) {
        const int h = h0 + g;
        if (ns == 1) {
            const float inv = 1.0f / stat_l[g];
            float * o = p.dst + ((int64_t) seq * p.n_head + h) * D + threadIdx.x * VE;
#pragma unroll
            for (int e = 0; e < VE; e++) {
                o[e] = acc[g][e] * inv;
            }
        } else {
            float * part = p.scratch + (((int64_t) seq * p.n_head + h) * p.max_split + split) * (D + 2);
            if (threadIdx.x == 0) {
                part[0] = stat_m[g];
                part[1] = stat_l[g];
            }
#pragma unroll
            for (int e = 0; e < VE; e++) {
                part[2 + threadIdx.x * VE + e] = acc[g][e];
            }
        }
    }
}

// The most kv heads times sequences a one-token launch splits the query heads of
// (paged_decode's HS): up to 4 users of NemoChonk's one kv head.
constexpr int DECODE_HEAD_SPLIT_MAX = 4;

// Merges the decode splits of (head, sequence); one thread per output dim.
template <int D>
__global__ void __launch_bounds__(D) paged_combine(const legion_paged_attn p) {
    const int h = blockIdx.x, seq = blockIdx.y;
    const int len  = p.n_past[seq] + 1;
    int bf, be;
    decode_blocks(len, p.window, &bf, &be);
    const int ns   = n_splits(p.max_split, be - bf);
    if (ns == 1) {
        return;  // written by the decode kernel
    }
    const float * part = p.scratch + ((int64_t) seq * p.n_head + h) * p.max_split * (D + 2);
    float m = -INFINITY;
    for (int s = 0; s < ns; s++) {
        m = fmaxf(m, part[s * (D + 2)]);
    }
    float l = 0.0f, o = 0.0f;
    for (int s = 0; s < ns; s++) {
        const float w = expf(part[s * (D + 2)] - m);
        l += w * part[s * (D + 2) + 1];
        o += w * part[s * (D + 2) + 2 + threadIdx.x];
    }
    p.dst[((int64_t) seq * p.n_head + h) * D + threadIdx.x] = o / l;
}

// paged_combine with the loads of 16 splits in flight at once, for launches with many splits. The
// same sums in the same order.
template <int D>
__global__ void __launch_bounds__(D) paged_combine_batched(const legion_paged_attn p) {
    constexpr int U = 16;  // splits in flight
    const int h = blockIdx.x, seq = blockIdx.y;
    const int len  = p.n_past[seq] + 1;
    int bf, be;
    decode_blocks(len, p.window, &bf, &be);
    const int ns   = n_splits(p.max_split, be - bf);
    if (ns == 1) {
        return;  // written by the decode kernel
    }
    const float * part = p.scratch + ((int64_t) seq * p.n_head + h) * p.max_split * (D + 2);
    float m = -INFINITY;
    for (int s0 = 0; s0 < ns; s0 += U) {
        float a[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            a[u] = part[(int64_t) min(s0 + u, ns - 1) * (D + 2)];
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            m = fmaxf(m, a[u]);
        }
    }
    float l = 0.0f, o = 0.0f;
    for (int s0 = 0; s0 < ns; s0 += U) {
        float2 a[U];
        float x[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const float * q = part + (int64_t) min(s0 + u, ns - 1) * (D + 2);
            a[u] = *(const float2 *) q;
            x[u] = q[2 + threadIdx.x];
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            if (s0 + u < ns) {
                const float w = expf(a[u].x - m);
                l += w * a[u].y;
                o += w * x[u];
            }
        }
    }
    p.dst[((int64_t) seq * p.n_head + h) * D + threadIdx.x] = o / l;
}

// The splits per sequence that fill `slots` CTAs with `units` of them a split: whole rounds of the
// GPU, the fewest that leave at most a tenth of it idle (else the fullest of up to 8), up to
// `room`. A last round with a few CTAs in it costs as much as a full one. Of the counts whose
// longest split of `blocks` key blocks is the same, the smallest: a launch waits for that one.
int fill_splits(int slots, int units, int room, int blocks) {
    int best = 1;
    double most = 0.0;
    for (int rounds = 1; rounds <= 8; rounds++) {
        const int ns = min(rounds * slots / units, room);
        const double use = (double) ns * units / ((double) rounds * slots);
        if (use > most) {
            most = use;
            best = ns;
        }
        if (use >= 0.9) {
            break;
        }
    }
    const int longest = (blocks + best - 1) / best;
    return (blocks + longest - 1) / longest;
}

using namespace nvcuda;

using AccFrag = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

// Whether the tensor cores of the arch being compiled truncate their accumulation (sm_70,
// sm_75, sm_12x): see the header comment.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800 || __CUDA_ARCH__ >= 1200)
constexpr bool TC_TRUNCATES = true;
#else
constexpr bool TC_TRUNCATES = false;
#endif

// acc += a * b. Where the tensor cores truncate, the product goes into a fresh fragment and is
// added to `acc` in F32 registers (accumulator fragments of one shape share their layout), so
// the truncation is confined to one 16-wide K step instead of compounding over the whole chain.
template <typename FA, typename FB>
__device__ __forceinline__ void mma_acc(AccFrag & acc, const FA & a, const FB & b) {
    if constexpr (TC_TRUNCATES) {
        AccFrag step;
        wmma::fill_fragment(step, 0.0f);
        wmma::mma_sync(step, a, b, step);
#pragma unroll
        for (int i = 0; i < step.num_elements; i++) {
            acc.x[i] += step.x[i];
        }
    } else {
        wmma::mma_sync(acc, a, b, acc);
    }
}

// ROWS query rows a CTA: 64, or 32 where 64 rows' tiles do not fit the device's shared memory
// (head size 512 on Turing's 64 KB a block: 93,184 bytes against 46,592).
// With Q (the staged variant over q8_0 / q4_0 caches, #1398): a tile of BLK keys x QDC dims of
// K or V, dequantized to F16. With 64 rows it lies in the score buffer S (17,408 bytes each):
// a K tile is read before the scores it makes are stored, a V tile after P is made from them,
// so the variant needs the F16 kernel's shared memory and keeps its 64 rows (and CTAs a
// multiprocessor) everywhere the F16 kernel does (#1398: heads of 512 on V100 ran 32 rows,
// twice the K/V traffic and staging per query). With 32 rows S is too small: the tile after P.
constexpr int QDC = 128;  // dims a staged tile holds (every head size is a multiple)

template <int D, int ROWS = 64, bool STAGED = false>
struct PrefillSmem {
    static constexpr int QLD = D + 8;    // halves
    static constexpr int SLD = BLK + 4;  // floats
    static constexpr int PLD = BLK + 8;  // halves
    static constexpr int TLD = QDC + 8;  // halves (STAGED)
    static constexpr size_t Q    = 0;
    static constexpr size_t S    = Q + ROWS * QLD * sizeof(half);
    static constexpr size_t P    = S + ROWS * SLD * sizeof(float);
    static constexpr size_t END  = P + ROWS * PLD * sizeof(half);
    // Whether the staged tile lies in S (see above).
    static constexpr bool   T_IN_S = STAGED && BLK * TLD * sizeof(half) <= ROWS * SLD * sizeof(float);
    static constexpr size_t T      = T_IN_S ? S : END;
    static constexpr size_t SIZE   = END + (STAGED && !T_IN_S ? BLK * TLD * sizeof(half) : 0);
};

// The staged variant (#1398): keys [0, BLK) x dims [e0, e0 + QDC) of the block whose cells start
// at `cells` (bytes, `cell` bytes a key) of a cache of type `ty`, as F16 into a tile `ts` (TLD
// halves a key); keys at or past `kend` (positions k0 ..) as zeros, since the pool may hold
// anything there and a zero weight times a NaN would spread. In two steps, so the next tile's
// loads run under the current tile's MMAs: fetch issues a tile's loads into registers, put
// dequantizes them into shared memory (qblock_f16).
//
// The tile is 64 keys x 4 blocks of 32 values: a thread takes one block (one q8_0 / q4_0 block
// in aligned words, qblock_words, with one scale; #1398 follow-up: four 8-value pieces in 2-byte
// loads took 20 registers and 20 loads), warp w keys 8 w + lane % 8, block lane / 8, so a quarter
// warp's 16-byte shared stores land on 8 different keys (TLD: conflict-free). Q == 2 (one of K,
// V F16, the other q8_0 / q4_0): an F16 side's 32 values as stored (16 words).
template <int TLD, int Q>
struct TileStage {
    static_assert(BLK == 64 && QDC == 4 * QK, "8 warps x 8 keys, 4 blocks a key");
    uint32_t w[Q == 2 ? 16 : 9];
    // bit 0: the key is visible (else zeros); bit 1: qblock_words' offset; bit 2: q8_0; bit 3:
    // an F16 side (Q == 2).
    uint32_t st;

    __device__ __forceinline__ static int key() { return threadIdx.x / 32 * 8 + threadIdx.x % 8; }
    __device__ __forceinline__ static int blk() { return threadIdx.x % 32 / 8; }

    __device__ __forceinline__ void fetch(const char * cells, int64_t cell, int ty, int e0, int k0, int kend) {
        const int r = key(), e = e0 + blk() * QK;
        const char * row = cells + r * cell;
        const bool on = k0 + r < kend;
        if constexpr (Q == 2) {
            if (ty == LEGION_KV_F16) {
                st = on ? 9 : 8;
                if (on) {
                    const uint4 * src = (const uint4 *) ((const half *) row + e);
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint4 x = src[k];
                        w[4 * k]     = x.x;
                        w[4 * k + 1] = x.y;
                        w[4 * k + 2] = x.z;
                        w[4 * k + 3] = x.w;
                    }
                }
                return;
            }
        }
        const bool q8 = ty == LEGION_KV_Q8_0;
        const char * b = row + (e / QK) * (q8 ? 34 : 18);
        st = (uint32_t) ((uintptr_t) b & 2) | (q8 ? 4u : 0u);
        if (on) {
            st |= 1;
            qblock_words(b, q8, w);
        }
    }

    __device__ __forceinline__ void put(half * ts) const {
        uint32_t o[16];
        if (!(st & 1)) {
#pragma unroll
            for (int k = 0; k < 16; k++) {
                o[k] = 0;
            }
        } else if (Q != 2 || !(st & 8)) {
            qblock_f16(w, st & 2, st & 4, o);
        } else if constexpr (Q == 2) {
#pragma unroll
            for (int k = 0; k < 16; k++) {
                o[k] = w[k];
            }
        }
        uint4 * dst = (uint4 *) (ts + key() * TLD + blk() * QK);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            dst[k] = make_uint4(o[4 * k], o[4 * k + 1], o[4 * k + 2], o[4 * k + 3]);
        }
    }
};

// ROWS (64 or 32) query rows of one kv head a CTA, 8 warps: RT row tiles of 16 rows, each split
// over 8 / RT warps by key columns (S) and output dims (P V). Every 16 x 16 tile of S and of
// the output sums the same products in the same order whatever warp computes it, and the
// softmax keeps four threads a row (the threads past ROWS rows idle there), so 32 rows give
// the 64-row kernel's bits: a CTA's extra masked key blocks add exact zeros.
//
// Q (#1398): the variant over q8_0 / q4_0 caches (K and V each, or F16 for one). Each key
// block's K, then its V, is staged in shared memory QDC dims at a time, dequantized to F16
// (TileStage), and the WMMA loads read the tile instead of the pool: the same products in the
// same order as over an F16 copy of the cache, so prefill no longer needs one (the gather path's
// span of every sequence, whose size grows with the context). Idea from llama.cpp's flash
// attention kernels for Volta / Turing (ggml-cuda/fattn-*.cuh, MIT), which dequantize K/V tiles
// in shared memory as well; the code is Legion's.
template <int D, int G, bool C = false, int ROWS = 64, int Q = 0>
__global__ void __launch_bounds__(256) paged_prefill(const legion_paged_attn p) {
    static_assert(ROWS == 64 || ROWS == 32, "64 or 32 query rows a CTA");
    using L = PrefillSmem<D, ROWS, Q != 0>;
    constexpr int QT = ROWS / G;     // tokens per CTA
    constexpr int RT = ROWS / 16;    // row tiles
    constexpr int CW = 8 / RT;       // warps a row tile
    constexpr int SW = BLK / CW;     // key columns a warp (S)
    constexpr int DH = D / CW;       // output dims a warp
    extern __shared__ __align__(128) unsigned char smem[];
    half  * qs = (half *) (smem + L::Q);
    float * ss = (float *) (smem + L::S);
    half  * ps = (half *) (smem + L::P);

    const int t0 = blockIdx.x * QT, kvh = blockIdx.y, seq = blockIdx.z;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int rw = warp % RT;  // row tile: rows 16 * rw ..
    const int dh = warp / RT;  // part: key columns for S, output dims for P V
    const int n_past = p.n_past[seq];
    const int t_last = min(t0 + QT, p.n_tok) - 1;
    // The tile's last query sees the latest keys (span_limit rises with the token).
    const int nblk = span_limit(p, seq, t_last, n_past + t_last) / BLK + 1;
    // The tile's first query sees the earliest keys; blocks before them are skipped.
    const int b_first = first_key(n_past + t0, p.window) / BLK;
    const Walk wk = walk(p, seq, b_first, nblk - 1);
    if (piece_idle(p, wk)) {
        return;
    }

    // Q rows: r = token_in_tile * G + head_in_group, as F16; rows past n_tok are zero, and so
    // are the rows past QT * G when G does not divide ROWS (e.g. 12: 5 tokens, 60 rows).
    for (int i = threadIdx.x; i < ROWS * D; i += blockDim.x) {
        const int r = i / D, c = i % D;
        const int t = t0 + r / G;
        float x = 0.0f;
        if (r < QT * G && t < p.n_tok) {
            x = *(const float *) ((const char *) p.q + seq * p.q_nb3 + t * p.q_nb2 +
                                  (kvh * G + r % G) * p.q_nb1 + c * sizeof(float));
        }
        qs[r * L::QLD + c] = __float2half(x);
    }
    __syncthreads();

    // Q: the staged tile, the end of the CTA's visible keys (TileStage), and the next tile's
    // loads in registers: K's first QDC dims of walk entry i (fetch_k), V's dims [dc, dc + QDC)
    // (fetch_v). Each tile is fetched one step before it is put, so its loads run under the MMAs
    // (or the softmax) of the step before.
    [[maybe_unused]] half * ts = (half *) (smem + L::T);
    [[maybe_unused]] const int kend = span_limit(p, seq, t_last, n_past + t_last) + 1;
    [[maybe_unused]] TileStage<L::TLD, Q> tile;
    [[maybe_unused]] auto fetch_k = [&](int i, int dc) {
        tile.fetch(wk.cells(p.k, p.k_stage, i, p.k_cell), p.k_cell, p.k_type, head_at<D, C>(p, kvh) + dc,
                   wk.block(i) * BLK, kend);
    };
    [[maybe_unused]] auto fetch_v = [&](int i, int dc) {
        tile.fetch(wk.cells(p.v, p.v_stage, i, p.v_cell), p.v_cell, p.v_type, head_at<D, C>(p, kvh) + dc,
                   wk.block(i) * BLK, kend);
    };

    // S = Q K^T for walk entry i: this warp's 16 rows x SW key columns, into ss. Q: `tile` holds
    // entry i's first K tile (fetch_k(i, 0)).
    auto scores = [&](int i) {
        AccFrag acc[SW / 16];
#pragma unroll
        for (int n = 0; n < SW / 16; n++) {
            wmma::fill_fragment(acc[n], 0.0f);
        }
        if constexpr (Q) {
            for (int dc = 0; dc < D; dc += QDC) {
                __syncthreads();  // the tile's earlier readers are done
                tile.put(ts);
                __syncthreads();
                if (dc + QDC < D) {
                    fetch_k(i, dc + QDC);
                }
#pragma unroll 4
                for (int k = 0; k < QDC / 16; k++) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                    wmma::load_matrix_sync(a, qs + rw * 16 * L::QLD + dc + k * 16, L::QLD);
#pragma unroll
                    for (int n = 0; n < SW / 16; n++) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
                        const int col = dh * SW + n * 16;
                        wmma::load_matrix_sync(kb, ts + col * L::TLD + k * 16, L::TLD);
                        mma_acc(acc[n], a, kb);
                    }
                }
            }
            if constexpr (L::T_IN_S) {
                __syncthreads();  // every warp's tile reads done before the scores overwrite it
            }
        } else {
            const half * kblk = (const half *) wk.cells(p.k, p.k_stage, i, p.k_cell) + head_at<D, C>(p, kvh);
#pragma unroll 4
            for (int k = 0; k < D / 16; k++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::load_matrix_sync(a, qs + rw * 16 * L::QLD + k * 16, L::QLD);
#pragma unroll
                for (int n = 0; n < SW / 16; n++) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
                    const int col = dh * SW + n * 16;
                    wmma::load_matrix_sync(kb, kblk + (int64_t) col * p.kv_row + k * 16, p.kv_row);
                    mma_acc(acc[n], a, kb);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < SW / 16; n++) {
            wmma::store_matrix_sync(ss + rw * 16 * L::SLD + dh * SW + n * 16, acc[n], L::SLD,
                                    wmma::mem_row_major);
        }
    };

    // Four threads per row, 16 columns each; with 32 rows, warps 4-7 hold no row (whole warps,
    // so the rows' shuffles stay within active warps).
    const int r = threadIdx.x / 4, part = threadIdx.x % 4;
    const bool row_on = ROWS == 64 || r < ROWS;
    const int limit = span_limit(p, seq, t0 + r / G, n_past + t0 + r / G);  // last visible key of row r
    const int lo    = first_key(n_past + t0 + r / G, p.window);  // first visible key of row r

    // Pass 1: each row's max and sum of exp.
    float m = -INFINITY, l = 0.0f;
    if constexpr (Q) {
        if (wk.i0 < wk.i1) {
            fetch_k(wk.i0, 0);
        }
    }
    for (int i = wk.i0; i < wk.i1; i++) {
        const int b = wk.block(i);
        scores(i);
        __syncthreads();
        if constexpr (Q) {
            if (i + 1 < wk.i1) {
                fetch_k(i + 1, 0);
            }
        }
        if (row_on) {
            float x[16];
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const int c = part * 16 + i;
                const int k = b * BLK + c;
                x[i] = k <= limit && k >= lo ? ss[r * L::SLD + c] * p.scale : -INFINITY;
                mx = fmaxf(mx, x[i]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            const float m_new = fmaxf(m, mx);
            // A row with no visible key yet keeps m = -inf (with a sliding window, a row whose
            // window starts in a later block); exp against 0 then gives 0 instead of NaN.
            const float m_use = m_new == -INFINITY ? 0.0f : m_new;
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                sum += expf(x[i] - m_use);
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            l = l * expf(m - m_use) + sum;
            m = m_new;
        }
        __syncthreads();
    }
    const float inv_l = 1.0f / l;

    // Pass 2: O += softmax(S) V; this warp's 16 rows x DH output dims.
    AccFrag o[DH / 16];
#pragma unroll
    for (int n = 0; n < DH / 16; n++) {
        wmma::fill_fragment(o[n], 0.0f);
    }
    if constexpr (Q) {
        if (wk.i0 < wk.i1) {
            fetch_k(wk.i0, 0);
        }
    }
    for (int i = wk.i0; i < wk.i1; i++) {
        const int b = wk.block(i);
        scores(i);
        __syncthreads();
        if constexpr (Q) {
            fetch_v(i, 0);
        }
        if (row_on) {
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const int c = part * 16 + i;
                const int k = b * BLK + c;
                const float w = k <= limit && k >= lo ? expf(ss[r * L::SLD + c] * p.scale - m) * inv_l : 0.0f;
                ps[r * L::PLD + c] = __float2half(w);
            }
        }
        __syncthreads();
        if constexpr (Q) {
            // V's tile QDC dims at a time; a warp's output dims lie in one tile or span several
            // (each 16-dim fragment in one), and every fragment adds its 16-key steps in order.
            for (int dc = 0; dc < D; dc += QDC) {
                if (dc > 0) {
                    __syncthreads();  // the previous tile read
                }
                tile.put(ts);
                __syncthreads();
                if (dc + QDC < D) {
                    fetch_v(i, dc + QDC);
                } else if (i + 1 < wk.i1) {
                    fetch_k(i + 1, 0);
                }
                if (dh * DH + DH <= dc || dh * DH >= dc + QDC) {
                    continue;  // none of this warp's dims
                }
#pragma unroll
                for (int kk = 0; kk < BLK / 16; kk++) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                    wmma::load_matrix_sync(a, ps + rw * 16 * L::PLD + kk * 16, L::PLD);
#pragma unroll
                    for (int n = 0; n < DH / 16; n++) {
                        const int col = dh * DH + n * 16 - dc;
                        if (col >= 0 && col < QDC) {
                            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
                            wmma::load_matrix_sync(vb, ts + kk * 16 * L::TLD + col, L::TLD);
                            mma_acc(o[n], a, vb);
                        }
                    }
                }
            }
        } else {
            const half * vblk = (const half *) wk.cells(p.v, p.v_stage, i, p.v_cell) + head_at<D, C>(p, kvh);
#pragma unroll
            for (int kk = 0; kk < BLK / 16; kk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::load_matrix_sync(a, ps + rw * 16 * L::PLD + kk * 16, L::PLD);
#pragma unroll
                for (int n = 0; n < DH / 16; n++) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
                    wmma::load_matrix_sync(vb, vblk + (int64_t) (kk * 16) * p.kv_row + dh * DH + n * 16, p.kv_row);
                    mma_acc(o[n], a, vb);
                }
            }
        }
    }
    __syncthreads();

    // Pieces (#352): each row's weights of the earlier pieces' output and this one's (in the
    // P buffer, free now), from the row's thread of part 0.
    float2 * mf = (float2 *) ps;
    if (p.ml) {
        if (part == 0 && row_on) {
            const int t = t0 + r / G;
            if (r < QT * G && t < p.n_tok) {
                const int64_t row = ((int64_t) seq * p.n_tok + t) * p.n_head + kvh * G + r % G;
                const float4 f = merge_row<false>(p, row, m, l);
                store_ml(p, row, f);
                mf[r] = make_float2(f.x, f.y);
            }
        }
        __syncthreads();
    }

    // Out through a 16x16 staging tile per warp (in the score buffer, free now).
    float * stage = ss + warp * 256;
#pragma unroll
    for (int n = 0; n < DH / 16; n++) {
        wmma::store_matrix_sync(stage, o[n], 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            const int rr = rw * 16 + i / 16;
            const int t = t0 + rr / G;
            if (rr < QT * G && t < p.n_tok) {
                const int h = kvh * G + rr % G;
                float * out = p.dst + (((int64_t) seq * p.n_tok + t) * p.n_head + h) * D + dh * DH + n * 16 + i % 16;
                if (p.ml && p.piece > 0) {
                    *out = mf[rr].x * *out + mf[rr].y * stage[i];
                } else {
                    *out = stage[i];
                }
            }
        }
        __syncwarp();
    }
}

// Prefill on sm_80+: mma.sync m16n8k16 + cp.async, namespace fa.
#include "../sm80/paged_attn.cuh"

// Prefill on compute capability 12.x, queries as the MMA's M: namespace fa_qm (#1133).
#include "../sm80/paged_attn_qm.cuh"

// Prefill on sm_80+ for heads of 512, each column's output over a warp pair: namespace fa_pair
// (#1181).
#include "../sm80/paged_attn_pair.cuh"

// Prefill on sm_80+ for small groups of heads of 256 on a wider grid: namespace fa_grid (#689).
#include "../sm80/paged_attn_grid.cuh"

// Prefill on sm_70 (Volta): mma.sync m8n8k4, namespace v70.
#include "../sm70/paged_attn.cuh"

// Prefill on Turing without tensor cores: FP32 FMAs, namespace tu75 (#1214).
#include "../sm75/paged_attn.cuh"

// The WMMA kernel's last-token rows split over the key blocks, namespace split (#436).
#include "../sm70/paged_split.cuh"

// The WMMA kernel's rows of a 2-16-token group split over the key blocks, namespace vsplit (#1211).
#include "../sm70/paged_vsplit.cuh"

// A prefill group over a q8_0 / q4_0 cache on the WMMA kernel's staged variant (#1398): 64 query
// rows a CTA where their tiles fit the device's shared memory (the F16 kernel's: the staged tile
// lies in S), else 32 (heads of 512 on Turing's 64 KB a block: 93,184 bytes against 64,000).
// Also 32 where one 32-row CTA holds a sequence's tokens (speculative verify steps: 4 tokens of
// 8 query heads), whose 64-row CTAs would be half empty rows; the same bits either way. Q: 1
// for q8_0 / q4_0 K and V, 2 for one of them beside an F16 other (TileStage).
template <int D, int G, bool C, int Q>
int launch_staged_q(const legion_paged_attn & p, cudaStream_t st) {
    constexpr size_t smem = PrefillSmem<D, 64, true>::SIZE;
    static std::atomic<int8_t> opted_in[GGML_CUDA_MAX_DEVICES];
    if (p.n_tok > 32 / G && legion_device::smem_opt_in(opted_in, paged_prefill<D, G, C, 64, Q>, (int) smem)) {
        constexpr int QT = 64 / G;
        paged_prefill<D, G, C, 64, Q><<<dim3((p.n_tok + QT - 1) / QT, p.n_head_kv, p.n_seqs), 256, smem, st>>>(p);
    } else {
        constexpr size_t smem32 = PrefillSmem<D, 32, true>::SIZE;
        static std::atomic<int8_t> opted_in32[GGML_CUDA_MAX_DEVICES];
        if (!legion_device::smem_opt_in(opted_in32, paged_prefill<D, G, C, 32, Q>, (int) smem32)) {
            return 2;
        }
        constexpr int QT32 = 32 / G;
        paged_prefill<D, G, C, 32, Q>
            <<<dim3((p.n_tok + QT32 - 1) / QT32, p.n_head_kv, p.n_seqs), 256, smem32, st>>>(p);
    }
    t_wq_launches++;
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

template <int D, int G, bool C = false>
int launch_staged(const legion_paged_attn & p, cudaStream_t st) {
    return p.k_type == LEGION_KV_F16 || p.v_type == LEGION_KV_F16 ? launch_staged_q<D, G, C, 2>(p, st)
                                                                   : launch_staged_q<D, G, C, 1>(p, st);
}

// The one-token kernel over HS CTAs a kv head: with batched loads for F16 caches where
// decode_batched says so, the same bits either way.
template <int D, int G, bool C, int HS>
void launch_decode(const legion_paged_attn & p, cudaStream_t st) {
    const dim3 grid(p.n_head_kv * HS, p.n_seqs, p.max_split);
    if (p.k_type == LEGION_KV_F16 && p.v_type == LEGION_KV_F16 && decode_batched(D)) {
        t_decode_f16_launches++;
        paged_decode_f16<D, G, C, HS><<<grid, DECODE_THREADS<D>, 0, st>>>(p);
    } else {
        paged_decode<D, G, C, HS><<<grid, DECODE_THREADS<D>, 0, st>>>(p);
    }
}

// CTAs of paged_decode_f16 the current V100 holds at once.
template <int D, int G, bool C, int HS>
int decode_slots() {
    static const int per_sm = [] {
        int n = 0;
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, paged_decode_f16<D, G, C, HS>, 128, 0) == cudaSuccess ? n : 1;
    }();
    return max(1, per_sm * legion_device::sm_count());
}

// The most key blocks a sequence of the launch can see.
int decode_blocks_max(const legion_paged_attn & p) {
    return p.window > 0 ? min(p.table_width, (p.window + BLK - 2) / BLK + 1) : p.table_width;
}

// A one-token launch over F16 caches on paged_decode_f16 with fill_splits' split counts, so other
// bits than with max_split splits where the counts differ. Nothing in it needs a V100, but only a
// V100 has been measured (`launch` takes it there alone).
//
// HS CTAs per kv head, or fewer when that many CTAs for every key block do not fit on the GPU at
// once: 4 (16+ query heads a kv head), 2, 1 (at 16+: 2).
template <int D, int G, bool C, int HS>
int launch_decode_filled(legion_paged_attn p, cudaStream_t st) {
    constexpr int LEAST = G >= 16 ? 2 : 1;
    const int units = p.n_head_kv * HS * p.n_seqs, slots = decode_slots<D, G, C, HS>();
    if constexpr (HS > LEAST) {
        if ((int64_t) units * decode_blocks_max(p) > slots) {
            return launch_decode_filled<D, G, C, HS / 2>(p, st);
        }
    }
    p.max_split = fill_splits(slots, units, p.split_room, decode_blocks_max(p));
    t_decode_f16_launches++;
    paged_decode_f16<D, G, C, HS><<<dim3(p.n_head_kv * HS, p.n_seqs, p.max_split), 128, 0, st>>>(p);
    if (p.max_split > 1) {
        paged_combine_batched<D><<<dim3(p.n_head, p.n_seqs), D, 0, st>>>(p);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

// Heads of 64 (#1446): the one-token kernel and paged_prefill_mma, with their split over the key
// blocks, and none of the other kernels, which are neither built nor proven for this size. The
// Rust side (paged::narrow) offers it only on the compute capabilities it was made for; here
// everything without paged_prefill_mma is refused.
template <int G>
int launch_narrow(const legion_paged_attn & p, cudaStream_t st) {
    if (!fa::available() || use_wmma() || use_m884() || use_ffma()) {
        return 1;
    }
    if (p.n_tok == 1) {
        launch_decode<64, G, false, 1>(p, st);
        if (p.max_split > 1) {
            paged_combine<64><<<dim3(p.n_head, p.n_seqs), 64, 0, st>>>(p);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 2;
    }
    if (p.max_split > 1 && !p.piece_blk && !p.ml && !p.span) {
        return fa::launch_split<64, G>(p, st);
    }
    return fa::launch<64, G>(p, st);
}

template <int D, int G, bool C = false>
int launch(const legion_paged_attn & p, cudaStream_t st) {
    if constexpr (D == 64) {
        return launch_narrow<G>(p, st);
    } else {
    if (p.n_tok == 1 && device_is_sm70() && t_decode_f16 < 0 && p.k_type == LEGION_KV_F16 && p.v_type == LEGION_KV_F16) {
        return launch_decode_filled<D, G, C, G >= 16 ? 4 : G >= 4 ? 2 : 1>(p, st);
    }
    if (p.n_tok == 1) {
        // Few CTAs (one kv head of 16+ query heads, a few sequences): 4 CTAs per kv head.
        constexpr int HS = G >= 16 && G % 4 == 0 ? 4 : 1;
        if (HS > 1 && p.n_head_kv * p.n_seqs <= DECODE_HEAD_SPLIT_MAX) {
            launch_decode<D, G, C, HS>(p, st);
        } else {
            launch_decode<D, G, C, 1>(p, st);
        }
        if (p.max_split > 1) {
            // Measured on a V100 only.
            if (device_is_sm70() && p.k_type == LEGION_KV_F16 && p.v_type == LEGION_KV_F16 && decode_batched(D)) {
                paged_combine_batched<D><<<dim3(p.n_head, p.n_seqs), D, 0, st>>>(p);
            } else {
                paged_combine<D><<<dim3(p.n_head, p.n_seqs), D, 0, st>>>(p);
            }
        }
    } else if (const int rc = use_m884() && !p.span
                                  ? (p.k_type == LEGION_KV_F16 && p.v_type == LEGION_KV_F16 ? v70::launch<D, G, C>(p, st)
                                  : p.k_type == LEGION_KV_F16 || p.v_type == LEGION_KV_F16 ? v70::launch<D, G, C, 2>(p, st)
                                                                                            : v70::launch<D, G, C, 1>(p, st))
                                  : -1;
               rc >= 0) {
        return rc;
    } else if (const int rc = use_ffma() && !p.split && !p.span
                                  ? (p.k_type == LEGION_KV_F16 && p.v_type == LEGION_KV_F16 ? tu75::launch<D, G, C>(p, st)
                                                                                            : tu75::launch<D, G, C, true>(p, st))
                                  : -1;
               rc >= 0) {
        return rc;  // -1: Q's rows unaligned, the default kernels instead
    } else if (fa::available() && !use_wmma()) {
        // A split scratch (--paged-verify-split): small groups split over the key blocks.
        if (p.max_split > 1 && !p.piece_blk && !p.ml && !p.span) {
            // The fixed split (--paged-verify-split-keys, #1133): on the quad kernel where
            // p.verify_grid picks a wide-grid kernel, else on paged_prefill_mma; the same bits.
            if constexpr (D == 256 && G == 6 && !C) {
                if (p.split_fixed > 0 && p.verify_grid > 0) {
                    if (const int rc = fa_grid::launch_split<D, G>(p, st); rc >= 0) {
                        return rc;
                    }
                }
            }
            return fa::launch_split<D, G, C>(p, st);
        }
        // Image spans (#1217): paged_prefill_mma reads them, the variants below do not.
        if (p.span) {
            return fa::launch<D, G, C>(p, st);
        }
        // Heads of 256, 6 query heads a kv head (Qwen3.8-27B): a small group takes the wide-grid
        // kernel where p.verify_grid says so (#689), the same bits.
        if constexpr (D == 256 && G == 6 && !C) {
            if (p.verify_grid > 0) {
                if (const int rc = fa_grid::launch<D, G>(p, st); rc >= 0) {
                    return rc;
                }
            }
        }
        // Heads of 256 on compute capability 12.x: queries as M where it covers the op, the same
        // bits (-1: no shared memory for it, paged_prefill_mma instead).
        if constexpr (D == 256 && !C) {
            if (fa_qm::takes<D, G>(p)) {
                if (const int rc = fa_qm::launch<D, G>(p, st); rc >= 0) {
                    return rc;
                }
            }
        }
        // Heads of 512, 8 query heads a kv head (Gemma 4's global layers): a small group takes
        // the warp-pair kernel where p.d512_pair says so (#1181), the same bits.
        if constexpr (D == 512 && G == 8 && !C) {
            if (p.d512_pair) {
                if (const int rc = fa_pair::launch<D, G>(p, st); rc >= 0) {
                    return rc;
                }
            }
        }
        return fa::launch<D, G, C>(p, st);
    } else if (p.k_type != LEGION_KV_F16 || p.v_type != LEGION_KV_F16) {
        // q8_0 / q4_0 (#1398): the WMMA kernel's staged variant; it computes every row (a split
        // scratch's rows included, whose other rows nothing reads).
        return launch_staged<D, G, C>(p, st);
    } else if (p.split && p.split_seqs > 0 && !p.piece_blk && p.vsplit_chunk == 0 && !p.span) {
        return split::launch<D, G, C>(p, st);
    } else if (const int rc = p.split && p.split_seqs > 0 && !p.piece_blk && !p.ml && p.vsplit_chunk > 0 && !p.span
                                  ? vsplit::launch<D, G, C>(p, st)
                                  : -1;
               rc >= 0) {
        return rc;  // -1: the device lacks the kernels' shared memory, the WMMA kernel instead
    } else {
        constexpr size_t smem = PrefillSmem<D>::SIZE;
        // Per device, once (the attribute is per function and device).
        static std::atomic<int8_t> opted_in[GGML_CUDA_MAX_DEVICES];
        if (!legion_device::smem_opt_in(opted_in, paged_prefill<D, G, C>, (int) smem)) {
            // 64 rows' tiles past the device's shared memory a block (head size 512 on Turing's
            // 64 KB): 32 rows a CTA, the same bits.
            if constexpr (smem > 64 * 1024) {
                constexpr size_t smem32 = PrefillSmem<D, 32>::SIZE;
                static std::atomic<int8_t> opted_in32[GGML_CUDA_MAX_DEVICES];
                if (!legion_device::smem_opt_in(opted_in32, paged_prefill<D, G, C, 32>, (int) smem32)) {
                    return 2;
                }
                constexpr int QT32 = 32 / G;
                paged_prefill<D, G, C, 32>
                    <<<dim3((p.n_tok + QT32 - 1) / QT32, p.n_head_kv, p.n_seqs), 256, smem32, st>>>(p);
                return cudaGetLastError() == cudaSuccess ? 0 : 2;
            } else {
                return 2;
            }
        }
        constexpr int QT = 64 / G;
        paged_prefill<D, G, C><<<dim3((p.n_tok + QT - 1) / QT, p.n_head_kv, p.n_seqs), 256, smem, st>>>(p);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
    }
}

// Part `part` of a prefill group in two launches (legion_paged_attn_launch_part, #1133). A group
// of one sequence that `launch` runs whole on paged_prefill_qm or paged_prefill_mma: that kernel
// picked here once from the whole group (fa_qm::takes, fa_qm::pingpong on p's n_tok, the shared
// memory opted into), the cut c the first multiple of its tokens per CTA (QT) from n0 on, part 1
// tokens 0..c and part 2 tokens c..n_tok (q, dst and q_off from c). Every CTA of a part is a CTA
// of the one launch: the tile at token t0 of the one launch is the part's tile t0 (part 1) or
// t0 - c (part 2), with the same positions (n_past + q_off + the part's token), the same last
// token (the clamp at n_tok - 1 is the group's last token in either), so the same key blocks in
// the same order, the same masks and the same sums; it writes the same rows of dst. Any other
// group: part 1 is the one launch, part 2 nothing.
template <int D, int G, bool C = false>
int launch_part(const legion_paged_attn & p, int n0, int part, cudaStream_t st) {
    // The first reason the group would not run whole on paged_prefill_mma / paged_prefill_qm.
    const int why = C                     ? LEGION_PART_COMPACT
                    : p.n_tok <= 1        ? LEGION_PART_ONE_TOKEN
                    : p.n_seqs != 1       ? LEGION_PART_SEQS
                    : p.q_off != 0        ? LEGION_PART_Q_OFF
                    : !fa::available() || use_wmma() ? LEGION_PART_NO_MMA
                    : use_m884()          ? LEGION_PART_M884
                    : use_ffma()          ? LEGION_PART_FFMA
                    : p.max_split > 1     ? LEGION_PART_KV_SPLIT
                    : p.span              ? LEGION_PART_SPANS
                    : p.piece_blk || p.ml ? LEGION_PART_PIECES
                    : p.split             ? LEGION_PART_SPLIT_SCRATCH
                    : p.verify_grid != 0  ? LEGION_PART_GRID
                    : p.d512_pair != 0    ? LEGION_PART_PAIR
                                          : 0;
    if (why != 0) {
        if (part == 1) {
            t_part_info[0] = why;
            t_part_info[1] = -1;
            t_part_info[2] = p.n_tok;
            return launch<D, G, C>(p, st);
        }
        return 0;
    }
    bool qm = false;
    [[maybe_unused]] bool pp = false;
    if constexpr (D == 256 && !C) {
        if (fa_qm::takes<D, G>(p)) {
            pp = fa_qm::pingpong<D, G>(p);
            if constexpr (G == 4 || G == 6 || G == 8) {
                qm = pp ? fa_qm::ready<D, G, true>() : fa_qm::ready<D, G, false>();
            } else {
                qm = fa_qm::ready<D, G, false>();
            }
        }
    }
    const int qt = qm ? fa_qm::Shape<D>::ROWS / G : fa::Shape<D>::COLS / G;
    const int c  = std::min(p.n_tok, (std::max(n0, 0) + qt - 1) / qt * qt);
    legion_paged_attn h = p;
    if (part == 1) {
        h.n_tok        = c;
        t_part_info[0] = 0;
        t_part_info[1] = qm ? (pp ? 2 : 1) : 0;
        t_part_info[2] = c;
    } else {
        if (c >= p.n_tok) {
            return 0;
        }
        h.n_tok = p.n_tok - c;
        h.q     = (const float *) ((const char *) p.q + (int64_t) c * p.q_nb2);
        h.dst   = p.dst + (int64_t) c * p.n_head * D;
        h.q_off = c;
    }
    if (h.n_tok <= 0) {
        return 0;
    }
    t_part_launches++;
    if constexpr (D == 256 && !C) {
        if (qm) {
            if constexpr (G == 4 || G == 6 || G == 8) {
                if (pp) {
                    return fa_qm::run<D, G, true>(h, st);
                }
            }
            return fa_qm::run<D, G, false>(h, st);
        }
    }
    return fa::launch<D, G, C>(h, st);
}

template <int D>
int launch_part_d(const legion_paged_attn & p, int n0, int part, cudaStream_t st) {
    switch (p.n_head / p.n_head_kv) {
        case 1: return launch_part<D, 1>(p, n0, part, st);
        case 2: return launch_part<D, 2>(p, n0, part, st);
        case 4: return launch_part<D, 4>(p, n0, part, st);
        case 6: return launch_part<D, 6>(p, n0, part, st);
        case 8: return launch_part<D, 8>(p, n0, part, st);
        case 12: return launch_part<D, 12>(p, n0, part, st);
        case 16: return launch_part<D, 16>(p, n0, part, st);
        default: return 1;
    }
}

template <int D>
int launch_d(const legion_paged_attn & p, cudaStream_t st) {
    switch (p.n_head / p.n_head_kv) {
        case 1: return launch<D, 1>(p, st);
        case 2: return launch<D, 2>(p, st);
        case 4: return launch<D, 4>(p, st);
        case 6: return launch<D, 6>(p, st);  // Qwen3.5 / 3.6 / 3.8-27B: 24 query heads, 4 kv heads
        case 8: return launch<D, 8>(p, st);
        case 12: return launch<D, 12>(p, st);  // qwen4exp's MTP head: 24 query heads, 2 kv heads
        case 16: return launch<D, 16>(p, st);  // Nemotron-H: 32 query heads, 2 kv heads
        default: return 1;
    }
}

}  // namespace

namespace legion_paged {

// The kernels of head size D (launch_d), each in its own translation unit (d64.cu, d128.cu, d256.cu,
// d512.cu), so nvcc builds them in parallel.
template <int D>
int launch_dim(const legion_paged_attn & p, cudaStream_t st);

template <> int launch_dim<64>(const legion_paged_attn & p, cudaStream_t st);
template <> int launch_dim<128>(const legion_paged_attn & p, cudaStream_t st);
template <> int launch_dim<256>(const legion_paged_attn & p, cudaStream_t st);
template <> int launch_dim<512>(const legion_paged_attn & p, cudaStream_t st);

// launch_part_d<D> (legion_paged_attn_launch_part), beside launch_dim<D> in its file.
template <int D>
int launch_part_dim(const legion_paged_attn & p, int n0, int part, cudaStream_t st);

template <> int launch_part_dim<64>(const legion_paged_attn & p, int n0, int part, cudaStream_t st);
template <> int launch_part_dim<128>(const legion_paged_attn & p, int n0, int part, cudaStream_t st);
template <> int launch_part_dim<256>(const legion_paged_attn & p, int n0, int part, cudaStream_t st);
template <> int launch_part_dim<512>(const legion_paged_attn & p, int n0, int part, cudaStream_t st);

// Gemma 4's compact global KV cache (#551): its global layers' 512-wide heads only, so the
// other caches' kernels stay as they are. In d512_compact.cu.
int launch_compact(const legion_paged_attn & p, cudaStream_t st);

}  // namespace legion_paged
