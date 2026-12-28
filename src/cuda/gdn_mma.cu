// gdn_mma (#781, #790): the chunked tensor-core gated delta rule for prompt groups whose head
// counts ggml-cuda keeps on its per-token kernel (a tensor parallel rank's 8 key / 24 value
// heads of Qwen3.8-Flash-Next). The Rust side (src/model/core/gdn_mma.rs) decides when it runs,
// picks the schedule (whole heads or value slices, by SM count), gives the kernels their shared
// memory and launches them with cudaLaunchKernel from the table at the end. This file is the
// kernels only.
//
// Ported from ggml (third_party/ggml/src/ggml-cuda/gated-delta-net-mma.cu, the kernel
// `gdn_single`, its `matrix`/`shared` layouts and `load`/`product`/`store`; and from mma.cuh the
// pieces it uses on NVIDIA sm_80+: the m16n8k16 BF16 `tile`s, `swizzle`, the swizzled
// `ldmatrix` loads and the BF16 `mma`). The arithmetic and its order are ggml's, unchanged, so
// the bits are those of PR #789, which compiled ggml's file in this place with the same flags.
// The HIP/MUSA/Volta branches are left out; nothing here includes ggml-cuda.
//
// ggml is MIT licensed:
//
//   MIT License
//
//   Copyright (c) 2023-2026 The ggml authors
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "conv_silu.cuh"
#include "fp8_act_row.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define LEGION_GDN_MMA_AVAILABLE
#endif

extern "C" {

// The kernel's argument (ggml_cuda_gdn_mma_args without `eligible`), filled by gdn_mma.rs's
// `Args` (the same layout, checked by the static_assert below and a Rust test). q/k element
// (i, head, t, seq) at i + head * sq1 + t * sq2 + (seq / rq3) * sq3 floats, key head h % H_k for
// value head h; v (i, h, t, seq) at i + h * sv1 + t * sv2 + seq * sv3; g and beta (h, t, seq) at
// h * sb1 + t * sb2 + seq * sb3; state and state_out [128, 128, H, n_seqs] contiguous; dst
// [128 * H, n_tokens * n_seqs].
struct legion_gdn_mma_args {
    const float * q;
    const float * k;
    const float * v;
    const float * g;
    const float * beta;
    const float * state;
    float *       dst;
    float *       state_out;

    int64_t H;
    int64_t H_k;
    int64_t n_tokens;
    int64_t n_seqs;
    int64_t rq3;
    int64_t sq1;
    int64_t sq2;
    int64_t sq3;
    int64_t sv1;
    int64_t sv2;
    int64_t sv3;
    int64_t sb1;
    int64_t sb2;
    int64_t sb3;
    float   scale;

    // The gated output norm in the delta rule (#1176 round 44, gdn_split's GN form; one
    // sequence): gout (BF16, [head_v * H, n_tokens] contiguous) gets fused.cu's
    // gated_norm_kernel's values of the tokens' outputs, which are not written to dst: the
    // norm over each head's head_v values times norm_w times sigmoid or (silu) SiLU of z
    // (F32, token t's row at z + t * z_ld), rounded to BF16. Unused by the other kernels.
    const float * z;
    int64_t       z_ld;
    const float * norm_w;
    void *        gout;
    float         eps;
    int32_t       silu;
    int32_t       head_v;
    // Nonzero (#1392, a Basalt pack's int8 ssm_out): the GN form writes the norm's F32 values
    // (y * g before gout's BF16 rounding) to dst, the tokens' own rows, instead of gout; the
    // projection's per-token int8 quantization reads them there.
    int32_t       f32_out;

    // The norm's rows as the ssm_out projection's FP8 codes (--dense-fp8-prompt, #1183;
    // gdn_split's GN form with CODES only): instead of gout, `codes` (E4M3 [head_v * H,
    // n_tokens]) and `scales` (F32 [n_tokens]) as fp8_act.cu's plain_bf16 makes them from the
    // BF16 rows. `slots` ([n_tokens, H] words, zeroed before the launch): CTA h's amax of
    // token t's BF16 values of its head, as float bits plus one (0: not written yet).
    uint8_t *     codes;
    float *       scales;
    uint32_t *    slots;

    // The gated DeltaNet's conv in the delta rule (#1392 part 4, gdn_ahead's CONV form; one
    // sequence, a kernel of 4 taps): q, k and v point at the conv's input, the qkv projection's
    // raw rows (q at channel 0 of a row, k at channel conv_kc, v at conv_vc; rows sq2 = sv2
    // floats apart), and the kernel makes fused.cu's conv_silu_kernel's outputs from them,
    // silu(sum_k in[t + k] * w[k]) over [conv_state | rows] with the q and k heads l2-normalized
    // as delta_prep does it (eps conv_eps, scale conv_scale), the same expressions
    // (conv_silu.cuh), so the bits of conv_silu_norm then this kernel. conv_w [4, C]: tap k of
    // channel c at conv_w[k + 4 c]; conv_state [3, C]: input j of channel c at conv_state[j +
    // 3 c]; conv_hist (the next step's state, the same layout) gets the last 3 inputs.
    // f32_out == 2: no norm, the delta rule's F32 outputs to dst (a node whose norm is off).
    const float * conv_w;
    const float * conv_state;
    float *       conv_hist;
    int32_t       conv_kc;
    int32_t       conv_vc;
    float         conv_eps;
    float         conv_scale;

    // gdn_pipe's scratch (#1392, the CONV form split in two roles; 256-byte aligned): PIPE_RING
    // slots of the chunks' prepared inputs, then the ready flags and the consumers' progress
    // words (pipe_flags_bytes, zeroed before the launch). Unused by the other kernels.
    void *        pipe;
};

}  // extern "C"

static_assert(sizeof(legion_gdn_mma_args) == 304 && offsetof(legion_gdn_mma_args, conv_w) == 256 &&
                  offsetof(legion_gdn_mma_args, conv_kc) == 280 && offsetof(legion_gdn_mma_args, conv_scale) == 292 &&
                  offsetof(legion_gdn_mma_args, pipe) == 296,
              "gdn_mma.rs's Args has this layout (the conv's fields)");
static_assert(offsetof(legion_gdn_mma_args, H) == 64 &&
                  offsetof(legion_gdn_mma_args, sq1) == 104 && offsetof(legion_gdn_mma_args, scale) == 176 &&
                  offsetof(legion_gdn_mma_args, z) == 184 && offsetof(legion_gdn_mma_args, eps) == 216 &&
                  offsetof(legion_gdn_mma_args, head_v) == 224 && offsetof(legion_gdn_mma_args, f32_out) == 228 &&
                  offsetof(legion_gdn_mma_args, codes) == 232 &&
                  offsetof(legion_gdn_mma_args, slots) == 248,
              "gdn_mma.rs's Args has this layout");

namespace {

// mma.cuh (ggml_cuda_mma), the NVIDIA DATA_LAYOUT_I_MAJOR tiles and operations the kernel uses.
namespace mma {

// A row-major I x J tile of 32-bit elements spread over a warp (J counts physical 32-bit
// elements: two BF16 values for nv_bfloat162).
template <int I_, int J_, typename T> struct tile {
    static constexpr int I  = I_;
    static constexpr int J  = J_;
    static constexpr int ne = I * J / 32;
    T                    x[ne] = { 0 };

    static __device__ __forceinline__ int get_i(const int l) {
        static_assert(I == 16 && J == 8, "only the accumulator's indices are used");
        return ((l / 2) * 8) + (threadIdx.x / 4);
    }

    static __device__ __forceinline__ int get_j(const int l) {
        static_assert(I == 16 && J == 8, "only the accumulator's indices are used");
        return ((threadIdx.x % 4) * 2) + (l % 2);
    }
};

template <int I_, int J_> struct tile<I_, J_, nv_bfloat162> {
    static constexpr int I  = I_;
    static constexpr int J  = J_;
    static constexpr int ne = I * J / 32;
    nv_bfloat162         x[ne] = { { 0.0f, 0.0f } };
};

template <int stride, typename T>
static __device__ __forceinline__ uint32_t swizzle(const uint32_t offset, const uint32_t i) {
    static_assert(sizeof(T) <= 4, "unsupported type size");
    constexpr int stride_bytes = stride * sizeof(T);
    static_assert(stride_bytes % 16 == 0, "bad stride");
    constexpr uint32_t shift = sizeof(T) == 1 ? 4 : (sizeof(T) == 2 ? 3 : 2);
    if (stride_bytes % 32 != 0) {
        return offset;  // Equivalent to padding with 16 bytes.
    }
    if (stride_bytes % 64 != 0) {
        return offset ^ (((i / 4) % 2) << shift);
    }
    if (stride_bytes % 128 != 0) {
        return offset ^ (((i / 2) % 4) << shift);
    }
    return offset ^ ((i % 8) << shift);
}

#ifdef LEGION_GDN_MMA_AVAILABLE
template <int stride, int I, int J, typename T>
static __device__ __forceinline__ void load_ldmatrix_swizzled(tile<I, J, T> & t, const T * __restrict__ xs0,
                                                              const int offset) {
    static_assert(I == 8 || I == 16, "bad tile width");
    static_assert(J == 8, "bad tile height");
    const int i         = threadIdx.x % t.I;
    const int j         = ((threadIdx.x / t.I) * (t.J / 2)) % t.J;
    int       offset_ij = offset + i * stride + j;
    offset_ij           = swizzle<stride, T>(offset_ij, i);
    int * xi            = (int *) t.x;
    if constexpr (I == 16) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
                     : "l"(xs0 + offset_ij));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
                     : "=r"(xi[0]), "=r"(xi[1])
                     : "l"(xs0 + offset_ij));
    }
}

template <int stride, int I, typename T>
static __device__ __forceinline__ void load_ldmatrix_trans_swizzled(tile<I, 8, T> & t, const T * __restrict__ xs0,
                                                                    const int offset) {
    static_assert(I == 8 || I == 16, "bad tile width");
    const int i         = threadIdx.x % 16;
    const int j         = I == 16 ? (threadIdx.x / 16) * (t.J / 2) : 0;
    int       offset_ij = offset + i * stride + j;
    offset_ij           = swizzle<stride, T>(offset_ij, i);
    int * xi            = (int *) t.x;
    if constexpr (I == 16) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(xi[0]), "=r"(xi[2]), "=r"(xi[1]), "=r"(xi[3])
                     : "l"(xs0 + offset_ij));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.b16 {%0, %1}, [%2];"
                     : "=r"(xi[0]), "=r"(xi[1])
                     : "l"(xs0 + offset_ij));
    }
}

static __device__ __forceinline__ void mma(tile<16, 8, float> & D, const tile<16, 8, nv_bfloat162> & A,
                                           const tile<8, 8, nv_bfloat162> & B) {
    const int * Axi = (const int *) A.x;
    const int * Bxi = (const int *) B.x;
    int *       Dxi = (int *) D.x;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, "
        "%2, %3};"
        : "+r"(Dxi[0]), "+r"(Dxi[1]), "+r"(Dxi[2]), "+r"(Dxi[3])
        : "r"(Axi[0]), "r"(Axi[1]), "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[0]), "r"(Bxi[1]));
}
#endif  // LEGION_GDN_MMA_AVAILABLE

}  // namespace mma

// gated-delta-net-mma.cu from here on.

constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
    bf16 hi[R * C], lo[R * C];

    static __device__ __forceinline__ int index(int r, int c) {
        return 2 * mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

// gdn_mma.rs's `smem`: 19584 + 576 * V bytes for C = 16.
static_assert(sizeof(shared<16, 32>) == 38016, "gdn_mma.rs's smem(32)");
static_assert(sizeof(shared<16, 128>) == 93312, "gdn_mma.rs's smem(128)");

#ifdef LEGION_GDN_MMA_AVAILABLE
using acc    = mma::tile<16, 8, float>;
using a_tile = mma::tile<16, 8, nv_bfloat162>;
using b_tile = mma::tile<8, 8, nv_bfloat162>;

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data   = low ? m.lo : m.hi;
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        mma::load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        mma::load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma::mma(c, al, bh);
        mma::mma(c, ah, bl);
        mma::mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
}
#endif  // LEGION_GDN_MMA_AVAILABLE

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(legion_gdn_mma_args a) {
#ifdef LEGION_GDN_MMA_AVAILABLE
    constexpr int WARPS = 8;
    constexpr int N     = 8;
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &                                         s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int                                      lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int                                      slice = blockIdx.x % (D / V);
    const int                                      h     = (blockIdx.x / (D / V)) % a.H;
    const int                                      seq   = blockIdx.x / ((D / V) * a.H);
    const int                                      v0    = slice * V;
    const int64_t                                  soff  = ((int64_t) seq * a.H + h) * D * D;
    const int64_t                                  qoff  = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t                                  voff  = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t                                  goff  = seq * a.sb3 + h * a.sb1;
    float *                                        out   = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int                                  STATE_TILES = (D / 16) * (V / N);
    constexpr int                                  PER_WARP    = STATE_TILES / WARPS;
    static_assert(STATE_TILES % WARPS == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * WARPS, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        t += warp;
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * lane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4         next_q, next_k;
    if constexpr (PREFETCH) {
        read_qk(0, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / 8; ++j) {
            const int t = warp + 8 * j, d = 4 * lane;
            float4    q, k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + 8 * j, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += 32) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const float previous = __shfl_up_sync(0xffffffff, g, offset, 32);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = __shfl_sync(0xffffffff, g, 31, 32);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + WARPS - 1) / WARPS];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : WARPS)) {
                const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
                acc       qs, ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   t = r + acc::get_i(i), v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / WARPS].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : WARPS)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += WARPS) {
            float x[(C + 31) / 32];
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                const int col = lane + 32 * j;
                x[j]          = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffff, x[pivot / 32], pivot % 32, 32);
#pragma unroll
                for (int j = 0; j < (C + 31) / 32; ++j) {
                    const int col = lane + 32 * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                if (lane + 32 * j < C) {
                    s.inverse.store(row, lane + 32 * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i), v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / WARPS].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += 256) {
            const int   t = i / V, v = i % V, j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    (void) a;
    __trap();  // gdn_mma.rs launches it on compute capability 8.0+ only
#endif  // LEGION_GDN_MMA_AVAILABLE
}

// gdn_staged (#1183): `gdn_single<16, 128>` (whole heads) with the same arithmetic in the same
// order, so the same bits, laid out for a GPU that waits on memory (the GB10):
// - The next chunk's q, k, v, g and beta are copied into shared memory (cp.async, two buffers)
//   while the current chunk computes; gdn_single loads them from global memory inside the chunk.
// - The state's BF16 high and low halves for Q S and K S come from the warp's own state
//   accumulators (a warp holds every row of its two 8-column blocks), moved into the B operand
//   layout with movmatrix, instead of going through 64 KB of shared memory every chunk. The
//   halves are matrix::store2's roundings and the products take ggml's operand order.
// - A operands shared by a warp's two column blocks are loaded once.
template <int C> struct alignas(128) staged_shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, D> delta, solved;
    float        lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }

    struct alignas(16) stage_t {
        float q[C * D], k[C * D], v[C * D], g[C], beta[C];
    } stage[2];
};

// gdn_mma.rs's `Schedule::Staged.smem()`.
static_assert(sizeof(staged_shared<16>) == 85376, "gdn_mma.rs's staged smem");

#ifdef LEGION_GDN_MMA_AVAILABLE
static __device__ __forceinline__ void cp_async16(float * dst, const float * src, bool ok) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

static __device__ __forceinline__ void cp_async4(float * dst, const float * src, bool ok) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(s), "l"(src), "r"(ok ? 4 : 0) : "memory");
}

// The B operand halves of a 16 x 8 state accumulator (rows: key dims, columns: value dims), as
// `load<b_tile, true>` reads them back after `store(m, x, r, c)`.
static __device__ __forceinline__ void state_b(const acc & x, b_tile & hi, b_tile & lo) {
    int * h = (int *) hi.x;
    int * l = (int *) lo.x;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float2       v       = make_float2(x.x[2 * p], x.x[2 * p + 1]);
        const nv_bfloat162 vh      = __float22bfloat162_rn(v);
        const float2       rounded = __bfloat1622float2(vh);
        const nv_bfloat162 vl      = __float22bfloat162_rn(make_float2(v.x - rounded.x, v.y - rounded.y));
        asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(h[p]) : "r"(*(const int *) &vh));
        asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(l[p]) : "r"(*(const int *) &vl));
    }
}
#endif  // LEGION_GDN_MMA_AVAILABLE

template <int C> static __global__ __launch_bounds__(256, 1) void gdn_staged(legion_gdn_mma_args a) {
#ifdef LEGION_GDN_MMA_AVAILABLE
    constexpr int WARPS = 8;
    constexpr int N     = 8;
    constexpr int V     = D;
    static_assert(C == 16, "one 16-row tile of tokens");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &                                         s    = *reinterpret_cast<staged_shared<C> *>(bytes);
    const int                                      lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int                                      h    = blockIdx.x % a.H;
    const int                                      seq  = blockIdx.x / a.H;
    const int64_t                                  soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t                                  qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t                                  voff = seq * a.sv3 + h * a.sv1;
    const int64_t                                  goff = seq * a.sb3 + h * a.sb1;
    float *                                        out  = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D;
    constexpr int                                  STATE_TILES = (D / 16) * (V / N);
    constexpr int                                  PER_WARP    = STATE_TILES / WARPS;
    static_assert(PER_WARP == 16, "a warp owns column blocks warp and warp + 8 of every row block");
    // State tile j of a warp: rows 16 * (j / 2), columns 8 * (warp + 8 * (j % 2)).
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * WARPS, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    // Tokens past the end are zeros (cp.async's zero fill), as gdn_single reads them.
    auto issue = [&](int buf, int64_t t0) {
        auto & st = s.stage[buf];
        for (int i = tid; i < C * (D / 4); i += 256) {
            const int     t = i / (D / 4), d = 4 * (i % (D / 4));
            const bool    ok = t0 + t < a.n_tokens;
            const int64_t tt = ok ? t0 + t : 0;
            cp_async16(st.q + t * D + d, a.q + qoff + tt * a.sq2 + d, ok);
            cp_async16(st.k + t * D + d, a.k + qoff + tt * a.sq2 + d, ok);
            cp_async16(st.v + t * D + d, a.v + voff + tt * a.sv2 + d, ok);
        }
        if (tid < 2 * C) {
            const int     t  = tid % C;
            const bool    ok = t0 + t < a.n_tokens;
            const int64_t tt = ok ? t0 + t : 0;
            if (tid < C) {
                cp_async4(st.g + t, a.g + goff + tt * a.sb2, ok);
            } else {
                cp_async4(st.beta + t, a.beta + goff + tt * a.sb2, ok);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    issue(0, 0);
    int buf = 0;
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C, buf ^= 1) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
        // The other buffer was last read before the previous chunk's solve.
        if (t0 + C < a.n_tokens) {
            issue(buf ^ 1, t0 + C);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        const auto & st = s.stage[buf];
#pragma unroll
        for (int j = 0; j < C / 8; ++j) {
            const int    t = warp + 8 * j, d = 4 * lane;
            const float4 q = *reinterpret_cast<const float4 *>(st.q + t * D + d);
            const float4 k = *reinterpret_cast<const float4 *>(st.k + t * D + d);
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += 32) {
                const int   t    = base + lane;
                float       g    = t < valid ? st.g[t] : 0.f;
                const float beta = t < valid ? st.beta[t] : 0.f;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const float previous = __shfl_up_sync(0xffffffff, g, offset, 32);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = __shfl_sync(0xffffffff, g, 31, 32);
            }
        }
        __syncthreads();
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N); ti += WARPS) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v  = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += WARPS) {
            float x[(C + 31) / 32];
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                const int col = lane + 32 * j;
                x[j]          = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffff, x[pivot / 32], pivot % 32, 32);
#pragma unroll
                for (int j = 0; j < (C + 31) / 32; ++j) {
                    const int col = lane + 32 * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                if (lane + 32 * j < C) {
                    s.inverse.store(row, lane + 32 * j, x[j]);
                }
            }
        }
        // delta = beta * (v - decay * K S), base output = decay * Q S, for the warp's column
        // blocks warp and warp + 8 (gdn_single's projection tiles ti = warp, warp + 8).
        acc base_output[2];
        {
            acc qs[2], ks[2];
#pragma unroll
            for (int kb = 0; kb < D / 16; ++kb) {
                const auto qh = load<a_tile, false>(s.q, 0, 16 * kb, false);
                const auto ql = load<a_tile, false>(s.q, 0, 16 * kb, true);
                const auto kh = load<a_tile, false>(s.k, 0, 16 * kb, false);
                const auto kl = load<a_tile, false>(s.k, 0, 16 * kb, true);
#pragma unroll
                for (int cb = 0; cb < 2; ++cb) {
                    b_tile bh, bl;
                    state_b(state[2 * kb + cb], bh, bl);
                    mma::mma(qs[cb], ql, bh);
                    mma::mma(qs[cb], qh, bl);
                    mma::mma(qs[cb], qh, bh);
                    mma::mma(ks[cb], kl, bh);
                    mma::mma(ks[cb], kh, bl);
                    mma::mma(ks[cb], kh, bh);
                }
            }
#pragma unroll
            for (int cb = 0; cb < 2; ++cb) {
                const int c = (warp + WARPS * cb) * N;
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   t = acc::get_i(i), v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? st.v[t * D + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks[cb].x[i]));
                    base_output[cb].x[i] = decay * qs[cb].x[i];
                }
            }
        }
        __syncthreads();
        // solved = inverse * delta
        {
            const auto ih = load<a_tile, false>(s.inverse, 0, 0, false);
            const auto il = load<a_tile, false>(s.inverse, 0, 0, true);
#pragma unroll
            for (int cb = 0; cb < 2; ++cb) {
                const int  c  = (warp + WARPS * cb) * N;
                const auto bh = load<b_tile, true>(s.delta, c, 0, false);
                const auto bl = load<b_tile, true>(s.delta, c, 0, true);
                acc        x;
                mma::mma(x, il, bh);
                mma::mma(x, ih, bl);
                mma::mma(x, ih, bh);
                store(s.solved, x, 0, c);
            }
        }
        __syncthreads();
        // out = base output + P * solved
        {
            const auto ph = load<a_tile, false>(s.p, 0, 0, false);
            const auto pl = load<a_tile, false>(s.p, 0, 0, true);
#pragma unroll
            for (int cb = 0; cb < 2; ++cb) {
                const int  c  = (warp + WARPS * cb) * N;
                const auto bh = load<b_tile, true>(s.solved, c, 0, false);
                const auto bl = load<b_tile, true>(s.solved, c, 0, true);
                acc        x;
                mma::mma(x, pl, bh);
                mma::mma(x, ph, bl);
                mma::mma(x, ph, bh);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = acc::get_i(i), v = c + acc::get_j(i);
                    if (t < valid) {
                        out[(t0 + t) * a.H * D + v] = base_output[cb].x[i] + x.x[i];
                    }
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += 256) {
            const int   t = i / V, v = i % V, j = s.solved.index(t, v);
            const float x = __bfloat162float(s.solved.hi[j]) + __bfloat162float(s.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
        b_tile      dh[2], dl[2];
#pragma unroll
        for (int cb = 0; cb < 2; ++cb) {
            const int c = (warp + WARPS * cb) * N;
            dh[cb]      = load<b_tile, true>(s.delta, c, 0, false);
            dl[cb]      = load<b_tile, true>(s.delta, c, 0, true);
        }
#pragma unroll
        for (int kb = 0; kb < D / 16; ++kb) {
            const auto kh = load<a_tile, true>(s.k, 16 * kb, 0, false);
            const auto kl = load<a_tile, true>(s.k, 16 * kb, 0, true);
#pragma unroll
            for (int cb = 0; cb < 2; ++cb) {
                acc & x = state[2 * kb + cb];
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    x.x[i] *= decay;
                }
                mma::mma(x, kl, dh[cb]);
                mma::mma(x, kh, dl[cb]);
                mma::mma(x, kh, dh[cb]);
            }
        }
        // The next chunk's first barrier orders these reads of k, delta and prefix before its
        // writes.
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    (void) a;
    __trap();  // gdn_mma.rs launches it on compute capability 8.0+ only
#endif  // LEGION_GDN_MMA_AVAILABLE
}

// gdn_split (#1183 round 9): gdn_staged's arithmetic in the same order (so ggml's bits), with
// COLS value columns a CTA (D / COLS CTAs a head; the state is independent per value column, so
// a CTA recomputes the chunk's Gram, P and inverse it shares with the head's other CTAs) and
// every warp owning CB 8-column blocks (warp + WARPS * cb) of every row block of the state:
// - <64, 8, 1, 2, 1>: two CTAs a head at 128 registers, so two CTAs an SM (96 CTAs for one
//   GPU's 48 heads on the GB10's 48 SMs);
// - <128, 16, 1, 1, S>: one CTA a head of 16 warps at 128 registers; with two input buffers
//   (S = 2) the default for whole heads on compute capability 12.x (GB10, 4K tokens: 1.33 ms a
//   layer, gdn_staged 1.45, ggml 2.41);
// - <128, 8, 2, 1, 1>: gdn_staged's layout.
// A warp's solve, output, decayed delta and state update read only its own columns of delta and
// solved, so those steps need warp barriers only. With one input buffer (STAGES 1) the inputs
// come in two cp.async groups: the next chunk's q, k, g and beta once this chunk's are
// converted, its v once this chunk's projection has read them; with two, the next chunk's whole
// inputs at the top of the chunk.
template <int COLS, int STAGES> struct alignas(128) split_shared {
    matrix<16, D>    q, k;
    matrix<16, 16>   p, inverse;
    matrix<16, COLS> delta, solved;
    float            lower[16 * 16], prefix[16], beta[16];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * 16 + c; }

    struct alignas(16) stage_t {
        float q[16 * D], k[16 * D], v[16 * COLS], g[16], beta[16];
    } stage[STAGES];
};

// gdn_mma.rs's `Schedule::smem()` for the split kernels.
static_assert(sizeof(split_shared<64, 1>) == 48384, "gdn_mma.rs's split smem(64, 1)");
static_assert(sizeof(split_shared<128, 1>) == 60672, "gdn_mma.rs's split smem(128, 1)");
static_assert(sizeof(split_shared<128, 2>) == 85376, "gdn_mma.rs's split smem(128, 2)");

// CODES (#1183, legion_gdn_mma_args::codes): a token's FP8 scale needs the amax over all H
// heads, that is over all H CTAs of the grid, so a CTA writes chunk c's codes CODES_LAG chunks
// later. Each warp keeps its token's BF16 row of the last CODES_LAG + 1 chunks (its own lanes'
// columns: no barrier between the write and the read), and CTA h posts each token's amax of its
// head in slot (t, h) as float bits plus one: the value is its own flag, so no fence is needed;
// a reader that finds a slot still 0 polls it. The slots of the chunk CODES_LAG back are copied
// in at the top of a chunk with its next inputs (cp.async.cg, from L2), so the codes step
// waits on L2 only where a CTA is that far behind. Every CTA waits for every other: the grid
// must be co-resident (H CTAs, at most one an SM; gdn_mma.rs checks H against the SMs).
constexpr int CODES_LAG   = 2;
constexpr int CODES_HEADS = 48;  // most heads (CTAs) a grid with codes takes

struct alignas(16) codes_shared {
    __nv_bfloat16 ring[CODES_LAG + 1][16][128];
    uint32_t      slots[16 * CODES_HEADS];
};

// gdn_mma.rs's CODES_SMEM: under the 99 KiB a block may opt in to on compute capability 12.x.
static_assert(sizeof(split_shared<128, 2>) + sizeof(codes_shared) == 100736, "gdn_mma.rs's CODES_SMEM");

__device__ __forceinline__ uint32_t ld_slot(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_slot(uint32_t * p, uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Slot p once its CTA has written it; a trap (a CUDA error, not a hang) after 2^24 polls
// (seconds: a CTA that never became resident).
__device__ __noinline__ uint32_t wait_slot(const uint32_t * p) {
    for (uint32_t n = 0;; ++n) {
        const uint32_t v = ld_slot(p);
        if (v != 0) {
            return v;
        }
        if (n > (1u << 24)) {
            __trap();
        }
        __nanosleep(64);
    }
}

// GN (#1176 round 44, whole heads with two input buffers only): the gated output norm in the
// kernel (legion_gdn_mma_args::gout). A chunk's outputs go to its q stage (free once converted)
// instead of dst, and its z rows land in its k stage (cp.async, issued once the stages are
// converted); after a block barrier warp t norms token t as fused.cu's gated_norm_w128_kernel
// does (lane l holds columns l, 32 + l, 64 + l, 96 + l: gated_norm_kernel's sums and values)
// and writes the BF16 row (with f32_out, #1392: the row's F32 values to dst, the token's own
// row, which the GN form leaves unwritten otherwise). The next chunk's inputs are issued after the top barrier, once every
// warp has read the stages of the chunk before. With CODES (codes_shared above) the row goes to
// the warp's ring instead, its amax to the slots, and the warp writes the codes of its token
// CODES_LAG chunks back (after the loop: of the last chunks), with fp8_act_row.cuh's
// expressions on the same BF16 values, so the bits of fp8_act's plain_bf16 of the rows.
template <int COLS, int WARPS, int CB, int MINB, int STAGES, bool GN = false, bool CODES = false>
static __global__ __launch_bounds__(32 * WARPS, MINB) void gdn_split(legion_gdn_mma_args a) {
#ifdef LEGION_GDN_MMA_AVAILABLE
    constexpr int C       = 16;
    constexpr int N       = 8;
    constexpr int THREADS = 32 * WARPS;
    constexpr int SLICES  = D / COLS;
    static_assert(COLS == N * WARPS * CB && D % COLS == 0, "warps own whole 8-column blocks");
    static_assert(!GN || (COLS == D && STAGES == 2 && WARPS == C && C * D == 4 * THREADS),
                  "GN: whole heads, two buffers, a warp a token, a 16-byte piece a thread");
    static_assert(!CODES || GN, "CODES: the GN form's rows");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<split_shared<COLS, STAGES> *>(bytes);
    [[maybe_unused]] auto & cs = *reinterpret_cast<codes_shared *>(bytes + sizeof(split_shared<COLS, STAGES>));
    static_assert(STAGES == 1 || STAGES == 2, "one buffer in two groups, or two buffers");
    const int                                      lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int                                      slice = blockIdx.x % SLICES;
    const int                                      h     = (blockIdx.x / SLICES) % a.H;
    const int                                      seq   = blockIdx.x / (SLICES * a.H);
    const int                                      v0    = slice * COLS;
    const int64_t                                  soff  = ((int64_t) seq * a.H + h) * D * D;
    const int64_t                                  qoff  = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t                                  voff  = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t                                  goff  = seq * a.sb3 + h * a.sb1;
    float *                                        out   = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    // State tile kb * CB + cb: rows 16 * kb, the CTA's columns 8 * (warp + WARPS * cb).
    acc state[(D / 16) * CB];
#pragma unroll
    for (int kb = 0; kb < D / 16; ++kb) {
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            const int c = (warp + WARPS * cb) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[kb * CB + cb].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + 16 * kb + acc::get_i(i)];
            }
        }
    }
    // Tokens past the end are zeros (cp.async's zero fill), as gdn_single reads them.
    auto issue_qk = [&](int buf, int64_t t0) {
        auto & st = s.stage[buf];
        for (int i = tid; i < C * (D / 4); i += THREADS) {
            const int     t = i / (D / 4), d = 4 * (i % (D / 4));
            const bool    ok = t0 + t < a.n_tokens;
            const int64_t tt = ok ? t0 + t : 0;
            cp_async16(st.q + t * D + d, a.q + qoff + tt * a.sq2 + d, ok);
            cp_async16(st.k + t * D + d, a.k + qoff + tt * a.sq2 + d, ok);
        }
        if (tid < 2 * C) {
            const int     t  = tid % C;
            const bool    ok = t0 + t < a.n_tokens;
            const int64_t tt = ok ? t0 + t : 0;
            if (tid < C) {
                cp_async4(st.g + t, a.g + goff + tt * a.sb2, ok);
            } else {
                cp_async4(st.beta + t, a.beta + goff + tt * a.sb2, ok);
            }
        }
        if constexpr (STAGES == 1) {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    };
    auto issue_v = [&](int buf, int64_t t0) {
        auto & st = s.stage[buf];
        for (int i = tid; i < C * (COLS / 4); i += THREADS) {
            const int     t = i / (COLS / 4), d = 4 * (i % (COLS / 4));
            const bool    ok = t0 + t < a.n_tokens;
            const int64_t tt = ok ? t0 + t : 0;
            cp_async16(st.v + t * COLS + d, a.v + voff + tt * a.sv2 + d, ok);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // CODES: the slots of chunk cc (C rows of H words, 16-byte aligned) into cs.slots, a group.
    auto issue_slots = [&](int64_t cc) {
        const float * src = reinterpret_cast<const float *>(a.slots + cc * C * a.H);
        for (int i = tid; i < C * a.H / 4; i += THREADS) {
            cp_async16(reinterpret_cast<float *>(cs.slots) + 4 * i, src + 4 * i, true);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // CODES: warp t's token of chunk cc, its row in the ring: the codes of the head and (CTA 0)
    // the scale, once every CTA's slot of the token is there (`staged`: first from cs.slots).
    auto codes_of = [&](int64_t cc, bool staged) {
        const int     t   = warp;
        const int64_t tok = cc * C + t;
        if (tok >= a.n_tokens) {
            return;
        }
        uint32_t top = 0;
        for (int i = lane; i < a.H; i += 32) {
            uint32_t v = staged ? cs.slots[t * a.H + i] : 0u;
            if (v == 0) {
                v = wait_slot(a.slots + tok * a.H + i);
            }
            top = max(top, v);
        }
        // Max of the heads' amaxes: non-negative floats (fmaxf drops NaNs) order as their bits.
        top                         = __reduce_max_sync(0xffffffff, top);
        const float           sc    = fp8_row_scale(__uint_as_float(top - 1));
        const float           inv   = fp8_row_inv(sc);
        const __nv_bfloat16 * row   = cs.ring[cc % (CODES_LAG + 1)][t];
        uint8_t *             codes = a.codes + tok * a.H * D + h * D;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            codes[32 * j + lane] = fp8_code(__bfloat162float(row[32 * j + lane]), inv);
        }
        if (h == 0 && lane == 0) {
            a.scales[tok] = sc;
        }
    };
    // STAGES 1: q, k, g, beta in one group and v in the next; STAGES 2: a chunk in one group.
    issue_qk(0, 0);
    issue_v(0, 0);
    int buf = 0;
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C, buf ^= STAGES - 1) {
        const int     valid = min((int64_t) C, a.n_tokens - t0);
        const bool    more  = t0 + C < a.n_tokens;
        [[maybe_unused]] const int64_t chunk = t0 / C;
        if constexpr (STAGES == 2 && !GN) {
            // The other buffer was last read before the previous chunk's solve.
            if (more) {
                issue_qk(buf ^ 1, t0 + C);
                issue_v(buf ^ 1, t0 + C);
            } else {
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }
        if constexpr (GN) {
            // In flight: this chunk's group only (the previous chunk's z rows were waited for).
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        } else {
            // In flight: this chunk's q/k group, then its v group (STAGES 1); this chunk's
            // group, then the next one's (STAGES 2).
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        }
        // Also orders the previous chunk's state update reads of k before the writes below.
        __syncthreads();
        if constexpr (GN) {
            // The other buffer's stages (the previous chunk's outputs and z rows) are read.
            if (more) {
                issue_qk(buf ^ 1, t0 + C);
                issue_v(buf ^ 1, t0 + C);
            }
            // The chunk before's codes step read cs.slots.
            if constexpr (CODES) {
                if (chunk >= CODES_LAG) {
                    issue_slots(chunk - CODES_LAG);
                }
            }
        }
        const auto & st = s.stage[buf];
        for (int t = warp; t < C; t += WARPS) {
            const int    d = 4 * lane;
            const float4 q = *reinterpret_cast<const float4 *>(st.q + t * D + d);
            const float4 k = *reinterpret_cast<const float4 *>(st.k + t * D + d);
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += 32) {
                const int   t    = base + lane;
                float       g    = t < valid ? st.g[t] : 0.f;
                const float beta = t < valid ? st.beta[t] : 0.f;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const float previous = __shfl_up_sync(0xffffffff, g, offset, 32);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = __shfl_sync(0xffffffff, g, 31, 32);
            }
        }
        __syncthreads();
        // The q/k stage is read; the next chunk's q, k, g and beta land while this one computes.
        if constexpr (STAGES == 1) {
            if (more) {
                issue_qk(0, t0 + C);
            } else {
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }
        if constexpr (GN) {
            // This chunk's z rows into its k stage (zeros past the end), a 16-byte piece a thread.
            const int     t = tid / (D / 4), d = 4 * (tid % (D / 4));
            const bool    ok = t0 + t < a.n_tokens;
            const int64_t tt = ok ? t0 + t : 0;
            cp_async16(s.stage[buf].k + t * D + d, a.z + tt * a.z_ld + h * D + d, ok);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N); ti += WARPS) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v  = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (STAGES == 1) {
            // In flight: this chunk's v group, then the next chunk's q/k group.
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += WARPS) {
            float x;
            {
                const int col = lane;
                x             = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffff, x, pivot, 32);
                if (lane < pivot) {
                    x -= xp * s.lower[s.lower_index(pivot, lane)];
                }
            }
            if (lane < C) {
                s.inverse.store(row, lane, x);
            }
        }
        // delta = beta * (v - decay * K S), base output = decay * Q S, for the warp's columns.
        acc base_output[CB];
        {
            acc qs[CB], ks[CB];
#pragma unroll
            for (int kb = 0; kb < D / 16; ++kb) {
                const auto qh = load<a_tile, false>(s.q, 0, 16 * kb, false);
                const auto ql = load<a_tile, false>(s.q, 0, 16 * kb, true);
                const auto kh = load<a_tile, false>(s.k, 0, 16 * kb, false);
                const auto kl = load<a_tile, false>(s.k, 0, 16 * kb, true);
#pragma unroll
                for (int cb = 0; cb < CB; ++cb) {
                    b_tile bh, bl;
                    state_b(state[kb * CB + cb], bh, bl);
                    mma::mma(qs[cb], ql, bh);
                    mma::mma(qs[cb], qh, bl);
                    mma::mma(qs[cb], qh, bh);
                    mma::mma(ks[cb], kl, bh);
                    mma::mma(ks[cb], kh, bl);
                    mma::mma(ks[cb], kh, bh);
                }
            }
#pragma unroll
            for (int cb = 0; cb < CB; ++cb) {
                const int c = (warp + WARPS * cb) * N;
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   t = acc::get_i(i), v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? st.v[t * COLS + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks[cb].x[i]));
                    base_output[cb].x[i] = decay * qs[cb].x[i];
                }
            }
        }
        // Orders the inverse's stores before the solves' reads, and the projections' reads of
        // the v stage before the next chunk's v lands there.
        __syncthreads();
        if constexpr (STAGES == 1) {
            if (more) {
                issue_v(0, t0 + C);
            } else {
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }
        // solved = inverse * delta
        {
            const auto ih = load<a_tile, false>(s.inverse, 0, 0, false);
            const auto il = load<a_tile, false>(s.inverse, 0, 0, true);
#pragma unroll
            for (int cb = 0; cb < CB; ++cb) {
                const int  c  = (warp + WARPS * cb) * N;
                const auto bh = load<b_tile, true>(s.delta, c, 0, false);
                const auto bl = load<b_tile, true>(s.delta, c, 0, true);
                acc        x;
                mma::mma(x, il, bh);
                mma::mma(x, ih, bl);
                mma::mma(x, ih, bh);
                store(s.solved, x, 0, c);
            }
        }
        __syncwarp();
        // out = base output + P * solved
        {
            const auto ph = load<a_tile, false>(s.p, 0, 0, false);
            const auto pl = load<a_tile, false>(s.p, 0, 0, true);
#pragma unroll
            for (int cb = 0; cb < CB; ++cb) {
                const int  c  = (warp + WARPS * cb) * N;
                const auto bh = load<b_tile, true>(s.solved, c, 0, false);
                const auto bl = load<b_tile, true>(s.solved, c, 0, true);
                acc        x;
                mma::mma(x, pl, bh);
                mma::mma(x, ph, bl);
                mma::mma(x, ph, bh);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = acc::get_i(i), v = c + acc::get_j(i);
                    if constexpr (GN) {
                        // Never merged into a multiply-add with base_output's product: the
                        // plain kernel adds the rounded product (ptxas fused one of the four
                        // here without __fadd_rn).
                        s.stage[buf].q[t * D + v] = __fadd_rn(base_output[cb].x[i], x.x[i]);
                    } else if (t < valid) {
                        out[(t0 + t) * a.H * D + v] = base_output[cb].x[i] + x.x[i];
                    }
                }
            }
        }
        if constexpr (GN) {
            // The chunk's outputs and z rows in place.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            const int t = warp;
            if (t < valid) {
                const float * o = s.stage[buf].q + t * D;
                const float * z = s.stage[buf].k + t * D;
                float         x[4], sum[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    x[j] = o[32 * j + lane];
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float tmp = 0.0f;
                    tmp += x[j] * x[j];
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        tmp += __shfl_xor_sync(0xffffffff, tmp, offset, 32);
                    }
                    sum[j] = tmp;
                }
                const float   tot   = (sum[0] + sum[2]) + (sum[1] + sum[3]);
                const float   mean  = tot / a.head_v;
                const float   scale = rsqrtf(mean + a.eps);
                [[maybe_unused]] const int64_t row = (t0 + t) * a.H * D + h * D;
                [[maybe_unused]] float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float         zv = z[32 * j + lane];
                    const float         y  = scale * x[j] * a.norm_w[32 * j + lane];
                    const float         g  = a.silu ? zv / (1.0f + expf(-zv)) : 1.0f / (1.0f + expf(-zv));
                    const __nv_bfloat16 b  = __float2bfloat16(y * g);
                    if constexpr (CODES) {
                        // fp8_act's amax: fmaxf over |value| from 0.
                        cs.ring[chunk % (CODES_LAG + 1)][t][32 * j + lane] = b;
                        amax = fmaxf(amax, fabsf(__bfloat162float(b)));
                    } else if (a.f32_out) {
                        __stcs(a.dst + row + 32 * j + lane, y * g);
                    } else {
                        __stcs((__nv_bfloat16 *) a.gout + row + 32 * j + lane, b);
                    }
                }
                if constexpr (CODES) {
                    const uint32_t top = __reduce_max_sync(0xffffffff, __float_as_uint(amax));
                    if (lane == 0) {
                        st_slot(a.slots + (t0 + t) * a.H + h, top + 1);
                    }
                }
            }
            if constexpr (CODES) {
                if (chunk >= CODES_LAG) {
                    codes_of(chunk - CODES_LAG, true);
                }
            }
        }
        // delta = solved * decay to chunk end, the warp's columns (gdn_single's values).
        const float end = s.prefix[valid - 1];
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            const int c = (warp + WARPS * cb) * N;
#pragma unroll
            for (int e = lane; e < C * N; e += 32) {
                const int   t = e / N, v = c + e % N, j = s.solved.index(t, v);
                const float x = __bfloat162float(s.solved.hi[j]) + __bfloat162float(s.solved.lo[j]);
                s.delta.store(t, v, x * expf(end - s.prefix[t]));
            }
        }
        __syncwarp();
        // S = decay(chunk) * S + K^T * delta
        const float decay = expf(end);
        b_tile      dh[CB], dl[CB];
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            const int c = (warp + WARPS * cb) * N;
            dh[cb]      = load<b_tile, true>(s.delta, c, 0, false);
            dl[cb]      = load<b_tile, true>(s.delta, c, 0, true);
        }
#pragma unroll
        for (int kb = 0; kb < D / 16; ++kb) {
            const auto kh = load<a_tile, true>(s.k, 16 * kb, 0, false);
            const auto kl = load<a_tile, true>(s.k, 16 * kb, 0, true);
#pragma unroll
            for (int cb = 0; cb < CB; ++cb) {
                acc & x = state[kb * CB + cb];
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    x.x[i] *= decay;
                }
                mma::mma(x, kl, dh[cb]);
                mma::mma(x, kh, dl[cb]);
                mma::mma(x, kh, dh[cb]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
    for (int kb = 0; kb < D / 16; ++kb) {
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            const int c = (warp + WARPS * cb) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                a.state_out[soff + (v0 + c + acc::get_j(i)) * D + 16 * kb + acc::get_i(i)] = state[kb * CB + cb].x[i];
            }
        }
    }
    if constexpr (CODES) {
        // The last CODES_LAG chunks' codes (their slots straight from L2).
        const int64_t chunks = (a.n_tokens + C - 1) / C;
        for (int64_t cc = max((int64_t) 0, chunks - CODES_LAG); cc < chunks; ++cc) {
            codes_of(cc, false);
        }
    }
#else
    (void) a;
    __trap();  // gdn_mma.rs launches it on compute capability 8.0+ only
#endif  // LEGION_GDN_MMA_AVAILABLE
}

// gdn_ahead (#1183): gdn_split<128, 16, 1, 1, 2, true, CODES> (whole heads, 16 warps, the gated
// output norm, with CODES its FP8 codes) with the same arithmetic in the same order, so its bits,
// and a shorter chunk:
// - A chunk's z rows are copied one chunk ahead, with its other inputs. gdn_split copies them
//   into the chunk's k stage once it is converted, behind the next chunk's inputs, and the norm
//   waits for them: at a GB10's DRAM rate the z rows of a chunk (48 heads) land about 4 us after
//   the chunk's top, most of the chunk. Here q, k, g and beta have one buffer (the next chunk's
//   are issued once this chunk's are converted), v and z two; the chunk's outputs go to its v
//   buffer (its projections have read it by then).
// - The Gram (warps 0 and 1) and P (warps 2 and 3) run while the other warps do their
//   projections, and every warp does its projections before its row of the inverse, which waits
//   for the Gram's rows only: warps 0 and 1 arrive at named barrier 1, the others sync on it
//   (gdn_split has a block barrier between the Gram and the inverse, with 12 warps idle during
//   the Gram). Warp 0 inverts rows 0 and 1 (they read its own Gram columns only), warp w >= 2
//   row w.
// Copy groups, in commit order per chunk c: after its top barrier S (CODES: the slots of chunk
// c - CODES_LAG; empty otherwise), after its convert barrier I (chunk c + 1's q, k, g, beta and v)
// and Z (chunk c + 1's z rows; both empty past the end). The top waits for I, the norm for Z and S.
struct alignas(128) ahead_shared {
    matrix<16, D>  q, k;
    matrix<16, 16> p, inverse;
    matrix<16, D>  delta, solved;
    float          lower[16 * 16], prefix[16], beta[16];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * 16 + c; }

    float q_in[16 * D], k_in[16 * D], g_in[16], beta_in[16];
    float v_in[2][16 * D], z_in[2][16 * D];
};

// gdn_mma.rs's AHEAD_SMEM and AHEAD_CODES_SMEM (under the 99 KiB a block may opt in to on
// compute capability 12.x).
static_assert(sizeof(ahead_shared) == 85248, "gdn_mma.rs's AHEAD_SMEM");
static_assert(sizeof(ahead_shared) + sizeof(codes_shared) == 100608, "gdn_mma.rs's AHEAD_CODES_SMEM");

// The conv's taps (gdn_ahead's CONV form) and the rows a chunk's conv reads: the 3 inputs
// before its first token, then its 16 tokens.
constexpr int CONV_TAPS = 4;
constexpr int CONV_ROWS = 16 + CONV_TAPS - 1;

// gdn_ahead's CONV form (#1392 part 4): ahead_shared's matrices, then one buffer of a chunk's raw
// q, k and v rows with the 3 inputs before it (q_in, k_in, v_in; row r is input t0 + r of
// [conv_state | rows]), g and beta, the chunk's conv'd v values (vc; then its outputs), two z
// buffers and the CTA's taps (w[q, k or v][column][tap], conv_w's layout: a column's 4 taps one
// 16-byte load, #1375).
struct alignas(128) ahead_conv_shared {
    matrix<16, D>  q, k;
    matrix<16, 16> p, inverse;
    matrix<16, D>  delta, solved;
    float          lower[16 * 16], prefix[16], beta[16];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * 16 + c; }

    float q_in[CONV_ROWS * D], k_in[CONV_ROWS * D], v_in[CONV_ROWS * D], g_in[16], beta_in[16];
    float vc[16 * D], z_in[2][16 * D];
    float w[3][D][CONV_TAPS];
};

// gdn_mma.rs's AHEAD_CONV_SMEM.
static_assert(sizeof(ahead_conv_shared) == 96000, "gdn_mma.rs's AHEAD_CONV_SMEM");

// CONV (#1392 part 4; not with CODES): the conv folded in (legion_gdn_mma_args::conv_w). The
// copies bring a chunk's raw rows with the 3 inputs before it (from conv_state for the first
// chunk); at the convert step warp t makes token t's conv outputs from rows t .. t + 3, the q and
// k heads normalized (lane l holds columns l, 32 + l, 64 + l, 96 + l: conv_silu_kernel's warp
// sums of a head's squares, then their sum in its order), and the v values go to vc. Origin:
// Basalt's gdn_prepare_kernel (github.com/jesdga95/basalt, src/kernels/cuda/gdn_prompt.cu, MIT),
// itself adapted from Infernix (Apache-2.0), which makes the delta rule's chunk inputs (conv and
// norms) from the projection's rows in one pass.
template <bool CODES, bool CONV = false>
static __global__ __launch_bounds__(512, 1) void gdn_ahead(legion_gdn_mma_args a) {
#ifdef LEGION_GDN_MMA_AVAILABLE
    constexpr int C       = 16;
    constexpr int N       = 8;
    constexpr int WARPS   = 16;
    constexpr int CB      = 1;
    constexpr int THREADS = 32 * WARPS;
    static_assert(WARPS == C && C * D == 4 * THREADS && D == N * WARPS * CB,
                  "a warp a token and an 8-column block, a 16-byte piece a thread");
    static_assert(!(CODES && CONV), "CONV: the rows or F32 forms only");
    using shared_t = std::conditional_t<CONV, ahead_conv_shared, ahead_shared>;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<shared_t *>(bytes);
    [[maybe_unused]] auto & cs = *reinterpret_cast<codes_shared *>(bytes + sizeof(shared_t));
    const int     lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int     h    = blockIdx.x % a.H;
    const int     seq  = blockIdx.x / a.H;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    if constexpr (CONV) {
        // Channel of column 0 of the CTA's q, k and v heads (one sequence: qoff and voff are
        // the heads' offsets in a row).
        const int64_t ch[3] = { qoff, a.conv_kc + qoff, a.conv_vc + voff };
        // The taps, and the next step's state: the last 3 inputs, tokens n_tokens - 3 on (the
        // key heads' q and k from the CTAs of the first H_k value heads, which read them).
        for (int i = tid; i < 3 * CONV_TAPS * D; i += THREADS) {
            const int m = i / (CONV_TAPS * D), k = (i / D) % CONV_TAPS, c = i % D;
            s.w[m][c][k] = a.conv_w[k + CONV_TAPS * (ch[m] + c)];
        }
        const float * rows[3] = { a.q + qoff, a.k + qoff, a.v + voff };
        for (int i = tid; i < 3 * (CONV_TAPS - 1) * D; i += THREADS) {
            const int m = i / ((CONV_TAPS - 1) * D), j = (i / D) % (CONV_TAPS - 1), c = i % D;
            if (m == 2 || h < a.H_k) {
                const int64_t tok = a.n_tokens - (CONV_TAPS - 1) + j;
                a.conv_hist[j + (CONV_TAPS - 1) * (ch[m] + c)] = rows[m][tok * (m == 2 ? a.sv2 : a.sq2) + c];
            }
        }
    }
    // State tile kb * CB + cb: rows 16 * kb, the CTA's columns 8 * (warp + WARPS * cb).
    acc state[(D / 16) * CB];
#pragma unroll
    for (int kb = 0; kb < D / 16; ++kb) {
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            const int c = (warp + WARPS * cb) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[kb * CB + cb].x[i] = a.state[soff + (c + acc::get_j(i)) * D + 16 * kb + acc::get_i(i)];
            }
        }
    }
    auto commit = [] { asm volatile("cp.async.commit_group;" ::: "memory"); };
    // Groups I and Z of the chunk at token t0 (v and z into buffer buf): thread (warp, lane) copies
    // token t0 + warp's 16-byte piece 4 * lane of q, k, v and z; tokens past the end are zeros
    // (cp.async's zero fill), as gdn_single reads them.
    auto issue = [&](int buf, int64_t t0) {
        if constexpr (CONV) {
            // Rows 0 .. CONV_ROWS - 1: inputs t0 .. of [conv_state | rows], 16-byte pieces of
            // the raw q, k and v rows (zeros past the end); the state's (the first chunk's first
            // rows, transposed there) by plain loads, which the top barrier orders.
            for (int i = tid; i < 3 * CONV_ROWS * (D / 4); i += THREADS) {
                const int     m = i / (CONV_ROWS * (D / 4)), r = (i / (D / 4)) % CONV_ROWS, d = 4 * (i % (D / 4));
                float *       dst = (m == 0 ? s.q_in : (m == 1 ? s.k_in : s.v_in)) + r * D + d;
                const int64_t tok = t0 + r - (CONV_TAPS - 1);
                if (tok >= 0) {
                    const bool    ok  = tok < a.n_tokens;
                    const int64_t tt  = ok ? tok : 0;
                    const float * src = m == 0 ? a.q + qoff + tt * a.sq2 :
                                                 (m == 1 ? a.k + qoff + tt * a.sq2 : a.v + voff + tt * a.sv2);
                    cp_async16(dst, src + d, ok);
                } else {
                    const int64_t c0 = (m == 0 ? qoff : (m == 1 ? a.conv_kc + qoff : a.conv_vc + voff)) + d;
                    const int     j  = (int) (t0 + r);
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        dst[e] = a.conv_state[j + (CONV_TAPS - 1) * (c0 + e)];
                    }
                }
            }
        } else {
            const int     d  = 4 * lane;
            const bool    ok = t0 + warp < a.n_tokens;
            const int64_t tt = ok ? t0 + warp : 0;
            cp_async16(s.q_in + warp * D + d, a.q + qoff + tt * a.sq2 + d, ok);
            cp_async16(s.k_in + warp * D + d, a.k + qoff + tt * a.sq2 + d, ok);
            cp_async16(s.v_in[buf] + warp * D + d, a.v + voff + tt * a.sv2 + d, ok);
        }
        if (tid < 2 * C) {
            const int     t  = tid % C;
            const bool    ok = t0 + t < a.n_tokens;
            const int64_t tt = ok ? t0 + t : 0;
            if (tid < C) {
                cp_async4(s.g_in + t, a.g + goff + tt * a.sb2, ok);
            } else {
                cp_async4(s.beta_in + t, a.beta + goff + tt * a.sb2, ok);
            }
        }
        commit();
        {
            const int     d  = 4 * lane;
            const bool    ok = t0 + warp < a.n_tokens;
            const int64_t tt = ok ? t0 + warp : 0;
            cp_async16(s.z_in[buf] + warp * D + d, a.z + tt * a.z_ld + h * D + d, ok);
        }
        commit();
    };
    // CODES: the slots of chunk cc (C rows of H words, 16-byte aligned) into cs.slots.
    [[maybe_unused]] auto issue_slots = [&](int64_t cc) {
        const float * src = reinterpret_cast<const float *>(a.slots + cc * C * a.H);
        for (int i = tid; i < C * a.H / 4; i += THREADS) {
            cp_async16(reinterpret_cast<float *>(cs.slots) + 4 * i, src + 4 * i, true);
        }
    };
    // CODES: warp t's token of chunk cc, its row in the ring: the codes of the head and (CTA 0)
    // the scale, once every CTA's slot of the token is there (`staged`: first from cs.slots).
    [[maybe_unused]] auto codes_of = [&](int64_t cc, bool staged) {
        const int     t   = warp;
        const int64_t tok = cc * C + t;
        if (tok >= a.n_tokens) {
            return;
        }
        uint32_t top = 0;
        for (int i = lane; i < a.H; i += 32) {
            uint32_t v = staged ? cs.slots[t * a.H + i] : 0u;
            if (v == 0) {
                v = wait_slot(a.slots + tok * a.H + i);
            }
            top = max(top, v);
        }
        // Max of the heads' amaxes: non-negative floats (fmaxf drops NaNs) order as their bits.
        top                         = __reduce_max_sync(0xffffffff, top);
        const float           sc    = fp8_row_scale(__uint_as_float(top - 1));
        const float           inv   = fp8_row_inv(sc);
        const __nv_bfloat16 * row   = cs.ring[cc % (CODES_LAG + 1)][t];
        uint8_t *             codes = a.codes + tok * a.H * D + h * D;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            codes[32 * j + lane] = fp8_code(__bfloat162float(row[32 * j + lane]), inv);
        }
        if (h == 0 && lane == 0) {
            a.scales[tok] = sc;
        }
    };
    issue(0, 0);
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int64_t chunk = t0 / C;
        const int     buf   = (int) (chunk & 1);
        const int     valid = min((int64_t) C, a.n_tokens - t0);
        const bool    more  = t0 + C < a.n_tokens;
        // In flight: this chunk's I and Z groups (the slots before them were waited for).
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        // Orders the chunk before's state update reads of k, its decay reads of the prefix and
        // its codes step's reads of cs.slots before the writes below.
        __syncthreads();
        if constexpr (CODES) {
            if (chunk >= CODES_LAG) {
                issue_slots(chunk - CODES_LAG);
            }
        }
        commit();
        // The chunk's v values (the delta step reads them) and then its outputs: the v buffer,
        // or with CONV the conv's v values.
        float * vbuf;
        if constexpr (CONV) {
            vbuf = s.vc;
        } else {
            vbuf = s.v_in[buf];
        }
        if constexpr (CONV) {
            // Warp t: token t's conv outputs from rows t .. t + 3, lane l columns 32 j + l (the
            // tokens past the end: zeros, as the copies' zero fill made them).
            const int t = warp;
            float     y[3][4];
#pragma unroll
            for (int m = 0; m < 3; m++) {
                const float * in = m == 0 ? s.q_in : (m == 1 ? s.k_in : s.v_in);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int c = 32 * j + lane;
                    const float4 w4 = *reinterpret_cast<const float4 *>(s.w[m][c]);
                    float        win[conv_math::MAX_D], w[conv_math::MAX_D];
#pragma unroll
                    for (int k = 0; k < conv_math::MAX_D; k++) {
                        win[k] = k < CONV_TAPS ? in[(t + k) * D + c] : 0.0f;
                        w[k]   = k == 0 ? w4.x : (k == 1 ? w4.y : (k == 2 ? w4.z : (k == 3 ? w4.w : 0.0f)));
                    }
                    y[m][j] = conv_math::silu_dot(win, w, CONV_TAPS);
                }
            }
            // q and k: each head's sum of squares as conv_silu_kernel's norm block makes it (a
            // warp sum per 32 columns, then those in its order), its mean and scale.
#pragma unroll
            for (int m = 0; m < 2; m++) {
                float sum[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float tmp = conv_math::square(y[m][j]);
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        tmp += __shfl_xor_sync(0xffffffff, tmp, offset, 32);
                    }
                    sum[j] = tmp;
                }
                const float tot = (sum[0] + sum[2]) + (sum[1] + sum[3]);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int   c = 32 * j + lane;
                    const float x =
                        t < valid ? conv_math::normed(y[m][j], tot, a.head_v, a.conv_eps, a.conv_scale) : 0.0f;
                    if (m == 0) {
                        s.q.store(t, c, x * a.scale);
                    } else {
                        s.k.store(t, c, x);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                vbuf[t * D + 32 * j + lane] = y[2][j];
            }
        } else {
            const int    t = warp, d = 4 * lane;
            const float4 q = *reinterpret_cast<const float4 *>(s.q_in + t * D + d);
            const float4 k = *reinterpret_cast<const float4 *>(s.k_in + t * D + d);
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += 32) {
                const int   t    = base + lane;
                float       g    = t < valid ? s.g_in[t] : 0.f;
                const float beta = t < valid ? s.beta_in[t] : 0.f;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const float previous = __shfl_up_sync(0xffffffff, g, offset, 32);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = __shfl_sync(0xffffffff, g, 31, 32);
            }
        }
        __syncthreads();
        // The q/k stage is converted, and the v and z buffers of the chunk before were read before
        // the top barrier: the next chunk's inputs land while this one computes.
        if (more) {
            issue(buf ^ 1, t0 + C);
        } else {
            commit();
            commit();
        }
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N); ti += WARPS) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v  = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        // The Gram's rows are stored (warps 0 and 1 wrote columns 0-7 and 8-15 of lower).
        if (warp < 2) {
            asm volatile("bar.arrive 1, %0;" ::"n"(THREADS) : "memory");
        }
        // delta = beta * (v - decay * K S), base output = decay * Q S, for the warp's columns.
        acc base_output[CB];
        {
            acc qs[CB], ks[CB];
#pragma unroll
            for (int kb = 0; kb < D / 16; ++kb) {
                const auto qh = load<a_tile, false>(s.q, 0, 16 * kb, false);
                const auto ql = load<a_tile, false>(s.q, 0, 16 * kb, true);
                const auto kh = load<a_tile, false>(s.k, 0, 16 * kb, false);
                const auto kl = load<a_tile, false>(s.k, 0, 16 * kb, true);
#pragma unroll
                for (int cb = 0; cb < CB; ++cb) {
                    b_tile bh, bl;
                    state_b(state[kb * CB + cb], bh, bl);
                    mma::mma(qs[cb], ql, bh);
                    mma::mma(qs[cb], qh, bl);
                    mma::mma(qs[cb], qh, bh);
                    mma::mma(ks[cb], kl, bh);
                    mma::mma(ks[cb], kh, bl);
                    mma::mma(ks[cb], kh, bh);
                }
            }
#pragma unroll
            for (int cb = 0; cb < CB; ++cb) {
                const int c = (warp + WARPS * cb) * N;
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   t = acc::get_i(i), v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? vbuf[t * D + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks[cb].x[i]));
                    base_output[cb].x[i] = decay * qs[cb].x[i];
                }
            }
        }
        // inverse = (I + A)^-1 by forward substitution, once the Gram's rows are there: warp 0
        // rows 0 and 1 (from its own lanes' stores), warp w >= 2 row w.
        if (warp >= 2) {
            asm volatile("bar.sync 1, %0;" ::"n"(THREADS) : "memory");
        } else {
            __syncwarp();
        }
        const int first = warp < 2 ? 0 : warp, rows = warp == 0 ? 2 : (warp == 1 ? 0 : 1);
        for (int row = first; row < first + rows; ++row) {
            float x;
            {
                const int col = lane;
                x             = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffff, x, pivot, 32);
                if (lane < pivot) {
                    x -= xp * s.lower[s.lower_index(pivot, lane)];
                }
            }
            if (lane < C) {
                s.inverse.store(row, lane, x);
            }
        }
        // Orders the inverse's stores before the solves' reads and P's before the outputs'.
        __syncthreads();
        // solved = inverse * delta
        {
            const auto ih = load<a_tile, false>(s.inverse, 0, 0, false);
            const auto il = load<a_tile, false>(s.inverse, 0, 0, true);
#pragma unroll
            for (int cb = 0; cb < CB; ++cb) {
                const int  c  = (warp + WARPS * cb) * N;
                const auto bh = load<b_tile, true>(s.delta, c, 0, false);
                const auto bl = load<b_tile, true>(s.delta, c, 0, true);
                acc        x;
                mma::mma(x, il, bh);
                mma::mma(x, ih, bl);
                mma::mma(x, ih, bh);
                store(s.solved, x, 0, c);
            }
        }
        __syncwarp();
        // out = base output + P * solved, into the v buffer (the warp's columns, which only its
        // own projections read).
        {
            const auto ph = load<a_tile, false>(s.p, 0, 0, false);
            const auto pl = load<a_tile, false>(s.p, 0, 0, true);
#pragma unroll
            for (int cb = 0; cb < CB; ++cb) {
                const int  c  = (warp + WARPS * cb) * N;
                const auto bh = load<b_tile, true>(s.solved, c, 0, false);
                const auto bl = load<b_tile, true>(s.solved, c, 0, true);
                acc        x;
                mma::mma(x, pl, bh);
                mma::mma(x, ph, bl);
                mma::mma(x, ph, bh);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = acc::get_i(i), v = c + acc::get_j(i);
                    // Never merged into a multiply-add with base_output's product (gdn_split's).
                    vbuf[t * D + v] = __fadd_rn(base_output[cb].x[i], x.x[i]);
                }
            }
        }
        // In flight: the next chunk's I and Z groups; this chunk's z rows and slots are in.
        asm volatile("cp.async.wait_group 2;" ::: "memory");
        // The chunk's outputs, z rows and slots in place for every warp.
        __syncthreads();
        {
            const int t = warp;
            if (t < valid) {
                const float * o = vbuf + t * D;
                const float * z = s.z_in[buf] + t * D;
                float         x[4], sum[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    x[j] = o[32 * j + lane];
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float tmp = 0.0f;
                    tmp += x[j] * x[j];
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        tmp += __shfl_xor_sync(0xffffffff, tmp, offset, 32);
                    }
                    sum[j] = tmp;
                }
                const float                    tot   = (sum[0] + sum[2]) + (sum[1] + sum[3]);
                const float                    mean  = tot / a.head_v;
                const float                    scale = rsqrtf(mean + a.eps);
                [[maybe_unused]] const int64_t row   = (t0 + t) * a.H * D + h * D;
                [[maybe_unused]] float         amax  = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float         zv = z[32 * j + lane];
                    const float         y  = scale * x[j] * a.norm_w[32 * j + lane];
                    const float         g  = a.silu ? zv / (1.0f + expf(-zv)) : 1.0f / (1.0f + expf(-zv));
                    const __nv_bfloat16 b  = __float2bfloat16(y * g);
                    if constexpr (CODES) {
                        // fp8_act's amax: fmaxf over |value| from 0.
                        cs.ring[chunk % (CODES_LAG + 1)][t][32 * j + lane] = b;
                        amax = fmaxf(amax, fabsf(__bfloat162float(b)));
                    } else if (CONV && a.f32_out == 2) {
                        // No norm (CONV only): the delta rule's outputs, as the plain kernel's.
                        __stcs(a.dst + row + 32 * j + lane, x[j]);
                    } else if (a.f32_out) {
                        __stcs(a.dst + row + 32 * j + lane, y * g);
                    } else {
                        __stcs((__nv_bfloat16 *) a.gout + row + 32 * j + lane, b);
                    }
                }
                if constexpr (CODES) {
                    const uint32_t top = __reduce_max_sync(0xffffffff, __float_as_uint(amax));
                    if (lane == 0) {
                        st_slot(a.slots + (t0 + t) * a.H + h, top + 1);
                    }
                }
            }
            if constexpr (CODES) {
                if (chunk >= CODES_LAG) {
                    codes_of(chunk - CODES_LAG, true);
                }
            }
        }
        // delta = solved * decay to chunk end, the warp's columns (gdn_single's values).
        const float end = s.prefix[valid - 1];
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            const int c = (warp + WARPS * cb) * N;
#pragma unroll
            for (int e = lane; e < C * N; e += 32) {
                const int   t = e / N, v = c + e % N, j = s.solved.index(t, v);
                const float x = __bfloat162float(s.solved.hi[j]) + __bfloat162float(s.solved.lo[j]);
                s.delta.store(t, v, x * expf(end - s.prefix[t]));
            }
        }
        __syncwarp();
        // S = decay(chunk) * S + K^T * delta
        const float decay = expf(end);
        b_tile      dh[CB], dl[CB];
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            const int c = (warp + WARPS * cb) * N;
            dh[cb]      = load<b_tile, true>(s.delta, c, 0, false);
            dl[cb]      = load<b_tile, true>(s.delta, c, 0, true);
        }
#pragma unroll
        for (int kb = 0; kb < D / 16; ++kb) {
            const auto kh = load<a_tile, true>(s.k, 16 * kb, 0, false);
            const auto kl = load<a_tile, true>(s.k, 16 * kb, 0, true);
#pragma unroll
            for (int cb = 0; cb < CB; ++cb) {
                acc & x = state[kb * CB + cb];
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    x.x[i] *= decay;
                }
                mma::mma(x, kl, dh[cb]);
                mma::mma(x, kh, dl[cb]);
                mma::mma(x, kh, dh[cb]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
    for (int kb = 0; kb < D / 16; ++kb) {
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            const int c = (warp + WARPS * cb) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                a.state_out[soff + (c + acc::get_j(i)) * D + 16 * kb + acc::get_i(i)] = state[kb * CB + cb].x[i];
            }
        }
    }
    if constexpr (CODES) {
        // The last CODES_LAG chunks' codes (their slots straight from L2).
        const int64_t chunks = (a.n_tokens + C - 1) / C;
        for (int64_t cc = max((int64_t) 0, chunks - CODES_LAG); cc < chunks; ++cc) {
            codes_of(cc, false);
        }
    }
#else
    (void) a;
    __trap();  // gdn_mma.rs launches it on compute capability 8.0+ only
#endif  // LEGION_GDN_MMA_AVAILABLE
}

// gdn_pipe (#1392): gdn_ahead<false, true> (the conv folded in, one sequence) with the work that
// does not read the state taken off the chunk's serial chain and onto the SMs the H CTAs leave
// idle. The grid is co-resident (one CTA an SM, at most the GPU's SMs): CTAs 0 .. H - 1 are
// consumers, one a value head, the rest producers. A producer takes items (chunk c, key head kh)
// in turn (item c * H_k + kh, every NP-th from its own index) and makes everything of the chunk
// that depends on the inputs only, with gdn_ahead's expressions in its order: the conv, SiLU and
// q/k norms of the key head (q and k as the BF16 halves of the MMAs' operands), and for each value
// head of the key head the conv's v values, the gate prefix and beta, the Gram's inverse and P.
// It writes them to a ring of PIPE_RING chunk slots (in L2 at a prompt step's sizes) and posts
// the item's ready flag. A consumer has 16 compute warps and a loader warp: the loader waits for
// a chunk's flag, copies its slot (and the z rows) into one of two shared buffers and posts its
// progress (a producer reuses a slot once the consumers reading it copied it); the compute warps
// run the chunk's state products, solve, outputs, the state update and the gated norm, with one
// block barrier a chunk (before the norm, which reads whole rows). Every value the outputs, states
// and conv history are made of comes from the same expressions in the same order as
// gdn_ahead<false, true>, so its bits.
//
// Origin: Basalt's gdn_prepare_kernel / gdn_chunk_kernel split (github.com/jesdga95/basalt,
// src/kernels/cuda/gdn_prompt.cu, MIT), itself adapted from Infernix (Apache-2.0): everything
// that does not depend on the recurrent state computed for all chunks in parallel, the serial
// loop fed through a shared-memory pipeline by a producer warp. Here the prepare side runs
// concurrently in the same grid, a bounded number of chunks ahead, so its outputs stay in L2.
constexpr int PIPE_RING    = 8;   // chunk slots in the ring: how far producers may run ahead
constexpr int PIPE_R       = 4;   // most value heads a key head
constexpr int PIPE_WARPS   = 17;  // 16 compute warps, and in a consumer the loader warp
constexpr int PIPE_THREADS = 32 * PIPE_WARPS;
// gdn_pipe<2>'s CTAs (pipe_half's 8 compute, 2 loader and 8 norm warps); its producers use the
// first PIPE_WARPS.
constexpr int HALF_WARPS   = 8;
constexpr int HALF_LOADERS = 2;
constexpr int HALF_THREADS = 32 * (2 * HALF_WARPS + HALF_LOADERS);
static_assert(HALF_THREADS > PIPE_THREADS, "a producer has all its warps");

// A ring slot: H_k pipe_qk (the key heads' q and k, gdn_ahead's s.q and s.k bytes), then H
// pipe_head (the value heads' P, inverse, prefix, beta and the conv's v values).
struct alignas(16) pipe_qk {
    matrix<16, D> q, k;
};

struct alignas(16) pipe_head {
    matrix<16, 16> p, inverse;
    float          prefix[16], beta[16];
    float          vc[16 * D];
};

static_assert(sizeof(pipe_qk) == 16384 && sizeof(pipe_head) == 10368, "gdn_mma.rs's PIPE_QK and PIPE_HEAD");

// A consumer: two buffers of a chunk's slot parts and z rows; delta and solved (each warp its
// own columns).
struct alignas(128) pipe_cons_shared {
    pipe_qk       qk[2];
    pipe_head     hd[2];
    float         z_in[2][16 * D];
    matrix<16, D> delta, solved;
};

// A producer: q and k (pipe_qk's layout), each value head's P, inverse, Gram, prefix and beta,
// then one buffer of the item's raw rows (gdn_ahead's CONV rows: the 3 inputs before the chunk,
// then its 16), gates and conv taps (w[q, k, v of each value head][channel][tap], conv_w's
// layout, copied whole when the key head changes).
struct alignas(128) pipe_prod_shared {
    matrix<16, D>  q, k;
    matrix<16, 16> p[PIPE_R], inverse[PIPE_R];
    float          lower[PIPE_R][16 * 16], prefix[PIPE_R][16], beta[PIPE_R][16];
    float          q_in[CONV_ROWS * D], k_in[CONV_ROWS * D], v_in[PIPE_R][CONV_ROWS * D];
    float          g_in[PIPE_R][16], beta_in[PIPE_R][16];
    float          w[2 + PIPE_R][D * CONV_TAPS];
};

// gdn_mma.rs's PIPE_SMEM: the larger of the two (under the 99 KiB a block may opt in to on
// compute capability 12.x).
static_assert(sizeof(pipe_cons_shared) == 86272 && sizeof(pipe_prod_shared) == 100352, "gdn_mma.rs's PIPE_SMEM");

__device__ __forceinline__ uint32_t ld_acquire(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release(uint32_t * p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Until *p >= want (acquire); a trap (a CUDA error, not a hang) after 2^26 polls.
__device__ __noinline__ void pipe_wait(const uint32_t * p, uint32_t want) {
    for (uint32_t n = 0; ld_acquire(p) < want; ++n) {
        if (n > (1u << 26)) {
            __trap();
        }
        __nanosleep(32);
    }
}

#ifdef LEGION_GDN_MMA_AVAILABLE
// gdn_pipe<2>'s consumer (#1375): half a value head's columns. Everything the recurrence makes of
// a column depends on that column of the state and of v alone, so two CTAs (on two SMs) each run
// it for 64 of the 128 columns: half the MMAs a chunk on an SM. 8 compute warps of 8 columns as
// gdn_pipe<1>'s 16 have (the same MMAs on the same accumulators in the same order: its bits),
// whose small matrices stay in registers. The gated norm is off their serial chain: 8 norm warps
// take a chunk's outputs from shared memory. It needs a row's sum of squares over all 128 columns:
// a norm warp posts its half of two rows' sums for its twin in the other CTA and takes the twin's
// a chunk later, when they are there, so neither waits for the other's current chunk. Two loader
// warps keep three chunks' inputs in shared memory. L40S, 32 value heads: 362 -> 260 us at 1,978
// tokens, 1,424 -> 1,077 at 8,192, of the form with one loader, two buffers and the norm in the
// compute warps.
constexpr int HALF_COLS = 64, HALF_XCH = 4;  // HALF_XCH: chunks of posted sums kept
constexpr int HALF_BUFS    = 3;  // chunks' inputs in shared memory

// pipe_head with the CTA's columns of v.
struct alignas(16) pipe_half_head {
    matrix<16, 16> p, inverse;
    float          prefix[16], beta[16];
    float          vc[16 * HALF_COLS];
};

static_assert(offsetof(pipe_half_head, vc) == offsetof(pipe_head, vc), "copied as one");

struct alignas(128) pipe_half_shared {
    pipe_qk        qk[HALF_BUFS];
    pipe_half_head hd[HALF_BUFS];
    float          z_in[HALF_BUFS + 1][16 * HALF_COLS], out[3][16 * HALF_COLS];
};

// Named barrier `id` for THREADS threads.
template <int THREADS> __device__ __forceinline__ void bar_sync(int id) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(THREADS) : "memory");
}

template <int THREADS> __device__ __forceinline__ void bar_arrive(int id) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "n"(THREADS) : "memory");
}

// After the consumers' progress words: the posted sums, [HALF_XCH][H][2][HALF_WARPS][4] (two rows'
// two parts a warp), each beside its chunk + 1 in one 8-byte word. Such a word is stored and
// loaded whole, so the tag alone says that its sum is there: no fence (one would wait for the
// chunk's outputs, 40% of the loop).
static_assert(sizeof(pipe_half_shared) <= 100352, "within gdn_mma.rs's PIPE_SMEM");

template <typename QK, typename HD>
__device__ __forceinline__ void pipe_half(const legion_gdn_mma_args & a, pipe_half_shared & s, int64_t chunks,
                                          uint32_t * ready, uint32_t * done, uint64_t * xch, QK ring_qk, HD ring_hd) {
    constexpr int C = 16, N = 8, W = HALF_WARPS;
    constexpr int T = 32 * (W + HALF_LOADERS), TF = 32 * (2 * W + HALF_LOADERS), TN = 32 * 2 * W;  // threads at each barrier
    const int     lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int     H = (int) a.H, H_k = (int) a.H_k;
    const int     h = (int) blockIdx.x % H, part = (int) blockIdx.x / H, kh = h % H_k, col0 = part * HALF_COLS;
    const int64_t soff = (int64_t) h * D * D;
    if (part == 0) {
        // The next step's conv state, as gdn_pipe<1>'s.
        const int64_t qoff = kh * a.sq1, voff = h * a.sv1;
        const int64_t ch[3]   = { qoff, a.conv_kc + qoff, a.conv_vc + voff };
        const float * rows[3] = { a.q + qoff, a.k + qoff, a.v + voff };
        for (int i = tid; i < 3 * (CONV_TAPS - 1) * D; i += HALF_THREADS) {
            const int m = i / ((CONV_TAPS - 1) * D), j = (i / D) % (CONV_TAPS - 1), c = i % D;
            if (m == 2 || h < a.H_k) {
                const int64_t tok = a.n_tokens - (CONV_TAPS - 1) + j;
                a.conv_hist[j + (CONV_TAPS - 1) * (ch[m] + c)] = rows[m][tok * (m == 2 ? a.sv2 : a.sq2) + c];
            }
        }
    }
    // Named barriers: 2 + b buffer b full (the loader to the compute warps), 4 + b free (both the
    // compute and the norm warps to the loader), 6 + b chunk c's outputs there (compute to norm),
    // 8 + b chunk c - 2's read (norm to compute); b = c & 1.
    constexpr int FULL = 2, FREE = 10;
    if (warp >= W && warp < W + HALF_LOADERS) {
        const int lt = tid - 32 * W, LT = 32 * HALF_LOADERS;
        for (int64_t c = 0; c < chunks; ++c) {
            const int     b  = (int) (c % HALF_BUFS);
            const int64_t t0 = c * C;
            if (c >= HALF_BUFS) {
                bar_sync<TF>(FREE + b);
            }
            pipe_wait(ready + (c % PIPE_RING) * H_k + kh, (uint32_t) (c + 1));
            {
                const float * src = reinterpret_cast<const float *>(ring_qk(c, kh));
                float *       dst = reinterpret_cast<float *>(&s.qk[b]);
                for (int i = lt; i < (int) (sizeof(pipe_qk) / 16); i += LT) {
                    cp_async16(dst + 4 * i, src + 4 * i, true);
                }
            }
            {
                constexpr int VC  = offsetof(pipe_head, vc) / 16;
                const float * src = reinterpret_cast<const float *>(ring_hd(c, h));
                float *       dst = reinterpret_cast<float *>(&s.hd[b]);
                for (int i = lt; i < VC; i += LT) {
                    cp_async16(dst + 4 * i, src + 4 * i, true);
                }
                for (int i = lt; i < C * (HALF_COLS / 4); i += LT) {
                    const int t = i / (HALF_COLS / 4), d = 4 * (i % (HALF_COLS / 4));
                    cp_async16(s.hd[b].vc + t * HALF_COLS + d, src + 4 * VC + t * D + col0 + d, true);
                }
            }
            for (int i = lt; i < C * (HALF_COLS / 4); i += LT) {
                const int     t = i / (HALF_COLS / 4), d = 4 * (i % (HALF_COLS / 4));
                const bool    ok = t0 + t < a.n_tokens;
                const int64_t tt = ok ? t0 + t : 0;
                cp_async16(s.z_in[c % (HALF_BUFS + 1)] + t * HALF_COLS + d, a.z + tt * a.z_ld + h * D + col0 + d, ok);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            asm volatile("bar.sync 1, %0;" ::"n"(32 * HALF_LOADERS) : "memory");
            if (lt == 0) {
                st_release(done + part * H + h, (uint32_t) (c + 1));
            }
            bar_arrive<T>(FULL + b);
        }
        return;
    }
    if (warp >= W + HALF_LOADERS) {
        // ---- the norm warps: a chunk's sums of squares, then the chunk before's rows ----
        const int nw = warp - W - HALF_LOADERS;
        auto sums_at = [&](int64_t c, int p) {
            return xch + ((((c % HALF_XCH) * H + h) * 2 + p) * W + nw) * 4 + lane % 4;
        };
        auto peek = [](const uint64_t * at) {
            uint64_t v;
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(at) : "memory");
            return v;
        };
        const float nwt[2] = { a.norm_w[col0 + lane], a.norm_w[col0 + 32 + lane] };
        float       own[2][2] = {};  // the chunk before's sums: [row][32 columns]
        uint64_t    word      = 0;   // the twin's, as last read (lane i % 4: sum i)
        // Rows 2 nw and 2 nw + 1 of chunk c: the twin's sums, then the norm, gate and output.
        auto finish = [&](int64_t c) {
            for (uint32_t n = 0; (uint32_t) (word >> 32) != (uint32_t) (c + 1); ++n) {
                if (n > (1u << 26)) {
                    __trap();
                }
                word = peek(sums_at(c, 1 - part));
            }
            __syncwarp();
            const float got = __uint_as_float((uint32_t) word);
    #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int     t   = 2 * nw + r;
                const int64_t tok = c * C + t;
                const float   e0 = own[r][0], e1 = own[r][1];
                const float   o0 = __shfl_sync(0xffffffff, got, 2 * r, 32),
                              o1 = __shfl_sync(0xffffffff, got, 2 * r + 1, 32);
                if (tok >= a.n_tokens) {
                    continue;
                }
                // (sum[0] + sum[2]) + (sum[1] + sum[3]) over the row's four 32-column parts.
                const float   tot   = part == 0 ? (e0 + o0) + (e1 + o1) : (o0 + e0) + (o1 + e1);
                const float   mean  = tot / a.head_v;
                const float   scale = rsqrtf(mean + a.eps);
                const int64_t row   = tok * a.H * D + h * D + col0;
                const float * o     = s.out[c % 3] + t * HALF_COLS;
                const float * z     = s.z_in[c % (HALF_BUFS + 1)] + t * HALF_COLS;
    #pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int           v  = 32 * j + lane;
                    const float         zv = z[v];
                    const float         y  = scale * o[v] * nwt[j];
                    const float         g  = a.silu ? zv / (1.0f + expf(-zv)) : 1.0f / (1.0f + expf(-zv));
                    const __nv_bfloat16 bv = __float2bfloat16(y * g);
                    if (a.f32_out == 2) {
                        __stcs(a.dst + row + v, o[v]);
                    } else if (a.f32_out) {
                        __stcs(a.dst + row + v, y * g);
                    } else {
                        __stcs((__nv_bfloat16 *) a.gout + row + v, bv);
                    }
                }
            }
        };
            for (int64_t chunk = 0; chunk < chunks; ++chunk) {
            // The twin's sums of the chunk before, on their way.
            if (chunk > 0) {
                word = peek(sums_at(chunk - 1, 1 - part));
            }
            bar_sync<TN>(6 + (int) (chunk & 1));
            const float * const out = s.out[chunk % 3];
            // This chunk's sums for the twin, then the chunk before's rows.
            float sum[2][2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const float v   = out[(2 * nw + r) * HALF_COLS + 32 * j + lane];
                    float       tmp = 0.0f;
                    tmp += v * v;
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        tmp += __shfl_xor_sync(0xffffffff, tmp, offset, 32);
                    }
                    sum[r][j] = tmp;
                }
            }
            if (lane < 4) {
                const uint64_t v =
                    (uint64_t) (uint32_t) (chunk + 1) << 32 | __float_as_uint(sum[lane / 2][lane % 2]);
                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(sums_at(chunk, part)), "l"(v) : "memory");
            }
            if (chunk > 0) {
                finish(chunk - 1);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                own[i / 2][i % 2] = sum[i / 2][i % 2];
            }
            // Chunk - 1's outputs and z rows (chunk + 2's place) are read.
            if (chunk + 2 < chunks) {
                bar_arrive<TN>(8 + (int) (chunk & 1));
            }
            if (chunk + HALF_BUFS < chunks) {
                bar_arrive<TF>(FREE + (int) (chunk % HALF_BUFS));
            }
        }
        finish(chunks - 1);
        return;
    }
    // ---- the compute warps ----
    const int c8 = col0 + warp * N;  // the warp's columns
    acc       state[D / 16];
#pragma unroll
    for (int kb = 0; kb < D / 16; ++kb) {
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[kb].x[i] = a.state[soff + (c8 + acc::get_j(i)) * D + 16 * kb + acc::get_i(i)];
        }
    }
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
        const int     b     = (int) (chunk % HALF_BUFS);
        const int64_t t0    = chunk * C;
        const int     valid = (int) min((int64_t) C, a.n_tokens - t0);
        bar_sync<T>(FULL + b);
        const pipe_qk &   qk  = s.qk[b];
        const pipe_half_head & hd = s.hd[b];
        float * const     out = s.out[chunk % 3];
        // delta = beta * (v - decay * K S), base output = decay * Q S, for the warp's columns. All of
        // a chunk's small matrices stay in the warp's registers (state_b: the halves store() and
        // load() would give).
        // (acc's elements i and i + 1 are of one token, i = 0, 2.)
        float decay_of[2], left[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            decay_of[p] = expf(hd.prefix[acc::get_i(2 * p)]);
        }
        acc    base_output;
        b_tile dh, dl;
        {
            acc qs, ks;
#pragma unroll
            for (int kb = 0; kb < D / 16; ++kb) {
                const auto qh = load<a_tile, false>(qk.q, 0, 16 * kb, false);
                const auto ql = load<a_tile, false>(qk.q, 0, 16 * kb, true);
                const auto kh_ = load<a_tile, false>(qk.k, 0, 16 * kb, false);
                const auto kl = load<a_tile, false>(qk.k, 0, 16 * kb, true);
                b_tile     bh, bl;
                state_b(state[kb], bh, bl);
                // The two chains in turn, so neither waits out its own latency.
                mma::mma(qs, ql, bh);
                mma::mma(ks, kl, bh);
                mma::mma(qs, qh, bl);
                mma::mma(ks, kh_, bl);
                mma::mma(qs, qh, bh);
                mma::mma(ks, kh_, bh);
            }
            acc delta;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   t = acc::get_i(i), v = c8 + acc::get_j(i);
                const float vv = t < valid ? hd.vc[t * HALF_COLS + v - col0] : 0.f;
                delta.x[i]       = hd.beta[t] * (vv - decay_of[i / 2] * ks.x[i]);
                base_output.x[i] = decay_of[i / 2] * qs.x[i];
            }
            state_b(delta, dh, dl);
        }
        // solved = inverse * delta
        acc    solved;
        b_tile sh, sl;
        {
            const auto ih = load<a_tile, false>(hd.inverse, 0, 0, false);
            const auto il = load<a_tile, false>(hd.inverse, 0, 0, true);
            mma::mma(solved, il, dh);
            mma::mma(solved, ih, dl);
            mma::mma(solved, ih, dh);
            state_b(solved, sh, sl);
        }
        // Chunk - 3's outputs (this chunk's place) are read.
        if (chunk >= 2) {
            bar_sync<TN>(8 + (int) (chunk & 1));
        }
        // out = base output + P * solved, the warp's columns.
        {
            const auto ph = load<a_tile, false>(hd.p, 0, 0, false);
            const auto pl = load<a_tile, false>(hd.p, 0, 0, true);
            acc        x;
            mma::mma(x, pl, sh);
            mma::mma(x, ph, sl);
            mma::mma(x, ph, sh);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = acc::get_i(i), v = c8 + acc::get_j(i);
                // Never merged into a multiply-add with base_output's product (gdn_split's).
                out[t * HALF_COLS + v - col0] = __fadd_rn(base_output.x[i], x.x[i]);
            }
        }
        // delta = solved * decay to chunk end, the warp's columns (gdn_single's values).
        const float end = hd.prefix[valid - 1];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            left[p] = expf(end - hd.prefix[acc::get_i(2 * p)]);
        }
        {
            acc delta;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const float hi = __bfloat162float(__float2bfloat16(solved.x[i]));
                const float lo = __bfloat162float(__float2bfloat16(solved.x[i] - hi));
                delta.x[i]     = (hi + lo) * left[i / 2];
            }
            state_b(delta, dh, dl);
        }
        // S = decay(chunk) * S + K^T * delta
        {
            const float decay = expf(end);
#pragma unroll
            for (int kb = 0; kb < D / 16; ++kb) {
                const auto kh_ = load<a_tile, true>(qk.k, 16 * kb, 0, false);
                const auto kl  = load<a_tile, true>(qk.k, 16 * kb, 0, true);
                acc &      x   = state[kb];
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    x.x[i] *= decay;
                }
                mma::mma(x, kl, dh);
                mma::mma(x, kh_, dl);
                mma::mma(x, kh_, dh);
            }
        }
        // The chunk's outputs are there: the norm warps' part.
        bar_arrive<TN>(6 + (int) (chunk & 1));
        // The buffer is read.
        if (chunk + HALF_BUFS < chunks) {
            bar_arrive<TF>(FREE + b);
        }
    }
#pragma unroll
    for (int kb = 0; kb < D / 16; ++kb) {
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (c8 + acc::get_j(i)) * D + 16 * kb + acc::get_i(i)] = state[kb].x[i];
        }
    }
}
#endif  // LEGION_GDN_MMA_AVAILABLE

// SPLIT: consumer CTAs a value head (2: pipe_half's, the first H the heads' columns 0-63).
template <int SPLIT>
static __global__ __launch_bounds__(SPLIT == 2 ? HALF_THREADS : PIPE_THREADS, 1) void gdn_pipe(legion_gdn_mma_args a) {
#ifdef LEGION_GDN_MMA_AVAILABLE
    constexpr int C = 16;
    constexpr int N = 8;
    constexpr int W = 16;  // compute warps
    static_assert(W == C && D == N * W, "a compute warp a token and an 8-column block");
    extern __shared__ __align__(128) unsigned char bytes[];
    const int     lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int     H = (int) a.H, H_k = (int) a.H_k, R = H / H_k;
    const int64_t chunks = (a.n_tokens + C - 1) / C;
    const size_t  slot   = (size_t) H_k * sizeof(pipe_qk) + (size_t) H * sizeof(pipe_head);
    unsigned char * const ring  = reinterpret_cast<unsigned char *>(a.pipe);
    uint32_t * const      ready = reinterpret_cast<uint32_t *>(ring + PIPE_RING * slot);  // [PIPE_RING][H_k]
    uint32_t * const      done  = ready + PIPE_RING * H_k;                                // [SPLIT * H]
    auto ring_qk = [&](int64_t c, int kh) {
        return reinterpret_cast<pipe_qk *>(ring + (c % PIPE_RING) * slot + kh * sizeof(pipe_qk));
    };
    auto ring_hd = [&](int64_t c, int h) {
        return reinterpret_cast<pipe_head *>(ring + (c % PIPE_RING) * slot + H_k * sizeof(pipe_qk) +
                                             h * sizeof(pipe_head));
    };
    auto commit = [] { asm volatile("cp.async.commit_group;" ::: "memory"); };
    if ((int) blockIdx.x >= SPLIT * H) {
        // ---- producer ----
        if (warp > W) {
            return;
        }
        auto &        s     = *reinterpret_cast<pipe_prod_shared *>(bytes);
        auto          sync  = [] { asm volatile("bar.sync 1, %0;" ::"n"(32 * W) : "memory"); };
        const int     NP    = (int) gridDim.x - SPLIT * H;
        const int64_t items = chunks * H_k;
        const int64_t first = (int) blockIdx.x - SPLIT * H;  // the CTA's items: first + j * NP
        // Named barriers: 1 the compute warps', 2 + (j & 1) the CTA's item j may fill its slot,
        // 4 + (j & 1) item j is in its slot. The 17th warp publishes: it waits for item j + 1's
        // slot to be free (the key head's value heads copied chunk c - PIPE_RING) while the
        // compute warps make item j, then posts item j's flag while they go on to item j + 1.
        if (warp == W) {
            auto gate = [&](int64_t j) {
                const int64_t item = first + j * NP;
                if (item >= items) {
                    return;
                }
                const int64_t c  = item / H_k;
                const int     kh = (int) (item % H_k);
                if (c >= PIPE_RING && lane < SPLIT * R) {
                    pipe_wait(done + kh + lane * H_k, (uint32_t) (c - PIPE_RING + 1));
                }
                __syncwarp();
                if (j & 1) {
                    asm volatile("bar.arrive 3, %0;" ::"n"(PIPE_THREADS) : "memory");
                } else {
                    asm volatile("bar.arrive 2, %0;" ::"n"(PIPE_THREADS) : "memory");
                }
            };
            gate(0);
            for (int64_t j = 0; first + j * NP < items; ++j) {
                gate(j + 1);
                if (j & 1) {
                    asm volatile("bar.sync 5, %0;" ::"n"(PIPE_THREADS) : "memory");
                } else {
                    asm volatile("bar.sync 4, %0;" ::"n"(PIPE_THREADS) : "memory");
                }
                if (lane == 0) {
                    const int64_t item = first + j * NP, c = item / H_k;
                    __threadfence();
                    st_release(ready + (c % PIPE_RING) * H_k + item % H_k, (uint32_t) (c + 1));
                }
            }
            return;
        }
        // The key head whose taps are in s.w (-1: none yet).
        int w_kh = -1;
        // The item's raw rows: inputs t0 - 3 .. t0 + 15 of [conv_state | rows] of the key head's q
        // and k and its value heads' v (zeros past the end; the state's by plain loads, which the
        // barrier after the copies' wait orders), the value heads' g and beta, and (a new key
        // head) the taps.
        auto issue = [&](int64_t item) {
            const int64_t c = item / H_k, t0 = c * C;
            const int     kh   = (int) (item % H_k);
            const int64_t qoff = kh * a.sq1;
            if (kh != w_kh) {
                for (int i = tid; i < (2 + R) * (D * CONV_TAPS / 4); i += 32 * W) {
                    const int     m = i / (D * CONV_TAPS / 4), e = 4 * (i % (D * CONV_TAPS / 4));
                    const int64_t ch =
                        m == 0 ? qoff : (m == 1 ? a.conv_kc + qoff : a.conv_vc + (int64_t) (kh + (m - 2) * H_k) * a.sv1);
                    cp_async16(s.w[m] + e, a.conv_w + CONV_TAPS * ch + e, true);
                }
                w_kh = kh;
            }
            for (int i = tid; i < (2 + R) * CONV_ROWS * (D / 4); i += 32 * W) {
                const int     m = i / (CONV_ROWS * (D / 4)), r = (i / (D / 4)) % CONV_ROWS, d = 4 * (i % (D / 4));
                float *       dst  = (m == 0 ? s.q_in : (m == 1 ? s.k_in : s.v_in[m - 2])) + r * D + d;
                const int64_t voff = (int64_t) (kh + (m - 2) * H_k) * a.sv1;
                const int64_t tok  = t0 + r - (CONV_TAPS - 1);
                if (tok >= 0) {
                    const bool    ok  = tok < a.n_tokens;
                    const int64_t tt  = ok ? tok : 0;
                    const float * src = m == 0 ? a.q + qoff + tt * a.sq2 :
                                                 (m == 1 ? a.k + qoff + tt * a.sq2 : a.v + voff + tt * a.sv2);
                    cp_async16(dst, src + d, ok);
                } else {
                    const int64_t c0 = (m == 0 ? qoff : (m == 1 ? a.conv_kc + qoff : a.conv_vc + voff)) + d;
                    const int     j  = (int) (t0 + r);
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        dst[e] = a.conv_state[j + (CONV_TAPS - 1) * (c0 + e)];
                    }
                }
            }
            for (int i = tid; i < 2 * R * C; i += 32 * W) {
                const int     r = (i / C) % R, t = i % C;
                const bool    is_beta = i >= R * C;
                const bool    ok      = t0 + t < a.n_tokens;
                const int64_t tt      = ok ? t0 + t : 0;
                const int64_t goff    = (int64_t) (kh + r * H_k) * a.sb1;
                cp_async4(is_beta ? s.beta_in[r] + t : s.g_in[r] + t, (is_beta ? a.beta : a.g) + goff + tt * a.sb2, ok);
            }
            commit();
        };
        if (first < items) {
            issue(first);
        }
        for (int64_t j = 0, item = first; item < items; ++j, item += NP) {
            const int64_t c = item / H_k, t0 = c * C;
            const int     kh    = (int) (item % H_k);
            const int     valid = (int) min((int64_t) C, a.n_tokens - t0);
            // The slot is free (the publisher's wait).
            if (j & 1) {
                asm volatile("bar.sync 3, %0;" ::"n"(PIPE_THREADS) : "memory");
            } else {
                asm volatile("bar.sync 2, %0;" ::"n"(PIPE_THREADS) : "memory");
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            sync();
            {
                // Warp t: token t's conv outputs from rows t .. t + 3 (gdn_ahead's CONV step).
                const int t = warp;
                float     y[2][4];
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    const float * in = m == 0 ? s.q_in : s.k_in;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int c = 32 * j + lane;
                        float     win[conv_math::MAX_D], w[conv_math::MAX_D];
#pragma unroll
                        for (int k = 0; k < conv_math::MAX_D; k++) {
                            win[k] = k < CONV_TAPS ? in[(t + k) * D + c] : 0.0f;
                            w[k]   = k < CONV_TAPS ? s.w[m][CONV_TAPS * c + k] : 0.0f;
                        }
                        y[m][j] = conv_math::silu_dot(win, w, CONV_TAPS);
                    }
                }
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    float sum[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float tmp = conv_math::square(y[m][j]);
#pragma unroll
                        for (int offset = 16; offset > 0; offset >>= 1) {
                            tmp += __shfl_xor_sync(0xffffffff, tmp, offset, 32);
                        }
                        sum[j] = tmp;
                    }
                    const float tot = (sum[0] + sum[2]) + (sum[1] + sum[3]);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int   c = 32 * j + lane;
                        const float x =
                            t < valid ? conv_math::normed(y[m][j], tot, a.head_v, a.conv_eps, a.conv_scale) : 0.0f;
                        if (m == 0) {
                            s.q.store(t, c, x * a.scale);
                        } else {
                            s.k.store(t, c, x);
                        }
                    }
                }
                // The value heads' conv'd v values, straight to their slots.
                for (int r = 0; r < R; r++) {
                    float * vc = ring_hd(c, kh + r * H_k)->vc + t * D;
#pragma unroll
                    for (int jj = 0; jj < 4; jj++) {
                        const int col = 32 * jj + lane;
                        float     win[conv_math::MAX_D], w[conv_math::MAX_D];
#pragma unroll
                        for (int k = 0; k < conv_math::MAX_D; k++) {
                            win[k] = k < CONV_TAPS ? s.v_in[r][(t + k) * D + col] : 0.0f;
                            w[k]   = k < CONV_TAPS ? s.w[2 + r][CONV_TAPS * col + k] : 0.0f;
                        }
                        vc[col] = conv_math::silu_dot(win, w, CONV_TAPS);
                    }
                }
            }
            if (warp < R) {
                // The value head's gate prefix and beta (gdn_ahead's scan).
                const int r     = warp;
                float     carry = 0.f;
                for (int base = 0; base < C; base += 32) {
                    const int   t    = base + lane;
                    float       g    = t < valid ? s.g_in[r][t] : 0.f;
                    const float beta = t < valid ? s.beta_in[r][t] : 0.f;
#pragma unroll
                    for (int offset = 1; offset < 32; offset *= 2) {
                        const float previous = __shfl_up_sync(0xffffffff, g, offset, 32);
                        if (lane >= offset) {
                            g += previous;
                        }
                    }
                    g += carry;
                    if (t < C) {
                        s.prefix[r][t] = g;
                        s.beta[r][t]   = beta;
                    }
                    carry = __shfl_sync(0xffffffff, g, 31, 32);
                }
            }
            sync();
            // The raw rows are read: the next item's land while this one finishes.
            if (item + NP < items) {
                issue(item + NP);
            }
            // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay): warp 4 r + i takes
            // value head r's tile i (gdn_ahead's tiles 0-3).
            if (warp < 4 * R) {
                const int  r = warp / 4, ti = warp % 4;
                const bool gram = ti < 2;
                const int  c    = (ti % 2) * N;
                acc        x;
                if (gram) {
                    product<D>(x, s.k, s.k, 0, c);
                } else {
                    product<D>(x, s.q, s.k, 0, c);
                }
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   rr = acc::get_i(i), cc = c + acc::get_j(i);
                    const float v  = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[r][rr] - s.prefix[r][cc]) : 0.f;
                    if (gram) {
                        if (cc < rr) {
                            s.lower[r][rr * C + cc] = v * s.beta[r][rr];
                        }
                    } else {
                        s.p[r].store(rr, cc, v);
                    }
                }
            }
            sync();
            // inverse = (I + A)^-1 by forward substitution: warp w row w of every value head, the
            // heads' substitutions interleaved (independent chains).
            {
                const int row = warp, col = lane;
                float     x[PIPE_R];
#pragma unroll
                for (int r = 0; r < PIPE_R; r++) {
                    if (r < R) {
                        x[r] = col == row ? 1.f : (col < row ? -s.lower[r][row * C + col] : 0.f);
                    }
                }
                for (int pivot = row - 1; pivot > 0; --pivot) {
#pragma unroll
                    for (int r = 0; r < PIPE_R; r++) {
                        if (r < R) {
                            const float xp = __shfl_sync(0xffffffff, x[r], pivot, 32);
                            if (lane < pivot) {
                                x[r] -= xp * s.lower[r][pivot * C + lane];
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < PIPE_R; r++) {
                    if (r < R && lane < C) {
                        s.inverse[r].store(row, lane, x[r]);
                    }
                }
            }
            sync();
            // Into the slot: q and k, then each value head's P, inverse, prefix and beta.
            {
                const uint4 * src = reinterpret_cast<const uint4 *>(&s.q);
                uint4 *       dst = reinterpret_cast<uint4 *>(ring_qk(c, kh));
                for (int i = tid; i < (int) (sizeof(pipe_qk) / 16); i += 32 * W) {
                    dst[i] = src[i];
                }
                constexpr int PU = sizeof(matrix<16, 16>) / 16, SU = 16 * 4 / 16;  // 64, 4
                for (int i = tid; i < R * (2 * PU + 2 * SU); i += 32 * W) {
                    const int     r = i / (2 * PU + 2 * SU), j = i % (2 * PU + 2 * SU);
                    const uint4 * from =
                        j < PU          ? reinterpret_cast<const uint4 *>(&s.p[r]) + j :
                        j < 2 * PU      ? reinterpret_cast<const uint4 *>(&s.inverse[r]) + (j - PU) :
                        j < 2 * PU + SU ? reinterpret_cast<const uint4 *>(s.prefix[r]) + (j - 2 * PU) :
                                          reinterpret_cast<const uint4 *>(s.beta[r]) + (j - 2 * PU - SU);
                    reinterpret_cast<uint4 *>(ring_hd(c, kh + r * H_k))[j] = *from;
                }
            }
            // The item is in its slot (every warp's stores, the v values too): the publisher posts
            // its flag. The next item's top barrier orders this copy's reads before its writes.
            if (j & 1) {
                asm volatile("bar.arrive 5, %0;" ::"n"(PIPE_THREADS) : "memory");
            } else {
                asm volatile("bar.arrive 4, %0;" ::"n"(PIPE_THREADS) : "memory");
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        return;
    }
    if constexpr (SPLIT == 2) {
        pipe_half(a, *reinterpret_cast<pipe_half_shared *>(bytes), chunks, ready, done,
                  reinterpret_cast<uint64_t *>(done + 2 * H), ring_qk, ring_hd);
        return;
    }
    // ---- consumer: value head h ----
    if (warp > W) {
        return;
    }
    auto &        s    = *reinterpret_cast<pipe_cons_shared *>(bytes);
    const int     h    = (int) blockIdx.x, kh = h % H_k;
    const int64_t soff = (int64_t) h * D * D;
    const int64_t qoff = kh * a.sq1;
    const int64_t voff = h * a.sv1;
    {
        // The next step's conv state: the last 3 inputs (q and k from the first H_k heads).
        const int64_t ch[3]   = { qoff, a.conv_kc + qoff, a.conv_vc + voff };
        const float * rows[3] = { a.q + qoff, a.k + qoff, a.v + voff };
        for (int i = tid; i < 3 * (CONV_TAPS - 1) * D; i += PIPE_THREADS) {
            const int m = i / ((CONV_TAPS - 1) * D), j = (i / D) % (CONV_TAPS - 1), c = i % D;
            if (m == 2 || h < a.H_k) {
                const int64_t tok = a.n_tokens - (CONV_TAPS - 1) + j;
                a.conv_hist[j + (CONV_TAPS - 1) * (ch[m] + c)] = rows[m][tok * (m == 2 ? a.sv2 : a.sq2) + c];
            }
        }
    }
    // Named barriers: 1 the compute warps', 2 + b buffer b full, 4 + b buffer b free.
    if (warp == W) {
        // ---- the loader warp ----
        for (int64_t c = 0; c < chunks; ++c) {
            const int     b  = (int) (c & 1);
            const int64_t t0 = c * C;
            if (c >= 2) {
                // The compute warps are done with chunk c - 2's buffer.
                if (b == 0) {
                    asm volatile("bar.sync 4, %0;" ::"n"(PIPE_THREADS) : "memory");
                } else {
                    asm volatile("bar.sync 5, %0;" ::"n"(PIPE_THREADS) : "memory");
                }
            }
            pipe_wait(ready + (c % PIPE_RING) * H_k + kh, (uint32_t) (c + 1));
            {
                const float * src = reinterpret_cast<const float *>(ring_qk(c, kh));
                float *       dst = reinterpret_cast<float *>(&s.qk[b]);
                for (int i = lane; i < (int) (sizeof(pipe_qk) / 16); i += 32) {
                    cp_async16(dst + 4 * i, src + 4 * i, true);
                }
            }
            {
                const float * src = reinterpret_cast<const float *>(ring_hd(c, h));
                float *       dst = reinterpret_cast<float *>(&s.hd[b]);
                for (int i = lane; i < (int) (sizeof(pipe_head) / 16); i += 32) {
                    cp_async16(dst + 4 * i, src + 4 * i, true);
                }
            }
            for (int i = lane; i < C * (D / 4); i += 32) {
                const int     t = i / (D / 4), d = 4 * (i % (D / 4));
                const bool    ok = t0 + t < a.n_tokens;
                const int64_t tt = ok ? t0 + t : 0;
                cp_async16(s.z_in[b] + t * D + d, a.z + tt * a.z_ld + h * D + d, ok);
            }
            commit();
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
            if (lane == 0) {
                st_release(done + h, (uint32_t) (c + 1));
            }
            if (b == 0) {
                asm volatile("bar.arrive 2, %0;" ::"n"(PIPE_THREADS) : "memory");
            } else {
                asm volatile("bar.arrive 3, %0;" ::"n"(PIPE_THREADS) : "memory");
            }
        }
        return;
    }
    // ---- the compute warps ----
    const int c8 = warp * N;
    acc       state[D / 16];
#pragma unroll
    for (int kb = 0; kb < D / 16; ++kb) {
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[kb].x[i] = a.state[soff + (c8 + acc::get_j(i)) * D + 16 * kb + acc::get_i(i)];
        }
    }
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
        const int     b     = (int) (chunk & 1);
        const int64_t t0    = chunk * C;
        const int     valid = (int) min((int64_t) C, a.n_tokens - t0);
        if (b == 0) {
            asm volatile("bar.sync 2, %0;" ::"n"(PIPE_THREADS) : "memory");
        } else {
            asm volatile("bar.sync 3, %0;" ::"n"(PIPE_THREADS) : "memory");
        }
        const pipe_qk & qk   = s.qk[b];
        pipe_head &     hd   = s.hd[b];
        float *         vbuf = hd.vc;
        // delta = beta * (v - decay * K S), base output = decay * Q S, for the warp's columns.
        acc base_output;
        {
            acc qs, ks;
#pragma unroll
            for (int kb = 0; kb < D / 16; ++kb) {
                const auto qh = load<a_tile, false>(qk.q, 0, 16 * kb, false);
                const auto ql = load<a_tile, false>(qk.q, 0, 16 * kb, true);
                const auto kh_ = load<a_tile, false>(qk.k, 0, 16 * kb, false);
                const auto kl = load<a_tile, false>(qk.k, 0, 16 * kb, true);
                b_tile     bh, bl;
                state_b(state[kb], bh, bl);
                mma::mma(qs, ql, bh);
                mma::mma(qs, qh, bl);
                mma::mma(qs, qh, bh);
                mma::mma(ks, kl, bh);
                mma::mma(ks, kh_, bl);
                mma::mma(ks, kh_, bh);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   t = acc::get_i(i), v = c8 + acc::get_j(i);
                const float decay = expf(hd.prefix[t]);
                const float vv    = t < valid ? vbuf[t * D + v] : 0.f;
                s.delta.store(t, v, hd.beta[t] * (vv - decay * ks.x[i]));
                base_output.x[i] = decay * qs.x[i];
            }
        }
        __syncwarp();
        // solved = inverse * delta
        {
            const auto ih = load<a_tile, false>(hd.inverse, 0, 0, false);
            const auto il = load<a_tile, false>(hd.inverse, 0, 0, true);
            const auto bh = load<b_tile, true>(s.delta, c8, 0, false);
            const auto bl = load<b_tile, true>(s.delta, c8, 0, true);
            acc        x;
            mma::mma(x, il, bh);
            mma::mma(x, ih, bl);
            mma::mma(x, ih, bh);
            store(s.solved, x, 0, c8);
        }
        __syncwarp();
        // out = base output + P * solved, into the v buffer (the warp's columns).
        {
            const auto ph = load<a_tile, false>(hd.p, 0, 0, false);
            const auto pl = load<a_tile, false>(hd.p, 0, 0, true);
            const auto bh = load<b_tile, true>(s.solved, c8, 0, false);
            const auto bl = load<b_tile, true>(s.solved, c8, 0, true);
            acc        x;
            mma::mma(x, pl, bh);
            mma::mma(x, ph, bl);
            mma::mma(x, ph, bh);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = acc::get_i(i), v = c8 + acc::get_j(i);
                // Never merged into a multiply-add with base_output's product (gdn_split's).
                vbuf[t * D + v] = __fadd_rn(base_output.x[i], x.x[i]);
            }
        }
        // delta = solved * decay to chunk end, the warp's columns (gdn_single's values).
        const float end = hd.prefix[valid - 1];
#pragma unroll
        for (int e = lane; e < C * N; e += 32) {
            const int   t = e / N, v = c8 + e % N, j = s.solved.index(t, v);
            const float x = __bfloat162float(s.solved.hi[j]) + __bfloat162float(s.solved.lo[j]);
            s.delta.store(t, v, x * expf(end - hd.prefix[t]));
        }
        __syncwarp();
        // S = decay(chunk) * S + K^T * delta
        {
            const float decay = expf(end);
            const auto  dh    = load<b_tile, true>(s.delta, c8, 0, false);
            const auto  dl    = load<b_tile, true>(s.delta, c8, 0, true);
#pragma unroll
            for (int kb = 0; kb < D / 16; ++kb) {
                const auto kh_ = load<a_tile, true>(qk.k, 16 * kb, 0, false);
                const auto kl  = load<a_tile, true>(qk.k, 16 * kb, 0, true);
                acc &      x   = state[kb];
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    x.x[i] *= decay;
                }
                mma::mma(x, kl, dh);
                mma::mma(x, kh_, dl);
                mma::mma(x, kh_, dh);
            }
        }
        // Every warp's outputs in the v buffer.
        asm volatile("bar.sync 1, %0;" ::"n"(32 * W) : "memory");
        {
            const int t = warp;
            if (t < valid) {
                const float * o = vbuf + t * D;
                const float * z = s.z_in[b] + t * D;
                float         x[4], sum[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    x[j] = o[32 * j + lane];
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float tmp = 0.0f;
                    tmp += x[j] * x[j];
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        tmp += __shfl_xor_sync(0xffffffff, tmp, offset, 32);
                    }
                    sum[j] = tmp;
                }
                const float   tot   = (sum[0] + sum[2]) + (sum[1] + sum[3]);
                const float   mean  = tot / a.head_v;
                const float   scale = rsqrtf(mean + a.eps);
                const int64_t row   = (t0 + t) * a.H * D + h * D;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float         zv = z[32 * j + lane];
                    const float         y  = scale * x[j] * a.norm_w[32 * j + lane];
                    const float         g  = a.silu ? zv / (1.0f + expf(-zv)) : 1.0f / (1.0f + expf(-zv));
                    const __nv_bfloat16 bv = __float2bfloat16(y * g);
                    if (a.f32_out == 2) {
                        // No norm: the delta rule's outputs, as the plain kernel's.
                        __stcs(a.dst + row + 32 * j + lane, x[j]);
                    } else if (a.f32_out) {
                        __stcs(a.dst + row + 32 * j + lane, y * g);
                    } else {
                        __stcs((__nv_bfloat16 *) a.gout + row + 32 * j + lane, bv);
                    }
                }
            }
        }
        // The buffer is read (q, k, the v buffer, z): the loader may refill it with chunk + 2.
        if (chunk + 2 < chunks) {
            if (b == 0) {
                asm volatile("bar.arrive 4, %0;" ::"n"(PIPE_THREADS) : "memory");
            } else {
                asm volatile("bar.arrive 5, %0;" ::"n"(PIPE_THREADS) : "memory");
            }
        }
    }
#pragma unroll
    for (int kb = 0; kb < D / 16; ++kb) {
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (c8 + acc::get_j(i)) * D + 16 * kb + acc::get_i(i)] = state[kb].x[i];
        }
    }
#else
    (void) a;
    __trap();  // gdn_mma.rs launches it on compute capability 8.0+ only
#endif  // LEGION_GDN_MMA_AVAILABLE
}

}  // namespace

// The kernels as the CUDA runtime knows them (their host stubs), for Rust's cudaLaunchKernel, in
// the order of gdn_mma.rs's `Schedule`: value slices of 32 at one and two blocks an SM, whole
// heads, whole heads staged, then the split kernels (two CTAs a head, 16 warps a head, 8 warps
// a head, 16 warps a head with two input buffers), and last the latter with the gated output
// norm (GN, #1176 round 44), and that writing the FP8 codes (CODES, #1183), then gdn_ahead's
// two forms of those (#1183), then gdn_ahead's rows form with the conv folded in (#1392
// part 4), and last that form split into producers and consumers (gdn_pipe, #1392). They sit in
// an anonymous namespace: with relocatable device code the device link left extern "C" kernels
// out of the linked image.
extern "C" const void * const legion_gdn_mma_kernels[15] = {
    reinterpret_cast<const void *>(&gdn_single<16, 32, 1>),
    reinterpret_cast<const void *>(&gdn_single<16, 32, 2>),
    reinterpret_cast<const void *>(&gdn_single<16, 128>),
    reinterpret_cast<const void *>(&gdn_staged<16>),
    reinterpret_cast<const void *>(&gdn_split<64, 8, 1, 2, 1>),
    reinterpret_cast<const void *>(&gdn_split<128, 16, 1, 1, 1>),
    reinterpret_cast<const void *>(&gdn_split<128, 8, 2, 1, 1>),
    reinterpret_cast<const void *>(&gdn_split<128, 16, 1, 1, 2>),
    reinterpret_cast<const void *>(&gdn_split<128, 16, 1, 1, 2, true>),
    reinterpret_cast<const void *>(&gdn_split<128, 16, 1, 1, 2, true, true>),
    reinterpret_cast<const void *>(&gdn_ahead<false>),
    reinterpret_cast<const void *>(&gdn_ahead<true>),
    reinterpret_cast<const void *>(&gdn_ahead<false, true>),
    reinterpret_cast<const void *>(&gdn_pipe<1>),
    reinterpret_cast<const void *>(&gdn_pipe<2>),
};
