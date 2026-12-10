// Small BF16 matmuls of 1-8 tokens that share one input, in one launch (#689; semantics and the
// CPU reference in src/model/core/mvf_bf16.rs): a gated DeltaNet layer's alpha and beta gate
// projections (48 rows each in Qwen3.8-27B and Flash-Next), which ggml-cuda runs as two
// mul_mat_vec_f launches of one CTA per row. Each row is computed as ggml-cuda's
// mul_mat_vec_f<nv_bfloat16, float, ncols_dst> computes it (mmvf.cu, MIT: one CTA per row,
// ggml's block size for the row length, bf16 pairs widened to float, one FMA per value, the
// warp sums and then the CTA's warp sums with ggml's own warp_reduce_sum), so every output has
// its bits. What differs: one launch for all the weights' rows, and each thread loads all its
// weight words before its first FMA (ggml's loop waits for each load in turn: on a GB10 a
// 48-row launch at 8 tokens takes ~12 us for ~0.5 MB), and by default a CTA computes four rows
// from one read of the activations (mvf_bf16_rows_kernel). A plain launch: the kernel ahead of it
// (the z projection's NVFP4 matvec) lets its dependents start early, and resident CTAs waiting
// for it would take its SMs' slots.
//
// The last weights may be F32 (#1375: a hyper-connection mixer's F32 inject [k, 4] beside its
// BF16 down [k, 256], one launch at one token instead of two): their rows are computed as
// mul_mat_vec_f<float, float, ncols_dst> computes them, float2 pairs and the same FMAs and sums
// (ggml's F32 loop is its BF16 loop without the widening). A CTA's rows are all of one type.

#include "device_cache.cuh"

#include <cstdint>

extern "C" {

constexpr int LEGION_MVF_MAX_W = 4;

struct legion_mvf_bf16 {
    const void * w[LEGION_MVF_MAX_W];  // [k, rows[i]]: row r at w[i] + r * w_ld[i] values
    int64_t w_ld[LEGION_MVF_MAX_W];    // in values of the weight's type
    int32_t rows[LEGION_MVF_MAX_W];
    int32_t n_w;
    int32_t f32_from;  // weights f32_from.. are F32 (n_w: none), the ones before BF16
    const float * x;   // [k, n_tok]: token t at x + t * x_ld
    int64_t x_ld;
    float * dst;       // [sum rows, n_tok]: the weights' rows in order, token t at dst + t * dst_ld
    int64_t dst_ld;
    int32_t k, n_tok;
    int32_t rows_per_cta;  // 2 or 4: mvf_bf16_rows_kernel; else one row a CTA (the same bits)
};

int legion_mvf_bf16_launch(const legion_mvf_bf16 * p, void * stream);

// Whether the current device runs the op (compute capability 9.0+).
int legion_mvf_bf16_supported(void);

}  // extern "C"

namespace {

constexpr int MVF_MAX_TOK = 8;

// ggml's nv_bfloat162 pair as two floats (element 0 in the low half).
__device__ __forceinline__ float2 mvf_widen(const uint32_t v) {
    return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}

// A weight type's pair of values: the word loaded per pair, its widening to two floats, and how
// many pairs per thread are loaded before the first FMA (PRE: BF16 rows of up to 2 * 16 * 256 =
// 8192 values at once, longer ones in a loop after them; F32 the same registers, half the pairs).
template <bool F32> struct mvf_type;

template <> struct mvf_type<false> {
    using word = uint32_t;
    static constexpr int PRE = 16;
    static constexpr int64_t SIZE = 2;
    __device__ static __forceinline__ word load(const void * row, const int col2) {
        return __ldg((const uint32_t *) row + col2);
    }
    __device__ static __forceinline__ word zero() { return 0u; }
    __device__ static __forceinline__ float2 widen(const word v) { return mvf_widen(v); }
};

template <> struct mvf_type<true> {
    using word = float2;
    static constexpr int PRE = 8;
    static constexpr int64_t SIZE = 4;
    __device__ static __forceinline__ word load(const void * row, const int col2) {
        return __ldg((const float2 *) row + col2);
    }
    __device__ static __forceinline__ word zero() { return make_float2(0.0f, 0.0f); }
    __device__ static __forceinline__ float2 widen(const word v) { return v; }
};

// Row `row` of all the weights' rows in order: its weight's row start.
__device__ __forceinline__ const void * mvf_row(const legion_mvf_bf16 & p, int row, const int64_t size) {
    int wi = 0;
    while (wi + 1 < p.n_w && row >= p.rows[wi]) {
        row -= p.rows[wi];
        wi++;
    }
    return (const char *) p.w[wi] + (int64_t) row * p.w_ld[wi] * size;
}

// One CTA per output row (all weights' rows in order); blockDim.x is ggml's block size for k.
template <int NT, bool F32>
__device__ __forceinline__ void mvf_row_body(const legion_mvf_bf16 & p) {
    using T = mvf_type<F32>;
    constexpr int PRE = T::PRE;
    const int tid = threadIdx.x;
    const int bs = blockDim.x;
    const int ncols2 = p.k / 2;
    const void * xb = mvf_row(p, blockIdx.x, T::SIZE);

    typename T::word pre[PRE];
#pragma unroll
    for (int i = 0; i < PRE; i++) {
        const int col2 = tid + i * bs;
        pre[i] = col2 < ncols2 ? T::load(xb, col2) : T::zero();
    }

    const float2 * y2 = (const float2 *) p.x;
    const int64_t y_ld2 = p.x_ld / 2;
    __shared__ float buf_iw[32];
    if (bs > 32) {
        if (tid < 32) {
            buf_iw[tid] = 0.0f;
        }
        __syncthreads();
    }

    // mul_mat_vec_f's loop over col2 = tid, tid + bs, ... and its sums (ggml_cuda_mad: one FMA
    // per value).
    float sumf[NT] = {0.0f};
#pragma unroll
    for (int i = 0; i < PRE; i++) {
        const int col2 = tid + i * bs;
        if (col2 < ncols2) {
            const float2 tmpx = T::widen(pre[i]);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const float2 tmpy = y2[j * y_ld2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            }
        }
    }
    for (int col2 = tid + PRE * bs; col2 < ncols2; col2 += bs) {
        const float2 tmpx = T::widen(T::load(xb, col2));
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const float2 tmpy = y2[j * y_ld2 + col2];
            ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
        }
    }

#pragma unroll
    for (int j = 0; j < NT; ++j) {
        sumf[j] = warp_reduce_sum<32>(sumf[j]);
        if (bs > 32) {
            buf_iw[tid / 32] = sumf[j];
            __syncthreads();
            if (tid < 32) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<32>(sumf[j]);
            }
            __syncthreads();
        }
    }
    if (tid < NT) {
        p.dst[(int64_t) tid * p.dst_ld + blockIdx.x] = sumf[tid];
    }
}

// The F32 weights' rows start at row `f32_row` (total rows: none).
template <int NT>
__global__ void __launch_bounds__(256) mvf_bf16_kernel(const legion_mvf_bf16 p, const int f32_row) {
    if ((int) blockIdx.x >= f32_row) {
        mvf_row_body<NT, true>(p);
    } else {
        mvf_row_body<NT, false>(p);
    }
}

// RPC (2 or 4) output rows per CTA (#689 round 7): each thread's activation loads feed the
// FMAs of all its rows (the activations are read from L2 once per CTA, so RPC times less
// often), and the CTA's warp sums of every (row, token) are added in one pass: all warps
// store theirs, one barrier, then warp q % warps adds pair q's with ggml's warp_reduce_sum over
// the same 32 values (the warp sums, zeros past the last warp). Each row's FMAs and sums are
// those of mvf_bf16_kernel (ggml's), so every output keeps its bits.
template <int NT, int RPC, bool F32>
__device__ __forceinline__ void mvf_rows_body(const legion_mvf_bf16 & p, const int total) {
    using T = mvf_type<F32>;
    constexpr int PRE = T::PRE;
    const int tid = threadIdx.x;
    const int bs = blockDim.x;
    const int ncols2 = p.k / 2;

    const void * xb[RPC];
    bool live[RPC];
#pragma unroll
    for (int r = 0; r < RPC; r++) {
        const int row = blockIdx.x * RPC + r;
        live[r] = row < total;
        xb[r] = mvf_row(p, live[r] ? row : 0, T::SIZE);
    }

    typename T::word pre[RPC][PRE];
#pragma unroll
    for (int i = 0; i < PRE; i++) {
        const int col2 = tid + i * bs;
#pragma unroll
        for (int r = 0; r < RPC; r++) {
            pre[r][i] = col2 < ncols2 && live[r] ? T::load(xb[r], col2) : T::zero();
        }
    }

    const float2 * y2 = (const float2 *) p.x;
    const int64_t y_ld2 = p.x_ld / 2;
    // The warp sums [row][token][warp], zeros past the last warp.
    __shared__ float buf[RPC * NT * 32];
    if (bs > 32) {
        for (int i = tid; i < RPC * NT * 32; i += bs) {
            buf[i] = 0.0f;
        }
        __syncthreads();
    }

    float sumf[RPC][NT];
#pragma unroll
    for (int r = 0; r < RPC; r++) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            sumf[r][j] = 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < PRE; i++) {
        const int col2 = tid + i * bs;
        if (col2 < ncols2) {
            float2 tmpx[RPC];
#pragma unroll
            for (int r = 0; r < RPC; r++) {
                tmpx[r] = T::widen(pre[r][i]);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const float2 tmpy = y2[j * y_ld2 + col2];
#pragma unroll
                for (int r = 0; r < RPC; r++) {
                    ggml_cuda_mad(sumf[r][j], tmpx[r].x, tmpy.x);
                    ggml_cuda_mad(sumf[r][j], tmpx[r].y, tmpy.y);
                }
            }
        }
    }
    for (int col2 = tid + PRE * bs; col2 < ncols2; col2 += bs) {
        float2 tmpx[RPC];
#pragma unroll
        for (int r = 0; r < RPC; r++) {
            tmpx[r] = T::widen(live[r] ? T::load(xb[r], col2) : T::zero());
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const float2 tmpy = y2[j * y_ld2 + col2];
#pragma unroll
            for (int r = 0; r < RPC; r++) {
                ggml_cuda_mad(sumf[r][j], tmpx[r].x, tmpy.x);
                ggml_cuda_mad(sumf[r][j], tmpx[r].y, tmpy.y);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPC; r++) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            sumf[r][j] = warp_reduce_sum<32>(sumf[r][j]);
        }
    }
    if (bs == 32) {
        if (tid == 0) {
#pragma unroll
            for (int r = 0; r < RPC; r++) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    if (live[r]) {
                        p.dst[(int64_t) j * p.dst_ld + blockIdx.x * RPC + r] = sumf[r][j];
                    }
                }
            }
        }
        return;
    }
    const int warp = tid / 32;
    const int lane = tid % 32;
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RPC; r++) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                buf[(r * NT + j) * 32 + warp] = sumf[r][j];
            }
        }
    }
    __syncthreads();
    const int nwarps = bs / 32;
    for (int q = warp; q < RPC * NT; q += nwarps) {
        const int r = q / NT;
        const int j = q % NT;
        const float v = warp_reduce_sum<32>(buf[q * 32 + lane]);
        if (lane == 0 && blockIdx.x * RPC + r < total) {
            p.dst[(int64_t) j * p.dst_ld + blockIdx.x * RPC + r] = v;
        }
    }
}

// The F32 weights' rows start at row `f32_row`, a multiple of RPC (total rows: none).
template <int NT, int RPC>
__global__ void __launch_bounds__(256) mvf_bf16_rows_kernel(const legion_mvf_bf16 p, const int total,
                                                            const int f32_row) {
    if ((int) blockIdx.x * RPC >= f32_row) {
        mvf_rows_body<NT, RPC, true>(p, total);
    } else {
        mvf_rows_body<NT, RPC, false>(p, total);
    }
}

template <int NT>
void mvf_go(const legion_mvf_bf16 * p, int total, int f32_row, int bs, cudaStream_t s) {
    // A CTA's rows are of one type: RPC rows a CTA only where the F32 rows start at a multiple.
    int rpc = p->rows_per_cta;
    if ((rpc == 2 || rpc == 4) && f32_row < total && f32_row % rpc != 0) {
        rpc = 1;
    }
    switch (rpc) {
        case 2: mvf_bf16_rows_kernel<NT, 2><<<(total + 1) / 2, bs, 0, s>>>(*p, total, f32_row); break;
        case 4: mvf_bf16_rows_kernel<NT, 4><<<(total + 3) / 4, bs, 0, s>>>(*p, total, f32_row); break;
        default: mvf_bf16_kernel<NT><<<total, bs, 0, s>>>(*p, f32_row); break;
    }
}

}  // namespace

int legion_mvf_bf16_supported(void) {
    return legion_device::compute_capability() >= 90 ? 1 : 0;
}

int legion_mvf_bf16_launch(const legion_mvf_bf16 * p, void * stream) {
    if (p->n_w < 1 || p->n_w > LEGION_MVF_MAX_W || p->f32_from < 0 || p->f32_from > p->n_w || p->n_tok < 1 ||
        p->n_tok > MVF_MAX_TOK || p->k < 2 || p->k % 2 != 0 || p->x_ld % 2 != 0 || p->dst_ld < 1) {
        return -1;
    }
    int64_t total = 0;
    int64_t f32_row = 0;
    for (int i = 0; i < p->n_w; i++) {
        const bool f32 = i >= p->f32_from;
        // A pair's word: 4 bytes (BF16) or 8 (F32), at an aligned address.
        const uintptr_t align = f32 ? 8 : 4;
        if (p->rows[i] < 1 || p->w_ld[i] % 2 != 0 || ((uintptr_t) p->w[i]) % align != 0) {
            return -1;
        }
        if (i == p->f32_from) {
            f32_row = total;
        }
        total += p->rows[i];
    }
    if (p->f32_from == p->n_w) {
        f32_row = total;
    }
    if (total > p->dst_ld || total > 0x7fffffff) {
        return -1;
    }
    // ggml_cuda_mul_mat_vec_f's block size (warp size 32, at most 256): the fewest iterations
    // per thread, the smallest block on ties.
    int64_t bs = 32;
    int64_t niter_best = (p->k + 2 * 32 - 1) / (2 * 32);
    for (int64_t b = 64; b <= 256; b += 32) {
        const int64_t niter = (p->k + 2 * b - 1) / (2 * b);
        if (niter < niter_best) {
            niter_best = niter;
            bs = b;
        }
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const int t = (int) total;
    const int f = (int) f32_row;
    switch (p->n_tok) {
        case 1: mvf_go<1>(p, t, f, (int) bs, s); break;
        case 2: mvf_go<2>(p, t, f, (int) bs, s); break;
        case 3: mvf_go<3>(p, t, f, (int) bs, s); break;
        case 4: mvf_go<4>(p, t, f, (int) bs, s); break;
        case 5: mvf_go<5>(p, t, f, (int) bs, s); break;
        case 6: mvf_go<6>(p, t, f, (int) bs, s); break;
        case 7: mvf_go<7>(p, t, f, (int) bs, s); break;
        default: mvf_go<8>(p, t, f, (int) bs, s); break;
    }
    return (int) cudaGetLastError();
}
