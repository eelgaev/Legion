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

#include "device_cache.cuh"
#include "launch_pdl.cuh"
#include "ggml-cuda/unary.cuh"

#include <cstdint>

extern "C" {

constexpr int LEGION_MVF_MAX_W = 4;

struct legion_mvf_bf16 {
    const uint16_t * w[LEGION_MVF_MAX_W];  // [k, rows[i]]: row r at w[i] + r * w_ld[i] (BF16 values)
    int64_t w_ld[LEGION_MVF_MAX_W];
    int32_t rows[LEGION_MVF_MAX_W];
    int32_t n_w;
    const float * x;  // [k, n_tok]: token t at x + t * x_ld
    int64_t x_ld;
    float * dst;      // [sum rows, n_tok]: the weights' rows in order, token t at dst + t * dst_ld
    int64_t dst_ld;
    int32_t k, n_tok;
    int32_t rows_per_cta;  // 2 or 4: mvf_bf16_rows_kernel; else one row a CTA (the same bits)
    // One token (#1242): 1 runs mvf_bf16_one_kernel (rows_per_cta 0 picks its rows a CTA, else
    // 1, 2, 4 or 8), 2 the same with w[0] the gate and w[1] the up projection of a SwiGLU (as
    // many rows each), writing up * silu(gate) per row: ggml's fused mul_mat_vec_f + GLU.
    int32_t one;
};

int legion_mvf_bf16_launch(const legion_mvf_bf16 * p, void * stream);

// Whether the current device runs the op (compute capability 9.0+).
int legion_mvf_bf16_supported(void);

}  // extern "C"

namespace {

// Weight words (bf16 pairs) per thread loaded before the first FMA: rows of up to
// 2 * PRE * 256 = 8192 values at once, longer ones in a loop after them.
constexpr int MVF_PRE = 16;
constexpr int MVF_MAX_TOK = 8;

// ggml's nv_bfloat162 pair as two floats (element 0 in the low half).
__device__ __forceinline__ float2 mvf_widen(const uint32_t v) {
    return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}

// One CTA per output row (all weights' rows in order); blockDim.x is ggml's block size for k.
template <int NT>
__global__ void __launch_bounds__(256) mvf_bf16_kernel(const legion_mvf_bf16 p) {
    int row = blockIdx.x;
    int wi = 0;
    while (wi + 1 < p.n_w && row >= p.rows[wi]) {
        row -= p.rows[wi];
        wi++;
    }
    const int tid = threadIdx.x;
    const int bs = blockDim.x;
    const int ncols2 = p.k / 2;
    const uint32_t * xb = (const uint32_t *) (p.w[wi] + (int64_t) row * p.w_ld[wi]);

    uint32_t pre[MVF_PRE];
#pragma unroll
    for (int i = 0; i < MVF_PRE; i++) {
        const int col2 = tid + i * bs;
        pre[i] = col2 < ncols2 ? __ldg(xb + col2) : 0u;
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
    for (int i = 0; i < MVF_PRE; i++) {
        const int col2 = tid + i * bs;
        if (col2 < ncols2) {
            const float2 tmpx = mvf_widen(pre[i]);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const float2 tmpy = y2[j * y_ld2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            }
        }
    }
    for (int col2 = tid + MVF_PRE * bs; col2 < ncols2; col2 += bs) {
        const float2 tmpx = mvf_widen(__ldg(xb + col2));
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

// RPC (2 or 4) output rows per CTA (#689 round 7): each thread's activation loads feed the
// FMAs of all its rows (the activations are read from L2 once per CTA, so RPC times less
// often), and the CTA's warp sums of every (row, token) are added in one pass: all warps
// store theirs, one barrier, then warp q % warps adds pair q's with ggml's warp_reduce_sum over
// the same 32 values (the warp sums, zeros past the last warp). Each row's FMAs and sums are
// those of mvf_bf16_kernel (ggml's), so every output keeps its bits.
template <int NT, int RPC>
__global__ void __launch_bounds__(256) mvf_bf16_rows_kernel(const legion_mvf_bf16 p, const int total) {
    const int tid = threadIdx.x;
    const int bs = blockDim.x;
    const int ncols2 = p.k / 2;

    const uint32_t * xb[RPC];
    bool live[RPC];
#pragma unroll
    for (int r = 0; r < RPC; r++) {
        int row = blockIdx.x * RPC + r;
        live[r] = row < total;
        int wi = 0;
        while (wi + 1 < p.n_w && row >= p.rows[wi]) {
            row -= p.rows[wi];
            wi++;
        }
        xb[r] = (const uint32_t *) (p.w[wi] + (int64_t) (live[r] ? row : 0) * p.w_ld[wi]);
    }

    uint32_t pre[RPC][MVF_PRE];
#pragma unroll
    for (int i = 0; i < MVF_PRE; i++) {
        const int col2 = tid + i * bs;
#pragma unroll
        for (int r = 0; r < RPC; r++) {
            pre[r][i] = col2 < ncols2 && live[r] ? __ldg(xb[r] + col2) : 0u;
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
    for (int i = 0; i < MVF_PRE; i++) {
        const int col2 = tid + i * bs;
        if (col2 < ncols2) {
            float2 tmpx[RPC];
#pragma unroll
            for (int r = 0; r < RPC; r++) {
                tmpx[r] = mvf_widen(pre[r][i]);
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
    for (int col2 = tid + MVF_PRE * bs; col2 < ncols2; col2 += bs) {
        float2 tmpx[RPC];
#pragma unroll
        for (int r = 0; r < RPC; r++) {
            tmpx[r] = mvf_widen(live[r] ? __ldg(xb[r] + col2) : 0u);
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

// One token (#1242): the small BF16 matvecs of a decode step (Qwen4-35B-A3B's hyper-connection
// mixers, 256 x 8192 and 8192 x 256, and shared expert, 2 x 512 x 2048 and 2048 x 512), which
// ggml's mul_mat_vec_f reads at 175-200 GB/s on a GB10 (one CTA a row: a CTA of the mixers' up
// projection reads 512 bytes, one load a thread; the down projection's threads wait for each
// of their 16 loads in turn). Each row is still computed as mul_mat_vec_f computes it (ggml's
// block size for the row length, thread t summing pairs t, t + bs, ... with one FMA per value,
// the warp sums, then the CTA's warp sums with zeros past the last warp, all with
// warp_reduce_sum), so every output has its bits. What differs: RPC rows a CTA, every weight
// word of a thread (PRE a row) loaded before its first FMA through the read-only path, and a
// programmatic dependent launch on compute capability 12.x (launch_pdl): the CTAs load their
// weights while the kernel ahead (which writes x) still runs, wait for it, then read x. Rows
// longer than 2 * PRE * bs values load the rest in a loop. GLU: rows r of w[0] (gate) and w[1]
// (up) in the same CTA, writing up * silu(gate) as ggml's fused mul_mat_vec_f does.
__device__ __forceinline__ void mvf_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mvf_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <int PRE, int RPC, bool GLU>
__global__ void __launch_bounds__(256) mvf_bf16_one_kernel(const legion_mvf_bf16 p, const int total) {
    constexpr int NR = GLU ? 2 * RPC : RPC;  // weight rows a CTA reads
    const int tid = threadIdx.x;
    const int bs = blockDim.x;
    const int ncols2 = p.k / 2;

    const uint32_t * xb[NR];
    bool live[NR];
#pragma unroll
    for (int r = 0; r < NR; r++) {
        int row = blockIdx.x * RPC + (GLU ? r % RPC : r);
        live[r] = row < total;
        int wi = 0;
        if constexpr (GLU) {
            wi = r / RPC;
        } else {
            while (wi + 1 < p.n_w && row >= p.rows[wi]) {
                row -= p.rows[wi];
                wi++;
            }
        }
        xb[r] = (const uint32_t *) (p.w[wi] + (int64_t) (live[r] ? row : 0) * p.w_ld[wi]);
    }

    uint32_t pre[NR][PRE];
#pragma unroll
    for (int i = 0; i < PRE; i++) {
        const int col2 = tid + i * bs;
#pragma unroll
        for (int r = 0; r < NR; r++) {
            pre[r][i] = col2 < ncols2 && live[r] ? __ldg(xb[r] + col2) : 0u;
        }
    }

    mvf_pdl_wait();

    const float2 * y2 = (const float2 *) p.x;
    __shared__ float buf[NR * 32];
    if (bs > 32) {
        for (int i = tid; i < NR * 32; i += bs) {
            buf[i] = 0.0f;
        }
    }

    float sumf[NR];
#pragma unroll
    for (int r = 0; r < NR; r++) {
        sumf[r] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < PRE; i++) {
        const int col2 = tid + i * bs;
        if (col2 < ncols2) {
            const float2 tmpy = y2[col2];
#pragma unroll
            for (int r = 0; r < NR; r++) {
                const float2 tmpx = mvf_widen(pre[r][i]);
                ggml_cuda_mad(sumf[r], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[r], tmpx.y, tmpy.y);
            }
        }
    }
    for (int col2 = tid + PRE * bs; col2 < ncols2; col2 += bs) {
        const float2 tmpy = y2[col2];
#pragma unroll
        for (int r = 0; r < NR; r++) {
            const float2 tmpx = mvf_widen(live[r] ? __ldg(xb[r] + col2) : 0u);
            ggml_cuda_mad(sumf[r], tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf[r], tmpx.y, tmpy.y);
        }
    }
    // As mul_mat_vec_f: its dependents may launch once its sums are done.
    mvf_pdl_trigger();

#pragma unroll
    for (int r = 0; r < NR; r++) {
        sumf[r] = warp_reduce_sum<32>(sumf[r]);
    }
    // Output row q's value from its weight rows' sums s (GLU: s[0] the gate's, s[1] the up's;
    // up * silu(gate)).
    auto out = [&](const int q, const float * s) {
        float v = s[GLU ? 1 : 0];
        if constexpr (GLU) {
            v *= ggml_cuda_op_silu_single(s[0]);
        }
        p.dst[blockIdx.x * RPC + q] = v;
    };
    if (bs == 32) {
        if (tid == 0) {
#pragma unroll
            for (int q = 0; q < RPC; q++) {
                if (live[q]) {
                    const float s[2] = {sumf[q], sumf[GLU ? q + RPC : q]};
                    out(q, s);
                }
            }
        }
        return;
    }
    const int warp = tid / 32;
    const int lane = tid % 32;
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < NR; r++) {
            buf[r * 32 + warp] = sumf[r];
        }
    }
    __syncthreads();
    const int nwarps = bs / 32;
    for (int q = warp; q < RPC; q += nwarps) {
        float s[2];
        s[0] = warp_reduce_sum<32>(buf[q * 32 + lane]);
        s[1] = GLU ? warp_reduce_sum<32>(buf[(q + RPC) * 32 + lane]) : s[0];
        if (lane == 0 && blockIdx.x * RPC + q < total) {
            out(q, s);
        }
    }
}

// Weight words a thread loads ahead per row: the fewest powers of two covering ggml's
// iterations, at most 16.
int mvf_one_pre(int64_t niter) {
    return niter <= 1 ? 1 : niter <= 2 ? 2 : niter <= 4 ? 4 : niter <= 8 ? 8 : 16;
}

// Rows a CTA when the caller leaves it to the launch (rows_per_cta 0): about 8 weight words in
// flight a thread (PRE * RPC), but no fewer than 128 CTAs while halving can keep that.
int mvf_one_rpc(int pre, int64_t total) {
    int rpc = pre >= 8 ? 1 : 8 / pre;
    while (rpc > 1 && (total + rpc - 1) / rpc < 128) {
        rpc /= 2;
    }
    return rpc;
}

template <int PRE, bool GLU>
void mvf_one_rpc_go(const legion_mvf_bf16 * p, int total, int bs, int rpc, cudaStream_t s) {
    switch (rpc) {
        case 1: launch_pdl(mvf_bf16_one_kernel<PRE, 1, GLU>, dim3(total), bs, 0, s, *p, total); break;
        case 2: launch_pdl(mvf_bf16_one_kernel<PRE, 2, GLU>, dim3((total + 1) / 2), bs, 0, s, *p, total); break;
        case 4: launch_pdl(mvf_bf16_one_kernel<PRE, 4, GLU>, dim3((total + 3) / 4), bs, 0, s, *p, total); break;
        default: launch_pdl(mvf_bf16_one_kernel<PRE, 8, GLU>, dim3((total + 7) / 8), bs, 0, s, *p, total); break;
    }
}

template <bool GLU>
void mvf_one_go(const legion_mvf_bf16 * p, int total, int bs, int64_t niter, cudaStream_t s) {
    const int pre = mvf_one_pre(niter);
    int rpc = p->rows_per_cta;
    if (rpc != 1 && rpc != 2 && rpc != 4 && rpc != 8) {
        rpc = mvf_one_rpc(pre, total);
    }
    // At most 32 weight words a thread in flight (64 with a GLU's two rows).
    while (rpc > 1 && pre * rpc > 32) {
        rpc /= 2;
    }
    switch (pre) {
        case 1: mvf_one_rpc_go<1, GLU>(p, total, bs, rpc, s); break;
        case 2: mvf_one_rpc_go<2, GLU>(p, total, bs, rpc, s); break;
        case 4: mvf_one_rpc_go<4, GLU>(p, total, bs, rpc, s); break;
        case 8: mvf_one_rpc_go<8, GLU>(p, total, bs, rpc, s); break;
        default: mvf_one_rpc_go<16, GLU>(p, total, bs, rpc, s); break;
    }
}

template <int NT>
void mvf_go(const legion_mvf_bf16 * p, int total, int bs, cudaStream_t s) {
    switch (p->rows_per_cta) {
        case 2: mvf_bf16_rows_kernel<NT, 2><<<(total + 1) / 2, bs, 0, s>>>(*p, total); break;
        case 4: mvf_bf16_rows_kernel<NT, 4><<<(total + 3) / 4, bs, 0, s>>>(*p, total); break;
        default: mvf_bf16_kernel<NT><<<total, bs, 0, s>>>(*p); break;
    }
}

}  // namespace

int legion_mvf_bf16_supported(void) {
    return legion_device::compute_capability() >= 90 ? 1 : 0;
}

int legion_mvf_bf16_launch(const legion_mvf_bf16 * p, void * stream) {
    if (p->n_w < 1 || p->n_w > LEGION_MVF_MAX_W || p->n_tok < 1 || p->n_tok > MVF_MAX_TOK || p->k < 2 ||
        p->k % 2 != 0 || p->x_ld % 2 != 0 || p->dst_ld < 1) {
        return -1;
    }
    int64_t total = 0;
    for (int i = 0; i < p->n_w; i++) {
        if (p->rows[i] < 1 || p->w_ld[i] % 2 != 0 || ((uintptr_t) p->w[i]) % 4 != 0) {
            return -1;
        }
        total += p->rows[i];
    }
    if (p->one == 2) {
        // A SwiGLU's gate and up: one output row per row pair.
        if (p->n_w != 2 || p->rows[0] != p->rows[1] || p->n_tok != 1) {
            return -1;
        }
        total = p->rows[0];
    }
    if (total > p->dst_ld || total > 0x7fffffff || (p->one != 0 && p->n_tok != 1)) {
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
    if (p->one == 1) {
        mvf_one_go<false>(p, t, (int) bs, niter_best, s);
        return (int) cudaGetLastError();
    }
    if (p->one == 2) {
        mvf_one_go<true>(p, t, (int) bs, niter_best, s);
        return (int) cudaGetLastError();
    }
    switch (p->n_tok) {
        case 1: mvf_go<1>(p, t, (int) bs, s); break;
        case 2: mvf_go<2>(p, t, (int) bs, s); break;
        case 3: mvf_go<3>(p, t, (int) bs, s); break;
        case 4: mvf_go<4>(p, t, (int) bs, s); break;
        case 5: mvf_go<5>(p, t, (int) bs, s); break;
        case 6: mvf_go<6>(p, t, (int) bs, s); break;
        case 7: mvf_go<7>(p, t, (int) bs, s); break;
        default: mvf_go<8>(p, t, (int) bs, s); break;
    }
    return (int) cudaGetLastError();
}
