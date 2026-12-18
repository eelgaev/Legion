// qwen4exp hyper-connection mixer after its norm, one-token steps, from a Basalt pack's FP8
// mixer rows as stored (E4M3 codes, one scale per row; #1392). The host side, when it runs and
// the CPU reference are in src/model/qwen4/hc_pack8.rs.
//
// The pack's BF16 copies of these rows are bf16_rn(e4m3(code) * scale) (the loader's widening,
// src/basalt/qwen4.rs). Each kernel here rebuilds exactly those BF16 values from the codes in
// registers (code -> half is exact, times the F32-widened BF16 scale is exact in F32, then one
// round to nearest even, as the loader rounds) and then does the arithmetic of the kernels the
// one-token BF16 path runs, in their order, so every output keeps its bits:
//
// - `hc_pack8_down<RPC>`: ggml-cuda's mul_mat_vec_f<nv_bfloat16, float, 1> (mmvf.cu, MIT; as
//   src/cuda/mvf_bf16.cu replays it: ggml's block size for k, one FMA per value over col2 = tid,
//   tid + bs, ..., the warp sums, then the CTA's warp sums with ggml's warp_reduce_sum), RPC rows
//   a CTA (mvf_bf16_rows_kernel's sums, the same bits), the rows' codes staged in shared memory
//   with 16-byte loads; then the gate's scale and SiLU (legion_hc_lo_act, hc_chain.cu's
//   lo_act_kernel) in its epilogue.
// - `hc_pack8_up_mix<NW>`: for the value i of a warp, the up rows c * e + i of the HC streams,
//   each as ggml's mul_mat_vec_f of a CTA of NW warps computes it (the warp replays the NW
//   warps' threads: lane l holds threads l + 32 j, and reduces each warp's sums and then the
//   CTA's as ggml does), the gates kept in registers; then hc_mix16.cu's hc_pre_x4_kernel's
//   gated mix of the streams: scale * sum_c xn[c * e + i] * sigmoid(g_c), its expressions.
//   With `plain` (the final mixers, which run ggml's separate ops: sigmoid, mul, the adds of the
//   streams, scale), those ops' expressions instead: each product rounded, the streams summed in
//   order, then ggml_scale's `scale * x + bias`.
// - With `inj` (#1392 round 2): one more CTA of the down kernel makes the block's inject weights
//   `inj @ xn` (F32 rows, HC of them), as ggml-cuda's mul_mat_vec_f<float, float, 1> computes
//   them at one token (the same block size as the down rows: both have k values): one launch
//   less a mixer.

#include "device_cache.cuh"
#include "hc_lo_act.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

extern "C" {

struct legion_hc_pack8 {
    const uint8_t * down;    // E4M3 [rank][k]
    const float *   down_s;  // [rank], the pack's BF16 scales widened (exact)
    const uint8_t * up;      // E4M3 [hc * e][rank]
    const float *   up_s;    // [hc * e]
    const float *   xn;      // F32 [hc][e], the normed streams of the token (k = hc * e)
    float *         lo;      // F32 [rank], the activated low-rank gate (the node's tail)
    float *         dst;     // F32 [e]
    int32_t         k;       // hc * e, a multiple of 16
    int32_t         rank;    // even
    int32_t         e;
    float           lo_scale;  // the SiLU's input scale (1 / hc)
    float           lo_bias;   // ggml_scale's bias (0)
    float           scale;     // the mix's scale (1 / hc)
    int32_t         down_rows; // rows a CTA of the down kernel: 0 the default, or 1, 2, 4 (tests)
    const float *   inj;       // F32 [HC][k], the inject weights, or null
    float *         inj_out;   // F32 [HC], inj @ xn
    int32_t         plain;     // 1: the final mixer's plain mix (ggml's ops), 0: the gated hc_pre
    float           mix_bias;  // plain: ggml_scale's bias (0)
};

// Launch both kernels on `stream`; return a cudaError_t.
int legion_hc_pack8_launch(const legion_hc_pack8 * p, void * stream);

}  // extern "C"

namespace {

constexpr int HC          = 4;
constexpr int UP_WARPS    = 8;
// Shared memory the down kernel stages its rows' codes in (the default limit).
constexpr int DOWN_SMEM   = 48 * 1024;
// Column pairs a virtual thread of the up kernel takes: one (rank <= 2 bs, so up to 512, where
// ggml's block size gives every thread one pair).
constexpr int UP_ITER     = 1;

// ggml_cuda_mul_mat_vec_f's block size for rows of k values (warp size 32, at most 256): the
// fewest iterations per thread, the smallest block on ties.
int ggml_block_size(const int64_t k) {
    int64_t bs = 32;
    int64_t niter_best = (k + 2 * 32 - 1) / (2 * 32);
    for (int64_t b = 64; b <= 256; b += 32) {
        const int64_t niter = (k + 2 * b - 1) / (2 * b);
        if (niter < niter_best) {
            niter_best = niter;
            bs = b;
        }
    }
    return (int) bs;
}

// Two E4M3 codes (element 0 in the low byte) as the loader's BF16 values bf16_rn(code * s),
// widened to F32.
__device__ __forceinline__ float2 pack8_widen(const uint16_t two, const float s) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) two, __NV_E4M3);
    const float2 f = __half22float2(*(const __half2 *) &h);
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * s, f.y * s);
    return __bfloat1622float2(b);
}

// The inject weights' HC rows times xn, ggml-cuda's mul_mat_vec_f<float, float, 1> for each row
// (its float2 loop over col2 = tid, tid + bs, ..., the warp sums, then the block's), the block
// the down rows' (k values both).
__device__ __forceinline__ void pack8_inject(const legion_hc_pack8 & p) {
    __shared__ float ib[HC * 32];
    const int tid = threadIdx.x;
    const int bs = blockDim.x;
    for (int i = tid; i < HC * 32; i += bs) {
        ib[i] = 0.0f;
    }
    __syncthreads();
    const int ncols2 = p.k / 2;
    const float2 * y2 = (const float2 *) p.xn;
    float sumf[HC];
#pragma unroll
    for (int c = 0; c < HC; c++) {
        sumf[c] = 0.0f;
    }
    for (int col2 = tid; col2 < ncols2; col2 += bs) {
        const float2 tmpy = y2[col2];
#pragma unroll
        for (int c = 0; c < HC; c++) {
            const float2 tmpx = __ldg((const float2 *) (p.inj + (int64_t) c * p.k) + col2);
            ggml_cuda_mad(sumf[c], tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf[c], tmpx.y, tmpy.y);
        }
    }
#pragma unroll
    for (int c = 0; c < HC; c++) {
        sumf[c] = warp_reduce_sum<32>(sumf[c]);
    }
    if (bs == 32) {
        if (tid == 0) {
#pragma unroll
            for (int c = 0; c < HC; c++) {
                p.inj_out[c] = sumf[c];
            }
        }
        return;
    }
    const int warp = tid / 32;
    const int lane = tid % 32;
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < HC; c++) {
            ib[c * 32 + warp] = sumf[c];
        }
    }
    __syncthreads();
    const int nwarps = bs / 32;
    for (int c = warp; c < HC; c += nwarps) {
        const float v = warp_reduce_sum<32>(ib[c * 32 + lane]);
        if (lane == 0) {
            p.inj_out[c] = v;
        }
    }
}

template <int RPC>
__global__ void __launch_bounds__(256) hc_pack8_down(const legion_hc_pack8 p) {
    extern __shared__ __align__(16) uint8_t sw[];
    const int tid = threadIdx.x;
    const int bs = blockDim.x;
    // The last CTA, with inject weights: their rows instead.
    if (p.inj != nullptr && blockIdx.x == gridDim.x - 1) {
        pack8_inject(p);
        return;
    }
    const int r0 = blockIdx.x * RPC;
    const int k16 = p.k / 16;
#pragma unroll
    for (int r = 0; r < RPC; r++) {
        const bool live = r0 + r < p.rank;
        const uint4 * src = (const uint4 *) (p.down + (int64_t) (live ? r0 + r : 0) * p.k);
        uint4 * to = (uint4 *) (sw + (int64_t) r * p.k);
        for (int c = tid; c < k16; c += bs) {
            to[c] = live ? __ldg(src + c) : make_uint4(0, 0, 0, 0);
        }
    }
    float sc[RPC];
#pragma unroll
    for (int r = 0; r < RPC; r++) {
        sc[r] = r0 + r < p.rank ? p.down_s[r0 + r] : 0.0f;
    }
    // The warp sums [row][warp], zeros past the last warp.
    __shared__ float buf[RPC * 32];
    for (int i = tid; i < RPC * 32; i += bs) {
        buf[i] = 0.0f;
    }
    __syncthreads();

    const int ncols2 = p.k / 2;
    const float2 * y2 = (const float2 *) p.xn;
    float sumf[RPC];
#pragma unroll
    for (int r = 0; r < RPC; r++) {
        sumf[r] = 0.0f;
    }
    for (int col2 = tid; col2 < ncols2; col2 += bs) {
        const float2 tmpy = y2[col2];
#pragma unroll
        for (int r = 0; r < RPC; r++) {
            const float2 tmpx = pack8_widen(((const uint16_t *) (sw + (int64_t) r * p.k))[col2], sc[r]);
            ggml_cuda_mad(sumf[r], tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf[r], tmpx.y, tmpy.y);
        }
    }
#pragma unroll
    for (int r = 0; r < RPC; r++) {
        sumf[r] = warp_reduce_sum<32>(sumf[r]);
    }
    if (bs == 32) {
        if (tid == 0) {
#pragma unroll
            for (int r = 0; r < RPC; r++) {
                if (r0 + r < p.rank) {
                    p.lo[r0 + r] = legion_hc_lo_act(sumf[r], p.lo_scale, p.lo_bias);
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
            buf[r * 32 + warp] = sumf[r];
        }
    }
    __syncthreads();
    const int nwarps = bs / 32;
    for (int r = warp; r < RPC; r += nwarps) {
        const float v = warp_reduce_sum<32>(buf[r * 32 + lane]);
        if (lane == 0 && r0 + r < p.rank) {
            p.lo[r0 + r] = legion_hc_lo_act(v, p.lo_scale, p.lo_bias);
        }
    }
}

// NW: the warps of ggml's block for rows of `rank` values (bs = 32 NW).
template <int NW>
__global__ void __launch_bounds__(UP_WARPS * 32) hc_pack8_up_mix(const legion_hc_pack8 p) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int i = blockIdx.x * UP_WARPS + warp;
    if (i >= p.e) {
        return;
    }
    constexpr int bs = NW * 32;
    const int ncols2 = p.rank / 2;
    const float2 * y2 = (const float2 *) p.lo;
    // The rows' codes first: thread v = lane + 32 j of ggml's block takes col2 = v + m bs.
    uint16_t w[HC][NW][UP_ITER];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const uint16_t * row = (const uint16_t *) (p.up + (int64_t) (c * p.e + i) * p.rank);
#pragma unroll
        for (int j = 0; j < NW; ++j)
#pragma unroll
            for (int m = 0; m < UP_ITER; ++m) {
                const int col2 = lane + 32 * j + m * bs;
                w[c][j][m] = col2 < ncols2 ? __ldg(row + col2) : (uint16_t) 0;
            }
    }
    float sc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        sc[c] = p.up_s[c * p.e + i];
    }
    float g[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        // Each of ggml's threads' sum, then each warp's.
        float ws[NW];
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            float s = 0.0f;
#pragma unroll
            for (int m = 0; m < UP_ITER; ++m) {
                const int col2 = lane + 32 * j + m * bs;
                if (col2 < ncols2) {
                    const float2 tmpy = y2[col2];
                    const float2 tmpx = pack8_widen(w[c][j][m], sc[c]);
                    ggml_cuda_mad(s, tmpx.x, tmpy.x);
                    ggml_cuda_mad(s, tmpx.y, tmpy.y);
                }
            }
            ws[j] = warp_reduce_sum<32>(s);
        }
        if (NW == 1) {
            g[c] = ws[0];
        } else {
            // The CTA's warp sums: lane q holds warp q's, zeros past the last warp.
            float v = 0.0f;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                if (lane == j) {
                    v = ws[j];
                }
            }
            g[c] = warp_reduce_sum<32>(v);
        }
    }
    if (lane == 0 && p.plain) {
        // ggml's sigmoid, mul (each product rounded), the adds in stream order, then its scale.
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float wv = 1.0f / (1.0f + expf(-g[c]));
            const float t = __fmul_rn(p.xn[(int64_t) c * p.e + i], wv);
            s = c == 0 ? t : __fadd_rn(s, t);
        }
        p.dst[i] = p.scale * s + p.mix_bias;
    } else if (lane == 0) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float wv = 1.0f / (1.0f + expf(-g[c]));
            s += p.xn[(int64_t) c * p.e + i] * wv;
        }
        p.dst[i] = p.scale * s;
    }
}

template <int RPC>
cudaError_t launch_down(const legion_hc_pack8 & p, cudaStream_t st) {
    const int smem = RPC * p.k;
    const int ctas = (p.rank + RPC - 1) / RPC + (p.inj != nullptr ? 1 : 0);
    hc_pack8_down<RPC><<<ctas, ggml_block_size(p.k), smem, st>>>(p);
    return cudaGetLastError();
}

template <int NW>
void launch_up(const legion_hc_pack8 & p, cudaStream_t st) {
    hc_pack8_up_mix<NW><<<(p.e + UP_WARPS - 1) / UP_WARPS, UP_WARPS * 32, 0, st>>>(p);
}

}  // namespace

extern "C" int legion_hc_pack8_launch(const legion_hc_pack8 * p, void * stream) {
    const int ubs = ggml_block_size(p->rank);
    if (p->k < 16 || p->k % 16 != 0 || p->k != HC * p->e || p->rank < 2 || p->rank % 2 != 0 ||
        p->k + 32 * (int) sizeof(float) > DOWN_SMEM || p->rank > UP_ITER * 2 * ubs || ((uintptr_t) p->down) % 16 != 0 ||
        ((uintptr_t) p->up) % 2 != 0 || ((uintptr_t) p->xn) % 8 != 0 || ((uintptr_t) p->lo) % 8 != 0 ||
        (p->inj != nullptr && (((uintptr_t) p->inj) % 8 != 0 || p->inj_out == nullptr))) {
        return (int) cudaErrorInvalidValue;
    }
    const auto st = (cudaStream_t) stream;
    // Four rows a CTA where their codes and the static warp sums (`buf`, RPC x 32 floats) fit
    // the shared memory, else fewer (the same bits).
    const auto fits = [&](int rpc) { return rpc * (p->k + 32 * (int) sizeof(float)) <= DOWN_SMEM; };
    const int dr = p->down_rows;
    if (dr != 0 && dr != 1 && dr != 2 && dr != 4) {
        return (int) cudaErrorInvalidValue;
    }
    cudaError_t err;
    if (dr == 1) {
        err = launch_down<1>(*p, st);
    } else if (dr == 2 && fits(2)) {
        err = launch_down<2>(*p, st);
    } else if ((dr == 0 || dr == 4) && fits(4)) {
        err = launch_down<4>(*p, st);
    } else if (fits(2)) {
        err = launch_down<2>(*p, st);
    } else {
        err = launch_down<1>(*p, st);
    }
    if (err != cudaSuccess) {
        return (int) err;
    }
    switch (ubs / 32) {
        case 1: launch_up<1>(*p, st); break;
        case 2: launch_up<2>(*p, st); break;
        case 3: launch_up<3>(*p, st); break;
        case 4: launch_up<4>(*p, st); break;
        case 5: launch_up<5>(*p, st); break;
        case 6: launch_up<6>(*p, st); break;
        case 7: launch_up<7>(*p, st); break;
        default: launch_up<8>(*p, st); break;
    }
    return (int) cudaGetLastError();
}
