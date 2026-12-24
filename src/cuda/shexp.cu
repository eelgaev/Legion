// A MoE layer's shared expert at 1-9 tokens from the FP8 copies of its matrices (`legion serve
// --shexp-side`, #1456): gate, up, the SwiGLU and the expert's own gate logit in one launch, so
// that the whole shared expert is two kernels that can run on a side stream beside the routed
// experts (after vLLM, Apache-2.0, which runs its shared expert on a stream of its own). The host
// side, when it runs and the CPU reference are in src/model/core/shexp_side.rs; the down matmul
// after it is fp8_mm.cu's.
//
// The dot products are fp8_mm.cu's fp8_gemv_rows (F32, E4M3 weights decoded exactly, lane l
// taking the 16-byte chunks l, l + 32, ..., the xor-shuffle sum, the row's scale last), so gate
// and up have that kernel's bits; act = silu(gate) * up as ggml's swiglu computes it.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "warp_sums.cuh"

extern "C" {

struct legion_shexp_act {
    const uint8_t * gate;    // E4M3 [ff][k]
    const float *   gate_s;  // [ff]
    const uint8_t * up;      // E4M3 [ff][k]
    const float *   up_s;    // [ff]
    const float *   gi;      // F32 [k], the shared expert's gate row
    const float *   x;       // F32 [n][k]
    float *         act;     // F32 [n][ff]
    float *         logit;   // F32 [n]
    int32_t         k;       // a multiple of 32
    int32_t         ff;
    int32_t         n;  // 1-9
};

// Launches the kernel on `stream`; returns a cudaError_t.
int legion_shexp_act_launch(const legion_shexp_act * p, void * stream);

// dst[i] = silu(gate[i]) * up[i] for `count` values (steps of 10-32 tokens, whose gate and up come
// from fp8_mm.cu's GEMMs): ggml's swiglu, its bits. Returns a cudaError_t.
int legion_shexp_swiglu_launch(const float * gate, const float * up, float * dst, int64_t count, void * stream);

}  // extern "C"

namespace {

constexpr int MAX_TOK = 9;
constexpr int WARPS   = 4;
static_assert(2 * MAX_TOK <= 32, "warp_sums32");

__device__ __forceinline__ float2 e4m3x2(uint16_t two) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) two, __NV_E4M3);
    return __half22float2(*(const __half2 *) &h);
}

// CTAs of WARPS rows (gate row r and up row r a warp), then one CTA for the logits.
template <int N>
__global__ void __launch_bounds__(WARPS * 32) shexp_act(const legion_shexp_act p) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int rows = (p.ff + WARPS - 1) / WARPS;
    if ((int) blockIdx.x == rows) {
        __shared__ float part[WARPS][N];
        float s[N];
#pragma unroll
        for (int t = 0; t < N; ++t) {
            s[t] = 0.0f;
        }
        for (int k0 = tid * 4; k0 < p.k; k0 += WARPS * 32 * 4) {
            const float4 w = __ldg((const float4 *) (p.gi + k0));
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float4 v = __ldg((const float4 *) (p.x + (int64_t) t * p.k + k0));
                s[t] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
            }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                s[t] += __shfl_xor_sync(0xffffffff, s[t], o);
            }
            if (lane == 0) {
                part[warp][t] = s[t];
            }
        }
        __syncthreads();
        if (tid < N) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                v += part[w][tid];
            }
            p.logit[tid] = v;
        }
        return;
    }
    const int row = (int) blockIdx.x * WARPS + warp;
    if (row >= p.ff) {
        return;
    }
    const uint8_t * w[2] = {p.gate + (int64_t) row * p.k, p.up + (int64_t) row * p.k};
    float acc[2][N];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < N; ++t) {
            acc[r][t] = 0.0f;
        }
    for (int k0 = lane * 16; k0 < p.k; k0 += 32 * 16) {
        const uint4 raw[2] = {__ldg((const uint4 *) (w[0] + k0)), __ldg((const uint4 *) (w[1] + k0))};
        float       wf[2][16];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint16_t * pairs = (const uint16_t *) &raw[r];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 f   = e4m3x2(pairs[i]);
                wf[r][2 * i]     = f.x;
                wf[r][2 * i + 1] = f.y;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float4 v = __ldg((const float4 *) (p.x + (int64_t) t * p.k + k0) + i);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    acc[r][t] += wf[r][4 * i] * v.x + wf[r][4 * i + 1] * v.y + wf[r][4 * i + 2] * v.z + wf[r][4 * i + 3] * v.w;
                }
            }
    }
    // Lane 2 t + r: token t's gate (r 0) or up (r 1).
    float v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = i < 2 * N ? acc[i % 2][i / 2 % N] : 0.0f;
    }
    const float s = warp_sums32(v, lane) * (lane % 2 ? p.up_s[row] : p.gate_s[row]);
    const float u = __shfl_down_sync(0xffffffff, s, 1);
    if (lane % 2 == 0 && lane < 2 * N) {
        p.act[(int64_t) (lane / 2) * p.ff + row] = s / (1.0f + expf(-s)) * u;
    }
}

constexpr int GLU_BLOCK = 256;

__global__ void shexp_swiglu(const float * gate, const float * up, float * dst, int64_t count) {
    const int64_t i = (int64_t) blockIdx.x * GLU_BLOCK + threadIdx.x;
    if (i < count) {
        const float g = gate[i];
        dst[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

template <int N>
void launch(const legion_shexp_act & p, cudaStream_t st) {
    shexp_act<N><<<(p.ff + WARPS - 1) / WARPS + 1, WARPS * 32, 0, st>>>(p);
}

}  // namespace

extern "C" int legion_shexp_act_launch(const legion_shexp_act * p, void * stream) {
    const auto st = (cudaStream_t) stream;
    if (p->k < 32 || p->k % 32 != 0 || p->ff < 1) {
        return (int) cudaErrorInvalidValue;
    }
    switch (p->n) {
        case 1: launch<1>(*p, st); break;
        case 2: launch<2>(*p, st); break;
        case 3: launch<3>(*p, st); break;
        case 4: launch<4>(*p, st); break;
        case 5: launch<5>(*p, st); break;
        case 6: launch<6>(*p, st); break;
        case 7: launch<7>(*p, st); break;
        case 8: launch<8>(*p, st); break;
        case 9: launch<9>(*p, st); break;
        default: return (int) cudaErrorInvalidValue;
    }
    return (int) cudaGetLastError();
}

extern "C" int legion_shexp_swiglu_launch(const float * gate, const float * up, float * dst, int64_t count, void * stream) {
    if (count < 1) {
        return (int) cudaErrorInvalidValue;
    }
    shexp_swiglu<<<(unsigned) ((count + GLU_BLOCK - 1) / GLU_BLOCK), GLU_BLOCK, 0, (cudaStream_t) stream>>>(gate, up, dst, count);
    return (int) cudaGetLastError();
}
