// A MoE layer's shared expert at 1-16 tokens from the FP8 copies of its matrices (`legion serve
// --shexp-side`, #1456): gate, up, the SwiGLU and the expert's own gate logit in one launch, so
// that the whole shared expert is two kernels that can run on a side stream beside the routed
// experts (after vLLM, Apache-2.0, which runs its shared expert on a stream of its own). The host
// side, when it runs and the CPU reference are in src/model/core/shexp_side.rs; the down matmul
// after it is fp8_mm.cu's.
//
// The dot products are fp8_mm.cu's fp8_gemv_rows (F32, E4M3 weights decoded exactly, lane l
// taking the 16-byte chunks l, l + 32, ..., the xor-shuffle sum, the row's scale last), so gate
// and up have that kernel's bits; act = silu(gate) * up as ggml's swiglu computes it.
//
// Without copies the matrices are the checkpoint's BF16 (gate_s, up_s null, #1375): the same sums
// over the exact values, and the down matmul is a kernel of this file (shexp_down16).

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "warp_sums.cuh"

extern "C" {

struct legion_shexp_act {
    const uint8_t * gate;    // E4M3 [ff][k], or BF16
    const float *   gate_s;  // [ff], or null: BF16 matrices
    const uint8_t * up;      // as gate
    const float *   up_s;    // [ff], or null
    const float *   gi;      // F32 [k], the shared expert's gate row
    const float *   x;       // F32 [n][k]
    float *         act;     // F32 [n][ff]
    float *         logit;   // F32 [n]
    int32_t         k;       // a multiple of 32
    int32_t         ff;
    int32_t         n;  // 1-16
};

// Launches the kernel on `stream`; returns a cudaError_t.
int legion_shexp_act_launch(const legion_shexp_act * p, void * stream);

struct legion_shexp_down16 {
    const uint16_t * w;    // BF16 [m][ff]
    const float *    act;  // F32 [n][ff]
    float *          out;  // F32 [n][m]
    int32_t          ff;   // a multiple of 32
    int32_t          m;
    int32_t          n;    // 1-16
};

int legion_shexp_down16_launch(const legion_shexp_down16 * p, void * stream);

// dst[i] = silu(gate[i]) * up[i] for `count` values (steps of 10-32 tokens, whose gate and up come
// from fp8_mm.cu's GEMMs): ggml's swiglu, its bits. Returns a cudaError_t.
int legion_shexp_swiglu_launch(const float * gate, const float * up, float * dst, int64_t count, void * stream);

}  // extern "C"

namespace {

constexpr int MAX_TOK = 16;
constexpr int WARPS   = 4;
static_assert(2 * MAX_TOK <= 32, "warp_sums32");

__device__ __forceinline__ float2 e4m3x2(uint16_t two) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) two, __NV_E4M3);
    return __half22float2(*(const __half2 *) &h);
}

// A lane's sums over its 16-byte chunks of two rows w of k weights (E4M3, or BF16) times the N
// token rows of x.
template <int N, bool B16>
__device__ __forceinline__ void row_sums(const uint8_t * const (&w)[2], const float * x, int k, int lane,
                                         float (&acc)[2][N]) {
    constexpr int V = B16 ? 8 : 16;  // weights a chunk
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < N; ++t) {
            acc[r][t] = 0.0f;
        }
    for (int k0 = lane * V; k0 < k; k0 += 32 * V) {
        const int64_t at     = (int64_t) k0 * (16 / V);
        const uint4   raw[2] = {__ldg((const uint4 *) (w[0] + at)), __ldg((const uint4 *) (w[1] + at))};
        float         wf[2][V];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (B16) {
                const uint32_t q[4] = {raw[r].x, raw[r].y, raw[r].z, raw[r].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wf[r][2 * i]     = __uint_as_float(q[i] << 16);
                    wf[r][2 * i + 1] = __uint_as_float(q[i] & 0xffff0000u);
                }
            } else {
                const uint16_t * pairs = (const uint16_t *) &raw[r];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 f   = e4m3x2(pairs[i]);
                    wf[r][2 * i]     = f.x;
                    wf[r][2 * i + 1] = f.y;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < V / 4; ++i)
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float4 v = __ldg((const float4 *) (x + (int64_t) t * k + k0) + i);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    acc[r][t] += wf[r][4 * i] * v.x + wf[r][4 * i + 1] * v.y + wf[r][4 * i + 2] * v.z + wf[r][4 * i + 3] * v.w;
                }
            }
    }
}

// CTAs of WARPS rows (gate row r and up row r a warp), then one CTA for the logits.
template <int N, bool B16>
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
    const int64_t   ld   = (int64_t) p.k * (B16 ? 2 : 1);
    const uint8_t * w[2] = {p.gate + row * ld, p.up + row * ld};
    float           acc[2][N];
    row_sums<N, B16>(w, p.x, p.k, lane, acc);
    // Lane 2 t + r: token t's gate (r 0) or up (r 1).
    float v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = i < 2 * N ? acc[i % 2][i / 2 % N] : 0.0f;
    }
    const float s = warp_sums32(v, lane) * (B16 ? 1.0f : lane % 2 ? p.up_s[row] : p.gate_s[row]);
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

// CTAs of WARPS warps of two rows of the BF16 down matrix.
template <int N>
__global__ void __launch_bounds__(WARPS * 32) shexp_down16(const legion_shexp_down16 p) {
    const int lane = threadIdx.x % 32;
    const int row  = 2 * ((int) blockIdx.x * WARPS + threadIdx.x / 32);
    if (row >= p.m) {
        return;
    }
    const uint8_t * w[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        w[r] = (const uint8_t *) (p.w + (int64_t) min(row + r, p.m - 1) * p.ff);
    }
    float acc[2][N];
    row_sums<N, true>(w, p.act, p.ff, lane, acc);
    float v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = i < 2 * N ? acc[i % 2][i / 2 % N] : 0.0f;
    }
    const float s = warp_sums32(v, lane);
    if (lane < 2 * N && row + lane % 2 < p.m) {
        p.out[(int64_t) (lane / 2) * p.m + row + lane % 2] = s;
    }
}

struct act_launch {
    template <int N> static void at(const legion_shexp_act & p, cudaStream_t st) {
        const int grid = (p.ff + WARPS - 1) / WARPS + 1;
        if (p.gate_s) {
            shexp_act<N, false><<<grid, WARPS * 32, 0, st>>>(p);
        } else {
            shexp_act<N, true><<<grid, WARPS * 32, 0, st>>>(p);
        }
    }
};

struct down16_launch {
    template <int N> static void at(const legion_shexp_down16 & p, cudaStream_t st) {
        shexp_down16<N><<<(p.m + 2 * WARPS - 1) / (2 * WARPS), WARPS * 32, 0, st>>>(p);
    }
};

// The launch for p.n of 1 to MAX_TOK tokens; false for any other count.
template <typename L, typename P, int N = MAX_TOK> bool launch(const P & p, cudaStream_t st) {
    if constexpr (N > 0) {
        if (p.n == N) {
            L::template at<N>(p, st);
            return true;
        }
        return launch<L, P, N - 1>(p, st);
    }
    return false;
}

}  // namespace

extern "C" int legion_shexp_act_launch(const legion_shexp_act * p, void * stream) {
    if (p->k < 32 || p->k % 32 != 0 || p->ff < 1 || !p->gate_s != !p->up_s ||
        !launch<act_launch>(*p, (cudaStream_t) stream)) {
        return (int) cudaErrorInvalidValue;
    }
    return (int) cudaGetLastError();
}

extern "C" int legion_shexp_down16_launch(const legion_shexp_down16 * p, void * stream) {
    if (p->ff < 32 || p->ff % 32 != 0 || p->m < 1 || !launch<down16_launch>(*p, (cudaStream_t) stream)) {
        return (int) cudaErrorInvalidValue;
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
