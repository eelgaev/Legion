// qwen4exp hyper-connection mixer after its norm, steps of 1-8 tokens, from FP8 E4M3 copies of the
// low-rank down and up matrices (one F32 scale per row; `legion serve --hc-fp8`, #1375). The host
// side, the shapes, when it runs and the CPU reference are in src/model/qwen4/hc_fp8.rs.
//
// - `hc_fp8_down<N>`: lo[t][r] = silu(lo_scale * s_r * sum_j w[r][j] * xn[t][j]) for the rank's
//   rows r, DOWN_ROWS rows a CTA of DOWN_THREADS threads: each thread takes 16-byte chunks of the
//   rows (one 128-bit load a row per K step, all rows' loads before the products), decodes them to
//   F32 (E4M3 -> half is exact) and multiplies them with the tokens' xn (read through the cache:
//   every CTA reads the same xn); warp sums, then the CTA's warps in order.
// - `hc_fp8_up_mix<N>`: for the value i of a warp, the up rows c * e + i of the HC streams (rank
//   bytes each, 8 a lane per chunk, loaded before anything else), each dotted with every token's
//   lo (read through the cache), times its scale: the gates g_c, summed over the warp and kept in
//   registers; lane t then writes ggml's gated hc_pre of token t:
//   scale * sum_c xn[t][c * e + i] * sigmoid(g_c).
//
// F32 activations and sums: the copies' rounding is the only one added to the BF16 path's.
//
// The tensor-core pair (`--hc-fp8-mma`, #1467; steps of up to MMA_MAX_TOK tokens, sm_80+), whose
// activations are rounded to BF16 (as fp8_mm.cu's GEMMs round theirs) and whose sums round in another
// order. On an L40S the down kernel above is 80 CTAs for 142 SMs and the up kernel dots every token
// on its own: 12.6 + 16.6 us a mixer at 7 tokens, for 6.6 MB of weights.
// - `hc_fp8_down_mma<NT>`: a CTA takes 16 rows x DM_K columns, its weights in registers by one
//   round of loads, so all CTAs (200 for 320 rows of 10,240) hold the whole matrix in flight at once.
//   Each warp runs m16n8k16 products over 64 columns; the CTA's sums go to the node's tail, and the
//   last CTA of a row tile to finish adds the column pieces in order and writes lo.
// - `hc_fp8_up_mma<NT>`: a CTA takes 16 values i, warp c the up rows c * e + i of stream c over the
//   whole rank; the gates meet in shared memory and the CTA writes the mix.
// The MMA fragments' layout is fp8_gemm_sliced's (sm80/fp8_sliced_k.cuh, after NInfer, Apache-2.0).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "device_cache.cuh"
#include "hc_lo_act.cuh"
#include "launch_pdl.cuh"
#include "warp_sums.cuh"

extern "C" {

struct legion_hc_fp8 {
    const uint8_t * down;    // E4M3 [rank][k]
    const float *   down_s;  // [rank]
    const uint8_t * up;      // E4M3 [hc * e][rank]
    const float *   up_s;    // [hc * e]
    const float *   xn;      // F32 [n][hc][e], the normed streams (k = hc * e values a token)
    float *         lo;      // F32 [n][rank], the activated low-rank gate (the node's tail)
    float *         dst;     // F32 [n][e]
    float *         part;    // mma: F32 [k / DM_K][8 NT][rank], the down kernel's column pieces
                             // (wide: [WIDE_SPLIT][rank][tokens, whole tiles], and lo is BF16)
    int32_t         k;       // hc * e, a multiple of 16
    int32_t         rank;    // a multiple of 8, at most UP_IT * 256
    int32_t         e;
    int32_t         n;       // tokens, 1-8 (mma: 1-MMA_MAX_TOK, wide: 1-WIDE_MAX_TOK)
    int32_t         mma;     // 1: the tensor-core pair, 2: its wide kernels
    float           lo_scale;  // the SiLU's input scale (1 / hc)
    float           scale;     // the mix's scale (1 / hc)
    // The tensor-core kernels' other form of xn (null: xn is read): BF16 for the down kernel, and for the mix
    // (res * scales) * gamma, the norm's own two multiplies.
    const uint16_t * xnb;     // BF16 [n][hc][e]
    const void *     res;     // F32 or (res16) BF16 [n][hc][e], the streams the norm normed
    const float *    scales;  // F32 [n][hc]
    const float *    gamma;   // F32 [hc][e]
    int32_t          res16;   // res is BF16 (`--hc-bf16-steps`): the 16-row kernels rebuild xn too then
};

// Launch both kernels on `stream`; return a cudaError_t.
int legion_hc_fp8_mix_launch(const legion_hc_fp8 * p, void * stream);

// Whether the current device runs the tensor-core pair: compute capability 8.0 or newer and a
// binary with sm_80+ code.
int legion_hc_fp8_mma_supported(void);

}  // extern "C"

namespace {

constexpr int HC           = 4;
constexpr int MAX_TOK      = 8;
constexpr int DOWN_ROWS    = 4;
constexpr int DOWN_THREADS = 256;
constexpr int DOWN_WARPS   = DOWN_THREADS / 32;
constexpr int UP_WARPS     = 8;
// Chunks of 8 values a lane takes of an up row (rank <= UP_IT * 256).
constexpr int UP_IT        = 4;
static_assert(HC * MAX_TOK <= 32 && DOWN_ROWS * MAX_TOK <= 32, "warp_sums32");

__device__ __forceinline__ float2 e4m3x2(uint16_t two) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) two, __NV_E4M3);
    return __half22float2(*(const __half2 *) &h);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

// Fewest tokens whose sums (4 a token) go through warp_sums32: below, one by one takes fewer steps.
constexpr int SUMS32_MIN_TOK = 2;

template <int N>
__global__ void __launch_bounds__(DOWN_THREADS) hc_fp8_down(const legion_hc_fp8 p) {
    const int r0 = blockIdx.x * DOWN_ROWS;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    float acc[DOWN_ROWS][N];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < N; ++t) {
            acc[r][t] = 0.0f;
        }
    const auto load = [&](uint4 * raw, int k0) {
#pragma unroll
        for (int r = 0; r < DOWN_ROWS; ++r) {
            raw[r] = __ldg((const uint4 *) (p.down + (int64_t) (r0 + r) * p.k + k0));
        }
    };
    // The first weights while the kernel ahead (the norm that writes xn) still runs.
    uint4 raw[DOWN_ROWS];
    if (tid * 16 < p.k) {
        load(raw, tid * 16);
    }
    pdl_enter();
    for (int k0 = tid * 16; k0 < p.k; k0 += DOWN_THREADS * 16) {
        if (k0 >= DOWN_THREADS * 16) {
            load(raw, k0);
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float4 * xv = (const float4 *) (p.xn + (int64_t) t * p.k + k0);
            float4 x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = __ldg(xv + i);
            }
#pragma unroll
            for (int r = 0; r < DOWN_ROWS; ++r) {
                const uint16_t * pairs = (const uint16_t *) &raw[r];
                float s = acc[r][t];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 a = e4m3x2(pairs[2 * i]);
                    const float2 b = e4m3x2(pairs[2 * i + 1]);
                    s += a.x * x[i].x + a.y * x[i].y + b.x * x[i].z + b.y * x[i].w;
                }
                acc[r][t] = s;
            }
        }
    }
    __shared__ float part[DOWN_WARPS][DOWN_ROWS * N];
    if constexpr (N >= SUMS32_MIN_TOK) {
        float v[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            v[i] = i < DOWN_ROWS * N ? acc[i / N % DOWN_ROWS][i % N] : 0.0f;
        }
        const float s = warp_sums32(v, lane);
        if (lane < DOWN_ROWS * N) {
            part[warp][lane] = s;
        }
    } else {
#pragma unroll
        for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float s = warp_sum(acc[r][t]);
                if (lane == 0) {
                    part[warp][r * N + t] = s;
                }
            }
    }
    __syncthreads();
    if (tid < DOWN_ROWS * N) {
        const int r = tid / N, t = tid % N;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < DOWN_WARPS; ++w) {
            s += part[w][tid];
        }
        const int row = r0 + r;
        p.lo[(int64_t) t * p.rank + row] = legion_hc_lo_act(s * p.down_s[row], p.lo_scale, 0.0f);
    }
}

template <int N>
__global__ void __launch_bounds__(UP_WARPS * 32) hc_fp8_up_mix(const legion_hc_fp8 p) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int i = blockIdx.x * UP_WARPS + warp;
    if (i >= p.e) {
        return;
    }
    // The warp's rows first.
    uint2 w[HC][UP_IT];
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int it = 0; it < UP_IT; ++it) {
            const int k0 = lane * 8 + it * 256;
            w[c][it] = k0 < p.rank ? __ldg((const uint2 *) (p.up + (int64_t) (c * p.e + i) * p.rank + k0))
                                   : make_uint2(0, 0);
        }
    // The down kernel's lo only after it.
    pdl_enter();
    float g[HC][N];
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int t = 0; t < N; ++t) {
            g[c][t] = 0.0f;
        }
#pragma unroll
    for (int it = 0; it < UP_IT; ++it) {
        const int k0 = lane * 8 + it * 256;
        if (k0 >= p.rank) {
            break;
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float4 * lv = (const float4 *) (p.lo + (int64_t) t * p.rank + k0);
            const float4 l0 = __ldg(lv), l1 = __ldg(lv + 1);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const uint16_t * pairs = (const uint16_t *) &w[c][it];
                const float2 a = e4m3x2(pairs[0]), b = e4m3x2(pairs[1]);
                const float2 d = e4m3x2(pairs[2]), f = e4m3x2(pairs[3]);
                g[c][t] += a.x * l0.x + a.y * l0.y + b.x * l0.z + b.y * l0.w + d.x * l1.x + d.y * l1.y +
                           f.x * l1.z + f.y * l1.w;
            }
        }
    }
    if constexpr (N >= SUMS32_MIN_TOK) {
        // Lane HC * t + c: token t's gate of stream c; lane HC * t then mixes token t.
        float v[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            v[j] = j < HC * N ? g[j % HC][j / HC % N] : 0.0f;
        }
        const float gate = warp_sums32(v, lane) * p.up_s[lane % HC * p.e + i];
        const float sig = 1.0f / (1.0f + expf(-gate));
        const float s1 = __shfl_down_sync(0xffffffff, sig, 1);
        const float s2 = __shfl_down_sync(0xffffffff, sig, 2);
        const float s3 = __shfl_down_sync(0xffffffff, sig, 3);
        if (lane % HC == 0 && lane < HC * N) {
            const int     t  = lane / HC;
            const float * xn = p.xn + (int64_t) t * p.k + i;
            float sum = 0.0f;
            sum += xn[0] * sig;
            sum += xn[p.e] * s1;
            sum += xn[2 * p.e] * s2;
            sum += xn[3 * p.e] * s3;
            p.dst[(int64_t) t * p.e + i] = p.scale * sum;
        }
    } else {
        float sc[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            sc[c] = p.up_s[c * p.e + i];
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float gate[HC];
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                gate[c] = warp_sum(g[c][t]) * sc[c];
            }
            if (lane == t) {
                const float * xn = p.xn + (int64_t) t * p.k;
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    sum += xn[c * p.e + i] * (1.0f / (1.0f + expf(-gate[c])));
                }
                p.dst[(int64_t) t * p.e + i] = p.scale * sum;
            }
        }
    }
}

template <int N>
void launch(const legion_hc_fp8 & p, cudaStream_t st) {
    // Programmatic dependent launches (compute capability 12.x, #1456): each kernel's first weight
    // loads, which no kernel writes, are issued while the kernel ahead of it still runs.
    launch_pdl(hc_fp8_down<N>, dim3(p.rank / DOWN_ROWS), dim3(DOWN_THREADS), 0, st, p);
    launch_pdl(hc_fp8_up_mix<N>, dim3((p.e + UP_WARPS - 1) / UP_WARPS), dim3(UP_WARPS * 32), 0, st, p);
}

// The tensor-core pair's shapes; src/model/qwen4/hc_fp8.rs holds the same.
constexpr int MMA_MAX_TOK  = 32;
constexpr int DM_K         = 1024;  // columns a down CTA takes
constexpr int DM_WARPS     = 16;    // 64 columns each
constexpr int DM_THREADS   = 32 * DM_WARPS;
constexpr int UM_IT        = 16;    // 16-byte weight chunks a lane of the up kernel holds at most
constexpr int UM_MAX_RANK  = UM_IT * 32;
constexpr int DM_MAX_TILES = UM_MAX_RANK / 16;

constexpr int down_mma_smem(int nt) {
    return 16 * DM_K + DM_WARPS * 8 * nt * 64 * 2;
}

constexpr int up_mma_smem(int nt, int rank) {
    return HC * 16 * rank + 8 * nt * rank * 2;
}

// Where the up kernels take xn from: read, or rebuilt from the F32 or the BF16 streams.
constexpr int XN_READ = 0, XN_F32 = 1, XN_BF16 = 2;

// Column pieces of a row tile that are done: the last one sums them and sets its counter back to 0
// for the next mixer, which this device's stream runs after this one.
__device__ unsigned int down_mma_done[DM_MAX_TILES];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *(const uint32_t *) &v;
}

// E4M3 pair -> BF16 pair, exact.
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint16_t two) {
    const float2 f = e4m3x2(two);
    return bf16x2(f.x, f.y);
}

// Value `at` ([n][hc][e]) of stream `c` of token `t`; `ga` its gamma.
template <int X>
__device__ __forceinline__ float up_xn(const legion_hc_fp8 & p, int64_t at, int64_t t, int c, float ga) {
    if constexpr (X == XN_READ) {
        return __ldg(p.xn + at);
    } else {
        const float v = X == XN_BF16 ? __bfloat162float(__ldg((const __nv_bfloat16 *) p.res + at)) :
                                       __ldg((const float *) p.res + at);
        return __fmul_rn(__fmul_rn(v, __ldg(p.scales + t * HC + c)), ga);
    }
}

// c += a (16 rows x 16 columns) . b (16 columns x 8 tokens), b from shared memory at `src`.
__device__ __forceinline__ void mma16(float (&c)[4], const uint32_t (&a)[4], const uint16_t * src) {
    const uint32_t addr = (uint32_t) __cvta_generic_to_shared(src);
    uint32_t b0, b1;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Grid (rank / 16, k / DM_K): 16 rows x DM_K columns x 8 NT tokens a CTA. XB: the streams from xnb.
template <int NT, bool XB>
__global__ void __launch_bounds__(DM_THREADS) hc_fp8_down_mma(const legion_hc_fp8 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int TOK    = 8 * NT;
    constexpr int CHUNKS = 16 * DM_K / 16 / DM_THREADS;
    static_assert(CHUNKS * DM_THREADS * 16 == 16 * DM_K, "whole chunks a thread");
    extern __shared__ __align__(16) unsigned char smem[];
    // Codes [16][DM_K], 16-byte chunks XOR-swizzled by row; then a warp's activations [TOK][64] BF16,
    // 16-byte chunks XOR-swizzled by token.
    unsigned char * codes = smem;
    uint16_t *      acts  = (uint16_t *) (smem + 16 * DM_K);

    const int     tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int     gid = lane / 4, lid = lane % 4;
    const int     r0  = blockIdx.x * 16;
    const int64_t k0  = (int64_t) blockIdx.y * DM_K;

    // The CTA's weights before anything else: no kernel writes them.
    uint4 w[CHUNKS];
#pragma unroll
    for (int i = 0; i < CHUNKS; ++i) {
        const int c = tid + i * DM_THREADS;
        w[i] = __ldg((const uint4 *) (p.down + (int64_t) (r0 + c / (DM_K / 16)) * p.k + k0) + c % (DM_K / 16));
    }
    pdl_enter();
    constexpr int XV = XB ? 8 : 4;  // values of xn in 16 bytes
    constexpr int XC = TOK * DM_K / XV / DM_THREADS;
    uint4         x[XC];
#pragma unroll
    for (int i = 0; i < XC; ++i) {
        const int     c = tid + i * DM_THREADS, t = c / (DM_K / XV);
        const int64_t at = (int64_t) t * p.k + k0;
        x[i] = t < p.n ? __ldg((XB ? (const uint4 *) (p.xnb + at) : (const uint4 *) (p.xn + at)) + c % (DM_K / XV)) :
                         make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < CHUNKS; ++i) {
        const int c = tid + i * DM_THREADS, r = c / (DM_K / 16), ch = c % (DM_K / 16);
        *(uint4 *) (codes + r * DM_K + (ch ^ (r & 7)) * 16) = w[i];
    }
#pragma unroll
    for (int i = 0; i < XC; ++i) {
        const int c = tid + i * DM_THREADS, t = c / (DM_K / XV), kc = c % (DM_K / XV) * XV;
        const int col = kc % 64;
        uint32_t * d = (uint32_t *) (acts + ((kc / 64) * TOK + t) * 64 + ((col / 8) ^ (t & 7)) * 8 + col % 8);
        if constexpr (XB) {
            *(uint4 *) d = x[i];
        } else {
            const float4 v = *(const float4 *) &x[i];
            d[0]           = bf16x2(v.x, v.y);
            d[1]           = bf16x2(v.z, v.w);
        }
    }
    __syncthreads();

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    }
    const uint16_t * xs = acts + warp * TOK * 64;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const auto pair = [&](int r, int col) {
            const int kc = warp * 64 + col;
            return e4m3x2_to_bf16x2(*(const uint16_t *) (codes + r * DM_K + ((kc / 16) ^ (r & 7)) * 16 + kc % 16));
        };
        const int      col  = ks * 16 + lid * 2;
        const uint32_t a[4] = { pair(gid, col), pair(gid + 8, col), pair(gid, col + 8), pair(gid + 8, col + 8) };
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int t = j * 8 + lane % 8, c8 = ks * 2 + lane / 8 % 2;
            mma16(acc[j], a, xs + t * 64 + (c8 ^ (t & 7)) * 8);
        }
    }
    __syncthreads();
    // Warp w's fragment j at [w][j][lane][4]. An m16 tile's: e 0, 1 at (row gid, tokens 2 lid + 0, 1),
    // e 2, 3 at row gid + 8.
    float * frag = (float *) smem;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        *(float4 *) (frag + ((warp * NT + j) * 32 + lane) * 4) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    }
    __syncthreads();
    const int r = tid % 16, t = tid / 16;
    if (t < TOK && t < p.n) {
        const int ln = (r % 8) * 4 + (t % 8) / 2, e = (r / 8) * 2 + t % 2;
        float     s  = 0.0f;
#pragma unroll
        for (int v = 0; v < DM_WARPS; ++v) {
            s += frag[((v * NT + t / 8) * 32 + ln) * 4 + e];
        }
        p.part[((int64_t) blockIdx.y * TOK + t) * p.rank + r0 + r] = s;
    }

    // The last column piece of the row tile to get here sees all pieces' sums.
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = atomicAdd(&down_mma_done[blockIdx.x], 1u) == gridDim.y - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    if (tid == 0) {
        down_mma_done[blockIdx.x] = 0;
    }
    __threadfence();
    if (t < TOK && t < p.n) {
        float s = 0.0f;
        // Past this SM's L1: other blocks wrote the pieces, and a block here may have read their cache
        // lines (a neighbouring row tile shares one) before they did.
        for (unsigned y = 0; y < gridDim.y; ++y) {
            s += __ldcg(p.part + ((int64_t) y * TOK + t) * p.rank + r0 + r);
        }
        p.lo[(int64_t) t * p.rank + r0 + r] = legion_hc_lo_act(s * p.down_s[r0 + r], p.lo_scale, 0.0f);
    }
#else
    __trap();
#endif
}

// Grid e / 16: the values i of 16, HC warps (one a stream) x 8 NT tokens a CTA. X: where xn comes from.
template <int NT, int X>
__global__ void __launch_bounds__(HC * 32) hc_fp8_up_mma(const legion_hc_fp8 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int TOK = 8 * NT;
    extern __shared__ __align__(16) unsigned char smem[];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int gid = lane / 4, lid = lane % 4;
    const int i0 = blockIdx.x * 16, rank = p.rank;
    // Codes [HC][16][rank], 16-byte chunks XOR-swizzled by row within groups of 4 (a rank of 320 has 20
    // chunks); then lo [TOK][rank] BF16, 16-byte chunks XOR-swizzled by token.
    unsigned char * codes = smem + warp * 16 * rank;
    uint16_t *      acts  = (uint16_t *) (smem + HC * 16 * rank);
    const int       per   = rank / 16;  // chunks a row, and lanes' chunks 16 * per / 32

    uint4 w[UM_IT];
#pragma unroll
    for (int i = 0; i < UM_IT; ++i) {
        const int c = lane + i * 32;
        w[i] = c < 16 * per ?
                   __ldg((const uint4 *) (p.up + (int64_t) (warp * p.e + i0 + c / per) * rank) + c % per) :
                   make_uint4(0, 0, 0, 0);
    }
    // The down kernel's lo only after it.
    pdl_enter();
#pragma unroll
    for (int i = 0; i < UM_IT; ++i) {
        const int c = lane + i * 32;
        if (c < 16 * per) {
            const int r = c / per, ch = c % per;
            *(uint4 *) (codes + r * rank + (ch ^ (r & 3)) * 16) = w[i];
        }
    }
    for (int c = tid; c < TOK * rank / 4; c += HC * 32) {
        const int    t = c / (rank / 4), col = c % (rank / 4) * 4;
        const float4 l = t < p.n ? __ldg((const float4 *) (p.lo + (int64_t) t * rank + col)) :
                                   make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint32_t *   d = (uint32_t *) (acts + t * rank + ((col / 8) ^ (t & 7)) * 8 + col % 8);
        d[0] = bf16x2(l.x, l.y);
        d[1] = bf16x2(l.z, l.w);
    }
    __syncthreads();

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    }
    for (int ks = 0; ks < per; ++ks) {
        const auto pair = [&](int r, int col) {
            return e4m3x2_to_bf16x2(*(const uint16_t *) (codes + r * rank + ((col / 16) ^ (r & 3)) * 16 + col % 16));
        };
        const int      col  = ks * 16 + lid * 2;
        const uint32_t a[4] = { pair(gid, col), pair(gid + 8, col), pair(gid, col + 8), pair(gid + 8, col + 8) };
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int t = j * 8 + lane % 8, c8 = ks * 2 + lane / 8 % 2;
            mma16(acc[j], a, acts + t * rank + (c8 ^ (t & 7)) * 8);
        }
    }
    __syncthreads();
    // Stream c's fragment j at [c][j][lane][4], laid out as the down kernel's.
    float * frag = (float *) smem;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        *(float4 *) (frag + ((warp * NT + j) * 32 + lane) * 4) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    }
    __syncthreads();
    for (int o = tid; o < 16 * TOK; o += HC * 32) {
        const int r = o % 16, t = o / 16;
        if (t >= p.n) {
            continue;
        }
        const int     ln = (r % 8) * 4 + (t % 8) / 2, el = (r / 8) * 2 + t % 2, i = i0 + r;
        const int64_t at  = (int64_t) t * p.k + i;
        float         sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float gate = frag[((c * NT + t / 8) * 32 + ln) * 4 + el] * p.up_s[c * p.e + i];
            const float ga   = X != XN_READ ? __ldg(p.gamma + c * p.e + i) : 1.0f;
            sum += up_xn<X>(p, at + c * p.e, t, c, ga) * (1.0f / (1.0f + expf(-gate)));
        }
        p.dst[(int64_t) t * p.e + i] = p.scale * sum;
    }
#else
    __trap();
#endif
}

template <int NT, bool XB>
int launch_mma(const legion_hc_fp8 & p, cudaStream_t st) {
    constexpr int X = XB ? XN_BF16 : XN_READ;
    static std::atomic<int8_t> down_opt[GGML_CUDA_MAX_DEVICES], up_opt[GGML_CUDA_MAX_DEVICES];
    if (!legion_device::smem_opt_in(down_opt, hc_fp8_down_mma<NT, XB>, down_mma_smem(NT)) ||
        !legion_device::smem_opt_in(up_opt, hc_fp8_up_mma<NT, X>, up_mma_smem(NT, UM_MAX_RANK))) {
        return (int) cudaErrorInvalidValue;
    }
    launch_pdl(hc_fp8_down_mma<NT, XB>, dim3(p.rank / 16, p.k / DM_K), dim3(DM_THREADS), down_mma_smem(NT), st, p);
    launch_pdl(hc_fp8_up_mma<NT, X>, dim3(p.e / 16), dim3(HC * 32), up_mma_smem(NT, p.rank), st, p);
    return (int) cudaGetLastError();
}

template <bool XB>
int launch_mma_for(const legion_hc_fp8 & p, cudaStream_t st) {
    switch ((p.n + 7) / 8) {
        case 1: return launch_mma<1, XB>(p, st);
        case 2: return launch_mma<2, XB>(p, st);
        case 3: return launch_mma<3, XB>(p, st);
        default: return launch_mma<4, XB>(p, st);
    }
}

// The wide pair (`--hc-fp8-mma-max` past 32, #1456; steps of up to WIDE_MAX_TOK tokens): the 16-row
// pair above reads all of xn again for every 16 rows, which costs more with every token. Here a CTA
// takes 128 or 160 rows x 32 or 64 tokens, so xn is read twice.
// - `hc_fp8_down_wide<WR, TW, XB>`: WR x TW warps of 32 rows x 32 tokens, over one of WIDE_SPLIT slices of
//   the columns; its sums go to the node's tail.
// - `hc_fp8_down_sum`: adds the slices in order, the row scale and the activation, and writes lo as
//   BF16, the up kernel's operand.
// - `hc_fp8_up_wide<TW, X>`: 32 values i of the HC streams (a stream TW warps) x 32 TW tokens over the
//   whole rank; the gates meet in shared memory and the CTA writes the mix.
// The tiles, the split K with its own epilogue and the gates of all streams in one CTA are the design
// of vLLM's qwen4_exp mixer kernels (Apache-2.0, vllm/models/qwen4_exp/nvidia/ops/hc.py).
constexpr int WIDE_MAX_TOK = 128;
constexpr int WIDE_SPLIT   = 16;
constexpr int WK           = 64;  // columns a step

constexpr int down_wide_smem(int wr, int tw) {
    return 32 * wr * WK + 32 * tw * WK * 2;
}

constexpr int up_wide_smem(int tw) {
    // The step's operands, then (in their place) the gates.
    const int step = 32 * HC * WK + 32 * tw * WK * 2, gates = HC * 32 * 32 * tw * 4;
    return step > gates ? step : gates;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// A warp's products of one step: its 32 rows of codes at `codes`, its 32 tokens at `acts`.
__device__ __forceinline__ void wide_step(float (&acc)[2][4][4], const unsigned char * codes, const uint16_t * acts,
                                          int lane) {
    const int gid = lane / 4, lid = lane % 4;
#pragma unroll
    for (int ks = 0; ks < WK / 16; ++ks) {
        // (Rows two apart share a memory bank's line without the swizzle.)
        const auto pair = [&](int r, int col) {
            return e4m3x2_to_bf16x2(
                *(const uint16_t *) (codes + r * WK + ((col / 16) ^ ((r >> 1) & 3)) * 16 + col % 16));
        };
        const int col = ks * 16 + lid * 2;
        uint32_t  a[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int r = m * 16 + gid;
            a[m][0]     = pair(r, col);
            a[m][1]     = pair(r + 8, col);
            a[m][2]     = pair(r, col + 8);
            a[m][3]     = pair(r + 8, col + 8);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = j * 8 + lane % 8, c8 = ks * 2 + lane / 8 % 2;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                mma16(acc[m][j], a[m], acts + t * WK + (c8 ^ (t & 7)) * 8);
            }
        }
    }
}

__device__ __forceinline__ void store_codes(unsigned char * codes, int r, int ch, uint4 v) {
    *(uint4 *) (codes + r * WK + (ch ^ ((r >> 1) & 3)) * 16) = v;
}
#endif

// Grid (rank / (32 WR), WIDE_SPLIT, ceil(n / (32 TW))). XB: the streams from xnb.
template <int WR, int TW, bool XB>
__global__ void __launch_bounds__(WR * TW * 32) hc_fp8_down_wide(const legion_hc_fp8 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int T = WR * TW * 32;
    constexpr int CW = 4 / TW;                 // 16-byte chunks of codes a thread and step
    constexpr int XV = XB ? 8 : 4;             // values of xn in 16 bytes
    constexpr int XN = 32 * TW * WK / XV;      // 16-byte chunks of xn a step
    constexpr int CX = (XN + T - 1) / T;
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char * codes = smem;
    uint16_t *      acts  = (uint16_t *) (smem + 32 * WR * WK);
    const int       tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int       r0 = blockIdx.x * 32 * WR, t0 = blockIdx.z * 32 * TW;
    const int       slice = p.k / WIDE_SPLIT, k0 = blockIdx.y * slice, steps = slice / WK;

    uint4 w[2][CW], x[2][CX];
    const auto load_w = [&](int b, int s) {
#pragma unroll
        for (int i = 0; i < CW; ++i) {
            const int c = tid + i * T;
            w[b][i] = __ldg((const uint4 *) (p.down + (int64_t) (r0 + c / 4) * p.k + k0 + s * WK) + c % 4);
        }
    };
    const auto load_x = [&](int b, int s) {
#pragma unroll
        for (int i = 0; i < CX; ++i) {
            const int     c = tid + i * T, t = t0 + c / (WK / XV);
            const int64_t at = (int64_t) t * p.k + k0 + s * WK;
            x[b][i] = c < XN && t < p.n ?
                          __ldg((XB ? (const uint4 *) (p.xnb + at) : (const uint4 *) (p.xn + at)) + c % (WK / XV)) :
                          make_uint4(0, 0, 0, 0);
        }
    };
    const auto store = [&](int b) {
#pragma unroll
        for (int i = 0; i < CW; ++i) {
            const int c = tid + i * T;
            store_codes(codes, c / 4, c % 4, w[b][i]);
        }
#pragma unroll
        for (int i = 0; i < CX; ++i) {
            const int c = tid + i * T, t = c / (WK / XV), col = c % (WK / XV) * XV;
            if (c < XN) {
                uint32_t * d = (uint32_t *) (acts + t * WK + ((col / 8) ^ (t & 7)) * 8 + col % 8);
                if constexpr (XB) {
                    *(uint4 *) d = x[b][i];
                } else {
                    const float4 v = *(const float4 *) &x[b][i];
                    d[0]           = bf16x2(v.x, v.y);
                    d[1]           = bf16x2(v.z, v.w);
                }
            }
        }
    };
    // The first weights while the norm that writes xn still runs: no kernel writes them.
    load_w(0, 0);
    if (steps > 1) {
        load_w(1, 1);
    }
    pdl_enter();
    load_x(0, 0);
    if (steps > 1) {
        load_x(1, 1);
    }
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc[i / 16][i / 4 % 4][i % 4] = 0.0f;
    }
    const unsigned char * mine_w = codes + warp / TW * 32 * WK;
    const uint16_t *      mine_x = acts + warp % TW * 32 * WK;
    // Two steps in flight: each half stores the values that came, asks for the ones two steps on, and
    // multiplies.
    for (int s = 0; s < steps; s += 2) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (s + b < steps) {
                store(b);
                if (s + b + 2 < steps) {
                    load_w(b, s + b + 2);
                    load_x(b, s + b + 2);
                }
                __syncthreads();
                wide_step(acc, mine_w, mine_x, lane);
                __syncthreads();
            }
        }
    }
    // An m16n8 tile's values 0, 1 are row gid's at tokens 2 lid + 0, 1, values 2, 3 row gid + 8's.
    const int     pad = (p.n + 32 * TW - 1) / (32 * TW) * 32 * TW;
    const int     gid = lane / 4, lid = lane % 4;
    float * const out = p.part + (int64_t) blockIdx.y * p.rank * pad;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + warp / TW * 32 + m * 16 + gid, t = t0 + warp % TW * 32 + j * 8 + lid * 2;
            *(float2 *) (out + (int64_t) r * pad + t)       = make_float2(acc[m][j][0], acc[m][j][1]);
            *(float2 *) (out + (int64_t) (r + 8) * pad + t) = make_float2(acc[m][j][2], acc[m][j][3]);
        }
#else
    __trap();
#endif
}

constexpr int DS_ROWS = 64, DS_TOK = 32;

// Grid (rank / DS_ROWS, pad / DS_TOK): a thread adds two rows' slices at four tokens.
__global__ void __launch_bounds__(DS_ROWS / 2 * DS_TOK / 4) hc_fp8_down_sum(const legion_hc_fp8 p, const int pad) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_enter();
    const int r  = blockIdx.x * DS_ROWS + threadIdx.x / (DS_TOK / 4) * 2;
    const int t0 = blockIdx.y * DS_TOK + threadIdx.x % (DS_TOK / 4) * 4;
    if (t0 >= p.n) {
        return;
    }
    float4 v[WIDE_SPLIT][2];
#pragma unroll
    for (int s = 0; s < WIDE_SPLIT; ++s) {
        const float * at = p.part + ((int64_t) s * p.rank + r) * pad + t0;
        v[s][0]          = __ldg((const float4 *) at);
        v[s][1]          = __ldg((const float4 *) (at + pad));
    }
    float4 a = v[0][0], b = v[0][1];
#pragma unroll
    for (int s = 1; s < WIDE_SPLIT; ++s) {
        a.x += v[s][0].x, a.y += v[s][0].y, a.z += v[s][0].z, a.w += v[s][0].w;
        b.x += v[s][1].x, b.y += v[s][1].y, b.z += v[s][1].z, b.w += v[s][1].w;
    }
    const float  sa = p.down_s[r], sb = p.down_s[r + 1];
    const float  va[4] = { a.x, a.y, a.z, a.w }, vb[4] = { b.x, b.y, b.z, b.w };
    uint16_t *   lo = (uint16_t *) p.lo;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (t0 + i < p.n) {
            *(uint32_t *) (lo + (int64_t) (t0 + i) * p.rank + r) =
                bf16x2(legion_hc_lo_act(va[i] * sa, p.lo_scale, 0.0f), legion_hc_lo_act(vb[i] * sb, p.lo_scale, 0.0f));
        }
    }
#else
    __trap();
#endif
}

// Grid (e / 32, ceil(n / (32 TW))). X: where xn comes from.
template <int TW, int X>
__global__ void __launch_bounds__(HC * TW * 32) hc_fp8_up_wide(const legion_hc_fp8 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int T  = HC * TW * 32;
    constexpr int CW = 4 / TW;
    constexpr int CX = 32 * TW * (WK / 8) / T;  // 16-byte chunks of lo a thread and step
    static_assert(CX * T == 32 * TW * (WK / 8), "whole chunks a thread");
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char * codes = smem;
    uint16_t *      acts  = (uint16_t *) (smem + 32 * HC * WK);
    const int       tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int       i0 = blockIdx.x * 32, t0 = blockIdx.y * 32 * TW;
    const int       steps = p.rank / WK;

    uint4      w[2][CW], x[2][CX];
    const auto load_w = [&](int b, int s) {
#pragma unroll
        for (int i = 0; i < CW; ++i) {
            const int     c = tid + i * T, r = c / 4;
            const int64_t row = (int64_t) (r / 32) * p.e + i0 + r % 32;
            w[b][i]           = __ldg((const uint4 *) (p.up + row * p.rank + s * WK) + c % 4);
        }
    };
    const auto load_x = [&](int b, int s) {
#pragma unroll
        for (int i = 0; i < CX; ++i) {
            const int c = tid + i * T, t = t0 + c / (WK / 8);
            x[b][i] = t < p.n ? __ldg((const uint4 *) ((const uint16_t *) p.lo + (int64_t) t * p.rank + s * WK) +
                                      c % (WK / 8)) :
                                make_uint4(0, 0, 0, 0);
        }
    };
    const auto store = [&](int b) {
#pragma unroll
        for (int i = 0; i < CW; ++i) {
            const int c = tid + i * T;
            store_codes(codes, c / 4, c % 4, w[b][i]);
        }
#pragma unroll
        for (int i = 0; i < CX; ++i) {
            const int c = tid + i * T, t = c / (WK / 8), ch = c % (WK / 8);
            *(uint4 *) (acts + t * WK + (ch ^ (t & 7)) * 8) = x[b][i];
        }
    };
    load_w(0, 0);
    if (steps > 1) {
        load_w(1, 1);
    }
    pdl_enter();
    load_x(0, 0);
    if (steps > 1) {
        load_x(1, 1);
    }
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc[i / 16][i / 4 % 4][i % 4] = 0.0f;
    }
    const unsigned char * mine_w = codes + warp / TW * 32 * WK;
    const uint16_t *      mine_x = acts + warp % TW * 32 * WK;
    for (int s = 0; s < steps; s += 2) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (s + b < steps) {
                store(b);
                if (s + b + 2 < steps) {
                    load_w(b, s + b + 2);
                    load_x(b, s + b + 2);
                }
                __syncthreads();
                wide_step(acc, mine_w, mine_x, lane);
                __syncthreads();
            }
        }
    }
    // The gates [HC][32][32 TW] in the operands' place.
    float *   gates = (float *) smem;
    const int gid = lane / 4, lid = lane % 4;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = warp / TW * 32 + m * 16 + gid, t = warp % TW * 32 + j * 8 + lid * 2;
            *(float2 *) (gates + r * 32 * TW + t)       = make_float2(acc[m][j][0], acc[m][j][1]);
            *(float2 *) (gates + (r + 8) * 32 * TW + t) = make_float2(acc[m][j][2], acc[m][j][3]);
        }
    __syncthreads();
    // Eight outputs a thread, at one value i.
    const int i = tid % 32;
    float     sc[HC], ga[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        sc[c] = __ldg(p.up_s + c * p.e + i0 + i);
        ga[c] = X != XN_READ ? __ldg(p.gamma + c * p.e + i0 + i) : 1.0f;
    }
#pragma unroll
    for (int o = 0; o < 32 * 32 * TW / T; ++o) {
        const int t = tid / 32 + o * (T / 32);
        if (t0 + t < p.n) {
            const int64_t at  = (int64_t) (t0 + t) * p.k + i0 + i;
            float         sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float v    = up_xn<X>(p, at + c * p.e, t0 + t, c, ga[c]);
                const float gate = gates[(c * 32 + i) * 32 * TW + t] * sc[c];
                sum += v * (1.0f / (1.0f + expf(-gate)));
            }
            p.dst[(int64_t) (t0 + t) * p.e + i0 + i] = p.scale * sum;
        }
    }
#else
    __trap();
#endif
}

template <int WR, int TW, int X>
int launch_wide(const legion_hc_fp8 & p, cudaStream_t st) {
    constexpr bool XB = X != XN_READ;
    static std::atomic<int8_t> down_opt[GGML_CUDA_MAX_DEVICES], up_opt[GGML_CUDA_MAX_DEVICES];
    if (!legion_device::smem_opt_in(down_opt, hc_fp8_down_wide<WR, TW, XB>, down_wide_smem(WR, TW)) ||
        !legion_device::smem_opt_in(up_opt, hc_fp8_up_wide<TW, X>, up_wide_smem(TW))) {
        return (int) cudaErrorInvalidValue;
    }
    const int tiles = (p.n + 32 * TW - 1) / (32 * TW), pad = tiles * 32 * TW;
    launch_pdl(hc_fp8_down_wide<WR, TW, XB>, dim3(p.rank / (32 * WR), WIDE_SPLIT, tiles), dim3(WR * TW * 32),
               down_wide_smem(WR, TW), st, p);
    launch_pdl(hc_fp8_down_sum, dim3(p.rank / DS_ROWS, pad / DS_TOK), dim3(DS_ROWS / 2 * DS_TOK / 4), 0, st, p, pad);
    launch_pdl(hc_fp8_up_wide<TW, X>, dim3(p.e / 32, tiles), dim3(HC * TW * 32), up_wide_smem(TW), st, p);
    return (int) cudaGetLastError();
}

template <int X>
int launch_wide_for(const legion_hc_fp8 & p, bool five, cudaStream_t st) {
    if (p.n <= 64) {
        return five ? launch_wide<5, 1, X>(p, st) : launch_wide<4, 1, X>(p, st);
    }
    return five ? launch_wide<5, 2, X>(p, st) : launch_wide<4, 2, X>(p, st);
}

}  // namespace

int legion_hc_fp8_mma_supported(void) {
    return legion_device::compute_capability() >= 80 && legion_device::sm80_code(hc_fp8_down_mma<1, false>) ? 1 : 0;
}

extern "C" int legion_hc_fp8_mix_launch(const legion_hc_fp8 * p, void * stream) {
    if (p->mma == 2) {
        const bool five = p->rank % 160 == 0;
        if (p->k != HC * p->e || p->k <= 0 || p->k % (WIDE_SPLIT * WK) != 0 || p->e % 32 != 0 || p->rank <= 0 ||
            p->rank % WK != 0 || (!five && p->rank % 128 != 0) || p->n < 1 || p->n > WIDE_MAX_TOK) {
            return (int) cudaErrorInvalidValue;
        }
        const auto st = (cudaStream_t) stream;
        if (p->xnb == nullptr) {
            return launch_wide_for<XN_READ>(*p, five, st);
        }
        return p->res16 != 0 ? launch_wide_for<XN_BF16>(*p, five, st) : launch_wide_for<XN_F32>(*p, five, st);
    }
    if (p->mma != 0) {
        if (p->k != HC * p->e || p->k <= 0 || p->k % DM_K != 0 || p->e % 16 != 0 || p->rank < 64 ||
            p->rank % 64 != 0 || p->rank > UM_MAX_RANK || p->n < 1 || p->n > MMA_MAX_TOK ||
            (p->xnb != nullptr) != (p->res16 != 0)) {
            return (int) cudaErrorInvalidValue;
        }
        const auto st = (cudaStream_t) stream;
        return p->res16 != 0 ? launch_mma_for<true>(*p, st) : launch_mma_for<false>(*p, st);
    }
    if (p->k < 16 || p->k % 16 != 0 || p->k != HC * p->e || p->rank < 8 || p->rank % 8 != 0 ||
        p->rank > UP_IT * 256 || p->rank % DOWN_ROWS != 0 || p->n < 1 || p->n > MAX_TOK) {
        return (int) cudaErrorInvalidValue;
    }
    const auto st = (cudaStream_t) stream;
    switch (p->n) {
        case 1: launch<1>(*p, st); break;
        case 2: launch<2>(*p, st); break;
        case 3: launch<3>(*p, st); break;
        case 4: launch<4>(*p, st); break;
        case 5: launch<5>(*p, st); break;
        case 6: launch<6>(*p, st); break;
        case 7: launch<7>(*p, st); break;
        default: launch<8>(*p, st); break;
    }
    return (int) cudaGetLastError();
}
