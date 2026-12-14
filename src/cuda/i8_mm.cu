// Int8-row matmuls (src/model/i8_mm.rs, whose CPU reference defines them): y = W x for a weight
// stored as int8 codes with one FP32 scale per output row, the form Basalt's packs store their
// dense projections and head in (Basalt, github.com/jesdga95/basalt, MIT, Jesús Gulfo:
// include/basalt/prefill/i8_gemm.hpp). Kernel bodies only: the Rust side launches them with
// cudaLaunchKernel (legion_i8_mm_kernels below).
//
// Layouts (ggml order, dim 0 fastest):
// - w:      int8 [k, m], row j (k bytes) is output j's codes; wscale F32 [m]
// - x:      F32 [k, n], token t's k values x_ld floats apart (the GEMV)
// - xq, xs: token t's int8 codes at xq + t * k and its scale xs[t] (the GEMMs, from i8_quant)
// - dst:    F32 [m, n], contiguous
//
// - i8_quant: Basalt's activation rows (i8_rows.cuh): per token s = amax / 127, codes
//   q = rint(x * (127 / amax)) clamped to +-127 (0 for an all-zero token).
// - i8_gemv<N> (1-8 tokens, decode): memory-bound, F32 activations as they are. One warp per
//   output row; each lane converts 16 codes (one 128-bit load) to F32 (exact, a byte permute and an add) and multiplies them
//   with the matching activations of every token, summing in F32; a warp reduction ends the row,
//   times the row's scale.
// - i8_gemm_skinny<BN> (9-64 tokens) and i8_gemm<C> (more): W8A8 on the int8 tensor cores,
//   mma.sync m16n8k32 s8 x s8 -> s32 (sm_80+), the tile loops of fp8_mm.cu's E4M3 GEMMs
//   (sm89/fp8_mm.cuh: fp8_gemm8_skinny, fp8_gemm8) with integer sums. Every output sums the
//   whole k exactly in int32 and is scaled once, (float) sum * xs[t] * wscale[j] (Basalt's
//   epilogue order), so its bits depend neither on the token count nor on the tile.
// - K-group activations (#1392 part 5, `legion serve --i8-act-group 32|64|128`, opt-in): the
//   quantizations give every group of G values of a token its own scale (group g of token t at
//   xs[g * n + t]); the GEMMs stage each K step's scales in shared memory with its codes and fold
//   each output's exact int32 sum over min(G, 64) bytes of K into F32 sums with that fold's group
//   scale, in K order, then scale by the row's at the end (as the CPU reference does, so the
//   bits again depend on neither the token count nor the tile).

#include <cstdint>

extern "C" {

// `Params` in src/model/i8_mm.rs.
struct legion_i8_mm {
    const int8_t * w;       // [k, m] codes
    const float *  wscale;  // [m]
    const float *  x;       // GEMV: F32 [k, n], columns x_ld floats apart
    const int8_t * xq;      // GEMMs: codes [k, n]
    const float *  xs;      // GEMMs: scales [n]
    float *        dst;     // [m, n]
    int64_t        k, m, n, x_ld;
    // The GEMV only: up to two more weights of the same k read the same activations, their
    // rows after w's (m_more 0: none); each output [m_i, n] follows the one before in dst.
    const int8_t * w_more[2];
    const float *  wscale_more[2];
    int64_t        m_more[2];
    // The quantization and the grouped GEMMs (#1392 part 5, `legion serve --i8-act-group`): the
    // activations' K-group size, 32, 64 or 128 (0: one scale a token).
    int64_t        group;
};

// `GateParams` in src/model/i8_mm.rs: value i of token t of an operand at
// t * ld + (i / run) * stride + i % run (floats).
struct legion_i8_gate {
    const float * x;
    const float * g;
    int8_t *      q;        // codes [k, n], then the F32 scales [n]
    float *       s;
    int64_t       k, n;
    int64_t       x_ld, x_run, x_stride, g_ld, g_run, g_stride;
    int64_t       group;    // as legion_i8_mm's
};

}  // extern "C"

namespace {

// ---- activations ----

constexpr int QT = 256;

// K-group rows (#1392 part 5, group G of 32, 64 or 128 values): each group of a token's k values
// gets its own scale amax / 127 and codes as i8_quant's, the scale of group g of token t at
// xs[g * n + t]. Warp w of the token's CTA takes groups w, w + 8, ..., each lane G / 32
// consecutive values of v (global or shared memory).
__device__ __forceinline__ void quant_groups(const float * v, int8_t * q, float * xs, int64_t k, int64_t n,
                                             int64_t t, int G) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int per = G / 32;
    for (int64_t g = warp; g < k / G; g += QT / 32) {
        const int64_t i0 = g * G + lane * per;
        float vals[4];
        float a = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            if (r < per) {
                vals[r] = v[i0 + r];
                a = fmaxf(a, fabsf(vals[r]));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
        }
        const float inv = a > 0.0f ? __fdiv_rn(127.0f, a) : 0.0f;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            if (r < per) {
                q[i0 + r] = (int8_t) max(-127, min(127, __float2int_rn(__fmul_rn(vals[r], inv))));
            }
        }
        if (lane == 0) {
            xs[g * n + t] = __fdiv_rn(a, 127.0f);
        }
    }
}

// One CTA per token: pass 1 the amax (max is exact, any order), pass 2 the codes, 4 a step.
// DOT (#1392, i8_quant_dot: a MoE layer's shared-expert gate logit from the same read of x): first
// x . w per token into dst[t], w the F32 [k] vector at wscale, as ggml-cuda's
// mul_mat_vec_f<float, float, 1, 256> computes mul_mat(w [k, 1], x) (fp8_act.cu's plain_dot: thread
// tid's float2 pairs tid, tid + 256, ... each a fused multiply-add, warp sums, then the eight warp
// sums in 32 zeroed slots reduced by warp 0). The host takes it only where ggml's block for k is 256.
template <bool DOT = false> __global__ void __launch_bounds__(QT) i8_quant(const legion_i8_mm p) {
    const int64_t t = blockIdx.x;
    const float * x = p.x + t * p.x_ld;
    int8_t * q = const_cast<int8_t *>(p.xq) + t * p.k;
    __shared__ float red[QT / 32];
    if constexpr (DOT) {
        static_assert(QT == 256, "ggml's 256-thread mul_mat_vec_f block");
        __shared__ float s_dot[32];
        const int tid = threadIdx.x;
        if (tid < 32) {
            s_dot[tid] = 0.0f;
        }
        __syncthreads();
        const float2 * x2 = (const float2 *) x;
        const float2 * w2 = (const float2 *) p.wscale;
        float acc = 0.0f;
        for (int64_t c2 = tid; c2 < p.k / 2; c2 += QT) {
            const float2 u = x2[c2];
            const float2 v = w2[c2];
            acc = fmaf(u.x, v.x, acc);
            acc = fmaf(u.y, v.y, acc);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xffffffff, acc, o, 32);
        }
        s_dot[tid / 32] = acc;
        __syncthreads();
        if (tid < 32) {
            acc = s_dot[tid];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc += __shfl_xor_sync(0xffffffff, acc, o, 32);
            }
            if (tid == 0) {
                p.dst[t] = acc;
            }
        }
    }
    if (p.group > 0) {
        quant_groups(x, q, const_cast<float *>(p.xs), p.k, p.n, t, (int) p.group);
        return;
    }
    float a = 0.0f;
    for (int64_t i = threadIdx.x; i < p.k; i += QT) {
        a = fmaxf(a, fabsf(x[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    }
    if (threadIdx.x % 32 == 0) {
        red[threadIdx.x / 32] = a;
    }
    __syncthreads();
    a = red[0];
#pragma unroll
    for (int w = 1; w < QT / 32; w++) {
        a = fmaxf(a, red[w]);
    }
    const float inv = a > 0.0f ? __fdiv_rn(127.0f, a) : 0.0f;
    for (int64_t i = (int64_t) threadIdx.x * 4; i < p.k; i += QT * 4) {
        char4 c;
        c.x = (signed char) max(-127, min(127, __float2int_rn(__fmul_rn(x[i], inv))));
        c.y = (signed char) max(-127, min(127, __float2int_rn(__fmul_rn(x[i + 1], inv))));
        c.z = (signed char) max(-127, min(127, __float2int_rn(__fmul_rn(x[i + 2], inv))));
        c.w = (signed char) max(-127, min(127, __float2int_rn(__fmul_rn(x[i + 3], inv))));
        *(char4 *) (q + i) = c;
    }
    if (threadIdx.x == 0) {
        const_cast<float *>(p.xs)[t] = __fdiv_rn(a, 127.0f);
    }
}

// x . sigmoid(g) as i8_quant's per-token rows, in one pass: a CTA per token holds the token's
// gated values in shared memory (k floats) for the amax, then writes the codes. The values are
// those of ggml's ops (sigmoid, mul).
__device__ __forceinline__ int64_t at_run(int64_t i, int64_t run, int64_t stride) {
    return (i / run) * stride + i % run;
}

__global__ void __launch_bounds__(QT) i8_gate(const legion_i8_gate p) {
    extern __shared__ float v[];
    __shared__ float red[QT / 32];
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float * x = p.x + t * p.x_ld;
    const float * g = p.g + t * p.g_ld;
    float a = 0.0f;
    for (int64_t i = threadIdx.x; i < p.k; i += QT) {
        const float y = x[at_run(i, p.x_run, p.x_stride)] *
                        (1.0f / (1.0f + expf(-g[at_run(i, p.g_run, p.g_stride)])));
        v[i] = y;
        a = fmaxf(a, fabsf(y));
    }
    if (p.group > 0) {
        __syncthreads();
        quant_groups(v, p.q + t * p.k, p.s, p.k, p.n, t, (int) p.group);
        return;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    }
    if (lane == 0) {
        red[warp] = a;
    }
    __syncthreads();
    a = red[0];
#pragma unroll
    for (int w = 1; w < QT / 32; w++) {
        a = fmaxf(a, red[w]);
    }
    const float inv = a > 0.0f ? __fdiv_rn(127.0f, a) : 0.0f;
    int8_t * q = p.q + t * p.k;
    for (int64_t i = threadIdx.x; i < p.k; i += QT) {
        q[i] = (int8_t) max(-127, min(127, __float2int_rn(__fmul_rn(v[i], inv))));
    }
    if (threadIdx.x == 0) {
        p.s[t] = __fdiv_rn(a, 127.0f);
    }
}

// ---- few tokens: the F32 GEMV ----

// Code i of a word (biased: word ^ 0x80808080) as an exact float: one byte permute builds the
// float 2^23 + 128 + code, one add removes 2^23 + 128 (cheaper than an int-to-float conversion,
// which runs at a quarter of the FMA rate).
__device__ __forceinline__ float s8(uint32_t biased, int i) {
    return __int_as_float((int) __byte_perm(biased, 0x4Bu, 0x4550u | (uint32_t) i)) - 8388736.0f;
}

template <int N>
__global__ void __launch_bounds__(128) i8_gemv(const legion_i8_mm p) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int64_t row = (int64_t) blockIdx.x * 4 + warp;
    // The weight this row is of, its row, scales and outputs.
    const int8_t * wb = p.w;
    const float * sc = p.wscale;
    float * out = p.dst;
    int64_t m = p.m;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        if (row >= m) {
            row -= m;
            out += m * p.n;
            wb = p.w_more[j];
            sc = p.wscale_more[j];
            m = p.m_more[j];
        }
    }
    if (row >= m) {
        return;
    }
    const int8_t * w = wb + row * p.k;
    float acc[N];
#pragma unroll
    for (int t = 0; t < N; t++) {
        acc[t] = 0.0f;
    }
    // GU chunks of 16 codes a lane at a time, all their loads issued before the math (a row of
    // 2,048 codes is one group: four 16-byte loads in flight a lane instead of one).
    constexpr int GU = 4;
    for (int64_t g0 = (int64_t) lane * 16; g0 < p.k; g0 += GU * 32 * 16) {
        uint4 raw[GU];
#pragma unroll
        for (int u = 0; u < GU; u++) {
            const int64_t k0 = g0 + u * 32 * 16;
            raw[u] = k0 < p.k ? __ldg((const uint4 *) (w + k0)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < GU; u++) {
            const int64_t k0 = g0 + u * 32 * 16;
            if (k0 >= p.k) {
                break;
            }
            const uint32_t words[4] = { raw[u].x ^ 0x80808080u, raw[u].y ^ 0x80808080u, raw[u].z ^ 0x80808080u,
                                         raw[u].w ^ 0x80808080u };
            float wf[16];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                wf[i] = s8(words[i / 4], i % 4);
            }
#pragma unroll
            for (int t = 0; t < N; t++) {
                const float4 * xv = (const float4 *) (p.x + t * p.x_ld + k0);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float4 v = __ldg(xv + i);
                    acc[t] += wf[4 * i] * v.x + wf[4 * i + 1] * v.y + wf[4 * i + 2] * v.z + wf[4 * i + 3] * v.w;
                }
            }
        }
    }
    const float ws = sc[row];
#pragma unroll
    for (int t = 0; t < N; t++) {
        float s = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_xor_sync(0xffffffff, s, o);
        }
        if (lane == 0) {
            out[t * m + row] = s * ws;
        }
    }
}

// ---- tensor cores (sm_80+) ----

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async16(void * smem, const void * gmem, bool valid) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    const int n = valid ? 16 : 0;  // 0: fill with zeros
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async4(void * smem, const void * gmem, bool valid) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    const int n = valid ? 4 : 0;  // 0: fill with zeros
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

// K-group activations (#1392 part 5): each output's exact int32 sum over FW bytes of K (one fold,
// FW = min(G, 64): 1 or 2 mmas), folded into F32 sums in K order, acc = fmaf((float) sum, s, acc)
// with s the fold's group scale of the output's token. The int sums start from the bits of
// 1.5 * 2^23, so each read as a float is 1.5 * 2^23 + sum exactly (|sum| <= 64 * 127 * 127 <
// 2^22) and one exact subtraction gives (float) sum without an int-to-float conversion (the trick
// of src/cuda/q40_mm.cu).
constexpr int MAGIC_I = 0x4B400000;
constexpr float MAGIC_F = 12582912.0f;

__device__ __forceinline__ void fold(float (&acc)[4], int (&d)[4], float s0, float s1) {
    acc[0] = fmaf(__int_as_float(d[0]) - MAGIC_F, s0, acc[0]);
    acc[1] = fmaf(__int_as_float(d[1]) - MAGIC_F, s1, acc[1]);
    acc[2] = fmaf(__int_as_float(d[2]) - MAGIC_F, s0, acc[2]);
    acc[3] = fmaf(__int_as_float(d[3]) - MAGIC_F, s1, acc[3]);
    d[0] = d[1] = d[2] = d[3] = MAGIC_I;
}
#endif

// The fold width of K groups of g values.
constexpr int fold_width(int g) {
    return g < 64 ? g : 64;
}

// One output: the exact int32 sum times the token's scale, then the row's.
__device__ __forceinline__ float i8_out(const legion_i8_mm & p, int sum, int64_t row, int64_t tok) {
    return (float) sum * p.xs[tok] * p.wscale[row];
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// A K step's group scales into shared memory with its codes (K-group activations): sc[f * BN + t]
// the scale of fold f of the step (K bytes k0 + f * FW ..) of token n0 + t, 0 past the tokens.
template <int BN, int BK, int FW, int T>
__device__ __forceinline__ void load_scales(const legion_i8_mm & p, float * sc, int64_t k0, int64_t n0, int lg) {
#pragma unroll
    for (int i = 0; i < (BN * (BK / FW) + T - 1) / T; i++) {
        const int c = threadIdx.x + i * T;
        if (c < BN * (BK / FW)) {
            const int f = c / BN, t = c % BN;
            const int64_t tok = n0 + t;
            const float * src = p.xs + ((k0 + f * FW) >> lg) * p.n + (tok < p.n ? tok : 0);
            cp_async4(sc + c, src, tok < p.n);
        }
    }
}
#endif

// The tile order of fp8_mm.cu's GEMMs (sm80/fp8_mm.cuh, grouped_tile): plain where the
// activations fit L2, else groups of 8 row tiles that share their token tiles.
__device__ __forceinline__ void grouped_tile(int64_t x_bytes, int64_t & row_tile, int64_t & tok_tile) {
    constexpr int64_t GROUPED_X_BYTES = 16 << 20;
    if (x_bytes <= GROUPED_X_BYTES) {
        row_tile = blockIdx.y;
        tok_tile = blockIdx.x;
        return;
    }
    constexpr int GROUP_M = 8;
    const int tiles_n = (int) gridDim.x, tiles_m = (int) gridDim.y;
    const int pid = (int) blockIdx.y * tiles_n + (int) blockIdx.x, in_group = GROUP_M * tiles_n;
    const int first_m = pid / in_group * GROUP_M;
    const int group = min(tiles_m - first_m, GROUP_M);
    row_tile = first_m + pid % in_group % group;
    tok_tile = pid % in_group / group;
}

// 9-64 tokens: W warps of 16 weight rows each over all BN tokens per CTA, K steps of 128 bytes
// through STAGES cp.async stages (fp8_gemm8_skinny's loop).
namespace sk {
constexpr int BK = 128, LD = BK + 16, W = 4, STAGES = 4;
// FW: K-group activations' fold width (0: per-token scales), whose scales follow the stages.
template <int BN, int FW = 0> constexpr int smem() {
    return STAGES * (16 * W + BN) * LD + (FW ? STAGES * BN * (BK / FW) * 4 : 0);
}
}  // namespace sk

template <int BN, int FW = 0>
__global__ void __launch_bounds__(32 * sk::W) i8_gemm_skinny(const legion_i8_mm p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace sk;
    constexpr int BM = 16 * W, T = 32 * W, NT = BN / 8;
    constexpr int STAGE = (BM + BN) * LD;
    constexpr int WCH = BM * BK / 16 / T, XCH = (BN * BK / 16 + T - 1) / T;
    extern __shared__ __align__(16) unsigned char smem[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int64_t m0 = (int64_t) blockIdx.x * BM, n0 = (int64_t) blockIdx.y * BN;
    const int64_t steps = p.k / BK;
    float * scales = (float *) (smem + STAGES * STAGE);
    const int lg = FW ? __ffs((int) p.group) - 1 : 0;

    auto load = [&](int64_t step, int stage) {
        unsigned char * ws = smem + stage * STAGE;
        unsigned char * xs = ws + BM * LD;
        const int64_t k0 = step * BK;
#pragma unroll
        for (int i = 0; i < WCH; i++) {
            const int c = threadIdx.x + i * T;
            const int r = c / (BK / 16), col = c % (BK / 16) * 16;
            const int64_t row = m0 + r;
            cp_async16(ws + r * LD + col, p.w + (row < p.m ? row : 0) * p.k + k0 + col, row < p.m);
        }
#pragma unroll
        for (int i = 0; i < XCH; i++) {
            const int c = threadIdx.x + i * T;
            if (c < BN * BK / 16) {
                const int t = c / (BK / 16), col = c % (BK / 16) * 16;
                const int64_t tok = n0 + t;
                cp_async16(xs + t * LD + col, p.xq + (tok < p.n ? tok : 0) * p.k + k0 + col, tok < p.n);
            }
        }
        if constexpr (FW > 0) {
            load_scales<BN, BK, FW, T>(p, scales + stage * BN * (BK / FW), k0, n0, lg);
        }
    };

    // FW: acc holds the current fold's int sums (from MAGIC_I), facc the F32 sums.
    constexpr int A0 = FW ? MAGIC_I : 0;
    int acc[NT][4];
    float facc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = A0;
        facc[j][0] = facc[j][1] = facc[j][2] = facc[j][3] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < steps) {
            load(s, s);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int64_t step = 0; step < steps; step++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2));
        __syncthreads();
        const int64_t next = step + STAGES - 1;
        if (next < steps) {
            load(next, (int) (next % STAGES));
        }
        asm volatile("cp.async.commit_group;\n" ::);
        const unsigned char * ws = smem + (step % STAGES) * STAGE;
        const unsigned char * xs = ws + BM * LD;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 32) {
            uint32_t a[4];
            {
                const unsigned char * src = ws + (warp * 16 + lane % 16) * LD + kk + (lane / 16) * 16;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(src);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                    : "r"(addr));
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
                uint32_t b[2];
                const unsigned char * src = xs + (j * 8 + lane % 8) * LD + kk + ((lane / 8) % 2) * 16;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(src);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b[0]), "=r"(b[1])
                    : "r"(addr));
                mma_s8(acc[j], a, b[0], b[1]);
            }
            if constexpr (FW > 0) {
                if ((kk + 32) % FW == 0) {
                    const float * sc = scales + (step % STAGES) * BN * (BK / FW) + kk / FW * BN;
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const int t = j * 8 + (lane % 4) * 2;
                        fold(facc[j], acc[j], sc[t], sc[t + 1]);
                    }
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

    const int64_t r0 = m0 + warp * 16 + lane / 4;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int64_t t0 = n0 + j * 8 + (lane % 4) * 2;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int64_t row = r0 + (e / 2) * 8, tok = t0 + e % 2;
            if (row < p.m && tok < p.n) {
                p.dst[tok * p.m + row] = FW ? facc[j][e] * p.wscale[row] : i8_out(p, acc[j][e], row, tok);
            }
        }
    }
#else
    __trap();
#endif
}

// More tokens: 64 * WM rows x 128 tokens per CTA, 8 warps as WM x (8 / WM) of 64 rows x
// 128 / (8 / WM) tokens, K steps of BK bytes through STAGES cp.async stages, each row's 16-byte
// chunks XOR-swizzled (fp8_mm.cu's a8::Cfg with SWZ, fp8_gemm8's loop).
template <int WM_, int STAGES_, int BK_> struct Cfg {
    static constexpr int WM = WM_, STAGES = STAGES_, BK = BK_, WN = 8 / WM, BN = 128;
    static constexpr int TM = 64 * WM, CH = BK / 16, LD = BK;
    static constexpr int TSTAGE = (TM + BN) * LD, SMEM = STAGES * TSTAGE;
    // With K-group activations of fold width FW: their scales after the stages.
    static constexpr int smem(int fw) { return SMEM + (fw ? STAGES * BN * (BK / fw) * 4 : 0); }
    static __device__ __forceinline__ int off(int row, int chunk) {
        return row * LD + (chunk ^ (row / (128 / BK) % CH)) * 16;
    }
};
using Narrow = Cfg<2, 3, 64>;  // 128 x 128, 48 KiB
using Wide = Cfg<4, 2, 128>;   // 256 x 128, 96 KiB

template <class C, int FW = 0>
__global__ void __launch_bounds__(256) i8_gemm(const legion_i8_mm p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BN = C::BN, BK = C::BK, LD = C::LD, STAGES = C::STAGES, CH = C::CH;
    constexpr int WN = C::WN, NJ = BN / 8 / WN, TM = C::TM;
    constexpr int TSTAGE = C::TSTAGE;
    extern __shared__ __align__(16) unsigned char smem[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = warp / WN, wn = warp % WN;
    int64_t tm, tn;
    grouped_tile(p.n * p.k, tm, tn);
    const int64_t m0 = tm * TM, n0 = tn * BN;
    const int64_t steps = p.k / BK;
    float * scales = (float *) (smem + STAGES * TSTAGE);
    const int lg = FW ? __ffs((int) p.group) - 1 : 0;

    auto load = [&](int64_t step, int stage) {
        unsigned char * ws = smem + stage * TSTAGE;
        unsigned char * xs = ws + TM * LD;
        const int64_t k0 = step * BK;
#pragma unroll
        for (int i = 0; i < (TM + BN) * CH / 256; i++) {
            const int c = threadIdx.x + i * 256;
            if (i < TM * CH / 256) {
                const int r = c / CH, ch = c % CH;
                const int64_t row = m0 + r;
                cp_async16(ws + C::off(r, ch), p.w + (row < p.m ? row : 0) * p.k + k0 + ch * 16, row < p.m);
            } else {
                const int t = (c - TM * CH) / CH, ch = c % CH;
                const int64_t tok = n0 + t;
                cp_async16(xs + C::off(t, ch), p.xq + (tok < p.n ? tok : 0) * p.k + k0 + ch * 16, tok < p.n);
            }
        }
        if constexpr (FW > 0) {
            load_scales<BN, BK, FW, 256>(p, scales + stage * BN * (BK / FW), k0, n0, lg);
        }
    };

    // FW: acc holds the current fold's int sums (from MAGIC_I), facc the F32 sums.
    constexpr int A0 = FW ? MAGIC_I : 0;
    int acc[4][NJ][4];
    float facc[4][NJ][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                acc[i][j][e] = A0;
                facc[i][j][e] = 0.0f;
            }

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < steps) {
            load(s, s);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int64_t step = 0; step < steps; step++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2));
        __syncthreads();
        const int64_t next = step + STAGES - 1;
        if (next < steps) {
            load(next, (int) (next % STAGES));
        }
        asm volatile("cp.async.commit_group;\n" ::);
        const unsigned char * ws = smem + (step % STAGES) * TSTAGE;
        const unsigned char * xs = ws + TM * LD;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 32) {
            uint32_t a[4][4], b[NJ][2];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned char * src = ws + C::off(wm * 64 + i * 16 + lane % 16, kk / 16 + lane / 16);
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(src);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                    : "r"(addr));
            }
#pragma unroll
            for (int j = 0; j < NJ / 2; j++) {
                const int tok = wn * NJ * 8 + j * 16 + lane % 8 + (lane / 16) * 8;
                const unsigned char * src = xs + C::off(tok, kk / 16 + (lane / 8) % 2);
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(src);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b[2 * j][0]), "=r"(b[2 * j][1]), "=r"(b[2 * j + 1][0]), "=r"(b[2 * j + 1][1])
                    : "r"(addr));
            }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mma_s8(acc[i][j], a[i], b[j][0], b[j][1]);
            if constexpr (FW > 0) {
                if ((kk + 32) % FW == 0) {
                    const float * sc = scales + (step % STAGES) * BN * (BK / FW) + kk / FW * BN;
#pragma unroll
                    for (int j = 0; j < NJ; j++) {
                        const int t = wn * NJ * 8 + j * 8 + (lane % 4) * 2;
                        const float s0 = sc[t], s1 = sc[t + 1];
#pragma unroll
                        for (int i = 0; i < 4; i++) fold(facc[i][j], acc[i][j], s0, s1);
                    }
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int64_t r0 = m0 + wm * 64 + i * 16 + lane / 4;
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            const int64_t t0 = n0 + wn * NJ * 8 + j * 8 + (lane % 4) * 2;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int64_t row = r0 + (e / 2) * 8, tok = t0 + e % 2;
                if (row < p.m && tok < p.n) {
                    p.dst[tok * p.m + row] =
                        FW ? facc[i][j][e] * p.wscale[row] : i8_out(p, acc[i][j][e], row, tok);
                }
            }
        }
    }
#else
    __trap();
#endif
}

}  // namespace

// The kernels as the CUDA runtime knows them (their host stubs), for Rust's cudaLaunchKernel
// (src/model/i8_mm.rs, `K_*`): the quantization, the GEMV for 1-8 tokens, the skinny GEMM for
// 16, 32 and 64 tokens a CTA, the 128 x 128 and 256 x 128 GEMMs, the gate's quantization and the
// quantization with the gate logit (#1392), then the skinny and 128 x 128 GEMMs on K-group
// activations folded every 32 bytes (groups of 32), then every 64 (groups of 64 and 128) (#1392
// part 5, `--i8-act-group`; the 256 x 128 tile's F32 sums spill there).
extern "C" const void * const legion_i8_mm_kernels[24] = {
    reinterpret_cast<const void *>(&i8_quant<false>),
    reinterpret_cast<const void *>(&i8_gemv<1>),
    reinterpret_cast<const void *>(&i8_gemv<2>),
    reinterpret_cast<const void *>(&i8_gemv<3>),
    reinterpret_cast<const void *>(&i8_gemv<4>),
    reinterpret_cast<const void *>(&i8_gemv<5>),
    reinterpret_cast<const void *>(&i8_gemv<6>),
    reinterpret_cast<const void *>(&i8_gemv<7>),
    reinterpret_cast<const void *>(&i8_gemv<8>),
    reinterpret_cast<const void *>(&i8_gemm_skinny<16>),
    reinterpret_cast<const void *>(&i8_gemm_skinny<32>),
    reinterpret_cast<const void *>(&i8_gemm_skinny<64>),
    reinterpret_cast<const void *>(&i8_gemm<Narrow>),
    reinterpret_cast<const void *>(&i8_gemm<Wide>),
    reinterpret_cast<const void *>(&i8_gate),
    reinterpret_cast<const void *>(&i8_quant<true>),
    reinterpret_cast<const void *>(&i8_gemm_skinny<16, 32>),
    reinterpret_cast<const void *>(&i8_gemm_skinny<32, 32>),
    reinterpret_cast<const void *>(&i8_gemm_skinny<64, 32>),
    reinterpret_cast<const void *>(&i8_gemm<Narrow, 32>),
    reinterpret_cast<const void *>(&i8_gemm_skinny<16, 64>),
    reinterpret_cast<const void *>(&i8_gemm_skinny<32, 64>),
    reinterpret_cast<const void *>(&i8_gemm_skinny<64, 64>),
    reinterpret_cast<const void *>(&i8_gemm<Narrow, 64>),
};

// Dynamic shared memory of the GEMMs (the same order, from the skinny ones).
extern "C" const int legion_i8_mm_smem[13] = {
    sk::smem<16>(),     sk::smem<32>(),     sk::smem<64>(),     Narrow::SMEM,       Wide::SMEM,
    sk::smem<16, 32>(), sk::smem<32, 32>(), sk::smem<64, 32>(), Narrow::smem(32),
    sk::smem<16, 64>(), sk::smem<32, 64>(), sk::smem<64, 64>(), Narrow::smem(64),
};
