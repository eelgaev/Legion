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
// - i8_gemv_sx<N, R> (4-8 tokens, #1394): i8_gemv_rows with the activations in shared memory,
//   the same sums.
// - i8_gemm_skinny<BN> (9-64 tokens) and i8_gemm<C> (more): W8A8 on the int8 tensor cores,
//   mma.sync m16n8k32 s8 x s8 -> s32 (sm_80+), the tile loops of fp8_mm.cu's E4M3 GEMMs
//   (sm89/fp8_mm.cuh: fp8_gemm8_skinny, fp8_gemm8) with integer sums. Every output sums the
//   whole k exactly in int32 and is scaled once, (float) sum * xs[t] * wscale[j] (Basalt's
//   epilogue order), so its bits depend neither on the token count nor on the tile.
// - i8_gemm_few<NT, KS> (up to 32 tokens, #1394): the same W8A8 sums, mma.sync fed from registers,
//   a warp per 16 rows, no shared memory (verify steps).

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
};

// `TmaParams` in src/model/i8_mm.rs: the GEMM fed by TMA (sm90/i8_gemm_tma.cuh, #1392). The
// tensor maps (CUtensorMap, 128 opaque bytes) of the activation codes [n][k] in boxes of 128
// bytes x BT tokens and of the weight codes [m][k] in boxes of 128 bytes x BR rows, both in the
// 128-byte swizzle; m a multiple of BR, k of 128.
struct alignas(64) legion_i8_tma_map {
    unsigned long long w[16];
};

struct alignas(64) legion_i8_tma {
    legion_i8_tma_map x;
    legion_i8_tma_map w;
    const float *     xs;      // [n]
    const float *     wscale;  // [m]
    float *           dst;     // [m, n]
    int               m, n, k_tiles, tok_tiles, tiles;
    int               row_tiles;
    int               group;    // row tiles a raster group (0: every token tile of a row tile, then the next)
};

}  // extern "C"

namespace {

// ---- activations ----

constexpr int QT = 256;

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

// i8_gemv<N> with R rows a warp (2-8 tokens, #1394): the activations each lane loads serve R rows
// instead of one, so their re-reads through L1 (N float4 loads per 16 codes a row) drop R times.
// Each row's lanes visit the same codes in the same order (codes lane * 16 + j * 512, j up) and
// sum each token's products with i8_gemv's expression, then the same warp reduction: the same
// bits as i8_gemv<N>, and as i8_gemv<1> for each token alone.
template <int N, int R>
__global__ void __launch_bounds__(128) i8_gemv_rows(const legion_i8_mm p) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int64_t first = ((int64_t) blockIdx.x * 4 + warp) * R;
    const int8_t * w[R];
    const float * sc[R];
    float * out[R];
    int64_t row[R], m[R];
    bool ok[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        // The weight this row is of, its row, scale and outputs (as i8_gemv).
        int64_t at = first + r;
        const int8_t * wb = p.w;
        const float * s = p.wscale;
        float * o = p.dst;
        int64_t mm = p.m;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            if (at >= mm) {
                at -= mm;
                o += mm * p.n;
                wb = p.w_more[j];
                s = p.wscale_more[j];
                mm = p.m_more[j];
            }
        }
        ok[r] = at < mm;
        w[r] = ok[r] ? wb + at * p.k : p.w;
        sc[r] = s;
        out[r] = o;
        row[r] = at;
        m[r] = mm;
    }
    if (!ok[0]) {
        return;
    }
    float acc[R][N];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int t = 0; t < N; t++) {
            acc[r][t] = 0.0f;
        }
    }
    constexpr int GU = R >= 4 ? 2 : 4;
    for (int64_t g0 = (int64_t) lane * 16; g0 < p.k; g0 += GU * 32 * 16) {
        uint4 raw[R][GU];
#pragma unroll
        for (int r = 0; r < R; r++) {
#pragma unroll
            for (int u = 0; u < GU; u++) {
                const int64_t k0 = g0 + u * 32 * 16;
                raw[r][u] = ok[r] && k0 < p.k ? __ldg((const uint4 *) (w[r] + k0)) : make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int u = 0; u < GU; u++) {
            const int64_t k0 = g0 + u * 32 * 16;
            if (k0 >= p.k) {
                break;
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // Codes 4i .. 4i + 3 of every row's chunk, as floats.
                float wf[R][4];
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const uint32_t word = (i == 0 ? raw[r][u].x : i == 1 ? raw[r][u].y : i == 2 ? raw[r][u].z : raw[r][u].w) ^
                                          0x80808080u;
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        wf[r][c] = s8(word, c);
                    }
                }
#pragma unroll
                for (int t = 0; t < N; t++) {
                    const float4 v = __ldg((const float4 *) (p.x + t * p.x_ld + k0) + i);
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        acc[r][t] += wf[r][0] * v.x + wf[r][1] * v.y + wf[r][2] * v.z + wf[r][3] * v.w;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const float ws = ok[r] ? sc[r][row[r]] : 0.0f;
#pragma unroll
        for (int t = 0; t < N; t++) {
            float s = acc[r][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                s += __shfl_xor_sync(0xffffffff, s, o);
            }
            if (lane == 0 && ok[r]) {
                out[r][t * m[r] + row[r]] = s * ws;
            }
        }
    }
}

// i8_gemv_rows<N, R> with the activations staged in shared memory (2-8 tokens, #1394 verify
// steps): 8 warps a CTA, R rows each, walk k in the GEMV's 512-code chunks together; the CTA
// copies each chunk's activations of every token (N x 512 floats) into shared memory once, the
// next chunk's while the current one is summed, so a warp reads them from shared memory instead
// of N float4 loads per 16 codes through L1 and L2 (at 8 tokens and k 4,096 the activations,
// 128 KiB, do not stay in L1, and every warp re-read them from L2). Each row's lanes visit the
// same codes in the same order and sum each token's products with the same expression, then
// the same warp reduction: the same bits as i8_gemv_rows<N, R> and i8_gemv<N>.
constexpr int SX_WARPS = 8;
constexpr int SX_CHUNK = 32 * 16;  // codes a warp covers in one step (a lane's 16)

template <int N, int R>
__global__ void __launch_bounds__(32 * SX_WARPS) i8_gemv_sx(const legion_i8_mm p) {
    // Chunk activations, lane-major: float4 i of lane l's 16 codes at [i * 32 + l] (no bank
    // conflicts when a warp reads one i of every lane).
    __shared__ float4 xs[2][N][SX_CHUNK / 4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int64_t first = ((int64_t) blockIdx.x * SX_WARPS + warp) * R;
    const int8_t * w[R];
    const float * sc[R];
    float * out[R];
    int64_t row[R], m[R];
    bool ok[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        // The weight this row is of, its row, scale and outputs (as i8_gemv).
        int64_t at = first + r;
        const int8_t * wb = p.w;
        const float * s = p.wscale;
        float * o = p.dst;
        int64_t mm = p.m;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            if (at >= mm) {
                at -= mm;
                o += mm * p.n;
                wb = p.w_more[j];
                s = p.wscale_more[j];
                mm = p.m_more[j];
            }
        }
        ok[r] = at < mm;
        w[r] = ok[r] ? wb + at * p.k : p.w;
        sc[r] = s;
        out[r] = o;
        row[r] = at;
        m[r] = mm;
    }
    // Chunk c's activations: float4 q of token t is x[t][c * 512 + 4q ..], zero past k.
    constexpr int XN = N * (SX_CHUNK / 4);                    // float4s of a chunk
    constexpr int XQ = (XN + 32 * SX_WARPS - 1) / (32 * SX_WARPS);  // a thread copies (N / 2 up)
    auto load_x = [&](int64_t c, float4 (&v)[XQ]) {
#pragma unroll
        for (int e = 0; e < XQ; e++) {
            const int idx = e * 32 * SX_WARPS + (int) threadIdx.x;
            if (XN % (32 * SX_WARPS) != 0 && idx >= XN) {
                break;
            }
            // Thread idx fills shared slot idx (lane-major, below): float4 q of the chunk.
            const int t = idx / (SX_CHUNK / 4), pos = idx % (SX_CHUNK / 4), q = (pos % 32) * 4 + pos / 32;
            const int64_t k0 = c * SX_CHUNK + 4 * q;
            v[e] = k0 < p.k ? __ldg((const float4 *) (p.x + t * p.x_ld + k0)) : make_float4(0, 0, 0, 0);
        }
    };
    auto store_x = [&](int b, const float4 (&v)[XQ]) {
#pragma unroll
        for (int e = 0; e < XQ; e++) {
            const int idx = e * 32 * SX_WARPS + (int) threadIdx.x;
            if (XN % (32 * SX_WARPS) != 0 && idx >= XN) {
                break;
            }
            xs[b][idx / (SX_CHUNK / 4)][idx % (SX_CHUNK / 4)] = v[e];
        }
    };
    auto load_w = [&](int64_t c, uint4 (&raw)[R]) {
        const int64_t k0 = c * SX_CHUNK + lane * 16;
#pragma unroll
        for (int r = 0; r < R; r++) {
            raw[r] = ok[r] && k0 < p.k ? __ldg((const uint4 *) (w[r] + k0)) : make_uint4(0, 0, 0, 0);
        }
    };
    float acc[R][N];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int t = 0; t < N; t++) {
            acc[r][t] = 0.0f;
        }
    }
    // The weights of the chunk being summed (raw) and of the next two (raw1, and raw2 loaded
    // at the top of each step), so every lane keeps three chunks' loads in flight.
    const int64_t chunks = (p.k + SX_CHUNK - 1) / SX_CHUNK;
    uint4 raw[R], raw1[R];
    float4 xv[XQ];
    load_w(0, raw);
    load_w(1, raw1);
    load_x(0, xv);
    store_x(0, xv);
    __syncthreads();
    for (int64_t c = 0; c < chunks; c++) {
        const bool more = c + 1 < chunks;
        uint4 raw2[R];
        load_w(c + 2, raw2);
        if (more) {
            load_x(c + 1, xv);
        }
        const int64_t k0 = c * SX_CHUNK + lane * 16;
        if (k0 < p.k) {
            const float4 * xc = &xs[c & 1][0][lane];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // Codes 4i .. 4i + 3 of every row's chunk, as floats (as i8_gemv_rows).
                float wf[R][4];
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const uint32_t word = (i == 0 ? raw[r].x : i == 1 ? raw[r].y : i == 2 ? raw[r].z : raw[r].w) ^
                                          0x80808080u;
#pragma unroll
                    for (int b = 0; b < 4; b++) {
                        wf[r][b] = s8(word, b);
                    }
                }
#pragma unroll
                for (int t = 0; t < N; t++) {
                    const float4 v = xc[t * (SX_CHUNK / 4) + i * 32];
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        acc[r][t] += wf[r][0] * v.x + wf[r][1] * v.y + wf[r][2] * v.z + wf[r][3] * v.w;
                    }
                }
            }
        }
        if (more) {
            store_x((c + 1) & 1, xv);
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            raw[r] = raw1[r];
            raw1[r] = raw2[r];
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const float ws = ok[r] ? sc[r][row[r]] : 0.0f;
#pragma unroll
        for (int t = 0; t < N; t++) {
            float s = acc[r][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                s += __shfl_xor_sync(0xffffffff, s, o);
            }
            if (lane == 0 && ok[r]) {
                out[r][t * m[r] + row[r]] = s * ws;
            }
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
#endif

// One output: the exact int32 sum times the token's scale, then the row's.
__device__ __forceinline__ float i8_out(const legion_i8_mm & p, int sum, int64_t row, int64_t tok) {
    return (float) sum * p.xs[tok] * p.wscale[row];
}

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
template <int BN> constexpr int smem() {
    return STAGES * (16 * W + BN) * LD;
}
}  // namespace sk

template <int BN>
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
    };

    int acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;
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
                p.dst[tok * p.m + row] = i8_out(p, acc[j][e], row, tok);
            }
        }
    }
#else
    __trap();
#endif
}

// 1-32 tokens (verify steps of 9-16 rows, #1394): W8A8 with no shared memory. i8_gemm_skinny<16>
// gives each CTA 64 rows, so a 512-row weight runs on 8 CTAs and a 2,048-row one on 32 of a
// GB10's 48 SMs, each streaming its rows through one cp.async ring: a step of 9 rows spent 8.25
// ms in it against 5.97 ms for the one-token GEMV over the same weights. Here a warp owns 16
// rows and feeds its mma.sync m16n8k32 straight from registers: lane (g, t) loads 16 bytes of
// rows g and g + 8 and of tokens g, 8 + g, .. at byte c * 64 + t * 16 of every 64-byte chunk c
// and hands bytes 0-7 to one mma and 8-15 to the next. The mma's k slots of a lane are the same
// for its A rows and its B columns, so each mma sums 32 distinct bytes of k, and the chunk's
// two sum all 64: any assignment of k to the slots gives the same int32 sums. KS warps of a
// CTA split one tile's chunks (c = KS * i + their index) and add their sums through shared
// memory (int32, exact), for weights with few rows. NT token tiles of 8 (tokens past n read
// token n - 1, their outputs dropped). The epilogue is i8_out's, so the bits are every other
// GEMM's. Up to two more weights after w (w_more, as i8_gemv's): each 16-row tile lies in one
// weight (their rows multiples of 16).
__device__ __forceinline__ uint4 ld_stream(const int8_t * p) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

template <int NT, int KS>
__global__ void __launch_bounds__(128) i8_gemm_few(const legion_i8_mm p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(KS == 1 || KS == 2 || KS == 4, "4 warps a CTA");
    constexpr int RT = 4 / KS;          // 16-row tiles a CTA
    constexpr int U = NT <= 2 ? 4 : 2;  // chunks a lane loads ahead
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane / 4, t4 = lane % 4, ks = warp % KS;
    int64_t row = ((int64_t) blockIdx.x * RT + warp / KS) * 16;
    // The weight this tile is of, its first row, scales and outputs (as i8_gemv).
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
    const bool live = row < m;
    int acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;
    }
    if (live) {
        const int8_t * w0 = wb + (row + g) * p.k + t4 * 16;
        const int8_t * w1 = w0 + 8 * p.k;
        const int8_t * xr[NT];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int64_t tok = min((int64_t) (j * 8 + g), p.n - 1);
            xr[j] = p.xq + tok * p.k + t4 * 16;
        }
        const int64_t chunks = p.k / 64;
        for (int64_t c0 = ks; c0 < chunks; c0 += (int64_t) KS * U) {
            uint4 a0[U], a1[U], b[U][NT];
#pragma unroll
            for (int u = 0; u < U; u++) {
                const int64_t c = c0 + (int64_t) u * KS;
                if (c < chunks) {
                    a0[u] = ld_stream(w0 + c * 64);
                    a1[u] = ld_stream(w1 + c * 64);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        b[u][j] = __ldg((const uint4 *) (xr[j] + c * 64));
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < U; u++) {
                if (c0 + (int64_t) u * KS >= chunks) {
                    break;
                }
                // Bytes 0-7 of the lane's 16, then 8-15: A rows g, g + 8 and B token columns.
                const uint32_t lo[4] = { a0[u].x, a1[u].x, a0[u].y, a1[u].y };
                const uint32_t hi[4] = { a0[u].z, a1[u].z, a0[u].w, a1[u].w };
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    mma_s8(acc[j], lo, b[u][j].x, b[u][j].y);
                }
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    mma_s8(acc[j], hi, b[u][j].z, b[u][j].w);
                }
            }
        }
    }
    if constexpr (KS > 1) {
        __shared__ int red[4][NT * 4][32];
#pragma unroll
        for (int j = 0; j < NT; j++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                red[warp][j * 4 + e][lane] = acc[j][e];
            }
        }
        __syncthreads();
        if (ks != 0) {
            return;
        }
#pragma unroll
        for (int s = 1; s < KS; s++) {
#pragma unroll
            for (int j = 0; j < NT; j++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    acc[j][e] += red[warp + s][j * 4 + e][lane];
                }
            }
        }
    }
    if (!live) {
        return;
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int64_t r = row + g + (e / 2) * 8, tok = j * 8 + t4 * 2 + e % 2;
            if (tok < p.n) {
                out[tok * m + r] = (float) acc[j][e] * p.xs[tok] * sc[r];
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
    static __device__ __forceinline__ int off(int row, int chunk) {
        return row * LD + (chunk ^ (row / (128 / BK) % CH)) * 16;
    }
};
using Narrow = Cfg<2, 3, 64>;  // 128 x 128, 48 KiB
using Wide = Cfg<4, 2, 128>;   // 256 x 128, 96 KiB

template <class C>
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
    };

    int acc[4][NJ][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0;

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
                    p.dst[tok * p.m + row] = i8_out(p, acc[i][j][e], row, tok);
                }
            }
        }
    }
#else
    __trap();
#endif
}

#include "sm90/i8_gemm_tma.cuh"

}  // namespace

// The kernels as the CUDA runtime knows them (their host stubs), for Rust's cudaLaunchKernel
// (src/model/i8_mm.rs, `K_*`): the quantization, the GEMV for 1-8 tokens, the skinny GEMM for
// 16, 32 and 64 tokens a CTA, the 128 x 128 and 256 x 128 GEMMs, the gate's quantization and the
// quantization with the gate logit (#1392), then the GEMV for 2-8 tokens with 2 and with 4 rows a
// warp (#1394), then the GEMM of 1-32 tokens with registers for 2 and for 4 token tiles, each
// with 1, 2 and 4 warps a tile (#1394), then the GEMV for 2-8 tokens with the activations in
// shared memory at 1, 2 and 4 rows a warp (#1394).
extern "C" const void * const legion_i8_mm_kernels[57] = {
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
    reinterpret_cast<const void *>(&i8_gemv_rows<2, 2>),
    reinterpret_cast<const void *>(&i8_gemv_rows<3, 2>),
    reinterpret_cast<const void *>(&i8_gemv_rows<4, 2>),
    reinterpret_cast<const void *>(&i8_gemv_rows<5, 2>),
    reinterpret_cast<const void *>(&i8_gemv_rows<6, 2>),
    reinterpret_cast<const void *>(&i8_gemv_rows<7, 2>),
    reinterpret_cast<const void *>(&i8_gemv_rows<8, 2>),
    reinterpret_cast<const void *>(&i8_gemv_rows<2, 4>),
    reinterpret_cast<const void *>(&i8_gemv_rows<3, 4>),
    reinterpret_cast<const void *>(&i8_gemv_rows<4, 4>),
    reinterpret_cast<const void *>(&i8_gemv_rows<5, 4>),
    reinterpret_cast<const void *>(&i8_gemv_rows<6, 4>),
    reinterpret_cast<const void *>(&i8_gemv_rows<7, 4>),
    reinterpret_cast<const void *>(&i8_gemv_rows<8, 4>),
    reinterpret_cast<const void *>(&i8_gemm_few<2, 1>),
    reinterpret_cast<const void *>(&i8_gemm_few<2, 2>),
    reinterpret_cast<const void *>(&i8_gemm_few<2, 4>),
    reinterpret_cast<const void *>(&i8_gemm_few<4, 1>),
    reinterpret_cast<const void *>(&i8_gemm_few<4, 2>),
    reinterpret_cast<const void *>(&i8_gemm_few<4, 4>),
    reinterpret_cast<const void *>(&i8_gemv_sx<2, 1>),
    reinterpret_cast<const void *>(&i8_gemv_sx<3, 1>),
    reinterpret_cast<const void *>(&i8_gemv_sx<4, 1>),
    reinterpret_cast<const void *>(&i8_gemv_sx<5, 1>),
    reinterpret_cast<const void *>(&i8_gemv_sx<6, 1>),
    reinterpret_cast<const void *>(&i8_gemv_sx<7, 1>),
    reinterpret_cast<const void *>(&i8_gemv_sx<8, 1>),
    reinterpret_cast<const void *>(&i8_gemv_sx<2, 2>),
    reinterpret_cast<const void *>(&i8_gemv_sx<3, 2>),
    reinterpret_cast<const void *>(&i8_gemv_sx<4, 2>),
    reinterpret_cast<const void *>(&i8_gemv_sx<5, 2>),
    reinterpret_cast<const void *>(&i8_gemv_sx<6, 2>),
    reinterpret_cast<const void *>(&i8_gemv_sx<7, 2>),
    reinterpret_cast<const void *>(&i8_gemv_sx<8, 2>),
    reinterpret_cast<const void *>(&i8_gemv_sx<2, 4>),
    reinterpret_cast<const void *>(&i8_gemv_sx<3, 4>),
    reinterpret_cast<const void *>(&i8_gemv_sx<4, 4>),
    reinterpret_cast<const void *>(&i8_gemv_sx<5, 4>),
    reinterpret_cast<const void *>(&i8_gemv_sx<6, 4>),
    reinterpret_cast<const void *>(&i8_gemv_sx<7, 4>),
    reinterpret_cast<const void *>(&i8_gemv_sx<8, 4>),
};

// Dynamic shared memory of the GEMMs (the same order, from the skinny ones).
extern "C" const int legion_i8_mm_smem[5] = {
    sk::smem<16>(), sk::smem<32>(), sk::smem<64>(), Narrow::SMEM, Wide::SMEM,
};

// The GEMMs fed by TMA (sm_90+, #1392): 128 tokens x 256 rows, 128 x 128 with two and with
// three stages a tile, and their dynamic shared memory, rows and tokens a tile, threads.
extern "C" const void * const legion_i8_tma_kernels[3] = {
    reinterpret_cast<const void *>(&tma8::i8_gemm_tma<tma8::Big>),
    reinterpret_cast<const void *>(&tma8::i8_gemm_tma<tma8::Mid>),
    reinterpret_cast<const void *>(&tma8::i8_gemm_tma<tma8::Mid3>),
};
extern "C" const int legion_i8_tma_cfg[3][4] = {
    { tma8::Big::SMEM, tma8::Big::BR, tma8::Big::BT, tma8::Big::NT },
    { tma8::Mid::SMEM, tma8::Mid::BR, tma8::Mid::BT, tma8::Mid::NT },
    { tma8::Mid3::SMEM, tma8::Mid3::BR, tma8::Mid3::BT, tma8::Mid3::NT },
};
