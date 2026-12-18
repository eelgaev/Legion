// nvfp4_mm on GPUs without sm_80's BF16 mma.sync (V100 = sm_70, and Turing, #1405): the same
// parameters (legion_nvfp4_mm, see common.cuh) for every op of the family. dispatch.cu's entry
// points hand their launches here on such a device, whatever kernel and tile the host picked
// for sm_80+; the kernels below take their own tiles:
// - nvfp4_mv70, steps of up to SM70_MV_MAX tokens (per expert: tokens of the step): a warp per
//   4 output rows (the SwiGLU's: 2, with their gate and up rows), each lane whole 64-value blocks
//   (36 bytes) of each in turn, every weight decoded exactly to F32 (an E2M1 code times its UE4M3
//   sub-block scale, through F16 bit placement) and FMA'd with the BF16 activations of up to 8
//   tokens a tile (staged in shared memory, shared by the warp's rows), then the warp's sum.
//   Grouped decode steps over many experts run their one-pair experts as a launch of 1-token
//   tiles of their own (see launch_sm70).
// - nvfp4_gemm70, more: 64 rows x 32 tokens a CTA on tensor cores through the portable WMMA
//   API. Each K step of one block decodes the tile's weights to F16 in shared memory (exact: at
//   most 6 significant bits, 2^-10 to 2688) and rounds the BF16 activations to F16 (exact
//   inside F16's range); each 16-deep product goes into a fresh fragment that is added into the
//   F32 sums (Volta's tensor cores truncate long accumulation chains; glm5next.cu's linear_mm
//   does the same).
// Grouped launches (plan set) find their tiles in the plan as the sm_80 kernels do (find_tile,
// honouring sel_lo / sel_hi), and the CTAs past the last tile store zeros for the plan's skipped
// pairs. Products are summed in another order than the sm_80 kernels', so the bits differ from
// theirs; the values are the same up to F32 rounding.

#include "common.cuh"

#include <cstdlib>
#include <cuda_fp16.h>
#include <mma.h>

namespace {

// Tokens (pairs, grouped) a tile of nvfp4_mv70, and the most tokens a step (per expert,
// grouped: the step's tokens) that takes it instead of nvfp4_gemm70.
constexpr int MV70_NT = 8;
constexpr int SM70_MV_MAX = 32;
// nvfp4_gemm70's tile: rows, tokens, and shared-memory row strides (halves, floats).
constexpr int G70_BM = 64, G70_BN = 32, G70_LD = 64 + 8, G70_LDC = G70_BN + 4;

// A UE4M3 sub-block scale as F32 (as ggml's ggml_ue4m3_to_fp32 times 2, the E2M1 codes taken
// at their own value; the sign bit ignored and 0x7f zero, as scale_bf16x2).
__device__ __forceinline__ float ue4m3_f32(uint32_t d) {
    d &= 0x7f;
    const uint32_t e = d >> 3, m = d & 7;
    return d == 0x7f ? 0.0f : e == 0 ? (float) m * 0x1p-9f : __uint_as_float(((e + 120) << 23) | (m << 20));
}

// An E2M1 code (low 4 bits of c) as F32: +-{0, 0.5, 1, 1.5, 2, 3, 4, 6}.
__device__ __forceinline__ float e2m1_f32(uint32_t c) {
    const uint32_t m = c & 7;
    const uint32_t mag = m < 2 ? (m ? 0x3f000000u : 0u) : ((((m >> 1) + 126) << 23) | ((m & 1) << 22));
    return __uint_as_float(mag | ((c & 8) << 28));
}

// The 16 weights of sub-block s of the block at `b` (4-byte aligned): element j in the low
// nibble of code byte j, element j + 8 in its high nibble.
__device__ __forceinline__ void sub_block(const uint8_t * b, int s, float (&v)[16]) {
    const float d = ue4m3_f32(b[s]);
    const uint32_t c0 = *(const uint32_t *) (b + 4 + 8 * s), c1 = *(const uint32_t *) (b + 8 + 8 * s);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const uint32_t byte = ((j < 4 ? c0 : c1) >> (8 * (j & 3))) & 0xff;
        v[j] = e2m1_f32(byte) * d;
        v[j + 8] = e2m1_f32(byte >> 4) * d;
    }
}

__device__ __forceinline__ float warp_sum70(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

// The tile's tokens of a grouped launch (warp 0 calls it): its expert (-1 past the last tile,
// then `total` holds the tile count), its pair count and each pair's x and dst offsets.
__device__ __forceinline__ void grouped_tile(const legion_nvfp4_mm & p, int bn, int tile, int lane, int & expert,
                                             int & tokens, int & total, int64_t * x_off, int64_t * d_off) {
    int e, first, count, t = 0;
    if (!find_tile(p.plan, p.n_expert, bn, tile, lane, p.sel_lo, p.sel_hi, e, first, count, &t)) {
        if (lane == 0) {
            expert = -1;
            total = t;
        }
        return;
    }
    if (lane == 0) {
        expert = e;
        tokens = count;
    }
    for (int i = lane; i < count; i += 32) {
        const int q = p.plan[p.n_expert + 1 + first + i];  // token * n_used + slot
        const int tk = q / p.n_used, slot = q % p.n_used;
        x_off[i] = ((int64_t) tk * p.n_x + (p.n_x == 1 ? 0 : slot)) * p.x_ld;
        d_off[i] = (int64_t) q * p.m;
    }
}

// A grouped CTA past the plan's last tile: zeros for the plan's skipped pairs (rows m0 ..
// m0 + rows - 1 of each), the spare CTAs splitting them, once per routing (the launch of
// every expert, or a split's first).
template <bool GLU>
__device__ __forceinline__ void store_skipped(const legion_nvfp4_mm & p, int tile, int total, int64_t m0, int rows) {
    const int routed = p.plan[p.n_expert];
    const int pad = (int) p.n - routed, spare = tile - total;
    if (pad <= 0 || spare < 0 || p.unread_skips || p.sel_lo != 0) {
        return;
    }
    const int n_spare = (int) gridDim.y - total;
    const int64_t r_end = min((int64_t) rows, p.m - m0);
    for (int j = spare; j < pad; j += n_spare) {
        const int64_t off = (int64_t) p.plan[p.n_expert + 1 + routed + j] * p.m + m0;
        for (int64_t r = threadIdx.x; r < r_end; r += blockDim.x) {
            if (GLU) {
                ((__nv_bfloat16 *) p.dst)[off + r] = __float2bfloat16_rn(0.0f);
            } else {
                store_out(p, off + r, 0.0f);
            }
        }
    }
}

// The four sub-block scales of a block's scale word as F32 times 2^14 (the factor mv70_codes
// leaves out): each UE4M3 byte (sign bit cleared, 0x7f zero, as ue4m3_f32) placed in an F16's
// exponent and top mantissa bits is its value times 2^-8, subnormals included, so the F16 to
// F32 conversion and a power of two give the exact value.
__device__ __forceinline__ void mv70_scales(uint32_t sw, float (&d)[4]) {
    sw &= 0x7f7f7f7fu;
    sw &= ~__vcmpeq4(sw, 0x7f7f7f7fu);
    const uint32_t even = (sw & 0x007f007fu) << 7, odd = ((sw >> 8) & 0x007f007fu) << 7;
    const float2 e = __half22float2(*(const __half2 *) &even), o = __half22float2(*(const __half2 *) &odd);
    d[0] = e.x * 0x1p22f;
    d[1] = o.x * 0x1p22f;
    d[2] = e.y * 0x1p22f;
    d[3] = o.y * 0x1p22f;
}

// The two E2M1 codes at bits 12-15 and 28-31 of q as an F16 pair, each its value times 2^-14
// (exact: the sign kept, exponent and mantissa bits moved under F16's, the zero-exponent code
// 0.5 a subnormal F16 of the same scale).
__device__ __forceinline__ float2 mv70_pair(uint32_t q) {
    const uint32_t h = (q & 0x80008000u) | ((q >> 3) & 0x0e000e00u);
    return __half22float2(*(const __half2 *) &h);
}

// The 16 weights of a sub-block (code words c0, c1: element j in the low nibble of byte j,
// j + 8 in its high nibble) times d (its scale times 2^14): the same values as sub_block's.
__device__ __forceinline__ void mv70_codes(uint32_t c0, uint32_t c1, float d, float (&v)[16]) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const uint32_t q = h ? c1 : c0;
        const int o = 4 * h;
        const float2 a = mv70_pair(q << 12), b = mv70_pair(q << 4), c = mv70_pair(q << 8), e = mv70_pair(q);
        v[o + 0] = a.x * d;
        v[o + 2] = a.y * d;
        v[o + 1] = b.x * d;
        v[o + 3] = b.y * d;
        v[o + 8] = c.x * d;
        v[o + 10] = c.y * d;
        v[o + 9] = e.x * d;
        v[o + 11] = e.y * d;
    }
}

// The 16 staged bf16 activations at `x` (16-byte aligned) as F32.
__device__ __forceinline__ void mv70_x(const __nv_bfloat16 * x, float (&xv)[16]) {
    const uint4 * xp = (const uint4 *) x;
    const uint4 h[2] = {xp[0], xp[1]};
    const uint32_t * hw = (const uint32_t *) h;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        xv[2 * j] = __uint_as_float(hw[j] << 16);
        xv[2 * j + 1] = __uint_as_float(hw[j] & 0xffff0000u);
    }
}

// nvfp4_mv70's rows a warp at NT tokens a tile (the SwiGLU's: gate and up pairs): 16-token
// tiles take half as many, to keep their sums in registers.
__host__ __device__ constexpr int mv70_rows(bool glu, int nt) {
    return (glu ? 2 : 4) / (nt > 8 ? 2 : 1);
}

// Up to NT tokens a tile (grid y), 4 warps a CTA (grid x) of R rows each (R gate and R up rows
// for the SwiGLU). Every lane takes the same blocks of its rows as one warp a row would (lane,
// lane + 32, ...), in the same order and with the same F32 sums (16 FMAs a sub-block and token,
// added into the token's sum; the warp's butterfly at the end), so the outputs keep their bits;
// a warp's rows share the activations, staged in shared memory a round of 32 blocks at a time
// (16-token tiles: a sub-block of each of the round's blocks at a time). Each block of a weight
// row is read once for all tokens of the tile.
template <bool GROUPED, bool GLU, int NT>
__global__ void __launch_bounds__(128, NT == 1 ? 4 : NT == 2 ? 1 : NT == 4 ? 4 : 3) nvfp4_mv70(const legion_nvfp4_mm p) {
    constexpr int R = mv70_rows(GLU, NT);
    constexpr int NM = GLU ? 2 * R : R;  // weight rows a warp reads
    // Sub-blocks a stage of activations, and the bf16 a block slot of the stage (the values and
    // 8 of padding, so each 8 lanes' 16-byte reads of their own slots hit distinct banks).
    constexpr int XSUB = NT > 8 ? 1 : NT > 4 ? 2 : 4;
    constexpr int XS = 16 * XSUB + 8;
    __shared__ __align__(16) __nv_bfloat16 xs[NT * 32 * XS];
    __shared__ int64_t x_off[NT], d_off[NT];
    __shared__ int tile_expert, tile_tokens, tile_total;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int64_t m0 = (int64_t) blockIdx.x * 4 * R;
    const uint8_t * w = p.w;
    const uint8_t * w2 = p.w2;
    float sc = p.scale ? *p.scale : 1.0f, sc2 = p.scale2 ? *p.scale2 : 1.0f;
    if (!GROUPED) {
        const int64_t n0 = (int64_t) blockIdx.y * NT;
        if (threadIdx.x < NT) {
            x_off[threadIdx.x] = (n0 + threadIdx.x) * p.x_ld;
            d_off[threadIdx.x] = (n0 + threadIdx.x) * p.m;
        }
        if (threadIdx.x == 0) {
            tile_expert = 0;
            tile_tokens = (int) min((int64_t) NT, p.n - n0);
        }
    } else if (warp == 0) {
        grouped_tile(p, NT, (int) blockIdx.y, lane, tile_expert, tile_tokens, tile_total, x_off, d_off);
    }
    __syncthreads();
    if (tile_expert < 0) {
        store_skipped<GLU>(p, (int) blockIdx.y, tile_total, m0, 4 * R);
        return;
    }
    if (GROUPED) {
        w += (int64_t) tile_expert * p.w_e;
        sc = p.scale ? p.scale[tile_expert] : 1.0f;
        if (GLU) {
            w2 += (int64_t) tile_expert * p.w_e;
            sc2 = p.scale2 ? p.scale2[tile_expert] : 1.0f;
        }
    }
    const int n_tok = tile_tokens;
    const int64_t blocks = p.k / 64;
    // The warp's weight rows (rows past m: the last row, never stored).
    const uint8_t * wr[NM];
#pragma unroll
    for (int i = 0; i < NM; i++) {
        const int64_t row = min(m0 + warp * R + i % R, p.m - 1);
        wr[i] = (i < R ? w : w2) + row * p.w_ld;
    }
    float acc[NM][NT];
#pragma unroll
    for (int i = 0; i < NM; i++) {
#pragma unroll
        for (int t = 0; t < NT; t++) {
            acc[i][t] = 0.0f;
        }
    }
    for (int64_t b0 = 0; b0 < blocks; b0 += 32) {
        const int64_t b = b0 + lane;
        const bool on = b < blocks;
        // The lane's block of each row (36 bytes: 4 scales, 32 code bytes), in flight while the
        // round's activations are staged.
        uint32_t q[NM][9];
#pragma unroll
        for (int i = 0; i < NM; i++) {
            const uint32_t * src = (const uint32_t *) (wr[i] + (on ? b : 0) * 36);
#pragma unroll
            for (int j = 0; j < 9; j++) {
                q[i][j] = __ldg(src + j);
            }
        }
#pragma unroll
        for (int g = 0; g < 4 / XSUB; g++) {
        __syncthreads();  // the last stage's reads of xs are done
        const int n_x = n_tok * 32 * 2 * XSUB;
        for (int i = threadIdx.x; i < n_x; i += blockDim.x) {
            const int t = i / (64 * XSUB), slot = i / (2 * XSUB) % 32, c = i % (2 * XSUB);
            if (b0 + slot < blocks) {
                *(uint4 *) (xs + (t * 32 + slot) * XS + 8 * c) =
                    __ldg((const uint4 *) (p.x + x_off[t] + (b0 + slot) * 64 + 16 * XSUB * g + 8 * c));
            }
        }
        __syncthreads();
        if (on) {
            float d[NM][4];
#pragma unroll
            for (int i = 0; i < NM; i++) {
                mv70_scales(q[i][0], d[i]);
            }
#pragma unroll
            for (int s2 = 0; s2 < XSUB; s2++) {
                const int s = g * XSUB + s2;
                if (NT <= 2) {
                    // A row at a time (fewer registers): the tokens' activations unpacked once,
                    // one row's weights decoded at a time.
                    float xv[NT][16];
#pragma unroll
                    for (int t = 0; t < NT; t++) {
                        if (t < n_tok) {
                            mv70_x(xs + (t * 32 + lane) * XS + 16 * s2, xv[t]);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < NM; i++) {
                        float v[16];
                        mv70_codes(q[i][1 + 2 * s], q[i][2 + 2 * s], d[i][s], v);
#pragma unroll
                        for (int t = 0; t < NT; t++) {
                            if (t < n_tok) {
                                float a = 0.0f;
#pragma unroll
                                for (int j = 0; j < 16; j++) {
                                    a = fmaf(v[j], xv[t][j], a);
                                }
                                acc[i][t] += a;
                            }
                        }
                    }
                    continue;
                }
                float v[NM][16];
#pragma unroll
                for (int i = 0; i < NM; i++) {
                    mv70_codes(q[i][1 + 2 * s], q[i][2 + 2 * s], d[i][s], v[i]);
                }
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    if (t < n_tok) {
                        float xv[16];
                        mv70_x(xs + (t * 32 + lane) * XS + 16 * s2, xv);
#pragma unroll
                        for (int i = 0; i < NM; i++) {
                            float a = 0.0f;
#pragma unroll
                            for (int j = 0; j < 16; j++) {
                                a = fmaf(v[i][j], xv[j], a);
                            }
                            acc[i][t] += a;
                        }
                    }
                }
            }
        }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int64_t row = m0 + warp * R + r;
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t < n_tok) {
                const float g = warp_sum70(acc[r][t]);
                const float up = GLU ? warp_sum70(acc[GLU ? R + r : r][t]) : 0.0f;
                if (lane == 0 && row < p.m) {
                    if (GLU) {
                        ((__nv_bfloat16 *) p.dst)[d_off[t] + row] = glu_out(p, g * sc, up * sc2);
                    } else {
                        store_out(p, d_off[t] + row, g * sc);
                    }
                }
            }
        }
    }
}

// The F16 weights of rows m0 .. m0 + 63 of `w`, block kb, into `ws` (rows past m: zeros).
__device__ __forceinline__ void stage_w70(const legion_nvfp4_mm & p, const uint8_t * w, int64_t m0, int64_t kb,
                                          __half * ws) {
    for (int i = threadIdx.x; i < G70_BM * 4; i += blockDim.x) {
        const int r = i / 4, s = i % 4;
        uint32_t h[8];
        if (m0 + r < p.m) {
            float v[16];
            sub_block(w + (m0 + r) * p.w_ld + kb * 36, s, v);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const __half2 hv = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
                h[j] = *(const uint32_t *) &hv;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                h[j] = 0;
            }
        }
        uint4 * d = (uint4 *) (ws + r * G70_LD + 16 * s);
        d[0] = make_uint4(h[0], h[1], h[2], h[3]);
        d[1] = make_uint4(h[4], h[5], h[6], h[7]);
    }
}

// 64 rows x 32 tokens a CTA (grid x: row tiles, y: token tiles), 4 warps of 16 rows each.
template <bool GROUPED, bool GLU> __global__ void __launch_bounds__(128) nvfp4_gemm70(const legion_nvfp4_mm p) {
    using namespace nvcuda;
    __shared__ __align__(32) __half ws[G70_BM * G70_LD];
    __shared__ __align__(32) __half us[GLU ? G70_BM * G70_LD : 8];
    __shared__ __align__(32) __half xs[G70_BN * G70_LD];
    __shared__ __align__(32) float cs[G70_BM * G70_LDC];
    __shared__ __align__(32) float cs2[GLU ? G70_BM * G70_LDC : 4];
    __shared__ int64_t x_off[G70_BN], d_off[G70_BN];
    __shared__ int tile_expert, tile_tokens, tile_total;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int64_t m0 = (int64_t) blockIdx.x * G70_BM;
    const uint8_t * w = p.w;
    const uint8_t * w2 = p.w2;
    float sc = p.scale ? *p.scale : 1.0f, sc2 = p.scale2 ? *p.scale2 : 1.0f;
    if (!GROUPED) {
        const int64_t n0 = (int64_t) blockIdx.y * G70_BN;
        if (threadIdx.x < G70_BN) {
            x_off[threadIdx.x] = (n0 + threadIdx.x) * p.x_ld;
            d_off[threadIdx.x] = (n0 + threadIdx.x) * p.m;
        }
        if (threadIdx.x == 0) {
            tile_expert = 0;
            tile_tokens = (int) min((int64_t) G70_BN, p.n - n0);
        }
    } else if (warp == 0) {
        grouped_tile(p, G70_BN, (int) blockIdx.y, lane, tile_expert, tile_tokens, tile_total, x_off, d_off);
    }
    __syncthreads();
    if (tile_expert < 0) {
        store_skipped<GLU>(p, (int) blockIdx.y, tile_total, m0, G70_BM);
        return;
    }
    if (GROUPED) {
        w += (int64_t) tile_expert * p.w_e;
        sc = p.scale ? p.scale[tile_expert] : 1.0f;
        if (GLU) {
            w2 += (int64_t) tile_expert * p.w_e;
            sc2 = p.scale2 ? p.scale2[tile_expert] : 1.0f;
        }
    }
    const int n_tok = tile_tokens;
    // Token fragments of the tile that hold a token.
    const int nf = (n_tok + 15) / 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2], acc2[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        wmma::fill_fragment(acc[j], 0.0f);
        wmma::fill_fragment(acc2[j], 0.0f);
    }
    const int64_t steps = p.k / 64;
    for (int64_t kb = 0; kb < steps; kb++) {
        stage_w70(p, w, m0, kb, ws);
        if (GLU) {
            stage_w70(p, w2, m0, kb, us);
        }
        for (int i = threadIdx.x; i < G70_BN * 8; i += blockDim.x) {
            const int t = i / 8, c = i % 8;
            uint4 o = make_uint4(0, 0, 0, 0);
            if (t < n_tok) {
                const uint4 v = __ldg((const uint4 *) (p.x + x_off[t] + kb * 64 + 8 * c));
                const __nv_bfloat162 * b = (const __nv_bfloat162 *) &v;
                uint32_t h[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 f = __bfloat1622float2(b[j]);
                    const __half2 hv = __floats2half2_rn(f.x, f.y);
                    h[j] = *(const uint32_t *) &hv;
                }
                o = make_uint4(h[0], h[1], h[2], h[3]);
            }
            *(uint4 *) (xs + t * G70_LD + 8 * c) = o;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa, fu;
            wmma::load_matrix_sync(fa, ws + 16 * warp * G70_LD + kk, G70_LD);
            if (GLU) {
                wmma::load_matrix_sync(fu, us + 16 * warp * G70_LD + kk, G70_LD);
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
                if (j < nf) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, xs + 16 * j * G70_LD + kk, G70_LD);
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> f;
                    wmma::fill_fragment(f, 0.0f);
                    wmma::mma_sync(f, fa, fb, f);
#pragma unroll
                    for (int e = 0; e < f.num_elements; e++) {
                        acc[j].x[e] += f.x[e];
                    }
                    if (GLU) {
                        wmma::fill_fragment(f, 0.0f);
                        wmma::mma_sync(f, fu, fb, f);
#pragma unroll
                        for (int e = 0; e < f.num_elements; e++) {
                            acc2[j].x[e] += f.x[e];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        wmma::store_matrix_sync(cs + 16 * warp * G70_LDC + 16 * j, acc[j], G70_LDC, wmma::mem_row_major);
        if (GLU) {
            wmma::store_matrix_sync(cs2 + 16 * warp * G70_LDC + 16 * j, acc2[j], G70_LDC, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < G70_BM * G70_BN; i += blockDim.x) {
        const int t = i / G70_BM, r = i % G70_BM;
        const int64_t row = m0 + r;
        if (t < n_tok && row < p.m) {
            if (GLU) {
                ((__nv_bfloat16 *) p.dst)[d_off[t] + row] =
                    glu_out(p, cs[r * G70_LDC + t] * sc, cs2[r * G70_LDC + t] * sc2);
            } else {
                store_out(p, d_off[t] + row, cs[r * G70_LDC + t] * sc);
            }
        }
    }
}

template <bool GROUPED, bool GLU> void go70(const legion_nvfp4_mm & p, int mv, unsigned ty, cudaStream_t st) {
    if (mv) {
        const int rows = 4 * mv70_rows(GLU, mv);
        const dim3 grid((unsigned) ((p.m + rows - 1) / rows), ty);
        if (mv == 1) {
            nvfp4_mv70<GROUPED, GLU, 1><<<grid, 128, 0, st>>>(p);
        } else if (mv == 2) {
            nvfp4_mv70<GROUPED, GLU, 2><<<grid, 128, 0, st>>>(p);
        } else if (mv == 4) {
            nvfp4_mv70<GROUPED, GLU, 4><<<grid, 128, 0, st>>>(p);
        } else if (mv == 8) {
            nvfp4_mv70<GROUPED, GLU, 8><<<grid, 128, 0, st>>>(p);
        } else {
            nvfp4_mv70<GROUPED, GLU, 16><<<grid, 128, 0, st>>>(p);
        }
    } else {
        const dim3 grid((unsigned) ((p.m + G70_BM - 1) / G70_BM), ty);
        nvfp4_gemm70<GROUPED, GLU><<<grid, 128, 0, st>>>(p);
    }
}

}  // namespace

namespace legion_nvfp4 {

bool below_sm80() {
    static std::atomic<int> cc[PDL_DEVICES];
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= PDL_DEVICES) {
        return false;
    }
    int v = cc[d].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d);
        v = major > 0 ? major : -1;
        cc[d].store(v, std::memory_order_relaxed);
    }
    return v >= 7 && v < 8;
}

int launch_sm70(const legion_nvfp4_mm & p, cudaStream_t st) {
    if (p.k % 64 != 0 || p.x_ld % 8 != 0 || ((uintptr_t) p.x % 16) != 0 || (p.w_ld % 4) != 0) {
        return -1;
    }
    if (p.m <= 0 || p.n <= 0) {
        return 0;
    }
    const bool grouped = p.plan != nullptr, glu = p.w2 != nullptr;
    // Tokens of the step (grouped: a bound on each expert's pairs).
    const int64_t toks = grouped ? (p.n + p.n_used - 1) / p.n_used : p.n;
    // The mv kernel's token tile: the step's tokens up to MV70_NT, a power of two (0: the GEMM).
    static const int exp16 = getenv("LEGION_MV70_EXP") ? atoi(getenv("LEGION_MV70_EXP")) : 1;
    const bool t16 = exp16 == 2 || (exp16 == 1 && !grouped);
    const int mv = toks > SM70_MV_MAX ? 0 : toks <= 1 ? 1 : toks <= 2 ? 2 : toks <= 4 ? 4 : toks <= 8 || !t16 ? 8 : 16;
    const int64_t bn = mv ? mv : G70_BN;
    // Grouped: at most pairs / bn full tiles, a partial one per expert holding a pair, and a spare
    // one for the CTAs that store the skipped pairs' zeros.
    const int64_t ty = grouped ? p.n / bn + (p.n < p.n_expert ? p.n : p.n_expert) + 1 : (p.n + bn - 1) / bn;
    if (ty > 65535) {
        return -1;
    }
    auto go = [&](const legion_nvfp4_mm & q, int t, int64_t y) {
        if (grouped && glu) {
            go70<true, true>(q, t, (unsigned) y, st);
        } else if (grouped) {
            go70<true, false>(q, t, (unsigned) y, st);
        } else if (glu) {
            go70<false, true>(q, t, (unsigned) y, st);
        } else {
            go70<false, false>(q, t, (unsigned) y, st);
        }
    };
    // Grouped steps of 3+ tokens with at most one pair per expert on average (decode of a few
    // sequences over many experts): most experts hold a single pair, and the step's 4- or 8-token
    // tile costs them its registers, occupancy and activation stages. Two launches on the plan
    // instead (sel_lo / sel_hi split the experts): the one-pair experts on the 1-token kernel
    // (which also stores the skipped pairs' zeros), the others on the step's tile. Every output
    // is the same blocks, FMAs and sums in the same order either way, so the same bits.
    if (grouped && mv >= 4 && p.n <= p.n_expert && p.sel_lo == 0) {
        legion_nvfp4_mm one = p, rest = p;
        one.sel_hi = p.sel_hi < 1 ? p.sel_hi : 1;
        rest.sel_lo = 1;
        // One tile per one-pair expert (at most n) and a spare; the others: at most n / 2 of them.
        go(one, 1, p.n + 1);
        if (rest.sel_hi > 1) {
            go(rest, mv, p.n / bn + p.n / 2 + 1);
        }
        return status();
    }
    go(p, mv, ty);
    return status();
}

}  // namespace legion_nvfp4

extern "C" int legion_nvfp4_sm70_device(void) {
    return legion_nvfp4::below_sm80() ? 1 : 0;
}
