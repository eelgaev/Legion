// Int8 x int8 GEMM of the dense projections of prompt steps on Ada (`--dense-int8-prompt`, #1375):
// the copies of dense_i8.cu (int8 codes, an F32 scale per 64 values of a row) and activations
// rounded the same way here (int8 codes, a scale per 64 values of a token). An Ada SM multiplies
// int8 twice as fast as BF16.
//
// legion_dense_i8_quant_launch makes the activations' codes; legion_dense_i8_gemm_launch the
// matmul: tiles of 256 rows x 128 tokens, 8 warps of 64 x 64, k in steps of 64 values through
// cp.async stages. A step's products of a warp (mma.sync m16n8k32 S8 x S8 -> S32) are exact; each
// output adds sum * token scale * row scale in F32, in k order.
//
// Scales: of the weights [m / 32][k / 64][32], of the activations [ceil(n / 32)][k / 64][32].
//
// L40S, k 2,048, 8,192 rows, operands in L2: 232 us at 1,978 tokens with the rounding (cuBLAS
// BF16 304-358), 851 at 8,192 (1,199-1,301).
//
// Shapes are checked in src/model/dense_i8/gemm.rs.

#include "device_cache.cuh"

#include <cuda_bf16.h>
#include <cstdint>

extern "C" {
struct legion_dense_i8_quant {
    const void * x;       // F32 or BF16 [n][x_ld], k values a token
    int8_t *     codes;   // [n][k]
    float *      scale;   // [ceil(n / 32)][k / 64][32]
    int64_t      x_ld;    // values, a multiple of 8
    int32_t      bf16;
    int32_t      k, n;    // k a multiple of 64
};
struct legion_dense_i8_gemm_part {
    const int8_t * w;      // [m][k]
    const float *  scale;  // [m / 32][k / 64][32]
    int64_t        m;      // a multiple of 32
};
struct legion_dense_i8_gemm {
    legion_dense_i8_gemm_part part[4];  // the matrices, `parts` of them, read as one of m rows
    const int8_t *            x;        // [n][k]
    const float *             xscale;   // [ceil(n / 32)][k / 64][32]
    float *                   dst;      // [n][m]
    int32_t                   parts;
    int32_t                   k, m, n;  // k a multiple of 64
};
int legion_dense_i8_quant_launch(const legion_dense_i8_quant * p, void * stream);
int legion_dense_i8_gemm_launch(const legion_dense_i8_gemm * p, void * stream);
}

namespace {

constexpr int B = 64;  // values a scale covers

// A warp takes a token's 1024 values (or the last ones) at a time: 32 a lane, 16 blocks.
template <bool BF16>
__global__ void __launch_bounds__(256) i8_quant(const legion_dense_i8_quant p) {
    const int     lane = threadIdx.x % 32;
    const int64_t per = (p.k + 1023) / 1024, all = per * p.n;
    for (int64_t w = (int64_t) blockIdx.x * 8 + threadIdx.x / 32; w < all; w += (int64_t) gridDim.x * 8) {
        const int64_t t = w / per;
        const int     k0 = (int) (w % per) * 1024;
        // Lane l: values 8 l .. + 7 of each 256; 4 such.
        float v[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int64_t at = t * p.x_ld + k0 + i * 256 + lane * 8;
            const bool    in = k0 + i * 256 + lane * 8 < p.k;
            if (BF16) {
                const uint4 r = in ? *(const uint4 *) ((const __nv_bfloat16 *) p.x + at) : make_uint4(0, 0, 0, 0);
                const uint32_t q[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[i][2 * j]     = __uint_as_float(q[j] << 16);
                    v[i][2 * j + 1] = __uint_as_float(q[j] & 0xffff0000u);
                }
            } else {
                const float4 * f = (const float4 *) ((const float *) p.x + at);
                const float4   a = in ? f[0] : make_float4(0, 0, 0, 0), b = in ? f[1] : make_float4(0, 0, 0, 0);
                v[i][0] = a.x, v[i][1] = a.y, v[i][2] = a.z, v[i][3] = a.w;
                v[i][4] = b.x, v[i][5] = b.y, v[i][6] = b.z, v[i][7] = b.w;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = k0 + i * 256 + lane * 8;
            float     m = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                m = fmaxf(m, fabsf(v[i][j]));
            }
            // The block's 8 lanes.
#pragma unroll
            for (int o = 1; o < 8; o *= 2) {
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
            }
            if (k >= p.k) {
                continue;
            }
            // The exact quotient, as the CPU op's: fast math's would move halves to the next code.
            const float s = m * (1.0f / 127.0f), inv = m > 0.0f ? __fdiv_rn(127.0f, m) : 0.0f;
            uint32_t    c[2] = {0, 0};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = __float2int_rn(v[i][j] * inv);
                c[j / 4] |= (uint32_t) (q & 0xff) << (8 * (j % 4));
            }
            *(uint2 *) (p.codes + t * p.k + k) = make_uint2(c[0], c[1]);
            if (lane % 8 == 0) {
                p.scale[(t / 32 * (p.k / B) + k / B) * 32 + t % 32] = s;
            }
        }
    }
}

constexpr int TM = 256, TN = 128, STAGES = 3;
constexpr int CH = B / 16;  // 16-byte pieces of a stage's row
struct Stage {
    unsigned char w[TM * B], x[TN * B];
    float         ws[TM], xs[TN];
};
constexpr int OUT_LD = 64 + 4;  // floats of a staged token's 64 rows
static_assert(sizeof(Stage) * STAGES <= 99 * 1024, "sm_89's shared memory");
static_assert(8 * 8 * OUT_LD * 4 <= sizeof(Stage) * STAGES, "the outputs' staging");

// Byte offset of piece `ch` of row `r`: the 8 rows an ldmatrix reads hit all banks.
__device__ __forceinline__ int off(int r, int ch) {
    return r * B + (ch ^ (r / 2 % CH)) * 16;
}

__device__ __forceinline__ void copy16(void * s, const void * g, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((uint32_t) __cvta_generic_to_shared(s)),
                 "l"(g), "r"(ok ? 16 : 0));
#endif
}

__global__ void __launch_bounds__(256, 1) i8_gemm(const legion_dense_i8_gemm p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem[];
    Stage * const st   = (Stage *) smem;
    const int     tid = threadIdx.x, warp = tid / 32, lane = tid % 32, wm = warp / 2, wn = warp % 2;
    const int     m0 = blockIdx.x * TM, n0 = blockIdx.y * TN, nc = p.k / B;

    // Where row r of the joined matrix lies, or that it is past the end.
    struct Row {
        const int8_t * w;
        const float *  scale;
        bool           ok;
    };
    auto find = [&](int r) {
        Row o{p.part[0].w, p.part[0].scale, r < p.m};
        if (o.ok) {
            int i = 0;
            while (r >= p.part[i].m) {
                r -= (int) p.part[i++].m;
            }
            o.w     = p.part[i].w + (int64_t) r * p.k;
            o.scale = p.part[i].scale + (int64_t) (r / 32) * 32 * nc + r % 32;
        }
        return o;
    };
    constexpr int NR = TM * CH / 256;
    Row           rows[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) {
        rows[i] = find(m0 + (tid + i * 256) / CH);
    }
    const Row srow = find(m0 + tid * 4);  // threads 0-63: 4 rows' scales

    auto load = [&](int c, int s) {
        Stage & S = st[s];
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            const int q = tid + i * 256, r = q / CH, ch = q % CH;
            copy16(S.w + off(r, ch), rows[i].w + c * B + ch * 16, rows[i].ok);
        }
#pragma unroll
        for (int i = 0; i < TN * CH / 256; ++i) {
            const int q = tid + i * 256, r = q / CH, ch = q % CH;
            const bool ok = n0 + r < p.n;
            copy16(S.x + off(r, ch), p.x + (int64_t) (ok ? n0 + r : 0) * p.k + c * B + ch * 16, ok);
        }
        // Threads 0-63 the rows' scales, 64-95 the tokens', 16 bytes each.
        if (tid < TM / 4) {
            copy16(S.ws + tid * 4, srow.scale + c * 32, srow.ok);
        } else if (tid < (TM + TN) / 4) {
            const int  t  = n0 + tid * 4 - TM;
            const bool ok = t < p.n;
            copy16(S.xs + (tid * 4 - TM), p.xscale + (ok ? ((int64_t) (t / 32) * nc + c) * 32 + t % 32 : 0), ok);
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[i][j][e] = 0.0f;
            }
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nc) {
            load(s, s);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int c = 0; c < nc; ++c) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2));
        __syncthreads();
        if (c + STAGES - 1 < nc) {
            load(c + STAGES - 1, (c + STAGES - 1) % STAGES);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        const Stage & S = st[c % STAGES];
        uint32_t      b[2][8][2];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int      t = wn * 64 + j * 16 + lane % 8 + (lane / 16) * 8;
                const uint32_t a = (uint32_t) __cvta_generic_to_shared(S.x + off(t, kk * 2 + (lane / 8) % 2));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(b[kk][2 * j][0]), "=r"(b[kk][2 * j][1]), "=r"(b[kk][2 * j + 1][0]),
                               "=r"(b[kk][2 * j + 1][1])
                             : "r"(a));
            }
        float xs[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 v = *(const float2 *) (S.xs + wn * 64 + j * 8 + (lane % 4) * 2);
            xs[j][0] = v.x, xs[j][1] = v.y;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t a[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const uint32_t at =
                    (uint32_t) __cvta_generic_to_shared(S.w + off(wm * 64 + i * 16 + lane % 16, kk * 2 + lane / 16));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a[kk][0]), "=r"(a[kk][1]), "=r"(a[kk][2]), "=r"(a[kk][3])
                             : "r"(at));
            }
            // The sums start at 1.5 * 2^23's bits, so as F32 they are that plus the sum (at most
            // 64 * 127^2 < 2^22): no conversion.
            int d[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    d[j][e] = 0x4b400000;
                }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(d[j][0]), "+r"(d[j][1]), "+r"(d[j][2]), "+r"(d[j][3])
                        : "r"(a[kk][0]), "r"(a[kk][1]), "r"(a[kk][2]), "r"(a[kk][3]), "r"(b[kk][j][0]),
                          "r"(b[kk][j][1]));
                }
            const float w0 = S.ws[wm * 64 + i * 16 + lane / 4], w1 = S.ws[wm * 64 + i * 16 + lane / 4 + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float v = __int_as_float(d[j][e]) - 12582912.0f;
                    acc[i][j][e]  = fmaf(v * xs[j][e % 2], e < 2 ? w0 : w1, acc[i][j][e]);
                }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    // The outputs, an n8 token tile of the warp's 64 rows at a time in whole runs of a token's.
    float * const o = (float *) smem + warp * 8 * OUT_LD;
    const int     r0 = m0 + wm * 64;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                o[(2 * (lane % 4) + e % 2) * OUT_LD + i * 16 + lane / 4 + (e / 2) * 8] = acc[i][j][e];
            }
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int     idx = q * 32 + lane, tk = idx / 16, c = idx % 16 * 4;
            const int64_t tok = n0 + wn * 64 + j * 8 + tk;
            if (tok < p.n && r0 + c < p.m) {
                *(float4 *) (p.dst + tok * p.m + r0 + c) = *(const float4 *) (o + tk * OUT_LD + c);
            }
        }
        __syncwarp();
    }
#else
    (void) p;
    __trap();
#endif
}

}  // namespace

extern "C" int legion_dense_i8_quant_launch(const legion_dense_i8_quant * p, void * stream) {
    if (p->k < B || p->k % B != 0 || p->n < 1 || p->x_ld % 8 != 0 || (uintptr_t) p->x % 16 != 0) {
        return (int) cudaErrorInvalidValue;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t      warps = (int64_t) ((p->k + 1023) / 1024) * p->n;
    const int          sms = legion_device::sm_count(), ctas = (int) ((warps + 7) / 8);
    const int          grid = ctas < 4 * sms ? ctas : 4 * sms;
    p->bf16 ? i8_quant<true><<<grid, 256, 0, st>>>(*p) : i8_quant<false><<<grid, 256, 0, st>>>(*p);
    return (int) cudaGetLastError();
}

extern "C" int legion_dense_i8_gemm_launch(const legion_dense_i8_gemm * p, void * stream) {
    static std::atomic<int8_t> opt[GGML_CUDA_MAX_DEVICES];
    constexpr int              bytes = (int) sizeof(Stage) * STAGES;
    int64_t                    m     = 0;
    bool                       ok    = p->parts >= 1 && p->parts <= 4;
    for (int i = 0; ok && i < p->parts; ++i) {
        ok = p->part[i].m >= 32 && p->part[i].m % 32 == 0;
        m += p->part[i].m;
    }
    if (!ok || m != p->m || p->k < B || p->k % B != 0 || p->n < 1 || (uintptr_t) p->dst % 16 != 0 ||
        !legion_device::smem_opt_in(opt, i8_gemm, bytes)) {
        return (int) cudaErrorInvalidValue;
    }
    i8_gemm<<<dim3((p->m + TM - 1) / TM, (p->n + TN - 1) / TN), 256, bytes, (cudaStream_t) stream>>>(*p);
    return (int) cudaGetLastError();
}
