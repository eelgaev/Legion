// Few-row MMQ for MUL_MAT_ID (#1414): routed-expert matmuls of 2-24 token steps (multi-sequence
// decode) on int8 tensor cores, MXFP4, Q8_0 and Q4_K experts. Shapes and the choice to use it are on
// the Rust side (src/model/core/mmq_few.rs); opt-in (`legion serve --expert-mmq-few`).
//
// A port of llama.cpp's few-row MMQ, ggml/src/ggml-cuda/mmq-few.cu and its src1 quantizer in
// quantize.cu (MIT): "CUDA: few-row MMQ for BS 2-24" (ggml-org/llama.cpp#31533) and "CUDA:
// few-row MMQ for MUL_MAT_ID" (#32065) by anujj, "CUDA: few-row MMQ for MXFP4" (#34768) by Ryn
// Wang. Only its MUL_MAT_ID form is here (one column group of 8 per expert and CTA, ncg = 1, one
// 16-row MMA tile a warp), without PDL, BF16 outputs or the RDNA WMMA variant.
//
//   dst[t][j][r] = sum_e W_{ids[t][j]}[r][e] * X[t][j or 0][e]
//
// - `quant`: one CTA per (token, slot) entry and 512 values. Every CTA builds the plan in shared
//   memory: the entries counted per expert, the experts in id order, each expert's entries in
//   groups of up to 8 ("pairs": expert, count, entries). The entries of an expert are ranked by
//   their index, not by token as upstream's bit mask does, so a token may name one expert in
//   several slots and more than 32 tokens would fit. CTA (0, 0) writes the pairs. Each CTA
//   quantizes its entry's 512 values to Q8_1 per 32 (amax / 127, upstream's rounding) straight
//   into the B fragment layout of its pair's column, so the matmul loads its fragments with
//   one 16-byte load per lane and sub-block pair. A skipped slot (id < 0 or past the experts) has
//   its dst row zeroed.
// - `mm<T, NUS>`: grid (row blocks, pairs); pairs past the plan's count return at once. Each warp
//   streams raw weight rows (units of 256 values, NUS units a stage) through its own two-stage
//   cp.async ring and multiplies 16 rows x 8 columns per 32 values with one m16n8k32 int8 MMA, the
//   int result scaled by the weight block's and the column's scales into an F32 sum. Rows of 8+
//   units: the 4 warps split K (16 rows a CTA, a fixed-order reduction over the warps); shorter
//   rows: each warp its own 16 rows (64 a CTA). Upstream needs NUS = 2 units a stage for these
//   types; NUS = 1 here takes rows of an odd unit count too (NemoChonk's 768-wide up projection),
//   from 16-byte chunks that start before the row where the stage is not 16-byte aligned (as
//   upstream does for its unaligned types). On compute capability 12.x (GB10) the CTA's rows are
//   first prefetched into L2 in address order, as upstream does on the DGX Spark.
//
// Each output is the int dots of its 32-value blocks scaled and summed in K order per warp (then
// warps 1-3's sums onto warp 0's, in that order): fixed by the shapes, so the same inputs give the
// same bits every run, at every column position and pair split. Not ggml-cuda 0.27's MMVQ or MMQ
// bits (other chains; on Blackwell its MMQ of MXFP4 quantizes the activations to FP4): opt-in.
//
// The bodies need cp.async and int8 mma.sync (sm_80+); older targets (a V100) compile a trap and
// the launcher refuses there (the Rust side keeps those GPUs on ggml).

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"

#include "device_cache.cuh"
#include "relu_clamp.cuh"

#include <atomic>
#include <cstdint>

extern "C" {

struct legion_mmq_few {
    const char * w;        // expert 0; expert e at w + e * w_nb2, rows w_nb1 bytes apart
    int64_t w_nb1, w_nb2;
    const float * x;       // [n_tok][n_x][k]: x_nb1 bytes per slot, x_nb2 per token
    int64_t x_nb1, x_nb2;
    int32_t n_x;           // 1 (shared by all slots: gate, up) or n_used (down)
    const int32_t * ids;   // [n_tok][n_used], ids_nb1 bytes per token
    int64_t ids_nb1;
    float * dst;           // [n_tok][n_used][rows]
    int64_t dst_nb1, dst_nb2;
    int32_t k, rows, n_used, n_tok, n_expert;
    // Scratch (one buffer of the GPU per stream, outside the graphs): the pairs (int32,
    // npairs_max x PAIR_INTS) at 0, the quantized activations (int4, npairs_max x k/256 x
    // Q8_1_INT4) at y_off.
    char * scratch;
    int64_t y_off;
    int32_t npairs_max;
    // 1: each output goes through NemoChonk's clamped squared ReLU (relu_clamp.cuh, act_inv =
    // 1 / act_c, act_c <= 0: no clamp) as the separate ggml ops would compute it; 0: as is.
    int32_t act;
    float act_inv, act_c;
};

// Returns a cudaError_t (cudaErrorInvalidValue: a type or shape the kernels do not take, or no
// sm_80+ code for the device).
int legion_mmq_few_launch(int type, const legion_mmq_few * p, void * stream);

// A plain matmul (#1414, `--dense-mmq-few`): w one Q8_0 weight [rows][k] (rows w_nb1 bytes apart),
// x [n_tok][k] (x_nb2 bytes per column), dst [n_tok][rows] (dst_nb2 bytes per column), 1-24 columns,
// the quantized activations at scratch + y_off; ids, n_x, n_used, n_expert and the pairs unused.
int legion_mmq_few_dense_launch(int type, const legion_mmq_few * p, void * stream);

}  // extern "C"

namespace {

constexpr int NWARPS     = 4;
constexpr int NROWS      = 16;  // weight rows of one MMA tile
constexpr int NCOLS      = 8;   // columns of a pair
constexpr int PAIR_INTS  = 2 + NCOLS;
constexpr int Q8_1_INT4  = 4 * WARP_SIZE + 4 * 4;  // int4 per 256 values of a pair
constexpr int QTHREADS   = 128;                    // threads of `quant`
constexpr int NSTAGES    = 2;

// Weight bytes per 256 values.
__host__ __device__ constexpr int unit_size(int type) {
    return type == GGML_TYPE_MXFP4 ? 8 * (int) sizeof(block_mxfp4)
         : type == GGML_TYPE_Q8_0  ? 8 * (int) sizeof(block_q8_0)
         : type == GGML_TYPE_Q4_K  ? (int) sizeof(block_q4_K)
         : 0;
}

// Q4_K also needs the activation sums for its mins: (d, sum) as half2 (upstream's DS4); the others
// d as float (D4).
__host__ __device__ constexpr bool ds4(int type) {
    return type == GGML_TYPE_Q4_K;
}

__host__ __device__ constexpr bool unaligned(int type, int nus) {
    return (nus * unit_size(type)) % 16 != 0;
}

__host__ __device__ constexpr int nchunks(int type, int nus) {
    return unaligned(type, nus) ? (14 + nus * unit_size(type) + 15) / 16 : nus * unit_size(type) / 16;
}

// Unaligned rows padded to an odd number of 16-byte chunks against bank conflicts (upstream).
__host__ __device__ constexpr int sram_stride(int type, int nus) {
    return unaligned(type, nus) && nchunks(type, nus) % 2 == 0 ? 16 * (nchunks(type, nus) + 1)
                                                                : 16 * nchunks(type, nus);
}

__host__ __device__ constexpr int smem_bytes(int type, int nus) {
    return NWARPS * NSTAGES * NROWS * sram_stride(type, nus);
}

// ---------------------------------------------------------------------------------------------
// quant: the plan and the activations in the B fragment layout (upstream's quantize.cuh):
//   qs: int4[4][32], [j][lane] holds the B fragments of sub-blocks 2j and 2j+1 of lane (g, t): the
//       values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of column g.
//   ds: int4[4][4], [t][j] holds d (float) or (d, sum) (half2) of the columns 2t and 2t+1 for
//       sub-block 2j, then 2j+1.

// Stores the 4 values xi of a thread, values [iu, iu + 4) of column g in a unit of 256 values.
template <bool DS4>
__device__ __forceinline__ void quant_store(const float4 xi, int4 * yg, const int iu, const int g) {
    // the 32 values of a sub-block are held by 8 threads
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    [[maybe_unused]] float sum = 0.0f;
    if constexpr (DS4) {
        int si = q.x + q.y + q.z + q.w;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            si += __shfl_xor_sync(0xFFFFFFFF, si, offset, WARP_SIZE);
        }
        sum = d * si;
    }

    const int s = iu / QK8_1;  // sub-block
    const int k = iu % QK8_1;  // first value in the sub-block
    *((char4 *) ((int *) (yg + (s / 2) * WARP_SIZE + 4 * g + (k % 16) / 4) + 2 * (s % 2) + k / 16)) = q;
    if (k == 0) {
        int4 * ds = yg + 4 * WARP_SIZE + 4 * (g / 2) + s / 2;
        if constexpr (DS4) {
            ((half2 *) ds)[2 * (s % 2) + g % 2] = make_half2(d, sum);
        } else {
            ((float *) ds)[2 * (s % 2) + g % 2] = d;
        }
    }
}

// grid (n_tok * n_used, ceil(k / 512)), QTHREADS threads; shared: ent[P], cnt[E], pair0[E], npairs.
template <bool DS4>
__global__ void __launch_bounds__(QTHREADS) mmq_few_quant(const legion_mmq_few p) {
    extern __shared__ int qsh[];
    const int P = gridDim.x;
    const int E = p.n_expert;
    int * ent   = qsh;          // expert of each entry, -1: skipped
    int * cnt   = ent + P;      // entries per expert
    int * pair0 = cnt + E;      // first pair of each expert
    int & npairs = pair0[E];

    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        const int e = *(const int32_t *) ((const char *) p.ids + (i / p.n_used) * p.ids_nb1 + (i % p.n_used) * 4);
        ent[i] = e >= 0 && e < E ? e : -1;
    }
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        cnt[e] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        if (ent[i] >= 0) {
            atomicAdd(&cnt[ent[i]], 1);
        }
    }
    __syncthreads();
    if (threadIdx.x < WARP_SIZE) {
        const int per_lane = (E + WARP_SIZE - 1) / WARP_SIZE;
        const int e0 = min((int) threadIdx.x * per_lane, E);
        const int e1 = min(e0 + per_lane, E);
        int n = 0;
        for (int e = e0; e < e1; ++e) {
            n += (cnt[e] + NCOLS - 1) / NCOLS;
        }
        int incl = n;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFF, incl, offset, WARP_SIZE);
            if ((int) threadIdx.x >= offset) {
                incl += v;
            }
        }
        int q = incl - n;
        for (int e = e0; e < e1; ++e) {
            pair0[e] = q;
            q += (cnt[e] + NCOLS - 1) / NCOLS;
        }
        if (threadIdx.x == WARP_SIZE - 1) {
            npairs = q;
        }
    }
    __syncthreads();

    // rank of entry i: the earlier entries of its expert
    auto rank = [&](const int i, const int e) {
        int r = 0;
        for (int j = 0; j < i; ++j) {
            r += ent[j] == e;
        }
        return r;
    };

    int * pairs = (int *) p.scratch;
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        for (int i = threadIdx.x; i < P; i += blockDim.x) {
            const int e = ent[i];
            if (e < 0) {
                continue;
            }
            const int r = rank(i, e);
            int * pair = pairs + (pair0[e] + r / NCOLS) * PAIR_INTS;
            pair[2 + r % NCOLS] = i;
            if (r % NCOLS == 0) {
                pair[0] = e;
                pair[1] = min(cnt[e] - r, NCOLS);
            }
        }
        for (int q = npairs + threadIdx.x; q < p.npairs_max; q += blockDim.x) {
            pairs[q * PAIR_INTS + 1] = 0;
        }
    }

    const int i  = blockIdx.x;
    const int e  = ent[i];
    const int it = i / p.n_used;
    const int is = i % p.n_used;
    if (e < 0) {
        if (blockIdx.y == 0) {
            float * row = (float *) ((char *) p.dst + it * p.dst_nb2 + is * p.dst_nb1);
            for (int r = threadIdx.x; r < p.rows; r += blockDim.x) {
                row[r] = 0.0f;
            }
        }
        return;
    }
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= p.k) {
        return;
    }
    const float4 xi = *(const float4 *) ((const char *) p.x + it * p.x_nb2 + (is % p.n_x) * p.x_nb1 + i0 * 4);
    const int r = rank(i, e);
    int4 * y = (int4 *) (p.scratch + p.y_off);
    int4 * yg = y + (int64_t(pair0[e] + r / NCOLS) * (p.k / QK_K) + i0 / QK_K) * Q8_1_INT4;
    quant_store<DS4>(xi, yg, (int) (i0 % QK_K), r % NCOLS);
}

// ---------------------------------------------------------------------------------------------
// mm

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define LEGION_MMQ_FEW_BODY 1
#endif

#ifdef LEGION_MMQ_FEW_BODY

// ggml-cuda/mmq-load-tiles.cuh (MIT): a Q4_K block's 6-bit scales, four per int.
__device__ __forceinline__ int unpack_scales_q45_K(const int * scales, const int ksc) {
    return ((scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F) |
           ((scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030);
}

__device__ __forceinline__ void cp_async16(unsigned int dst, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// The activation fragments of a lane for one unit of 256 values.
struct y_frag {
    int4 qs[4];
    int4 ds[4];
};

__device__ __forceinline__ void load_y(y_frag & yf, const int4 * y) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.qs[j] = y[j * WARP_SIZE + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.ds[j] = y[4 * WARP_SIZE + 4 * (threadIdx.x % 4) + j];
    }
}

__device__ __forceinline__ int2 get_b(const y_frag & yf, const int s) {
    const int4 q = yf.qs[s / 2];
    return s % 2 == 0 ? make_int2(q.x, q.y) : make_int2(q.z, q.w);
}

template <bool DS4>
__device__ __forceinline__ float2 get_d(const y_frag & yf, const int s) {
    if constexpr (!DS4) {
        const float * d = (const float *) &yf.ds[s / 2];
        return make_float2(d[2 * (s % 2) + 0], d[2 * (s % 2) + 1]);
    } else {
        const half2 * ds = (const half2 *) &yf.ds[s / 2];
        return make_float2(__low2float(ds[2 * (s % 2) + 0]), __low2float(ds[2 * (s % 2) + 1]));
    }
}

__device__ __forceinline__ float2 get_sum(const y_frag & yf, const int s) {
    const half2 * ds = (const half2 *) &yf.ds[s / 2];
    return make_float2(__high2float(ds[2 * (s % 2) + 0]), __high2float(ds[2 * (s % 2) + 1]));
}

// m16n8k32 s8 MMA: A rows g and g + 8 (lo: k = 4t.., hi: k = 16 + 4t..), B column g.
// C[0], C[1]: row g, columns 2t and 2t + 1; C[2], C[3]: row g + 8.
__device__ __forceinline__ void mma_s8(int (&c)[4], const int (&lo)[2], const int (&hi)[2], const int2 b) {
    c[0] = c[1] = c[2] = c[3] = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(lo[0]), "r"(lo[1]), "r"(hi[0]), "r"(hi[1]), "r"(b.x), "r"(b.y));
}

// sum += d * (C * ls) of sub-block s for each of the NCG column groups, ls the weight rows' scales
// (upstream's mmq_few_mma_add).
template <bool DS4, int NCG, typename scale_t>
__device__ __forceinline__ void mma_add(const int (&lo)[2], const int (&hi)[2], const scale_t (&ls)[2],
                                        const y_frag (&yf)[NCG], const int s, float (&sum)[NCG][4]) {
#pragma unroll
    for (int g = 0; g < NCG; ++g) {
        int c[4];
        mma_s8(c, lo, hi, get_b(yf[g], s));
        const float2 d = get_d<DS4>(yf[g], s);
        sum[g][0] += d.x * float(c[0] * ls[0]);
        sum[g][1] += d.y * float(c[1] * ls[0]);
        sum[g][2] += d.x * float(c[2] * ls[1]);
        sum[g][3] += d.y * float(c[3] * ls[1]);
    }
}

// One unit of 256 values of the 16 rows of a warp; x[0], x[1] are the rows g and g + 8 of lane
// (g, t). The lane decodes the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of each sub-block,
// once for the NCG column groups (MUL_MAT_ID: 1).
template <int T, int NCG>
__device__ __forceinline__ void vec_dot(const char * const (&x)[2], const y_frag (&yf)[NCG], float (&sum)[NCG][4]) {
    const int t = threadIdx.x % 4;
    if constexpr (T == GGML_TYPE_Q4_K) {
        int   qs[2][4][2];
        int   sc[2][2];
        int   mn[2][2];
        float d[2];
        float dmin[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q4_K * bx = (const block_q4_K *) x[r];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qs[r][j][0] = get_int_b4(bx->qs + 32 * j,      t);
                qs[r][j][1] = get_int_b4(bx->qs + 32 * j + 16, t);
            }
            const int4 hdr = *(const int4 *) bx;  // dm and the 12 scale bytes
            const int scales[3] = {hdr.y, hdr.z, hdr.w};
            sc[r][0] = unpack_scales_q45_K(scales, 0);
            sc[r][1] = unpack_scales_q45_K(scales, 1);
            mn[r][0] = unpack_scales_q45_K(scales, 2);
            mn[r][1] = unpack_scales_q45_K(scales, 3);
            const float2 dm = __half22float2(bx->dm);
            d[r]    = dm.x;
            dmin[r] = dm.y;
        }
        float sum_d[NCG][4];
        float sum_m[NCG][4];
#pragma unroll
        for (int g = 0; g < NCG; ++g) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                sum_d[g][l] = 0.0f;
                sum_m[g][l] = 0.0f;
            }
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int j     = s / 2;
            const int shift = 4 * (s % 2);
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = (qs[r][j][0] >> shift) & 0x0F0F0F0F;
                hi[r] = (qs[r][j][1] >> shift) & 0x0F0F0F0F;
            }
            const int   ls[2] = {(sc[0][s / 4] >> (8 * (s % 4))) & 0xFF, (sc[1][s / 4] >> (8 * (s % 4))) & 0xFF};
            const float m0    = (mn[0][s / 4] >> (8 * (s % 4))) & 0xFF;
            const float m1    = (mn[1][s / 4] >> (8 * (s % 4))) & 0xFF;
            mma_add<true, NCG>(lo, hi, ls, yf, s, sum_d);
#pragma unroll
            for (int g = 0; g < NCG; ++g) {
                const float2 sm = get_sum(yf[g], s);
                sum_m[g][0] += m0 * sm.x;
                sum_m[g][1] += m0 * sm.y;
                sum_m[g][2] += m1 * sm.x;
                sum_m[g][3] += m1 * sm.y;
            }
        }
#pragma unroll
        for (int g = 0; g < NCG; ++g) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                sum[g][l] += d[l / 2] * sum_d[g][l] - dmin[l / 2] * sum_m[g][l];
            }
        }
    } else {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            int   lo[2];
            int   hi[2];
            float d[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if constexpr (T == GGML_TYPE_Q8_0) {
                    const block_q8_0 * bx = (const block_q8_0 *) x[r] + s;
                    lo[r] = get_int_b2(bx->qs,      t);
                    hi[r] = get_int_b2(bx->qs + 16, t);
                    d[r]  = __half2float(bx->d);
                } else {
                    // MXFP4: 17-byte blocks, the 16 nibble bytes after the E8M0 scale
                    const uint32_t * xw = (const uint32_t *) x[r];
                    const int byte_off  = s * (int) sizeof(block_mxfp4) + 1 + 4 * t;
                    const int word      = byte_off / 4;
                    const int rem       = (s * (int) sizeof(block_mxfp4) + 1) % 4;
                    const uint32_t q4   = rem == 0 ? xw[word] : __funnelshift_r(xw[word], xw[word + 1], 8 * rem);
                    const int2 v        = get_int_from_table_16(q4, kvalues_mxfp4);
                    lo[r] = v.x;
                    hi[r] = v.y;
                    d[r]  = ggml_cuda_e8m0_to_fp32(((const block_mxfp4 *) x[r] + s)->e) * 0.5f;
                }
            }
            mma_add<false, NCG>(lo, hi, d, yf, s, sum);
        }
    }
}

#endif  // LEGION_MMQ_FEW_BODY

// grid (row blocks, npairs_max; DENSE: 1), block (32, NWARPS), smem_bytes(T, NUS) of dynamic shared
// memory. MUL_MAT_ID: NCG 1.
template <int T, int NUS, int NCG, bool DENSE>
__global__ void __launch_bounds__(NWARPS * WARP_SIZE, 1) mmq_few_mm(const legion_mmq_few p) {
#ifdef LEGION_MMQ_FEW_BODY
    constexpr int  usz          = unit_size(T);
    constexpr bool unal         = unaligned(T, NUS);
    constexpr int  nch          = nchunks(T, NUS);
    constexpr int  stride       = sram_stride(T, NUS);
    constexpr int  nbytes_stage = NROWS * stride;
    constexpr int  ncopies      = NROWS * nch;

    extern __shared__ __align__(16) char data[];
    char * ring = data + threadIdx.y * NSTAGES * nbytes_stage;

    // MUL_MAT_ID: the CTA's pair (expert, up to 8 entries); DENSE: all n_tok columns of the one
    // weight, in NCG groups of 8.
    const int * pair = DENSE ? nullptr : (const int *) p.scratch + blockIdx.y * PAIR_INTS;
    const int ncols = DENSE ? p.n_tok : pair[1];
    if (ncols == 0) {
        return;
    }
    const int nunits  = p.k / QK_K;
    const int nrows_x = p.rows;
    const bool ksplit = DENSE || nunits >= 2 * NWARPS;
    const int row0_blk = blockIdx.x * (ksplit ? NROWS : NWARPS * NROWS);
    const int row0     = ksplit ? row0_blk : row0_blk + threadIdx.y * NROWS;
    const int iu_begin = ksplit ? NUS * threadIdx.y : 0;
    const int iu_step  = ksplit ? NUS * NWARPS : NUS;

    const char * x = DENSE ? p.w : p.w + int64_t(pair[0]) * p.w_nb2;
    const int64_t stride_row_x = p.w_nb1;
    const int4 * y = (const int4 *) (p.scratch + p.y_off) + (DENSE ? 0 : int64_t(blockIdx.y) * nunits * Q8_1_INT4);

    auto load_stage = [&](const int stage, const int iu0) {
        const unsigned int dst_stage = (unsigned int) __cvta_generic_to_shared(ring + stage * nbytes_stage);
#pragma unroll
        for (int c0 = 0; c0 < ncopies; c0 += WARP_SIZE) {
            const int c  = c0 + threadIdx.x;
            const int i  = c / nch;
            const int ic = c % nch;
            if (ncopies % WARP_SIZE == 0 || c < ncopies) {
                const int row = min(row0 + i, nrows_x - 1);
                const char * src = x + int64_t(row) * stride_row_x + int64_t(iu0) * usz;
                if constexpr (unal) {
                    const int off = (int) ((uintptr_t) src % 16);
                    if (16 * ic < off + NUS * usz) {
                        cp_async16(dst_stage + i * stride + 16 * ic, src - off + 16 * ic);
                    }
                } else {
                    cp_async16(dst_stage + i * stride + 16 * ic, src + 16 * ic);
                }
            }
        }
    };

    // offsets of the rows of this lane from their 16-byte boundary
    int off_row[2] = {0, 0};
    if constexpr (unal) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = min(row0 + (int) threadIdx.x / 4 + 8 * r, nrows_x - 1);
            off_row[r] = (int) ((uintptr_t) (x + int64_t(row) * stride_row_x) % 16);
        }
    }

#if __CUDA_ARCH__ >= 1200
    // GB10: its DRAM serves the short row pieces of the stage copies slowly, so the CTA's rows are
    // first prefetched into L2 in address order (upstream, DGX Spark only).
    {
        const int     tid       = threadIdx.y * WARP_SIZE + threadIdx.x;
        const int     nrows_blk = min(ksplit ? NROWS : NWARPS * NROWS, nrows_x - row0_blk);
        const int64_t row_bytes = int64_t(nunits) * usz;
        const bool    contig    = stride_row_x == row_bytes;
        for (int ir = 0; ir < (contig ? 1 : nrows_blk); ++ir) {
            const uintptr_t p0 = (uintptr_t) (x + int64_t(row0_blk + ir) * stride_row_x);
            const uintptr_t p1 = p0 + (contig ? nrows_blk * row_bytes : row_bytes);
            for (uintptr_t a = (p0 & ~uintptr_t(127)) + 128 * tid; a < p1; a += 128 * NWARPS * WARP_SIZE) {
                asm volatile("prefetch.global.L2 [%0];\n" :: "l"(a));
            }
        }
    }
#endif

#pragma unroll
    for (int stage = 0; stage < NSTAGES - 1; ++stage) {
        const int iu0 = iu_begin + stage * iu_step;
        if (iu0 < nunits) {
            load_stage(stage, iu0);
        }
        cp_async_commit();
    }

    // The activation fragments of unit iu, group g: MUL_MAT_ID one group a pair; DENSE the groups of
    // a unit side by side (upstream's layout).
    auto y_at = [&](const int iu, const int g) { return y + (int64_t(iu) * NCG + g) * Q8_1_INT4; };
    // The next activation fragments are loaded right after the MMAs that use the current ones.
    y_frag yf[NUS][NCG];
    if (iu_begin < nunits) {
#pragma unroll
        for (int k = 0; k < NUS; ++k) {
#pragma unroll
            for (int g = 0; g < NCG; ++g) {
                load_y(yf[k][g], y_at(iu_begin + k, g));
            }
        }
    }

    float sum[NCG][4];
#pragma unroll
    for (int g = 0; g < NCG; ++g) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[g][l] = 0.0f;
        }
    }

    for (int iter = 0, iu0 = iu_begin; iu0 < nunits; ++iter, iu0 += iu_step) {
        const int iu_load = iu0 + (NSTAGES - 1) * iu_step;
        if (iu_load < nunits) {
            load_stage((iter + NSTAGES - 1) % NSTAGES, iu_load);
        }
        cp_async_commit();

        const bool has_next = iu0 + iu_step < nunits;

        cp_async_wait<NSTAGES - 1>();
        __syncwarp();

        const char * xs = ring + (iter % NSTAGES) * nbytes_stage;
        const int off_stage = unal ? (iu0 * usz) % 16 : 0;
#pragma unroll
        for (int k = 0; k < NUS; ++k) {
            const char * const xr[2] = {
                xs + (threadIdx.x / 4 + 0) * stride + (off_row[0] + off_stage) % 16 + k * usz,
                xs + (threadIdx.x / 4 + 8) * stride + (off_row[1] + off_stage) % 16 + k * usz,
            };
            vec_dot<T, NCG>(xr, yf[k], sum);
            if (has_next) {
#pragma unroll
                for (int g = 0; g < NCG; ++g) {
                    load_y(yf[k][g], y_at(iu0 + iu_step + k, g));
                }
            }
        }

        __syncwarp();  // the stage is overwritten in the next iteration
    }
    cp_async_wait<0>();

    // reduce the sums over the warps
    if (ksplit) {
        constexpr int nsum = NCG * 4;
        float * buf = (float *) data;
        __syncthreads();
        if (threadIdx.y > 0) {
#pragma unroll
            for (int g = 0; g < NCG; ++g) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    buf[((threadIdx.y - 1) * nsum + g * 4 + l) * WARP_SIZE + threadIdx.x] = sum[g][l];
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < NWARPS - 1; ++w) {
#pragma unroll
            for (int g = 0; g < NCG; ++g) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sum[g][l] += buf[(w * nsum + g * 4 + l) * WARP_SIZE + threadIdx.x];
                }
            }
        }
    }

#pragma unroll
    for (int g = 0; g < NCG; ++g) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int i = row0 + (l / 2) * 8 + threadIdx.x / 4;
            const int j = g * NCOLS + 2 * (threadIdx.x % 4) + l % 2;
            if (i < nrows_x && j < ncols) {
                float * out;
                if constexpr (DENSE) {
                    out = (float *) ((char *) p.dst + int64_t(j) * p.dst_nb2);
                } else {
                    const int e = pair[2 + j];  // token * n_used + slot
                    out = (float *) ((char *) p.dst + int64_t(e / p.n_used) * p.dst_nb2 + int64_t(e % p.n_used) * p.dst_nb1);
                }
                out[i] = p.act ? relu_clamp_sqr(sum[g][l], p.act_inv, p.act_c) : sum[g][l];
            }
        }
    }
#else
    (void) p;
    __trap();
#endif  // LEGION_MMQ_FEW_BODY
}

// Shared memory past the 48 KB default, once per kernel and device.
template <int T, int NUS, int NCG, bool DENSE>
bool smem_ready() {
    constexpr int bytes = smem_bytes(T, NUS);
    if (bytes <= 48 * 1024) {
        return true;
    }
    static std::atomic<int> state[GGML_CUDA_MAX_DEVICES];  // 0 unknown, 1 set, 2 failed
    const int dev = legion_device::current();
    if (dev < 0) {
        return false;
    }
    int st = state[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        const cudaError_t before = cudaPeekAtLastError();
        const bool ok = cudaFuncSetAttribute(mmq_few_mm<T, NUS, NCG, DENSE>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             bytes) == cudaSuccess;
        if (!ok) {
            legion_device::clear_own_error(before);
        }
        st = ok ? 1 : 2;
        state[dev].store(st, std::memory_order_relaxed);
    }
    return st == 1;
}

template <int T, int NUS, int NCG = 1, bool DENSE = false>
int launch_mm(const legion_mmq_few & p, cudaStream_t s) {
    if (!smem_ready<T, NUS, NCG, DENSE>()) {
        return cudaErrorInvalidValue;
    }
    const int nunits = p.k / QK_K;
    const int nrows_blk = (DENSE || nunits >= 2 * NWARPS ? 1 : NWARPS) * NROWS;
    const dim3 grid((p.rows + nrows_blk - 1) / nrows_blk, DENSE ? 1 : p.npairs_max);
    const dim3 block(WARP_SIZE, NWARPS);
    mmq_few_mm<T, NUS, NCG, DENSE><<<grid, block, smem_bytes(T, NUS), s>>>(p);
    return cudaSuccess;
}

template <int T>
int launch_type(const legion_mmq_few & p, cudaStream_t s) {
    const int nunits = p.k / QK_K;
    // Q8_0's two-unit stages take 68 KB a CTA (one CTA an SM): one unit a stage instead.
    if (T != GGML_TYPE_Q8_0 && nunits % 2 == 0) {
        return launch_mm<T, 2>(p, s);
    }
    return launch_mm<T, 1>(p, s);
}

// A plain matmul's NCG column groups (upstream's MUL_MAT form, ncg = ceil(n / 8), one 16-row tile a
// CTA, the warps splitting K): two units a stage up to two groups, one with three (registers).
template <int T>
int launch_dense(const legion_mmq_few & p, cudaStream_t s) {
    const int nunits = p.k / QK_K;
    const bool two = nunits % 2 == 0;
    switch ((p.n_tok + NCOLS - 1) / NCOLS) {
        case 1: return two ? launch_mm<T, 2, 1, true>(p, s) : launch_mm<T, 1, 1, true>(p, s);
        case 2: return two ? launch_mm<T, 2, 2, true>(p, s) : launch_mm<T, 1, 2, true>(p, s);
        case 3: return launch_mm<T, 1, 3, true>(p, s);
        default: return cudaErrorInvalidValue;
    }
}

// The dense quantizer: grid (n_tok rounded up to 8, ceil(k / 512)), QTHREADS threads. Column t goes to
// group t / 8, column t % 8 of each unit's fragments; the padding columns are zeros (upstream's
// quantize_mmq_few_q8_1).
template <bool DS4>
__global__ void __launch_bounds__(QTHREADS) mmq_few_quant_dense(const legion_mmq_few p) {
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= p.k) {
        return;
    }
    const int t = blockIdx.x;
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < p.n_tok) {
        xi = *(const float4 *) ((const char *) p.x + t * p.x_nb2 + i0 * 4);
    }
    const int ncg = gridDim.x / NCOLS;
    int4 * y = (int4 *) (p.scratch + p.y_off);
    int4 * yg = y + ((i0 / QK_K) * ncg + t / NCOLS) * Q8_1_INT4;
    quant_store<DS4>(xi, yg, (int) (i0 % QK_K), t % NCOLS);
}

// The sm_80+ code for the current device (cached per device).
bool has_code() {
    static std::atomic<int> state[GGML_CUDA_MAX_DEVICES];  // 0 unknown, 1 yes, 2 no
    const int dev = legion_device::current();
    if (dev < 0) {
        return false;
    }
    int st = state[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        st = legion_device::compute_capability() >= 80 && legion_device::sm80_code(mmq_few_mm<GGML_TYPE_MXFP4, 2, 1, false>) ? 1 : 2;
        state[dev].store(st, std::memory_order_relaxed);
    }
    return st == 1;
}

}  // namespace

extern "C" int legion_mmq_few_launch(int type, const legion_mmq_few * pp, void * stream) {
    const legion_mmq_few p = *pp;
    auto s = (cudaStream_t) stream;
    if (unit_size(type) == 0 || p.k % QK_K != 0 || p.n_tok < 1 || p.npairs_max < 1 || !has_code()) {
        return cudaErrorInvalidValue;
    }
    const int P = p.n_used * p.n_tok;
    const size_t qsmem = (size_t) (P + 2 * p.n_expert + 1) * sizeof(int);
    const dim3 qgrid(P, (p.k + 4 * QTHREADS - 1) / (4 * QTHREADS));
    if (ds4(type)) {
        mmq_few_quant<true><<<qgrid, QTHREADS, qsmem, s>>>(p);
    } else {
        mmq_few_quant<false><<<qgrid, QTHREADS, qsmem, s>>>(p);
    }
    int err = cudaSuccess;
    switch (type) {
        case GGML_TYPE_MXFP4: err = launch_type<GGML_TYPE_MXFP4>(p, s); break;
        case GGML_TYPE_Q8_0:  err = launch_type<GGML_TYPE_Q8_0>(p, s);  break;
        case GGML_TYPE_Q4_K:  err = launch_type<GGML_TYPE_Q4_K>(p, s);  break;
        default: return cudaErrorInvalidValue;
    }
    if (err != cudaSuccess) {
        return err;
    }
    return cudaGetLastError();
}

extern "C" int legion_mmq_few_dense_launch(int type, const legion_mmq_few * pp, void * stream) {
    const legion_mmq_few p = *pp;
    auto s = (cudaStream_t) stream;
    if (type != GGML_TYPE_Q8_0 || p.k % QK_K != 0 || p.n_tok < 1 || p.n_tok > 3 * NCOLS || !has_code()) {
        return cudaErrorInvalidValue;
    }
    const int ncg = (p.n_tok + NCOLS - 1) / NCOLS;
    const dim3 qgrid(ncg * NCOLS, (p.k + 4 * QTHREADS - 1) / (4 * QTHREADS));
    mmq_few_quant_dense<false><<<qgrid, QTHREADS, 0, s>>>(p);
    const int err = launch_dense<GGML_TYPE_Q8_0>(p, s);
    if (err != cudaSuccess) {
        return err;
    }
    return cudaGetLastError();
}
