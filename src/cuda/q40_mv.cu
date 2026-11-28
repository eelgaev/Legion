// Q4_0 matvecs of 1-8 columns on weights repacked for the prompt op (#1161), with the bits of
// ggml-cuda's quantize_q8_1 + mul_mat_vec_q pair on the weight as loaded. Kernel bodies only:
// the host side, the shapes and the CPU reference are in src/model/q40_mv.rs, which launches
// the kernels from `legion_q40_mv_kernels` with cudaLaunchKernelExC.
//
// The repacked weight (the prompt op's, src/cuda/q40_mm.cu): 32-row units u (rows 32 u ..
// 32 u + 31), each the k / 128 stages of 4 K blocks in order, a stage 2304 bytes:
// - 512 words of quants: block bl's word q of unit row 8 j + g at word ((bl 8 + g) 4 + q) 4 + j,
//   so one 16-byte read holds word q of the unit rows g, 8 + g, 16 + g, 24 + g;
// - then 128 F16 scales: block bl's of unit row 8 j + g at half (bl 8 + g) 4 + j.
// The same bytes as the Q4_0 rows, only moved.
//
// ggml's mul_mat_vec_q<Q4_0, N> (mmvq.cu, MIT) runs CTAs of NW warps (calc_nwarps, the GB10's
// table: 4 for 1-4 columns, 2 for 5-8, 8 for one column where doubling the warps halves the K
// loop's trips) over 1 or 2 rows. Thread t (0 .. 32 NW - 1) adds ggml's vec_dot_q4_0_q8_1 of
// block t / 2 + 16 NW i (i = 0, 1, ...), ints 2 (t % 2) and 2 (t % 2) + 1 of it, into an F32
// sum of its own, from 0, in that order, per row and column; lane l of warp 0 then adds warps
// 1 .. NW - 1's sums of lane l to its own, in that order, and warp_reduce_sum (xor 16, 8, 4, 2,
// 1) gives the output. A row's sum does not depend on the rows next to it.
//
// `mv<N, NW>`: a CTA of 256 threads is one unit's rows g of 8 / NW values of g (G of them), each
// 4 rows (8 j + g): thread 32 NW gi + t of the CTA is ggml's thread t of those 4 rows, so its
// warps are ggml's warps and the reduction above runs as ggml's, per row. A thread's step reads
// its 2 words of the 4 rows as two 16-byte loads (a lane pair 64 contiguous bytes, the CTA's
// G pairs 64 G), their 4 scales as one 8-byte load, and the column's 4 activation ints once for
// the 4 rows. Each product is ggml's own vec_dot_q4_0_q8_1_impl on the same ints and scales, so
// every output has ggml's bits. U: steps whose weight loads a thread issues before it
// multiplies them (a quarter of ggml's threads, so more loads in flight each); PF: steps ahead
// whose weights it sends towards L2 with each load (ggml's prefetch, 2 of its iterations);
// MB: CTAs an SM the registers must allow. Fewer than 8 / NW values of g a CTA where the
// reduction buffer would pass 48 KB. Under a programmatic dependent launch the first steps'
// weights go towards L2 before griddepcontrol.wait.
//
// - `quantize`: x as Q8_1 blocks, ggml's quantize_q8_1 (quantize.cu, MIT) value for value: one
//   thread per value, a warp per 32-value block, amax and sum by ggml's warp reductions,
//   d = amax / 127, q = roundf(x / d), ds = (d, sum) as half2. Column j's blocks at j k / 32.
//
// The same flags as ggml-cuda (--use_fast_math), so the same arithmetic.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"

#include <cstdint>

extern "C" {
struct legion_q40_mv {
    const void *  w;       // the repacked weight: rows / 32 units of k / 128 stages of 2304 bytes
    int32_t       rows;    // a multiple of 32
    int32_t       k;       // a multiple of 128
    const float * x;       // F32 [n][k], x_ld floats between columns (the quantization's input)
    int64_t       x_ld;
    void *        xq;      // Q8_1 blocks [n][k / 32]
    float *       dst;     // F32 [n][rows], dst_ld floats between columns
    int64_t       dst_ld;
    int32_t       n;       // 1-8
    int32_t       pdl;     // launched as a programmatic dependent launch
};
}

namespace {

constexpr int QUANTIZE_THREADS = 256;  // ggml's CUDA_QUANTIZE_BLOCK_SIZE
constexpr int RP_UNIT          = 32;    // rows a unit
constexpr int RP_CHUNK         = 2304;  // bytes a unit's stage
constexpr int RP_CHUNK16       = RP_CHUNK / 16;
constexpr int VARIANTS         = 5;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void prefetch_l2(const void * a) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
}

// Bytes of mv's reduction buffer for G groups of NW warps and N columns.
__host__ __device__ constexpr int red_bytes(int N, int NW, int G) {
    return G * (NW > 1 ? NW - 1 : 1) * N * 4 * 32 * 4;
}

// Values of g a CTA takes at N columns and NW warps: 8 / NW (256 threads), fewer where the
// reduction buffer would pass 48 KB.
__host__ __device__ constexpr int mv_groups(int N, int NW) {
    int g = 8 / NW;
    while (g > 1 && red_bytes(N, NW, g) > 48 * 1024) {
        g /= 2;
    }
    return g;
}

// Variant v: U, steps of weight loads in flight a thread (v 3: 1, else 2); PF, steps ahead of
// the one it loads that a thread sends towards L2 (v 0: none, v 1: 2, the next loop trip's,
// v 2 and 4: 4, v 3: 2, ggml's distance); MB, CTAs an SM the registers must allow (v 4: 2).
__host__ __device__ constexpr int mv_depth(int v) {
    return v == 3 ? 1 : 2;
}

__host__ __device__ constexpr int mv_ahead(int v) {
    return v == 0 ? 0 : v == 1 || v == 3 ? 2 : 4;
}

__host__ __device__ constexpr int mv_min_blocks(int v) {
    return v == 4 ? 2 : 1;
}

// ggml's quantize_q8_1 for one value per thread: grid (ceil(k / 256), n).
__global__ void __launch_bounds__(QUANTIZE_THREADS) quantize(const legion_q40_mv p) {
    pdl_wait();
    const int64_t i0 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= p.k) {
        return;
    }
    const int64_t j = blockIdx.y;
    block_q8_1 * y = (block_q8_1 *) p.xq + j * (p.k / QK8_1);
    const int64_t ib  = i0 / QK8_1;
    const int64_t iqs = i0 % QK8_1;

    const float xi = p.x[j * p.x_ld + i0];
    float amax = fabsf(xi);
    float sum = xi;

    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, sum);
}

__device__ __forceinline__ float q40_half(const uint32_t w, const int hi) {
    return __half2float(__ushort_as_half((unsigned short) (hi ? w >> 16 : w & 0xFFFF)));
}

// Rows 8 j + g (j = 0..3) of unit blockIdx.x / (8 / G) for N columns (see the file comment).
template <int N, int NW, int U, int G, int PF, int MB>
__global__ void __launch_bounds__(G * NW * WARP_SIZE, MB) mv(const legion_q40_mv p) {
    constexpr int BPI = 16 * NW;     // ggml's blocks_per_iter
    constexpr int CPU = 8 / G;       // CTAs a unit
    static_assert(8 % G == 0 && G * NW * WARP_SIZE <= 1024, "a CTA is G groups of ggml's warps");

    const int gi = threadIdx.x / (WARP_SIZE * NW);
    const int t  = threadIdx.x % (WARP_SIZE * NW);  // ggml's tid
    const int wi = t / WARP_SIZE;                    // ggml's warp
    const int l  = t % WARP_SIZE;
    const int u  = blockIdx.x / CPU;
    const int g  = (blockIdx.x % CPU) * G + gi;
    const int h  = t % 2;
    const int nb = p.k / QK4_0;

    const uint4 * wu = (const uint4 *) ((const char *) p.w + (int64_t) u * (p.k / 128) * RP_CHUNK);
    const block_q8_1 * y = (const block_q8_1 *) p.xq;

    // Under a programmatic dependent launch: the first steps' weights (no kernel's output) on
    // their way to L2 while the kernel ahead (the quantization) ends: 2, or the PF the loop
    // below does not send ahead itself.
    if (p.pdl) {
#pragma unroll
        for (int s = 0; s < (PF > 0 ? PF : 2); s++) {
            const int kbx = t / 2 + s * BPI;
            if (kbx < nb) {
                const uint4 * ch = wu + (int64_t) (kbx >> 2) * RP_CHUNK16;
                prefetch_l2(ch + ((kbx & 3) * 8 + g) * 4 + 2 * h);
                if (h == 0) {
                    prefetch_l2((const uint2 *) ch + 256 + (kbx & 3) * 8 + g);
                }
            }
        }
        pdl_wait();
    }

    float acc[N][4];
#pragma unroll
    for (int c = 0; c < N; c++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[c][j] = 0.0f;
        }
    }

    // U steps' weights loaded first (all in flight at once), then multiplied in step order.
    for (int kb0 = t / 2; kb0 < nb; kb0 += U * BPI) {
        uint4 a[U], b[U];
        uint2 sc[U];
#pragma unroll
        for (int s = 0; s < U; s++) {
            const int kbx = kb0 + s * BPI;
            if (kbx < nb) {
                const uint4 * ch = wu + (int64_t) (kbx >> 2) * RP_CHUNK16;
                const int     o  = ((kbx & 3) * 8 + g) * 4 + 2 * h;
                a[s]  = __ldg(ch + o);
                b[s]  = __ldg(ch + o + 1);
                sc[s] = __ldg((const uint2 *) ch + 256 + (kbx & 3) * 8 + g);
                const int kpf = kbx + PF * BPI;
                if (PF > 0 && kpf < nb) {
                    const uint4 * cp = wu + (int64_t) (kpf >> 2) * RP_CHUNK16;
                    prefetch_l2(cp + ((kpf & 3) * 8 + g) * 4 + 2 * h);
                    if (h == 0) {
                        prefetch_l2((const uint2 *) cp + 256 + (kpf & 3) * 8 + g);
                    }
                }
            }
        }
#pragma unroll
        for (int s = 0; s < U; s++) {
            const int kbx = kb0 + s * BPI;
            if (kbx >= nb) {
                break;
            }
            const int   va[4] = { (int) a[s].x, (int) a[s].y, (int) a[s].z, (int) a[s].w };
            const int   vb[4] = { (int) b[s].x, (int) b[s].y, (int) b[s].z, (int) b[s].w };
            const float d4[4] = { q40_half(sc[s].x, 0), q40_half(sc[s].x, 1), q40_half(sc[s].y, 0),
                                  q40_half(sc[s].y, 1) };
#pragma unroll
            for (int c = 0; c < N; c++) {
                const block_q8_1 * yb = y + (int64_t) c * nb + kbx;
                const int * qs = (const int *) yb->qs;
                // vec_dot_q4_0_q8_1's u for iqs 2 h: ints 2 h, 2 h + 4, 2 h + 1, 2 h + 5.
                const int uu[4] = { qs[2 * h], qs[2 * h + QI4_0], qs[2 * h + 1], qs[2 * h + 1 + QI4_0] };
                const half2 ds = yb->ds;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int v[2] = { va[j], vb[j] };
                    acc[c][j] += vec_dot_q4_0_q8_1_impl<VDR_Q4_0_Q8_1_MMVQ>(v, uu, d4[j], ds);
                }
            }
        }
    }

    static_assert(red_bytes(N, NW, G) <= 48 * 1024, "static shared memory");
    __shared__ float red[G][NW > 1 ? NW - 1 : 1][N][4][WARP_SIZE];
    if (wi > 0) {
#pragma unroll
        for (int c = 0; c < N; c++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                red[gi][wi - 1][c][j][l] = acc[c][j];
            }
        }
    }
    __syncthreads();
    if (wi > 0) {
        return;
    }
#pragma unroll
    for (int c = 0; c < N; c++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float s = acc[c][j];
#pragma unroll
            for (int w = 0; w < NW - 1; w++) {
                s += red[gi][w][c][j][l];
            }
            s = warp_reduce_sum<WARP_SIZE>(s);
            if (l == c * 4 + j) {
                p.dst[(int64_t) c * p.dst_ld + u * RP_UNIT + 8 * j + g] = s;
            }
        }
    }
}

}  // namespace

// The kernels: the quantization, then variant v of mv for N columns and NW warps at
// 1 + ((N - 1) * 3 + log2(NW) - 1) * VARIANTS + v; legion_q40_mv_groups holds each one's G.
#define LEGION_Q40_MV_V(N, NW, V)                                                              \
    reinterpret_cast<const void *>(                                                            \
        &mv<N, NW, mv_depth(V), mv_groups(N, NW), mv_ahead(V), mv_min_blocks(V)>)
#define LEGION_Q40_MV_NW(N, NW)                                                                \
    LEGION_Q40_MV_V(N, NW, 0), LEGION_Q40_MV_V(N, NW, 1), LEGION_Q40_MV_V(N, NW, 2),          \
        LEGION_Q40_MV_V(N, NW, 3), LEGION_Q40_MV_V(N, NW, 4)
#define LEGION_Q40_MV_N(N) LEGION_Q40_MV_NW(N, 2), LEGION_Q40_MV_NW(N, 4), LEGION_Q40_MV_NW(N, 8)
#define LEGION_Q40_MV_GV(N, NW)                                                                \
    mv_groups(N, NW), mv_groups(N, NW), mv_groups(N, NW), mv_groups(N, NW), mv_groups(N, NW)
#define LEGION_Q40_MV_GN(N) LEGION_Q40_MV_GV(N, 2), LEGION_Q40_MV_GV(N, 4), LEGION_Q40_MV_GV(N, 8)

static_assert(VARIANTS == 5, "the tables below list 5 variants");

extern "C" const void * const legion_q40_mv_kernels[1 + 8 * 3 * VARIANTS] = {
    reinterpret_cast<const void *>(&quantize),
    LEGION_Q40_MV_N(1), LEGION_Q40_MV_N(2), LEGION_Q40_MV_N(3), LEGION_Q40_MV_N(4),
    LEGION_Q40_MV_N(5), LEGION_Q40_MV_N(6), LEGION_Q40_MV_N(7), LEGION_Q40_MV_N(8),
};

extern "C" const int legion_q40_mv_groups[1 + 8 * 3 * VARIANTS] = {
    0,
    LEGION_Q40_MV_GN(1), LEGION_Q40_MV_GN(2), LEGION_Q40_MV_GN(3), LEGION_Q40_MV_GN(4),
    LEGION_Q40_MV_GN(5), LEGION_Q40_MV_GN(6), LEGION_Q40_MV_GN(7), LEGION_Q40_MV_GN(8),
};
