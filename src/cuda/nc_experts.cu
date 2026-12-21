// NemoChonk's routed MXFP4 experts in small steps (decode, MTP verify): up, the soft-clamped
// squared ReLU and down in two launches instead of ggml's seven (quantize_q8_1, the up mmvq,
// softcap, relu, sqr, quantize_q8_1, the down mmvq). The Rust side (src/model/nemochonk/
// experts.rs) launches the kernels itself; the shapes, checks and the CPU reference are there.
//
//   act[p][r] = sqr(relu(tanhf(scale * (W_up[id_p][r] . x_t)) * cap))   (no tanh when cap <= 0)
//   dst[p][r] = W_down[id_p][r] . act[p]                                 p = t * used + j
//
// Expert `id` starts at `w + id * nb2` (mul_mat_id's addressing; a tiered tensor's VRAM cache
// slots and host experts alike: the GPU reads host memory in place over NVLink2 / ATS).
//
// The same bits as ggml's chain (both built with --use_fast_math): x and act are quantized to
// Q8_1 as quantize_q8_1 does (quantize.cu, MIT) and every row's dot products are ggml's
// vec_dot_mxfp4_q8_1 (vecdotq.cuh, MIT), added in the order ggml's mmvq adds them
// (mmvq.cu, MIT): for one token (`MODE` 0) `mul_mat_vec_q` with 4 warps, where thread v of 128
// takes blocks v / 2, v / 2 + 64, ... at quant offset 2 (v % 2), warp 0 adds warps 1..3's
// partials lane by lane and then reduces over its lanes; for 2-8 tokens (`MODE` 1)
// `mul_mat_vec_q_moe`, one warp per (token, expert), lane l taking blocks l / 2, l / 2 + 16, ...
// What differs is how the weights get there: a CTA owns a tile of rows of one expert, issues
// all its 16-byte loads at once (what keeps a high-latency link or HBM busy) into shared
// memory, and computes from there; the up launch's CTA owns 32 rows, one Q8_1 block of act, so
// it applies the activation and quantizes act itself.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"

#include <cstdint>

extern "C" {

// Must match src/model/nemochonk/experts.rs (`Up`).
struct legion_nc_up {
    const uint8_t * w;        // up experts, [k, rows, n_expert] MXFP4
    const float *   x;        // token t's k values at x + t * x_ld
    const int32_t * ids;      // [used, n], contiguous
    block_q8_1 *    actq;     // out: pair p's rows / 32 blocks at actq + p * rows / 32
    long long       nb1, nb2; // bytes between rows, experts
    long long       x_ld;
    int             k, rows, used, n;
    float           scale, cap;
};

// Must match src/model/nemochonk/experts.rs (`Down`).
struct legion_nc_down {
    const uint8_t *    w;     // down experts, [k, rows, n_expert] MXFP4
    const block_q8_1 * actq;  // the up launch's
    const int32_t *    ids;
    float *            dst;   // [rows, used, n]
    long long          nb1, nb2;
    int                k, rows, used, n;
};
}

namespace {

constexpr int NC_THREADS = 128;
constexpr int NC_UP_ROWS = 32;    // rows of an up CTA: one Q8_1 block of act
constexpr int NC_DOWN_ROWS = 8;   // rows of a down CTA

// `bytes` (a multiple of 16) from `src` into shared memory, every load issued before the first
// store waits on one; `between` runs after the first batch's loads are issued (work that
// overlaps them).
template <int U, typename F>
__device__ __forceinline__ void nc_load_tile(int4 * dst, const int4 * src, int bytes, F between) {
    const int n16 = bytes / 16;
    for (int base = 0; base < n16; base += NC_THREADS * U) {
        int4 r[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = base + u * NC_THREADS + threadIdx.x;
            if (i < n16) {
                r[u] = src[i];
            }
        }
        if (base == 0) {
            between();
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = base + u * NC_THREADS + threadIdx.x;
            if (i < n16) {
                dst[i] = r[u];
            }
        }
    }
}

// One row's dot product with y (`nblocks` blocks), in ggml's order (see the top); the same value
// in every lane.
template <int MODE>
__device__ __forceinline__ float nc_row_dot(const void * row, const block_q8_1 * y, int nblocks, int lane) {
    if constexpr (MODE == 0) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v = lane + 32 * j;
            float t = 0.0f;
            for (int kbx = v / 2; kbx < nblocks; kbx += 64) {
                t += vec_dot_mxfp4_q8_1(row, &y[kbx], kbx, 2 * (v % 2));
            }
            if (j == 0) {
                s = t;
            } else {
                s += t;
            }
        }
        return warp_reduce_sum<WARP_SIZE>(s);
    } else {
        float t = 0.0f;
        for (int kbx = lane / 2; kbx < nblocks; kbx += 16) {
            t += vec_dot_mxfp4_q8_1(row, &y[kbx], kbx, 2 * (lane % 2));
        }
        return warp_reduce_sum<WARP_SIZE>(t);
    }
}

// 32 values (one per lane) as a Q8_1 block, as quantize_q8_1 does.
__device__ __forceinline__ void nc_quantize(float xi, block_q8_1 * b, int lane) {
    float amax = fabsf(xi);
    float sum = xi;
    amax = warp_reduce_max<QK8_1>(amax);
    sum = warp_reduce_sum<QK8_1>(sum);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    b->qs[lane] = q;
    if (lane == 0) {
        b->ds = make_half2(d, sum);
    }
}

// grid (rows / 32, used * n), NC_THREADS threads; shared: k / 32 Q8_1 blocks of x, then the tile.
template <int MODE>
__global__ void __launch_bounds__(NC_THREADS) nc_up_kernel(const legion_nc_up p) {
    extern __shared__ int4 nc_smem[];
    const int nb = p.k / QK8_1;
    block_q8_1 * xq = reinterpret_cast<block_q8_1 *>(nc_smem);
    const int xq_bytes = (nb * (int) sizeof(block_q8_1) + 15) / 16 * 16;
    uint8_t * tile = reinterpret_cast<uint8_t *>(nc_smem) + xq_bytes;
    __shared__ float act[NC_UP_ROWS];

    const int pair = blockIdx.y;
    const int t = pair / p.used;
    const int id = p.ids[pair];
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    const uint8_t * src = p.w + (long long) id * p.nb2 + (long long) blockIdx.x * NC_UP_ROWS * p.nb1;
    const float * x = p.x + (long long) t * p.x_ld;
    // x quantized while the tile's loads are in flight.
    nc_load_tile<8>(reinterpret_cast<int4 *>(tile), reinterpret_cast<const int4 *>(src), NC_UP_ROWS * (int) p.nb1, [&] {
        for (int b = warp; b < nb; b += NC_THREADS / WARP_SIZE) {
            nc_quantize(x[b * QK8_1 + lane], &xq[b], lane);
        }
    });
    __syncthreads();
    constexpr int per_warp = NC_UP_ROWS / (NC_THREADS / WARP_SIZE);
#pragma unroll
    for (int i = 0; i < per_warp; ++i) {
        const int r = warp * per_warp + i;
        float v = nc_row_dot<MODE>(tile + r * p.nb1, xq, nb, lane);
        if (p.cap > 0.0f) {
            v = tanhf(p.scale * v) * p.cap;
        }
        v = fmaxf(v, 0);
        v = v * v;
        if (lane == 0) {
            act[r] = v;
        }
    }
    __syncthreads();
    if (warp == 0) {
        nc_quantize(act[lane], &p.actq[(long long) pair * (p.rows / QK8_1) + blockIdx.x], lane);
    }
}

// grid (rows / NC_DOWN_ROWS, used * n), NC_THREADS threads; shared: the tile.
template <int MODE>
__global__ void __launch_bounds__(NC_THREADS) nc_down_kernel(const legion_nc_down p) {
    extern __shared__ int4 nc_smem[];
    uint8_t * tile = reinterpret_cast<uint8_t *>(nc_smem);
    const int pair = blockIdx.y;
    const int id = p.ids[pair];
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    const uint8_t * src = p.w + (long long) id * p.nb2 + (long long) blockIdx.x * NC_DOWN_ROWS * p.nb1;
    nc_load_tile<9>(reinterpret_cast<int4 *>(tile), reinterpret_cast<const int4 *>(src), NC_DOWN_ROWS * (int) p.nb1, [] {});
    __syncthreads();
    const int nb = p.k / QK8_1;
    const block_q8_1 * y = p.actq + (long long) pair * nb;
    constexpr int per_warp = NC_DOWN_ROWS / (NC_THREADS / WARP_SIZE);
#pragma unroll
    for (int i = 0; i < per_warp; ++i) {
        const int r = warp * per_warp + i;
        const float v = nc_row_dot<MODE>(tile + r * p.nb1, y, nb, lane);
        const int row = blockIdx.x * NC_DOWN_ROWS + r;
        if (lane == 0) {
            p.dst[(long long) pair * p.rows + row] = v;
        }
    }
}

}  // namespace

// The kernels as the CUDA runtime knows them, for Rust's launches (see gate_q8.cu).
extern "C" const void * const legion_nc_up_one = reinterpret_cast<const void *>(&nc_up_kernel<0>);
extern "C" const void * const legion_nc_up_few = reinterpret_cast<const void *>(&nc_up_kernel<1>);
extern "C" const void * const legion_nc_down_one = reinterpret_cast<const void *>(&nc_down_kernel<0>);
extern "C" const void * const legion_nc_down_few = reinterpret_cast<const void *>(&nc_down_kernel<1>);
