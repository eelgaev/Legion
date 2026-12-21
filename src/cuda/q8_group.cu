// Q8_0 matvecs that share one input, quantized once (#819): `w_i @ x` for 1-4 Q8_0 weights and one
// F32 input `x` of 1-8 columns, as ggml-cuda's quantize_q8_1 + mul_mat_vec_q pair per weight would
// compute them. The host side, the shapes and the CPU reference are in src/model/core/q8_group.rs,
// which launches the kernels from `legion_q8_group_kernels` with cudaLaunchKernel.
//
// - `quantize`: x as Q8_1 blocks, ggml's quantize_q8_1 (quantize.cu, MIT) value for value: one
//   thread per value, a warp per 32-value block, amax and sum by ggml's warp reductions,
//   d = amax / 127, q = roundf(x / d). Its own graph node, shared by every group that reads x
//   (or replaced by the blocks qwen4exp's hyper-connection mixer writes beside x).
// - `mv<N, NW, RPB, GLU>`: ggml's mul_mat_vec_q<GGML_TYPE_Q8_0, N> (mmvq.cu, MIT) for N columns,
//   with its warps (NW) and rows per CTA (RPB) for NVIDIA compute capability 7.x-8.x
//   (calc_nwarps / calc_rows_per_block, MMVQ_PARAMETERS_GENERIC and _TURING give the same for
//   Q8_0) and its K loop, vec_dot_q8_0_q8_1 (vecdotq.cuh), cross-warp sums in shared memory and
//   warp_reduce_sum: the same products added in the same order, so ggml's bits. One launch covers
//   every weight: CTA b works on the weight whose range of CTAs (`start`) holds it. With GLU (two
//   weights, gate and up) a CTA takes the same rows of both and writes up * silu(gate), as ggml's
//   fused gate/up matvec does (`has_fusion` with `use_gate`) and as its separate swiglu op does.
// - Q8OUT (with GLU, round 6): the SwiGLU's Q8_1 blocks for the next matvec (a shared expert's
//   down projection) too, so that matvec has no quantize launch. A 32-row block's values come
//   from 32 / RPB CTAs: each CTA counts itself in on the block's counter after its stores, and
//   the last one (a threadfence reduction) reads the block's 32 values of each column back and
//   quantizes them as `quantize` does (one value per lane, the same warp max and sum), into the
//   slot's blocks. SLOTIN: the matvec reads its Q8_1 blocks from the slot instead of `xq`. The
//   slots (one per layer) and their counters are device globals: zero at load, and the last CTA
//   sets its counter back to zero, so every launch finds them so.
// - GB10 (compute capability 12.1, #311): ggml's mmvq there is the same kernel at 2-8 columns
//   (MMVQ_PARAMETERS_GB10 widens only one column's CTA) plus an L2 prefetch of the weight blocks
//   two K iterations ahead (`mmvq_prefetch_l2`), which the kernels issue the same way under
//   `__CUDA_ARCH__ == 1210`; it moves no bits. On sm_90+ every kernel waits for the kernel ahead
//   of it (griddepcontrol.wait, ggml's ggml_cuda_pdl_sync) before it reads or writes activations,
//   and the quantization lets the next one launch early (ggml's ggml_cuda_pdl_lc), so the Rust
//   launcher may start them as programmatic dependent launches as ggml-cuda does there.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"
#include "ggml-cuda/unary.cuh"

#include <cstdint>

extern "C" {
struct legion_q8_group {
    const float * x;      // F32 [n][k], x_ld floats between columns
    int64_t       x_ld;
    void *        xq;     // block_q8_1 [n][k / 32], written by `quantize`, read by `mv`
    const void *  w[4];   // Q8_0 rows of k values, w_ld blocks apart
    int64_t       w_ld[4];
    float *       dst[4]; // F32 [n][rows[i]]
    int32_t       rows[4];
    int32_t       start[5];  // first CTA of each weight; start[nw] = the grid
    int32_t       k;      // a multiple of 32
    int32_t       nw;     // weights, 1-4
    int32_t       slot;   // Q8OUT / SLOTIN: the slot of the SwiGLU's Q8_1 blocks
    int32_t       sms;    // mv_q40_mmq: the GPU's SMs (ggml's stream-k grid)
};
}

namespace {

constexpr int QUANTIZE_THREADS = 256;  // ggml's CUDA_QUANTIZE_BLOCK_SIZE

// The SwiGLU outputs' Q8_1 blocks (Q8OUT writes them, SLOTIN reads them): src/model/core/q8_group.rs's
// SLOTS, SLOT_BLOCKS (rows / 32 * columns) and SLOT_ROW_BLOCKS (rows / 32).
constexpr int SLOTS           = 64;
constexpr int SLOT_BLOCKS     = 256;
constexpr int SLOT_ROW_BLOCKS = 64;

__device__ block_q8_1   slot_q8[SLOTS][SLOT_BLOCKS];
__device__ unsigned int slot_done[SLOTS][SLOT_ROW_BLOCKS];

// ggml's programmatic dependent launch primitives (common.cuh: ggml_cuda_pdl_sync and
// ggml_cuda_pdl_lc); no-ops below sm_90 and in a plain launch.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}

// ggml's GB10 L2 prefetch of a weight block (mmvq.cu: mmvq_prefetch_l2, for Q8_0 on DGX Spark).
__device__ __forceinline__ void prefetch_l2(const void * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
    (void) p;
#endif
}

// What a matvec reads and writes besides ggml's pair: plain, the SwiGLU's Q8_1 blocks written
// to the slot (Q8OUT, GLU only), or its input's Q8_1 blocks read from the slot (SLOTIN).
enum { IO_PLAIN = 0, IO_Q8OUT = 1, IO_SLOTIN = 2 };

// The Q8_1 blocks of the matvec groups run on a meta device (#1359,
// src/model/core/q8_group/meta.rs): one slot per stream of a device, up to 8 columns of
// k <= 16,384 values each. Written by `quantize` (or `quantize_lane`) and read by `mv_q40` (or
// `mv_q40_lane`) in the same stream. 16-byte aligned for `mv_q40_lane`'s loads.
constexpr int META_SLOTS       = 4;
constexpr int META_SLOT_BLOCKS = 8 * 512;

__device__ __align__(16) block_q8_1 meta_xq[META_SLOTS][META_SLOT_BLOCKS];

// A slot in the lane order (`quantize_lane`): the blocks' values first, 32 bytes a block (as
// two 16-byte halves), then their `ds` words from this byte offset on.
constexpr int LANE_DS_OFFSET = META_SLOT_BLOCKS * QK8_1;

// ggml's quantize_q8_1 for one value per thread: grid (ceil(k / 256), n).
__global__ void __launch_bounds__(QUANTIZE_THREADS) quantize(const legion_q8_group p) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i0 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= p.k) {
        return;
    }
    const int64_t col = blockIdx.y;
    block_q8_1 * y = (block_q8_1 *) p.xq + col * (p.k / QK8_1);
    const int64_t ib  = i0 / QK8_1;
    const int64_t iqs = i0 % QK8_1;

    const float xi = p.x[col * p.x_ld + i0];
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

// `quantize`'s values (the same warp max and sum, the same q and ds) into a meta slot in the
// lane order `mv_q40_lane` reads (#1359): block b of column c (b + c * k / 32) has two 16-byte
// halves at 32 * b; half h holds the ints {2h, 2h + 4, 2h + 1, 2h + 5} of ggml's qs, the u[] of
// vec_dot_q4_0_q8_1 for the lane with iqs = 2h, so a lane reads them with one load. The blocks'
// ds are LANE_DS_OFFSET bytes on.
__global__ void __launch_bounds__(QUANTIZE_THREADS) quantize_lane(const legion_q8_group p) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i0 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= p.k) {
        return;
    }
    const int64_t col = blockIdx.y;
    const int64_t ib  = col * (p.k / QK8_1) + i0 / QK8_1;
    const int     iqs = i0 % QK8_1;

    const float xi = p.x[col * p.x_ld + i0];
    float amax = fabsf(xi);
    float sum = xi;

    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int j    = iqs / 4;                           // ggml's int of the value
    const int h    = (j & 3) >> 1;                      // the half (lane) that reads it
    const int slot = ((j & 1) << 1) | (j >> 2);         // its place in that lane's u[]
    int8_t * qs = (int8_t *) p.xq + ib * QK8_1;
    qs[h * 16 + slot * 4 + iqs % 4] = q;

    if (iqs > 0) {
        return;
    }

    ((half2 *) ((char *) p.xq + LANE_DS_OFFSET))[ib] = make_half2(d, sum);
}

// ggml's mul_mat_vec_q<GGML_TYPE_Q8_0, N> on the weight CTA blockIdx.x falls in; with GLU, rows
// of weight 0 (gate) and weight 1 (up) together, up * silu(gate) written to dst[0].
template <int N, int NW, int RPB, bool GLU, int IO = IO_PLAIN>
__global__ void __launch_bounds__(NW * WARP_SIZE, 1) mv(const legion_q8_group p) {
    static_assert(IO != IO_Q8OUT || GLU, "Q8OUT writes a SwiGLU's blocks");
    constexpr int qk  = QK8_0;
    constexpr int qi  = QI8_0;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int warp_size = WARP_SIZE;

    int wi = 0;
    if (!GLU) {
        while (wi + 1 < p.nw && (int) blockIdx.x >= p.start[wi + 1]) {
            ++wi;
        }
    }

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = RPB*((int) blockIdx.x - p.start[wi]);
    const     int blocks_per_row_x = p.k / qk;
    constexpr int blocks_per_iter = vdr * NW*warp_size / qi;

    const void       * vx = p.w[wi];
    const void       * vg = p.w[1];
    const int          stride_row_x = (int) p.w_ld[wi];
    const int          stride_row_g = (int) p.w_ld[1];
    const int          stride_col_y = p.k / QK8_1;
    const block_q8_1 * y  = IO == IO_SLOTIN ? slot_q8[p.slot] : (const block_q8_1 *) p.xq;

    // partial sum for each thread (with GLU: tmp the gate, tmp_up the up rows)
    float tmp[N][RPB] = {{0.0f}};
    float tmp_up[GLU ? N : 1][GLU ? RPB : 1] = {{0.0f}};

    const int kbx_offset = row0*stride_row_x;
    const int kbg_offset = row0*stride_row_g;

    // The weights are constant: their first prefetches (GB10) go out before the wait for the
    // kernel ahead, everything that reads or writes activations after it.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
    constexpr int pf_dist = 2; // loop iterations, not blocks (ggml's)
    const auto prefetch = [&](const int kbx_pf) {
        if (kbx_pf < blocks_per_row_x) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                prefetch_l2((const char *) vx + (size_t) (kbx_offset + i*stride_row_x + kbx_pf) * sizeof(block_q8_0));
                if constexpr (GLU) {
                    prefetch_l2((const char *) vg + (size_t) (kbg_offset + i*stride_row_g + kbx_pf) * sizeof(block_q8_0));
                }
            }
        }
    };
#pragma unroll
    for (int it = 0; it < pf_dist; ++it) {
        prefetch(tid / (qi/vdr) + it*blocks_per_iter);
    }
#endif
    pdl_wait();

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
        // ggml's GB10 mmvq: start the next iterations' weight loads early
        prefetch(kbx + pf_dist*blocks_per_iter);
#endif

#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                tmp[j][i] += vec_dot_q8_0_q8_1(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (GLU) {
                    tmp_up[j][i] += vec_dot_q8_0_q8_1(vg, &y[j*stride_col_y + kby], kbg_offset + i*stride_row_g + kbx, kqs);
                }
            }
        }
    }

    __shared__ float tmp_shared[NW-1 > 0 ? NW-1 : 1][N][RPB][warp_size];
    __shared__ float tmp_shared_up[GLU && NW-1 > 0 ? NW-1 : 1][GLU ? N : 1][GLU ? RPB : 1][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (GLU) {
                    tmp_shared_up[threadIdx.y-1][j][i][threadIdx.x] = tmp_up[j][i];
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    float * dst = p.dst[wi] + row0;
    const int stride_col_dst = p.rows[wi];

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
#pragma unroll
            for (int l = 0; l < NW-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (GLU) {
                    tmp_up[j][i] += tmp_shared_up[l][j][i][threadIdx.x];
                }
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (GLU) {
                tmp_up[j][i] = warp_reduce_sum<warp_size>(tmp_up[j][i]);
            }

            if (threadIdx.x == i) {
                if constexpr (GLU) {
                    float result = tmp_up[j][i];
                    result *= ggml_cuda_op_silu_single(tmp[j][i]);
                    dst[j*stride_col_dst + i] = result;
                } else {
                    dst[j*stride_col_dst + i] = tmp[j][i];
                }
            }
        }
    }

    if constexpr (IO == IO_Q8OUT) {
        // This CTA's rows are stored; the last of the 32 / RPB CTAs of their 32-row block
        // quantizes the block's values of every column.
        __threadfence();
        __syncwarp();
        const int blk = row0 / QK8_1;
        unsigned int before = 0;
        if (threadIdx.x == 0) {
            before = atomicAdd(&slot_done[p.slot][blk], 1u);
        }
        before = __shfl_sync(0xffffffff, before, 0);
        if (before != QK8_1 / RPB - 1) {
            return;
        }
        __threadfence();
        const int    m  = p.rows[0];
        block_q8_1 * yq = slot_q8[p.slot];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            // ggml's quantize_q8_1 of the value, as `quantize`.
            const float xi = __ldcg(p.dst[0] + j*m + blk*QK8_1 + threadIdx.x);
            float amax = fabsf(xi);
            float sum = xi;

            amax = warp_reduce_max<QK8_1>(amax);
            sum  = warp_reduce_sum<QK8_1>(sum);

            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

            block_q8_1 & b = yq[j*(m / QK8_1) + blk];
            b.qs[threadIdx.x] = q;
            if (threadIdx.x == 0) {
                b.ds = make_half2(d, sum);
            }
        }
        if (threadIdx.x == 0) {
            slot_done[p.slot][blk] = 0;
        }
    }
}

// ggml's mul_mat_vec_q<GGML_TYPE_Q4_0, N> without fusion (#1359), as `mv` plain: the weight CTA
// blockIdx.x falls in, its K loop over Q4_0 blocks with vec_dot_q4_0_q8_1 (vecdotq.cuh), ggml's
// cross-warp and warp sums. ggml's warps and rows per CTA for Q4_0 on compute capability 7.x are
// those of Q8_0 (calc_nwarps / calc_rows_per_block, MMVQ_PARAMETERS_TURING); the Rust side takes
// it on 7.x only. No GB10 prefetch (ggml has one there for Q4_0 too; never launched there).
template <int N, int NW, int RPB>
__global__ void __launch_bounds__(NW * WARP_SIZE, 1) mv_q40(const legion_q8_group p) {
    constexpr int qk  = QK4_0;
    constexpr int qi  = QI4_0;
    constexpr int vdr = VDR_Q4_0_Q8_1_MMVQ;
    constexpr int warp_size = WARP_SIZE;

    int wi = 0;
    while (wi + 1 < p.nw && (int) blockIdx.x >= p.start[wi + 1]) {
        ++wi;
    }

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = RPB*((int) blockIdx.x - p.start[wi]);
    const     int blocks_per_row_x = p.k / qk;
    constexpr int blocks_per_iter = vdr * NW*warp_size / qi;

    const void       * vx = p.w[wi];
    const int          stride_row_x = (int) p.w_ld[wi];
    const int          stride_col_y = p.k / QK8_1;
    const block_q8_1 * y  = (const block_q8_1 *) p.xq;

    // partial sum for each thread
    float tmp[N][RPB] = {{0.0f}};

    const int kbx_offset = row0*stride_row_x;

    pdl_wait();

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                tmp[j][i] += vec_dot_q4_0_q8_1(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
            }
        }
    }

    __shared__ float tmp_shared[NW-1 > 0 ? NW-1 : 1][N][RPB][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    float * dst = p.dst[wi] + row0;
    const int stride_col_dst = p.rows[wi];

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
#pragma unroll
            for (int l = 0; l < NW-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);

            if (threadIdx.x == i) {
                dst[j*stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

// `mv_q40` over a slot in `quantize_lane`'s order (#1359): the same lanes, blocks, products and
// sums (vec_dot_q4_0_q8_1_impl on the same v, u, d4 and ds), so the same bits, but a lane reads
// a column's u[] with one 16-byte load and its ds with one 4-byte load, once for all RPB rows,
// instead of four 4-byte loads and a ds load spread over 16 blocks of 36 bytes a warp. With 3-8
// columns ggml's loads of the input, not the weights, bound a V100's L1: one V100,
// 5376 x 21504 at 4 columns 614 -> 756 GB/s, 5376 x 4096 507 -> 586 (at one column the
// plain kernel is faster, so this one runs from 2).
template <int N, int NW, int RPB>
__global__ void __launch_bounds__(NW * WARP_SIZE, 1) mv_q40_lane(const legion_q8_group p) {
    constexpr int qk  = QK4_0;
    constexpr int qi  = QI4_0;
    constexpr int vdr = VDR_Q4_0_Q8_1_MMVQ;
    constexpr int warp_size = WARP_SIZE;
    static_assert(vdr == 2 && qi / vdr == 2, "two lanes a Q4_0 block, two ints each");

    int wi = 0;
    while (wi + 1 < p.nw && (int) blockIdx.x >= p.start[wi + 1]) {
        ++wi;
    }

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = RPB*((int) blockIdx.x - p.start[wi]);
    const     int blocks_per_row_x = p.k / qk;
    constexpr int blocks_per_iter = vdr * NW*warp_size / qi;

    const block_q4_0 * vx = (const block_q4_0 *) p.w[wi];
    const int          stride_row_x = (int) p.w_ld[wi];
    const int          stride_col_y = p.k / QK8_1;
    const int4       * yq = (const int4 *) p.xq;
    const half2      * yd = (const half2 *) ((const char *) p.xq + LANE_DS_OFFSET);

    float tmp[N][RPB] = {{0.0f}};

    const int kbx_offset = row0*stride_row_x;
    const int half = tid % (qi/vdr);
    const int kqs = vdr * half;

    pdl_wait();

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);

        int4  u4[N];
        half2 ds[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            u4[j] = yq[2*(j*stride_col_y + kby) + half];
            ds[j] = yd[j*stride_col_y + kby];
        }

#pragma unroll
        for (int i = 0; i < RPB; ++i) {
            const block_q4_0 * bq4_0 = vx + kbx_offset + i*stride_row_x + kbx;
            int v[vdr];
#pragma unroll
            for (int l = 0; l < vdr; ++l) {
                v[l] = get_int_b2(bq4_0->qs, kqs + l);
            }
            const float d4 = bq4_0->d;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const int u[2*vdr] = {u4[j].x, u4[j].y, u4[j].z, u4[j].w};
                tmp[j][i] += vec_dot_q4_0_q8_1_impl<vdr>(v, u, d4, ds[j]);
            }
        }
    }

    __shared__ float tmp_shared[NW-1 > 0 ? NW-1 : 1][N][RPB][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    float * dst = p.dst[wi] + row0;
    const int stride_col_dst = p.rows[wi];

#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
#pragma unroll
            for (int l = 0; l < NW-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);

            if (threadIdx.x == i) {
                dst[j*stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

// ggml's quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4> (quantize.cu, MIT) of 9-16 columns into a
// meta slot (#1359): its values (4 a thread, amax and sum over 8 threads, d = 1 / (127 / amax),
// q = roundf(x * 127 / amax)) in column order, 32 bytes a block from the slot's start, the
// blocks' (d, sum) LANE_DS_OFFSET bytes on, for `mv_q40_mmq`. Grid (n, ceil(k / 512)), 128 threads.
__global__ void __launch_bounds__(128) quantize_mmq_lane(const legion_q8_group p) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= p.k) {
        return;
    }
    const int64_t col = blockIdx.x;
    const float4 xi = ((const float4 *) (p.x + col * p.x_ld))[i0 / 4];
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }
    float sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
    }
    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = 1.0f / d_inv;

    const int64_t i = col * p.k + i0;
    ((char4 *) p.xq)[i / 4] = q;
    if (i0 % QK8_1 == 0) {
        ((half2 *) ((char *) p.xq + LANE_DS_OFFSET))[i / QK8_1] = make_half2(d, sum);
    }
}

// Whether a CTA of ggml's stream-k MMQ launch (`grid` CTAs over `total` K blocks, 8 Q4_0 blocks
// an iteration, blocks per row a multiple of 8) starts at continuous K block `kbc`, a multiple
// of 8: kbc_b = b total / grid rounded down to its iteration (mmq.cuh) for some b.
__device__ __forceinline__ bool mmq_cta_starts(const int kbc, const int total, const int grid) {
    const int64_t b = ((int64_t) kbc * grid + total - 1) / total;  // the first b with kbc_b >= kbc
    return b < grid && (int64_t) b * total / grid < kbc + 8;
}

constexpr int MMQ_TILE_ROWS = 128;  // ggml's MMQ tile height (I) for Q4_0 on a V100
constexpr int MMQ_RT        = 2;    // `mv_q40_mmq`: rows a thread
constexpr int MMQ_NW        = 4;    // warps a CTA
constexpr int MMQ_ROWS      = 8 * MMQ_RT * MMQ_NW;  // rows a CTA

// The Q4_0 matmuls of 9-16 columns (MTP verify steps of 3-4 users) that ggml-cuda runs on a V100
// as quantize_mmq_q8_1 + mul_mat_q (MMQ's dp4a path, 128 x 16 tiles, stream-k over the SMs with
// a fixup; mmq.cuh, MIT), with each output's bits (#1359). An output of ggml's is a chain: in
// each stream-k piece (a CTA's share of the tile's K blocks) sum += vec_dot_q4_0_q8_1_impl<4> per
// Q4_0 block in K order from 0; the piece reaching the tile's end is stored, the fixup adds the
// earlier pieces from the last but one back to the first into a sum from 0 and adds that to it.
// Here a thread follows those chains for MMQ_RT rows (r, r + 8) and up to 4 columns (g, g + 4,
// ...), the pieces from the last back (no piece is kept), each piece's K iterations of 256
// values with the CTA's 64 rows of weights (144 bytes each) and the columns' Q8_1 blocks staged
// in shared memory, the next iteration's weights loaded ahead into registers. The same
// impl call on the same values, so the same bits; one launch for every weight of the run, its
// input quantized once (ggml quantizes it for each). One V100: Q, K and V of 4096 + 2048 + 2048
// rows at 16 columns 135 -> 98 us; gate + up of 2 x 10752, 237 -> 217 us.
template <int N>
__global__ void __launch_bounds__(MMQ_NW * WARP_SIZE) mv_q40_mmq(const legion_q8_group p) {
    constexpr int CPT = (N + 3) / 4;
    constexpr int NT  = MMQ_NW * WARP_SIZE;
    constexpr int WPT = (MMQ_ROWS * 9 + NT - 1) / NT;  // 16-byte weight words a thread stages
    __shared__ int4  ws[MMQ_ROWS * 9];
    __shared__ int4  yqs[8 * N * 2];   // [block][column], 32 bytes each
    __shared__ half2 yds[8 * N];

    int wi = 0;
    while (wi + 1 < p.nw && (int) blockIdx.x >= p.start[wi + 1]) {
        ++wi;
    }

    pdl_wait();

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int g    = lane % 4;
    const int rl0  = warp * 8 * MMQ_RT + lane / 4;  // the CTA's row of i = 0; rows rl0 + 8 i
    const int row_base = MMQ_ROWS * ((int) blockIdx.x - p.start[wi]);
    const int bpr  = p.k / QK4_0;
    const int it   = row_base / MMQ_TILE_ROWS;
    const int tiles = p.rows[wi] / MMQ_TILE_ROWS;
    const int total = tiles * bpr;
    // ggml's stream-k grid (launch_mul_mat_q): one CTA a tile where that fills 90% of the waves.
    const int nwaves = (tiles + p.sms - 1) / p.sms;
    const int sk_grid = 100 * tiles / (p.sms * nwaves) >= 90 ? tiles : p.sms;
    const int row_words = (int) (p.w_ld[wi] / 8) * 9;
    const int4 * wbase = (const int4 *) p.w[wi] + (int64_t) row_base * row_words;
    const int4  * yq = (const int4 *) p.xq;
    const half2 * yd = (const half2 *) ((const char *) p.xq + LANE_DS_OFFSET);

    float out[MMQ_RT][CPT];
    float fix[MMQ_RT][CPT];
#pragma unroll
    for (int i = 0; i < MMQ_RT; ++i) {
#pragma unroll
        for (int jj = 0; jj < CPT; ++jj) {
            out[i][jj] = 0.0f;
            fix[i][jj] = 0.0f;
        }
    }
    bool last = true;
    for (int hi = bpr; hi > 0;) {
        int lo = hi - 8;
        while (lo > 0 && !mmq_cta_starts(it * bpr + lo, total, sk_grid)) {
            lo -= 8;
        }
        float sum[MMQ_RT][CPT];
#pragma unroll
        for (int i = 0; i < MMQ_RT; ++i) {
#pragma unroll
            for (int jj = 0; jj < CPT; ++jj) {
                sum[i][jj] = 0.0f;
            }
        }
        int4 pre[WPT];
#pragma unroll
        for (int t = 0; t < WPT; ++t) {
            const int l = threadIdx.x + t * NT;
            if (l < MMQ_ROWS * 9) {
                pre[t] = wbase[(int64_t) (l / 9) * row_words + lo / 8 * 9 + l % 9];
            }
        }
        for (int kb = lo; kb < hi; kb += 8) {
            __syncthreads();
#pragma unroll
            for (int t = 0; t < WPT; ++t) {
                const int l = threadIdx.x + t * NT;
                if (l < MMQ_ROWS * 9) {
                    ws[l] = pre[t];
                }
            }
            for (int l = threadIdx.x; l < N * 16; l += NT) {
                const int c = l / 16, q = l % 16;
                yqs[((q / 2) * N + c) * 2 + q % 2] = yq[((int64_t) c * bpr + kb) * 2 + q];
            }
            for (int l = threadIdx.x; l < N * 8; l += NT) {
                const int c = l / 8, q = l % 8;
                yds[q * N + c] = yd[(int64_t) c * bpr + kb + q];
            }
            if (kb + 8 < hi) {
#pragma unroll
                for (int t = 0; t < WPT; ++t) {
                    const int l = threadIdx.x + t * NT;
                    if (l < MMQ_ROWS * 9) {
                        pre[t] = wbase[(int64_t) (l / 9) * row_words + (kb + 8) / 8 * 9 + l % 9];
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                // Block b of a row: 18 bytes at 18 b of the staged 144; an even block's ints
                // straddle two words, an odd one's are aligned.
                int v[MMQ_RT][VDR_Q4_0_Q8_1_MMQ];
                float d4[MMQ_RT];
#pragma unroll
                for (int i = 0; i < MMQ_RT; ++i) {
                    const int * W = (const int *) &ws[(rl0 + 8 * i) * 9] + 9 * (b / 2);
                    unsigned short dh;
                    if (b % 2 == 0) {
                        dh = (unsigned short) (W[0] & 0xFFFF);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            v[i][l] = __byte_perm(W[l], W[l + 1], 0x5432);
                        }
                    } else {
                        dh = (unsigned short) ((unsigned) W[4] >> 16);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            v[i][l] = W[5 + l];
                        }
                    }
                    d4[i] = __half2float(__ushort_as_half(dh));
                }
#pragma unroll
                for (int jj = 0; jj < CPT; ++jj) {
                    const int c = g + 4 * jj;
                    if (c < N) {
                        const int4  a  = yqs[(b * N + c) * 2 + 0];
                        const int4  a2 = yqs[(b * N + c) * 2 + 1];
                        const half2 ds = yds[b * N + c];
                        // MMQ's u[]: ints l and l + 4 of the block's values for x int l.
                        const int u[2*VDR_Q4_0_Q8_1_MMQ] = {a.x, a2.x, a.y, a2.y, a.z, a2.z, a.w, a2.w};
#pragma unroll
                        for (int i = 0; i < MMQ_RT; ++i) {
                            sum[i][jj] += vec_dot_q4_0_q8_1_impl<VDR_Q4_0_Q8_1_MMQ>(v[i], u, d4[i], ds);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MMQ_RT; ++i) {
#pragma unroll
            for (int jj = 0; jj < CPT; ++jj) {
                if (last) {
                    out[i][jj] = sum[i][jj];
                } else {
                    // mul_mat_q_stream_k_fixup: sum = 0, the earlier pieces from the last back.
                    fix[i][jj] += sum[i][jj];
                }
            }
        }
        if (lo > 0) {
            last = false;
        }
        hi = lo;
    }
    float * dst = p.dst[wi];
    const int stride_col_dst = p.rows[wi];
#pragma unroll
    for (int i = 0; i < MMQ_RT; ++i) {
#pragma unroll
        for (int jj = 0; jj < CPT; ++jj) {
            const int c = g + 4 * jj;
            if (c < N) {
                // More than one piece: the fixup adds its sum to the stored last piece.
                dst[(int64_t) c * stride_col_dst + row_base + rl0 + 8 * i] =
                    last ? out[i][jj] : out[i][jj] + fix[i][jj];
            }
        }
    }
}

}  // namespace

// The meta groups' Q8_1 slots as the CUDA runtime knows them (for cudaGetSymbolAddress).
extern "C" const void * const legion_q8_group_meta_xq = reinterpret_cast<const void *>(&meta_xq);

// The kernels as the CUDA runtime knows them (their host stubs), for Rust's cudaLaunchKernel, in
// the order of src/model/core/q8_group.rs's `KERNELS`: the quantization, then the matvec of 1-8
// columns (ggml's warps and rows per CTA for each), then the same with GLU, with GLU and Q8OUT,
// with SLOTIN, the Q4_0 matvec of 1-8 columns, the same over a lane-ordered slot, the
// lane-ordered quantization, the Q4_0 MMQ chains of 9-16 columns and their quantization.
extern "C" const void * const legion_q8_group_kernels[59] = {
    reinterpret_cast<const void *>(&quantize),
    reinterpret_cast<const void *>(&mv<1, 4, 1, false>),
    reinterpret_cast<const void *>(&mv<2, 4, 2, false>),
    reinterpret_cast<const void *>(&mv<3, 4, 2, false>),
    reinterpret_cast<const void *>(&mv<4, 4, 2, false>),
    reinterpret_cast<const void *>(&mv<5, 2, 2, false>),
    reinterpret_cast<const void *>(&mv<6, 2, 2, false>),
    reinterpret_cast<const void *>(&mv<7, 2, 2, false>),
    reinterpret_cast<const void *>(&mv<8, 2, 2, false>),
    reinterpret_cast<const void *>(&mv<1, 4, 1, true>),
    reinterpret_cast<const void *>(&mv<2, 4, 2, true>),
    reinterpret_cast<const void *>(&mv<3, 4, 2, true>),
    reinterpret_cast<const void *>(&mv<4, 4, 2, true>),
    reinterpret_cast<const void *>(&mv<5, 2, 2, true>),
    reinterpret_cast<const void *>(&mv<6, 2, 2, true>),
    reinterpret_cast<const void *>(&mv<7, 2, 2, true>),
    reinterpret_cast<const void *>(&mv<8, 2, 2, true>),
    reinterpret_cast<const void *>(&mv<1, 4, 1, true, IO_Q8OUT>),
    reinterpret_cast<const void *>(&mv<2, 4, 2, true, IO_Q8OUT>),
    reinterpret_cast<const void *>(&mv<3, 4, 2, true, IO_Q8OUT>),
    reinterpret_cast<const void *>(&mv<4, 4, 2, true, IO_Q8OUT>),
    reinterpret_cast<const void *>(&mv<5, 2, 2, true, IO_Q8OUT>),
    reinterpret_cast<const void *>(&mv<6, 2, 2, true, IO_Q8OUT>),
    reinterpret_cast<const void *>(&mv<7, 2, 2, true, IO_Q8OUT>),
    reinterpret_cast<const void *>(&mv<8, 2, 2, true, IO_Q8OUT>),
    reinterpret_cast<const void *>(&mv<1, 4, 1, false, IO_SLOTIN>),
    reinterpret_cast<const void *>(&mv<2, 4, 2, false, IO_SLOTIN>),
    reinterpret_cast<const void *>(&mv<3, 4, 2, false, IO_SLOTIN>),
    reinterpret_cast<const void *>(&mv<4, 4, 2, false, IO_SLOTIN>),
    reinterpret_cast<const void *>(&mv<5, 2, 2, false, IO_SLOTIN>),
    reinterpret_cast<const void *>(&mv<6, 2, 2, false, IO_SLOTIN>),
    reinterpret_cast<const void *>(&mv<7, 2, 2, false, IO_SLOTIN>),
    reinterpret_cast<const void *>(&mv<8, 2, 2, false, IO_SLOTIN>),
    reinterpret_cast<const void *>(&mv_q40<1, 4, 1>),
    reinterpret_cast<const void *>(&mv_q40<2, 4, 2>),
    reinterpret_cast<const void *>(&mv_q40<3, 4, 2>),
    reinterpret_cast<const void *>(&mv_q40<4, 4, 2>),
    reinterpret_cast<const void *>(&mv_q40<5, 2, 2>),
    reinterpret_cast<const void *>(&mv_q40<6, 2, 2>),
    reinterpret_cast<const void *>(&mv_q40<7, 2, 2>),
    reinterpret_cast<const void *>(&mv_q40<8, 2, 2>),
    reinterpret_cast<const void *>(&mv_q40_lane<1, 4, 1>),
    reinterpret_cast<const void *>(&mv_q40_lane<2, 4, 2>),
    reinterpret_cast<const void *>(&mv_q40_lane<3, 4, 2>),
    reinterpret_cast<const void *>(&mv_q40_lane<4, 4, 2>),
    reinterpret_cast<const void *>(&mv_q40_lane<5, 2, 2>),
    reinterpret_cast<const void *>(&mv_q40_lane<6, 2, 2>),
    reinterpret_cast<const void *>(&mv_q40_lane<7, 2, 2>),
    reinterpret_cast<const void *>(&mv_q40_lane<8, 2, 2>),
    reinterpret_cast<const void *>(&quantize_lane),
    reinterpret_cast<const void *>(&mv_q40_mmq<9>),
    reinterpret_cast<const void *>(&mv_q40_mmq<10>),
    reinterpret_cast<const void *>(&mv_q40_mmq<11>),
    reinterpret_cast<const void *>(&mv_q40_mmq<12>),
    reinterpret_cast<const void *>(&mv_q40_mmq<13>),
    reinterpret_cast<const void *>(&mv_q40_mmq<14>),
    reinterpret_cast<const void *>(&mv_q40_mmq<15>),
    reinterpret_cast<const void *>(&mv_q40_mmq<16>),
    reinterpret_cast<const void *>(&quantize_mmq_lane),
};
