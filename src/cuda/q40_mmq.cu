// Q4_0 matmuls of 9+ columns (verify steps, small prompt steps, prompt steps the prompt op
// leaves to ggml's stream-k grid) on weights repacked for the
// prompt op (#1161), with the bits of ggml-cuda's MMQ on the weight as loaded. Kernel bodies
// only: the host side, the shapes and the CPU reference are in src/model/q40_mmq.rs, which
// launches the kernels from `legion_q40_mmq_kernels` with cudaLaunchKernel.
//
// The repacked weight (src/model/q40_mv.rs): 32-row units u, each the k / 128 stages of 4 K
// blocks in order, a stage 2304 bytes: 512 words of quants (block bl's word q of unit row
// 8 j + g at word ((bl 8 + g) 4 + q) 4 + j), then 128 F16 scales (that row's block bl at half
// (bl 8 + g) 4 + j).
//
// ggml_cuda_mul_mat_q runs a Q4_0 weight times 9+ F32 columns on a GB10 (Ampere's config for
// Q4_0: 256 threads, 128-row tiles, 8 K blocks an iteration, the int8 MMA layout of a Q8_0
// tile) as quantize_mmq_q8_1 (DS4 layout), mul_mat_q on its stream-k grid and, where tiles are
// split over CTAs, mul_mat_q_stream_k_fixup. Here (third_party/ggml/src/ggml-cuda, MIT):
// - `quantize`: ggml's quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4> for a dense input, value for
//   value, the columns padded to MATRIX_ROW_PADDING with zeros as ggml pads them.
// - `mm<J, split>`: mul_mat_q's stream-k loop for a dense matmul on ggml's grid (host side), so
//   every CTA sums the K blocks ggml's CTA of the same index sums. Its tile is ggml's
//   mul_mat_q_process_tile with one change: the weight's 128 x 8-block slice comes from the
//   repacked bytes (`load`/`store`), written to shared memory exactly as
//   ggml_cuda_mmq_load_tiles_q4_0 writes it from the rows (nibbles less 8 as int8, low then
//   high, the F16 scale as F32). The MMA (ggml's vec_dot_q8_0_q8_1_mma for DS4), the input
//   tile and the write back are ggml's, so the sums are ggml's. A thread loads its share of
//   the next slice (four 16-byte words of quants, one of scales) before the current slice's
//   MMA, so those loads overlap it; ggml loads each slice after the last one's MMA.
// - split tiles: the last piece in dst, the others in `part` as ggml's tmp_fixup, added up by
//   `split_fixup` (mmq_fixup.cuh) in ggml's order.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/mmq.cuh"

#include <cstdint>

extern "C" {
struct legion_q40_mmq {
    const char * w;      // the repacked weight: rows / 32 units of unit_bytes
    const float * x;     // F32 [n][k], x_ld floats between columns
    void * yq;           // block_q8_1_mmq [k_pad / 128][n] (+ MMQ's read-ahead padding)
    float * part;        // [grid][J * 128] partial sums of split tiles (ggml's tmp_fixup)
    float * dst;         // F32 [n][rows]
    int64_t x_ld;
    int64_t unit_bytes;  // k / 128 stages of 2304 bytes
    int32_t k;           // a multiple of 256
    int32_t k_pad;       // k rounded up to 512 (MATRIX_ROW_PADDING)
    int32_t n;           // columns
    int32_t rows;        // a multiple of 128
    int32_t ntiles;      // output tiles of the matmul
    uint32_t bpt_mp;     // ggml's fastdiv values of the K blocks per tile (k / 32)
    uint32_t bpt_l;
    uint32_t ntx_mp;     // and of the column tiles
    uint32_t ntx_l;
};
}

namespace {

constexpr ggml_type TYPE = GGML_TYPE_Q4_0;
constexpr ggml_prec PREC = GGML_PREC_Q8;

// ggml's CUDA_QUANTIZE_BLOCK_SIZE_MMQ.
constexpr int QUANT_THREADS = 128;

constexpr int RP_CHUNK  = 2304;  // bytes a unit's stage
constexpr int RP_SCALES = 2048;  // bytes of quants before a stage's scales

#include "mmq_fixup.cuh"

// quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, false> for a dense, contiguous-row input: grid
// (n, k_pad / (4 * QUANT_THREADS)), QUANT_THREADS threads, 4 values each.
__global__ void __launch_bounds__(QUANT_THREADS) quantize(const legion_q40_mmq p) {
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= p.k_pad) {
        return;
    }
    const float * xc = p.x + blockIdx.x * p.x_ld;
    block_q8_1_mmq * y = (block_q8_1_mmq *) p.yq;

    const int64_t k_block = i0 / QK8_1_MMQ;
    const int64_t iqs     = i0 % QK8_1_MMQ;

    // k is a multiple of 32: the 4 values are all in or all padding. One 16-byte load where
    // aligned (the same values).
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < p.k) {
        const float * src = xc + i0;
        xi = (reinterpret_cast<uintptr_t>(src) & 15) == 0
            ? *reinterpret_cast<const float4 *>(src)
            : make_float4(src[0], src[1], src[2], src[3]);
    }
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

    const int64_t ib = k_block * p.n + blockIdx.x;
    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;
    if (iqs % 32 == 0) {
        y[ib].ds4[iqs/32] = make_half2(d, sum);
    }
}

// A thread's share of a tile's 128 x 8-block slice of the repacked weight: stage s = tid / 128
// of the slice's 2 and word v = tid % 128 of its quants in each of the tile's 4 units, and for
// tid < 128 word tid % 16 of the scales of unit tid / 32's stage (tid / 16) % 2.
struct slice {
    uint4 q[4];
    uint4 sc;
};

// The slice of K blocks kb0 .. kb0 + 7 (kb0 a multiple of 8: stages kb0 / 4 and kb0 / 4 + 1) of
// the tile whose first unit is at `w`.
__device__ __forceinline__ void load(slice & sl, const char * __restrict__ w, const int64_t unit_bytes, const int kb0, const int tid) {
    const int st0 = kb0 / 4;
    const int s = tid >> 7, v = tid & 127;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        sl.q[r] = __ldg((const uint4 *) (w + r * unit_bytes + (int64_t) (st0 + s) * RP_CHUNK) + v);
    }
    if (tid < 128) {
        const int us = tid >> 4;
        sl.sc = __ldg((const uint4 *) (w + (us >> 1) * unit_bytes + (int64_t) (st0 + (us & 1)) * RP_CHUNK + RP_SCALES) + (tid & 15));
    }
}

// The slice into ggml's Q4_0 tile of the MMA layout (ggml_cuda_mmq_load_tiles_q4_0): row i's
// word kqsx of block kbx at x_qs[i * stride + kbx * 8 + kqsx] (low nibbles less 8) and
// + kqsx + 4 (high nibbles less 8), its scale as F32 at x_df[i * stride + kbx].
template <int J>
__device__ __forceinline__ void store(const slice & sl, int * __restrict__ x_tile, const int tid) {
    constexpr int stride = ggml_cuda_mmq_get_sram_stride(TYPE, J, false, PREC);
    int   * x_qs = x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);
    {
        // Word v of stage s: block bl = v / 32 of the stage, word q = v % 4 of unit rows
        // 8 j + g (g = (v / 4) % 8), j = 0..3 in its 4 ints.
        const int s = tid >> 7, v = tid & 127;
        const int kbx = 4 * s + (v >> 5), g = (v >> 2) & 7, q = v & 3;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int wj[4] = { (int) sl.q[r].x, (int) sl.q[r].y, (int) sl.q[r].z, (int) sl.q[r].w };
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int i = 32 * r + 8 * j + g;
                x_qs[i*stride + kbx*(2*QI4_0) + q + 0]     = __vsub4((wj[j] >> 0) & 0x0F0F0F0F, 0x08080808);
                x_qs[i*stride + kbx*(2*QI4_0) + q + QI4_0] = __vsub4((wj[j] >> 4) & 0x0F0F0F0F, 0x08080808);
            }
        }
    }
    if (tid < 128) {
        // Word w of a stage's scales: halves 8 w + e, block bl = w / 4 of the stage, unit row
        // 8 j + g with g = 2 (w % 4) + e / 4, j = e % 4.
        const int us = tid >> 4, r = us >> 1, w = tid & 15;
        const int kbx = 4 * (us & 1) + (w >> 2);
        const uint32_t h[4] = { sl.sc.x, sl.sc.y, sl.sc.z, sl.sc.w };
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int g = 2 * (w & 3) + (e >> 2), j = e & 3;
            const int i = 32 * r + 8 * j + g;
            const unsigned short b = (unsigned short) (e & 1 ? h[e >> 1] >> 16 : h[e >> 1] & 0xFFFF);
            x_df[i*stride + kbx] = __half2float(__ushort_as_half(b));
        }
    }
}

// mul_mat_q_process_tile<GGML_TYPE_Q4_0, J, false, fixup, GGML_PREC_Q8> with the weight's
// slices from the repacked tile at `w` (see the file comment): the same shared memory, so the
// same MMA input and the same sums.
template <int J, bool fixup>
__device__ __forceinline__ void process_tile(
        const char * __restrict__ w, const int64_t unit_bytes, const int * __restrict__ y,
        const int * __restrict__ ids_dst, float * __restrict__ dst, float * __restrict__ tmp_fixup,
        const int ncols_y, const int stride_col_dst,
        const int tile_x_max_i, const int tile_y_max_j, const int kb0_start, const int kb0_stop) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(TYPE, J, false, PREC) / warp_size;
    constexpr int qk        = ggml_cuda_type_traits<TYPE>::qk;
    constexpr int I         = ggml_cuda_mmq_get_I(TYPE, J, false, PREC);
    constexpr ggml_cuda_mmq_vec_dot_t    vec_dot    = ggml_cuda_mmq_get_vec_dot<TYPE, J, false, PREC>();
    constexpr ggml_cuda_mmq_write_back_t write_back = ggml_cuda_mmq_get_write_back<TYPE, J, false, PREC>();
    constexpr int ne_block        = QK8_1_MMQ;
    constexpr int blocks_per_iter = ggml_cuda_mmq_get_K_vram(TYPE, J, false, PREC) / qk;
    static_assert(nwarps * warp_size == 256 && I == 128 && blocks_per_iter == 8, "ggml's Q4_0 config");

    extern __shared__ int data_mul_mat_q[];
    int * tile_y = data_mul_mat_q + J;
    int * tile_x = tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size);

    float sum[J*I / (nwarps*warp_size)] = {0.0f};

    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
    const int tid = threadIdx.y*warp_size + threadIdx.x;

    slice sl;
    load(sl, w, unit_bytes, kb0_start, tid);
    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        store<J>(sl, tile_x, tid);
        {
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + tid;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        if (kb0 + blocks_per_iter < kb0_stop) {
            load(sl, w, unit_bytes, kb0 + blocks_per_iter, tid);
        }

        vec_dot(tile_x, tile_y, sum, 0);

        __syncthreads();

        {
            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + tid;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K);

        __syncthreads();
    }

    if (fixup) {
        write_back(sum, ids_dst, tmp_fixup + blockIdx.x*(J*I), nullptr, I, I, J);
    } else {
        write_back(sum, ids_dst, dst, nullptr, stride_col_dst, tile_x_max_i, tile_y_max_j);
    }
#else
    // The op runs on a GB10 only (ggml's Ampere-and-later MMA tile layout).
    GGML_UNUSED_VARS(w, unit_bytes, y, ids_dst, dst, tmp_fixup, ncols_y, stride_col_dst,
                     tile_x_max_i, tile_y_max_j, kb0_start, kb0_stop);
    NO_DEVICE_CODE;
#endif
}

// mul_mat_q's stream-k loop for a dense matmul (one channel, one sample, no ids) on ggml's grid
// (gridDim.x CTAs) around `process_tile`. `split`: the grid splits tiles, a CTA's last piece of
// one goes to `part` for `split_fixup`; without it every CTA runs whole tiles.
template <int J, bool split>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(TYPE, J, false, PREC), ggml_cuda_mmq_get_occupancy(TYPE, J, false, PREC))
__global__ void mm(const legion_q40_mmq p) {
    if (ggml_cuda_mmq_get_config(TYPE, J, false, PREC).type == GGML_TYPE_COUNT) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nthreads  = ggml_cuda_mmq_get_nthreads(TYPE, J, false, PREC);
    constexpr int nwarps    = nthreads / warp_size;
    constexpr int qk        = ggml_cuda_type_traits<TYPE>::qk;
    constexpr int I         = ggml_cuda_mmq_get_I(TYPE, J, false, PREC);
    constexpr int bpi       = ggml_cuda_mmq_get_K_vram(TYPE, J, false, PREC) / qk;
    constexpr int sz        = sizeof(block_q8_1_mmq) / sizeof(int);

    extern __shared__ int ids_dst_shared[];
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
        const int j = j0 + threadIdx.y*warp_size + threadIdx.x;
        if (j0 + nwarps*warp_size > J && j >= J) {
            break;
        }
        ids_dst_shared[j] = j;
    }
    __syncthreads();

    const int grid   = gridDim.x;
    const int bpt    = p.k / qk;
    const int ntx    = (p.n + J - 1) / J;
    const int nty    = (p.rows + I - 1) / I;
    const int64_t total = int64_t(ntx) * nty * bpt;
    const int * y = (const int *) p.yq;
    // The tile index math as ggml's mul_mat_q does it (fastdiv): the same values.
    const uint3 bpt_fd = make_uint3(p.bpt_mp, p.bpt_l, bpt);
    const uint3 ntx_fd = make_uint3(p.ntx_mp, p.ntx_l, ntx);

    int kbc      = int64_t(blockIdx.x)     * total / grid;
    int kbc_stop = int64_t(blockIdx.x + 1) * total / grid;
    kbc      -= fastmodulo(kbc,      bpt_fd) % bpi;
    kbc_stop -= fastmodulo(kbc_stop, bpt_fd) % bpi;
    int kb0_start = fastmodulo(kbc, bpt_fd);
    int kb0_stop  = min(bpt, kb0_start + kbc_stop - kbc);
    while (kbc < kbc_stop && kb0_stop == bpt) {
        const int t  = fastdiv(kbc, bpt_fd);
        const uint2 tj = fast_div_modulo(t, ntx_fd);
        const int jt = tj.y;
        const int it = tj.x;
        const int offset_y   = jt*J*sz;
        const int offset_dst = jt*J*p.rows + it*I;
        const int tile_x_max_i = p.rows - it*I - 1;
        const int tile_y_max_j = p.n    - jt*J - 1;

        process_tile<J, false>
            (p.w + (int64_t) it * (I / 32) * p.unit_bytes, p.unit_bytes, y + offset_y, ids_dst_shared,
             p.dst + offset_dst, p.part, p.n, p.rows, tile_x_max_i, tile_y_max_j, kb0_start, kb0_stop);

        kbc += bpt;
        kbc -= fastmodulo(kbc, bpt_fd);
        kb0_start = 0;
        kb0_stop  = min(bpt, kbc_stop - kbc);
    }
    if constexpr (split) {
        if (kbc >= kbc_stop) {
            return;
        }
        const int t  = fastdiv(kbc, bpt_fd);
        const uint2 tj = fast_div_modulo(t, ntx_fd);
        const int jt = tj.y;
        const int it = tj.x;
        const int offset_y   = jt*J*sz;
        const int offset_dst = jt*J*p.rows + it*I;
        const int tile_x_max_i = p.rows - it*I - 1;
        const int tile_y_max_j = p.n    - jt*J - 1;
        // Writes to p.part + blockIdx.x * (J * I), as ggml's to its fixup buffer.
        process_tile<J, true>
            (p.w + (int64_t) it * (I / 32) * p.unit_bytes, p.unit_bytes, y + offset_y, ids_dst_shared,
             p.dst + offset_dst, p.part, p.n, p.rows, tile_x_max_i, tile_y_max_j, kb0_start, kb0_stop);
    }
}

}  // namespace

// The quantization, then `mm<J, true>` (split tiles) for J = 8, 16, ..., 128 at J / 8 (ggml has
// no Q4_0 config for 56, 72, 88, 104 or 120), then `mm<J, false>` (a CTA per tile) at 16 + J / 8,
// then `split_fixup<J>` at 32 + J / 8.
#define LEGION_Q40_MMQ_WIDTHS(F, ...)                                   \
    F(8, __VA_ARGS__), F(16, __VA_ARGS__), F(24, __VA_ARGS__),          \
    F(32, __VA_ARGS__), F(40, __VA_ARGS__), F(48, __VA_ARGS__),         \
    nullptr, F(64, __VA_ARGS__), nullptr, F(80, __VA_ARGS__), nullptr,  \
    F(96, __VA_ARGS__), nullptr, F(112, __VA_ARGS__), nullptr,          \
    F(128, __VA_ARGS__)
#define LEGION_Q40_MM(J, split) reinterpret_cast<const void *>(&mm<J, split>)
#define LEGION_Q40_FIXUP(J, _) reinterpret_cast<const void *>(&split_fixup<J, legion_q40_mmq>)

extern "C" const void * const legion_q40_mmq_kernels[49] = {
    reinterpret_cast<const void *>(&quantize),
    LEGION_Q40_MMQ_WIDTHS(LEGION_Q40_MM, true),
    LEGION_Q40_MMQ_WIDTHS(LEGION_Q40_MM, false),
    LEGION_Q40_MMQ_WIDTHS(LEGION_Q40_FIXUP, 0),
};
