// Q4_K matmuls of 9-128 columns (the verify steps of a drafter, a DFlash draft block) with
// ggml-cuda's MMQ bits from a streaming main loop (#1460). The host side, the shapes and the CPU
// reference are in src/model/core/q4k_mmq.rs, which launches the kernels of
// `legion_q4k_mmq_kernels` with cudaLaunchKernelExC.
//
// ggml-cuda (third_party/ggml/src/ggml-cuda, MIT) runs these as quantize_mmq_q8_1, mul_mat_q and,
// where its row tiles do not fill the SMs' waves, mul_mat_q_stream_k_fixup. mul_mat_q's loop loads
// a 128-row slice of 256 values into shared memory, waits, multiplies, waits and loads the next:
// no weight is on its way while it computes. On a GB10 at 9-16 columns the matmul is all weight
// reads, so that is what the time goes to.
//
// The bits. For every output ggml sums, over the 32-value sub-blocks of K in order,
//     sum = fma(dA * dB, C, sum); sum = fma(mA, sB, sum)
// (mmq-vec-dot.cuh, ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma): C the exact integer dot product of the
// nibbles and the int8 activations, (dA, mA) = half2(d, -dmin) * half2(scale, min) in F16
// (mmq-load-tiles.cuh), (dB, sB) the activation sub-block's scale and value sum as F16. A tile of
// 128 rows split over several CTAs is summed in pieces, each from 0, and the fixup adds them as
//     dst = last + (((0 + P[b - 1]) + P[b - 2]) + ...)
// walking back from the CTA b that holds the tile's end. The pieces' ends depend on ggml's grid
// only (`cut`: CTA b starts at unit b * total / ctas). So any code that sums the same pieces in
// the same order gives the same bits. Here a warp computes 16 rows over all of K, the pieces from
// the last to the first (the order the fixup adds them), the units of a piece in K order: no
// partial sums in memory, no fixup launch.
//
// The loop: a CTA is one warp; the grid is a few per SM (the host's choice) and they stay, each
// walking the 16-row blocks `gridDim.x` apart. A block's rows of a unit (256 values, 144 bytes a
// row) are one stage of a cp.async ring, filled NST - 1 stages ahead.
// The activations are read through L1, in the order a lane's MMA fragments take them.
//
// A GB10's DRAM serves the ring's short row pieces (144 bytes of each of 16 rows) slowly, slower
// than ggml's own tile loads. So the rows are first prefetched into L2 in address order, as
// llama.cpp's few-row MMQ does there (ggml/src/ggml-cuda/mmq-few.cu, MIT; ggml-org/llama.cpp#31533
// by anujj): a window of units ahead of the ring, or whole blocks, the next block's after this one's.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"

#include <cstdint>

extern "C" {
struct legion_q4k_mmq {
    const char *  w;     // Q4_K [rows][nb blocks], w_ld bytes between rows, 16-byte aligned
    const float * x;     // F32 [n][k], x_ld floats between columns, 16-byte aligned
    int4 *        y;     // quantized activations [nb][ng][Y_INT4]
    float *       dst;   // F32 [n][rows]
    int64_t       w_ld;
    int64_t       x_ld;
    int32_t       nb;    // blocks (256 values) per row
    int32_t       n;     // columns
    int32_t       rows;
    int32_t       tiles; // ggml's row tiles of 128
    int32_t       ctas;  // ggml's grid
    int32_t       ahead; // units a warp prefetches into L2 at a time; 0: none, -1: a block when it
                         // starts, -2: also the next block halfway through one
};
}

namespace {

constexpr int QB     = 144;                          // bytes of a Q4_K block
constexpr int NROWS  = 16;                           // weight rows of a warp
constexpr int NCOLS  = 8;                            // columns of a group (an m16n8k32 MMA's)
constexpr int Y_INT4 = 4 * WARP_SIZE + 4 * 4;        // int4 of a unit's group: fragments, scales
constexpr int CHUNKS = NROWS * QB / 16;              // 16-byte copies of a stage
constexpr int QTHREADS = 128;

static_assert(sizeof(block_q4_K) == QB, "Q4_K block");

// Both kernels are programmatic dependent launches, as ggml's own on a GB10 (ggml_cuda_pdl_sync):
// they start while the kernel ahead winds down, and wait for it before they touch what a kernel
// writes; `mm` sends its first weight prefetches before that, as no kernel writes the weights.
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>'s values (quantize.cu), stored as the matmul reads
// them. A unit's group of 8 columns:
//   qs int4[4][32]: [j][lane] the B fragments of sub-blocks 2j and 2j + 1 for lane (c, t): column
//                   c's values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of each;
//   ds int4[4][4]:  [t][j] (d, sum) as half2 of columns 2t and 2t + 1 for sub-block 2j, then for
//                   2j + 1.
// Grid (8 ng, ceil(k / 512)); the columns past n are zeros.
__global__ void __launch_bounds__(QTHREADS) quantize(const legion_q4k_mmq p) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= (int64_t) p.nb * QK_K) {
        return;
    }
    const int col = blockIdx.x;
    const float4 xi = col < p.n ? *(const float4 *) (p.x + col * p.x_ld + i0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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

    const int ng = gridDim.x / NCOLS;
    const int c  = col % NCOLS;
    const int iu = i0 % QK_K;
    const int s  = iu / QK8_1;
    const int k  = iu % QK8_1;
    int4 * y = p.y + ((i0 / QK_K) * ng + col / NCOLS) * Y_INT4;
    *((char4 *) ((int *) (y + (s / 2) * WARP_SIZE + 4 * c + (k % 16) / 4) + 2 * (s % 2) + k / 16)) = q;
    if (k == 0) {
        ((half2 *) (y + 4 * WARP_SIZE + 4 * (c / 2) + s / 2))[2 * (s % 2) + c % 2] = make_half2(d, sum);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void cp16(void * smem, const void * gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

__device__ __forceinline__ void prefetch_l2(const uintptr_t a) {
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(a));
}

// The walk over a row tile's units: the pieces ggml's CTAs hold of it from the last to the first,
// each in K order. `u`: the unit; `start`, `end`: its piece.
struct walk {
    int64_t total;  // units of all tiles
    int     ctas;
    int     t0;     // the tile's first unit
    int     u, start, end;

    // The piece that ends at unit `e` (exclusive) of the tile: it starts where the last CTA that
    // starts before `e` does.
    __device__ __forceinline__ void piece(const int e) {
        const int64_t b = ((int64_t) e * ctas - 1) / total;
        end   = e;
        start = max(t0, (int) (b * total / ctas));
        u     = start;
    }
    __device__ __forceinline__ walk(const legion_q4k_mmq & p, const int tile) {
        total = (int64_t) p.tiles * p.nb;
        ctas  = p.ctas;
        t0    = tile * p.nb;
        piece(t0 + p.nb);
    }
    // Whether `u` is its piece's last unit.
    __device__ __forceinline__ bool last() const { return u + 1 == end; }
    // The next unit; only while there is one.
    __device__ __forceinline__ void next() {
        if (!last()) {
            u++;
        } else if (start > t0) {
            piece(start);
        }
    }
};

// The L2 prefetches of a CTA of `THREADS` threads (`tid` one of them) and R rows a block, blocks
// `step` rows apart: a call reads a window of units and moves on, by the units in the order the
// loops below take them and into the CTA's next blocks, at least one window ahead of the loop.
template <int R, int THREADS>
struct prefetcher {
    const legion_q4k_mmq & p;
    const int tid, step;
    int  row;
    walk pf;

    __device__ __forceinline__ prefetcher(const legion_q4k_mmq & p, const int tid, const int step)
        : p(p), tid(tid), step(step), row(blockIdx.x * R), pf(p, min(row, p.rows - 1) / 128) {}

    __device__ __forceinline__ void operator()() {
        if (row >= p.rows) {
            return;
        }
        const int64_t bytes = (int64_t) p.nb * QB;
        const uintptr_t w0  = (uintptr_t) (p.w + (int64_t) row * p.w_ld);
        if (p.ahead < 0) {
            const int  rows  = min(R, p.rows - row);
            const bool whole = p.w_ld == bytes;
            for (int r = 0; r < (whole ? 1 : rows); ++r) {
                const uintptr_t a0 = w0 + (int64_t) r * p.w_ld;
                const uintptr_t a1 = a0 + (whole ? rows * bytes : bytes);
                for (uintptr_t a = (a0 & ~uintptr_t(127)) + 128 * tid; a < a1; a += 128 * THREADS) {
                    prefetch_l2(a);
                }
            }
        } else {
            const int e = min(pf.u + p.ahead, pf.end);
            for (int r = THREADS > WARP_SIZE ? tid / WARP_SIZE : 0; r < min(R, p.rows - row); r += THREADS / WARP_SIZE) {
                const uintptr_t w  = w0 + (int64_t) r * p.w_ld;
                const uintptr_t a1 = w + (int64_t) (e - pf.t0) * QB;
                for (uintptr_t a = ((w + (int64_t) (pf.u - pf.t0) * QB) & ~uintptr_t(127)) + 128 * (tid % WARP_SIZE);
                     a < a1; a += 128 * WARP_SIZE) {
                    prefetch_l2(a);
                }
            }
            if (e < pf.end) {
                pf.u = e;
                return;
            }
            if (pf.start > pf.t0) {
                pf.piece(pf.start);
                return;
            }
        }
        row += step;
        if (row < p.rows) {
            pf = walk(p, row / 128);
        }
    }
};

// ggml-cuda/mmq-load-tiles.cuh (MIT): a Q4_K block's 6-bit scales, four per int.
__device__ __forceinline__ int unpack_scales(const int * scales, const int ksc) {
    return ((scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F) |
           ((scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030);
}

#endif

// 1.5 * 2^23 as a float's bits: an MMA accumulator that starts there holds, read as a float,
// 12582912 + C for |C| < 2^22 (here at most 32 * 15 * 127), so C comes out exact without the
// integer to float conversion.
constexpr int   MAGIC_BITS = 0x4B400000;
constexpr float MAGIC      = 12582912.0f;

// NG groups of 8 columns, a ring of NST stages. Grid: up to ceil(rows / 16) CTAs of one warp.
template <int NG, int NST>
__global__ void __launch_bounds__(WARP_SIZE) mm(const legion_q4k_mmq p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) char ring[];
    const int lane = threadIdx.x;
    const int g = lane / 4, t = lane % 4;
    const int step = gridDim.x * NROWS;

    pdl_launch_dependents();

    prefetcher<NROWS, WARP_SIZE> window(p, lane, step);
    if (p.ahead != 0) {
        window();
    }
    pdl_wait();

    for (int row0 = blockIdx.x * NROWS; row0 < p.rows; row0 += step) {
        if (p.ahead == -1 && row0 >= step) {
            window();
        }
        walk ahead(p, row0 / 128);  // the units to load
        walk at = ahead;            // the units to multiply
        const int t0 = at.t0;

        const auto load = [&](const int st) {
            if (st < p.nb) {
                const char * src = p.w + (int64_t) (ahead.u - t0) * QB;
                char * dst = ring + (st % NST) * (NROWS * QB);
#pragma unroll
                for (int c = lane; c < CHUNKS; c += WARP_SIZE) {
                    const int r = c / (QB / 16), ch = c % (QB / 16);
                    cp16(dst + c * 16, src + (int64_t) min(row0 + r, p.rows - 1) * p.w_ld + ch * 16);
                }
                ahead.next();
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        float acc[NG][4], end[NG][4], rest[NG][4];
#pragma unroll
        for (int c = 0; c < NG; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                acc[c][l] = end[c][l] = rest[c][l] = 0.0f;
            }
        }
        bool first = true;  // still in the tile's last piece

#pragma unroll
        for (int st = 0; st < NST - 1; ++st) {
            load(st);
        }
        for (int st = 0; st < p.nb; ++st) {
            if (p.ahead > 0 ? st % p.ahead == 0 : p.ahead == -2 && st == p.nb / 2) {
                window();
            }
            load(st + NST - 1);
            // The activations of the unit, on their way while the weights arrive.
            // Plain loads, not __ldg: read-only ones may move past the warp barrier below, and compiled
            // whole-program ptxas sinks them into the math, where every one is waited for.
            const int4 * y = p.y + (int64_t) (at.u - t0) * (NG * Y_INT4);
            int4 bq[NG][4], bd[NG][4];
#pragma unroll
            for (int c = 0; c < NG; ++c) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    bq[c][j] = y[c * Y_INT4 + j * WARP_SIZE + lane];
                    bd[c][j] = y[c * Y_INT4 + 4 * WARP_SIZE + 4 * t + j];
                }
            }
            asm volatile("cp.async.wait_group %0;\n" ::"n"(NST - 1));
            __syncwarp();

            const char * xs = ring + (st % NST) * (NROWS * QB);
            int   qs[2][4][2];
            int   sc[2][2], mn[2][2];
            half2 dm[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const block_q4_K * bx = (const block_q4_K *) (xs + (g + 8 * r) * QB);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    qs[r][j][0] = get_int_b4(bx->qs + 32 * j,      t);
                    qs[r][j][1] = get_int_b4(bx->qs + 32 * j + 16, t);
                }
                const int4 hdr = *(const int4 *) bx;
                const int scales[3] = {hdr.y, hdr.z, hdr.w};
                sc[r][0] = unpack_scales(scales, 0);
                sc[r][1] = unpack_scales(scales, 1);
                mn[r][0] = unpack_scales(scales, 2);
                mn[r][1] = unpack_scales(scales, 3);
                dm[r] = bx->dm * make_half2(1.0f, -1.0f);
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int j = s / 2, shift = 4 * (s % 2);
                float2 dmA[2];
                int a[2][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    a[r][0] = (qs[r][j][0] >> shift) & 0x0F0F0F0F;
                    a[r][1] = (qs[r][j][1] >> shift) & 0x0F0F0F0F;
                    const unsigned int sc8 = ((unsigned int) sc[r][s / 4] >> (8 * (s % 4))) & 0xFF;
                    const unsigned int mn8 = ((unsigned int) mn[r][s / 4] >> (8 * (s % 4))) & 0xFF;
                    dmA[r] = __half22float2(dm[r] * make_half2((float) sc8, (float) mn8));
                }
#pragma unroll
                for (int c = 0; c < NG; ++c) {
                    const int4 b4 = bq[c][j];
                    const int  b0 = s % 2 == 0 ? b4.x : b4.z;
                    const int  b1 = s % 2 == 0 ? b4.y : b4.w;
                    const int4 d4 = bd[c][j];
                    const int  h0 = s % 2 == 0 ? d4.x : d4.z;
                    const int  h1 = s % 2 == 0 ? d4.y : d4.w;
                    const float2 dsB[2] = {__half22float2(*(const half2 *) &h0), __half22float2(*(const half2 *) &h1)};
                    int m[4] = {MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS};
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                        "{%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(m[0]), "+r"(m[1]), "+r"(m[2]), "+r"(m[3])
                        : "r"(a[0][0]), "r"(a[1][0]), "r"(a[0][1]), "r"(a[1][1]), "r"(b0), "r"(b1));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const float cf = __int_as_float(m[l]) - MAGIC;
                        acc[c][l] += dmA[l / 2].x * dsB[l % 2].x * cf;
                        acc[c][l] += dmA[l / 2].y * dsB[l % 2].y;
                    }
                }
            }
            __syncwarp();  // the slot is read before the copies of stage st + NST overwrite it

            if (at.last()) {
#pragma unroll
                for (int c = 0; c < NG; ++c) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        if (first) {
                            end[c][l] = acc[c][l];
                        } else {
                            rest[c][l] += acc[c][l];
                        }
                        acc[c][l] = 0.0f;
                    }
                }
                first = false;
            }
            at.next();
        }
        asm volatile("cp.async.wait_group 0;\n" ::);

        const bool split = at.end != t0 + p.nb;  // more than one piece
#pragma unroll
        for (int c = 0; c < NG; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = row0 + g + 8 * (l / 2);
                const int j = c * NCOLS + 2 * t + l % 2;
                if (i < p.rows && j < p.n) {
                    p.dst[(int64_t) j * p.rows + i] = split ? end[c][l] + rest[c][l] : end[c][l];
                }
            }
        }
        __syncwarp();
    }
#else
    NO_DEVICE_CODE;
#endif
}

// 17-128 columns: a warp sums 32 rows x NG groups of 8 columns, a CTA is WR x NW warps over
// 32 WR rows x 8 NG NW columns. With this many columns the activations of a unit are more bytes
// than its weights and miss L1, so they go through the ring too, as in q4k_mm.cu: a stage is half
// a unit (4 sub-blocks), the header and 64 bytes of nibbles of every row and the activations of
// every column, loaded by all the threads while the stage before is multiplied. The same pieces in
// the same order as `mm`; a tile's last piece waits in dst and the others' sum in shared memory, as
// the 64 sums of a thread leave no registers for them.
template <int NW, int NG, int WR, int NST>
__global__ void __launch_bounds__(WARP_SIZE * NW * WR) wide(const legion_q4k_mmq p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int THREADS = WARP_SIZE * NW * WR;
    constexpr int R = 32 * WR, MT = 2, NC = NW * NG;
    constexpr int ROW = 5, GRP = 2 * WARP_SIZE + 8;  // int4 a stage: of a row, of a column group
    constexpr int W_COPIES = R * ROW, COPIES = W_COPIES + NC * GRP, SLOT = COPIES * 16;
    extern __shared__ __align__(16) char ring[];
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, wp = tid / WARP_SIZE;
    const int g = lane / 4, t = lane % 4;
    const int wn = wp % NW, wr = wp / NW;
    const int step = gridDim.x * R;
    float * rest = (float *) (ring + NST * SLOT);

    pdl_launch_dependents();
    prefetcher<R, THREADS> window(p, tid, step);
    if (p.ahead != 0) {
        window();
    }
    pdl_wait();

    for (int row0 = blockIdx.x * R; row0 < p.rows; row0 += step) {
        if (p.ahead == -1 && row0 >= step) {
            window();
        }
        walk ahead(p, row0 / 128);
        walk at = ahead;
        const int t0 = at.t0;

        const auto load = [&](const int st) {
            if (st < 2 * p.nb) {
                const int half = st % 2;
                const char * src = p.w + (int64_t) (ahead.u - t0) * QB;
                const int4 * y   = p.y + (int64_t) (ahead.u - t0) * (NC * Y_INT4);
                char * dst = ring + (st % NST) * SLOT;
#pragma unroll
                for (int c = tid; c < COPIES; c += THREADS) {
                    const void * from;
                    if (c < W_COPIES) {
                        const int r = c / ROW, ch = c % ROW;
                        from = src + (int64_t) min(row0 + r, p.rows - 1) * p.w_ld + (ch == 0 ? 0 : 64 * half + 16 * ch);
                    } else {
                        // The fragments of j = 2 half, 2 half + 1, then [t][2] of the scales.
                        const int e = (c - W_COPIES) % GRP, i = e - 2 * WARP_SIZE;
                        from = y + (c - W_COPIES) / GRP * Y_INT4 +
                               (i < 0 ? 2 * WARP_SIZE * half + e : 4 * WARP_SIZE + i / 2 * 4 + 2 * half + i % 2);
                    }
                    cp16(dst + c * 16, from);
                }
                if (half == 1) {
                    ahead.next();
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };
        const auto out = [&](const int mt, const int c, const int l, const auto & f) {
            const int i = row0 + wr * 32 + mt * 16 + g + 8 * (l / 2);
            const int j = (wn * NG + c) * NCOLS + 2 * t + l % 2;
            if (i < p.rows && j < p.n) {
                f(p.dst[(int64_t) j * p.rows + i], rest[((mt * NG + c) * 4 + l) * THREADS + tid]);
            }
        };

        float acc[MT][NG][4];
#pragma unroll
        for (int i = 0; i < MT * NG * 4; ++i) {
            acc[i / (NG * 4)][i / 4 % NG][i % 4] = 0.0f;
        }
        int pieces = 0;  // summed and put away

#pragma unroll
        for (int st = 0; st < NST - 1; ++st) {
            load(st);
        }
        for (int st = 0; st < 2 * p.nb; ++st) {
            if (p.ahead > 0 ? st % (2 * p.ahead) == 0 : p.ahead == -2 && st == p.nb) {
                window();
            }
            asm volatile("cp.async.wait_group %0;\n" ::"n"(NST - 2));
            __syncthreads();  // stage st is there, stage st - 1 read, for every warp
            load(st + NST - 1);

            const int half  = st % 2;
            const int4 * xs = (const int4 *) (ring + (st % NST) * SLOT) + (wr * 32 + g) * ROW;
            const int4 * y  = (const int4 *) (ring + (st % NST) * SLOT) + W_COPIES + wn * NG * GRP;
            int   sc[MT][2], mn[MT][2];
            half2 dm[MT][2];
#pragma unroll
            for (int i = 0; i < MT * 2; ++i) {
                const int4 hdr = xs[8 * i * ROW];
                const int scales[3] = {hdr.y, hdr.z, hdr.w};
                sc[i / 2][i % 2] = half ? unpack_scales(scales, 1) : unpack_scales(scales, 0);
                mn[i / 2][i % 2] = half ? unpack_scales(scales, 3) : unpack_scales(scales, 2);
                dm[i / 2][i % 2] = *(const half2 *) &hdr.x * make_half2(1.0f, -1.0f);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                // Sub-blocks 2 j and 2 j + 1 of the half: the nibbles and scales of the warp's 32 rows.
                int    a[2][MT][4];
                float2 dmA[2][MT][2];
#pragma unroll
                for (int i = 0; i < MT * 2; ++i) {
                    const int * qs = (const int *) (xs + 8 * i * ROW + 1 + 2 * j);
                    const int q0 = qs[t], q1 = qs[4 + t];
                    const int mt = i / 2, h = i % 2;
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int s = 2 * j + e;
                        a[e][mt][h]     = (q0 >> (4 * e)) & 0x0F0F0F0F;
                        a[e][mt][h + 2] = (q1 >> (4 * e)) & 0x0F0F0F0F;
                        const unsigned int sc8 = ((unsigned int) sc[mt][h] >> (8 * s)) & 0xFF;
                        const unsigned int mn8 = ((unsigned int) mn[mt][h] >> (8 * s)) & 0xFF;
                        dmA[e][mt][h] = __half22float2(dm[mt][h] * make_half2((float) sc8, (float) mn8));
                    }
                }
#pragma unroll
                for (int c = 0; c < NG; ++c) {
                    const int4 b4 = y[c * GRP + j * WARP_SIZE + lane];
                    const int4 d4 = y[c * GRP + 2 * WARP_SIZE + 2 * t + j];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int b0 = e == 0 ? b4.x : b4.z, b1 = e == 0 ? b4.y : b4.w;
                        const int h0 = e == 0 ? d4.x : d4.z, h1 = e == 0 ? d4.y : d4.w;
                        const float2 dsB[2] = {__half22float2(*(const half2 *) &h0),
                                               __half22float2(*(const half2 *) &h1)};
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            int m[4] = {MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS};
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, "
                                "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+r"(m[0]), "+r"(m[1]), "+r"(m[2]), "+r"(m[3])
                                : "r"(a[e][mt][0]), "r"(a[e][mt][1]), "r"(a[e][mt][2]), "r"(a[e][mt][3]),
                                  "r"(b0), "r"(b1));
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                const float cf = __int_as_float(m[l]) - MAGIC;
                                acc[mt][c][l] += dmA[e][mt][l / 2].x * dsB[l % 2].x * cf;
                                acc[mt][c][l] += dmA[e][mt][l / 2].y * dsB[l % 2].y;
                            }
                        }
                    }
                }
            }

            if (half == 1 && at.last() && st + 1 < 2 * p.nb) {
#pragma unroll
                for (int i = 0; i < MT * NG * 4; ++i) {
                    float & v = acc[i / (NG * 4)][i / 4 % NG][i % 4];
                    out(i / (NG * 4), i / 4 % NG, i % 4, [&](float & d, float & r) {
                        if (pieces == 0) {
                            d = v;
                            r = 0.0f;
                        } else {
                            r += v;
                        }
                    });
                    v = 0.0f;
                }
                pieces++;
            }
            if (half == 1) {
                at.next();
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::);

#pragma unroll
        for (int i = 0; i < MT * NG * 4; ++i) {
            const float v = acc[i / (NG * 4)][i / 4 % NG][i % 4];
            out(i / (NG * 4), i / 4 % NG, i % 4, [&](float & d, float & r) { d = pieces == 0 ? v : d + (r + v); });
        }
        __syncthreads();
    }
#else
    NO_DEVICE_CODE;
#endif
}

}  // namespace

// `quantize`, then `mm<NG, NST>` for NG 2-4 and NST 2-4 (index 1 + 3 (NST - 2) + NG - 2), then
// `wide<NW, NG, WR, NST>` for NST 2 and 3, 16 each: <1, 3-8, 2>, <1, 3-8, 4>, <2, 5-8, 2>.
#define LEGION_Q4K_MMQ(NST)                          \
    reinterpret_cast<const void *>(&mm<2, NST>),     \
    reinterpret_cast<const void *>(&mm<3, NST>),     \
    reinterpret_cast<const void *>(&mm<4, NST>)
#define LEGION_Q4K_WIDE4(NW, NG, WR, NST)                          \
    reinterpret_cast<const void *>(&wide<NW, NG, WR, NST>),        \
    reinterpret_cast<const void *>(&wide<NW, NG + 1, WR, NST>),    \
    reinterpret_cast<const void *>(&wide<NW, NG + 2, WR, NST>),    \
    reinterpret_cast<const void *>(&wide<NW, NG + 3, WR, NST>)
#define LEGION_Q4K_WIDE(NST)                          \
    reinterpret_cast<const void *>(&wide<1, 3, 2, NST>), \
    reinterpret_cast<const void *>(&wide<1, 4, 2, NST>), \
    LEGION_Q4K_WIDE4(1, 5, 2, NST),                   \
    reinterpret_cast<const void *>(&wide<1, 3, 4, NST>), \
    reinterpret_cast<const void *>(&wide<1, 4, 4, NST>), \
    LEGION_Q4K_WIDE4(1, 5, 4, NST),                   \
    LEGION_Q4K_WIDE4(2, 5, 2, NST)

extern "C" const void * const legion_q4k_mmq_kernels[42] = {
    reinterpret_cast<const void *>(&quantize),
    LEGION_Q4K_MMQ(2),
    LEGION_Q4K_MMQ(3),
    LEGION_Q4K_MMQ(4),
    LEGION_Q4K_WIDE(2),
    LEGION_Q4K_WIDE(3),
};
