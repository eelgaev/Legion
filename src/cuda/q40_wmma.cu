// Q4_0 matmuls of 8-64 columns on Volta tensor cores (#1362): multi-user decode and MTP verify
// steps of a Gemma 4 QAT GGUF (every matmul weight Q4_0). Kernel bodies only: the host side,
// the shapes and the CPU reference are in src/model/core/q40_wmma.rs, which launches the kernels
// from `legion_q40_wmma_kernels` with cudaLaunchKernel.
//
// - `x_to_f16`: x (F32, `k` values a column, `n` columns `x_ld` floats apart) as F16 columns
//   `k` apart, columns `n` .. 16 NT - 1 zero.
// - `mm<NT>`: CTAs of 8 warps over 32 weight rows. Warp w takes row tile w % 2 (16 rows) and
//   K slice w / 2 of 4: the groups of 4 Q4_0 blocks (128 values) g = slice, slice + 4, ... Each
//   lane loads two whole blocks of one row (36 bytes, 4-byte aligned: lane l has row l / 2,
//   blocks 2 (l % 2) and 2 (l % 2) + 1 of the group), the next group's while it computes this
//   one's, and writes them dequantized ((q - 8) * d rounded to F16 once, as ggml's own F16
//   converter) into its warp's shared tile. Per 32-value block, every 16-column tile of x gets
//   two m16n16k16 wmma steps into a fresh F32 accumulator, which is then added to the warp's own
//   F32 sums: the tensor cores only ever sum 32 products from zero (Volta's HMMA truncates its
//   accumulation, so long K chains drift), and the sums over K are plain F32 adds in block order.
//   At the end the 4 slices' sums of each output are added in slice order through shared memory.
//   Weights of few rows split K over `splits` CTAs too (grid.y; split y the groups y G / splits
//   up to (y + 1) G / splits), each writing its sums apart, and `join` adds them in split order.
//   A column's outputs depend on its own values only, not on how many columns ride along.

#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

namespace {

using namespace nvcuda;

struct Params {
    const uint8_t * w;  // Q4_0 rows, w_ld bytes apart
    long long w_ld;
    int rows;           // a multiple of 32
    int k;              // a multiple of 128
    const float * x;    // F32 columns, x_ld floats apart
    long long x_ld;
    __half * xh;        // F16 columns, k apart, 16 NT of them
    float * dst;        // F32 columns, dst_ld floats apart
    long long dst_ld;
    int n;              // columns
    int splits;         // K splits (grid.y); split y's sums at dst + y split_ld
    long long split_ld;
};

constexpr int WARPS = 8;
constexpr int SLICES = 4;
constexpr int ROWS = 32;           // rows a CTA
constexpr int GROUP = 128;         // values a group (4 Q4_0 blocks)
constexpr int LDT = GROUP + 8;     // the shared tile's row stride (halves)
constexpr int TILE = 16 * LDT;     // halves of a warp's tile

__global__ void x_to_f16(Params p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y;
    if (i >= p.k) {
        return;
    }
    const float v = j < p.n ? p.x[(long long)j * p.x_ld + i] : 0.0f;
    p.xh[(long long)j * p.k + i] = __float2half_rn(v);
}

// Two dequantized halves (q - 8) * d from bytes b0, b1 (low 4 bits each) of `v`.
__device__ __forceinline__ __half2 deq2(uint32_t v, uint32_t sel, __half2 d2) {
    // (0x6400 | q) as F16 is 1024 + q, exactly; minus 1032 is q - 8, exactly.
    const uint32_t u = __byte_perm(v, 0x64646464u, sel);
    __half2 h = *reinterpret_cast<const __half2 *>(&u);
    h = __hsub2(h, __float2half2_rn(1032.0f));
    return __hmul2(h, d2);
}

// One Q4_0 block (scale d, 16 bytes qs as four words) dequantized into 32 halves at `t`.
__device__ __forceinline__ void put_block(__half * t, __half d, const uint32_t q[4]) {
    const __half2 d2 = __halves2half2(d, d);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = q[i] & 0x0F0F0F0Fu;
        const uint32_t hi = (q[i] >> 4) & 0x0F0F0F0Fu;
        __half2 a = deq2(lo, 0x5140, d2), b = deq2(lo, 0x7362, d2);
        __half2 c = deq2(hi, 0x5140, d2), e = deq2(hi, 0x7362, d2);
        uint2 vl, vh;
        vl.x = *reinterpret_cast<uint32_t *>(&a);
        vl.y = *reinterpret_cast<uint32_t *>(&b);
        vh.x = *reinterpret_cast<uint32_t *>(&c);
        vh.y = *reinterpret_cast<uint32_t *>(&e);
        *reinterpret_cast<uint2 *>(t + 4 * i) = vl;       // values 4i .. 4i + 3
        *reinterpret_cast<uint2 *>(t + 16 + 4 * i) = vh;  // values 16 + 4i ..
    }
}

template <int NT>
__global__ void __launch_bounds__(WARPS * 32, 2) mm(Params p) {
    __shared__ __align__(32) __half smem[WARPS * TILE];
    // Each warp's group as read: 16 rows of 72 bytes (9 8-byte words each).
    __shared__ __align__(16) uint2 raw[WARPS][16 * 9];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rt = warp & 1, slice = warp >> 1;
    const int row0 = blockIdx.x * ROWS + rt * 16;
    const int all = p.k / GROUP;
    // This CTA's groups: split blockIdx.y of p.splits.
    const int gbeg = (int)((long long)blockIdx.y * all / p.splits);
    const int groups = (int)((long long)(blockIdx.y + 1) * all / p.splits);
    __half * tile = smem + warp * TILE;

    // The loads: word i = lane + 32 m (m < 5, i < 144) is row i / 9, word i % 9 of the group,
    // so a load instruction reads few rows' consecutive words.
    const uint8_t * lsrc[5];
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const int i = min(lane + 32 * m, 16 * 9 - 1);
        lsrc[m] = p.w + (long long)(row0 + i / 9) * p.w_ld + (i % 9) * 8;
    }
    // This lane's row and blocks when dequantizing.
    const int lr = lane >> 1, lh = lane & 1;
    const uint32_t * mine = reinterpret_cast<const uint32_t *>(&raw[warp][0]) + lr * 18 + lh * 9;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        wmma::fill_fragment(acc[t], 0.0f);
    }

    uint2 nw[5];
    int g = gbeg + slice;
    if (g < groups) {
#pragma unroll
        for (int m = 0; m < 5; ++m) {
            nw[m] = __ldg(reinterpret_cast<const uint2 *>(lsrc[m] + (long long)g * 72));
        }
    }
    for (; g < groups; g += SLICES) {
        __syncwarp();
#pragma unroll
        for (int m = 0; m < 5; ++m) {
            if (lane + 32 * m < 16 * 9) {
                raw[warp][lane + 32 * m] = nw[m];
            }
        }
        if (g + SLICES < groups) {
#pragma unroll
            for (int m = 0; m < 5; ++m) {
                nw[m] = __ldg(
                    reinterpret_cast<const uint2 *>(lsrc[m] + (long long)(g + SLICES) * 72));
            }
        }
        __syncwarp();
        uint32_t w[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            w[i] = mine[i];
        }
        // Block 0: d at bytes 0-1, qs at 2-17; block 1: d at 18-19, qs at 20-35.
        uint32_t q0[4], q1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q0[i] = __byte_perm(w[i], w[i + 1], 0x5432);
            q1[i] = w[5 + i];
        }
        const uint16_t d0b = w[0] & 0xFFFF, d1b = w[4] >> 16;
        put_block(tile + lr * LDT + lh * 64, *reinterpret_cast<const __half *>(&d0b), q0);
        put_block(tile + lr * LDT + lh * 64 + 32, *reinterpret_cast<const __half *>(&d1b), q1);
        __syncwarp();

        const __half * xg = p.xh + (long long)g * GROUP;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(a0, tile + 32 * b, LDT);
            wmma::load_matrix_sync(a1, tile + 32 * b + 16, LDT);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
                const __half * xb = xg + (long long)(16 * t) * p.k + 32 * b;
                wmma::load_matrix_sync(b0, xb, p.k);
                wmma::load_matrix_sync(b1, xb + 16, p.k);
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> part;
                wmma::fill_fragment(part, 0.0f);
                wmma::mma_sync(part, a0, b0, part);
                wmma::mma_sync(part, a1, b1, part);
#pragma unroll
                for (int e = 0; e < part.num_elements; ++e) {
                    acc[t].x[e] += part.x[e];
                }
            }
        }
    }

    // The slices' sums, added in slice order. Each warp's [16 rows][16 NT columns] as F32,
    // column-major (ld 16), in the space of the tiles.
    __syncthreads();
    float * red = reinterpret_cast<float *>(smem);
    constexpr int PER = 16 * 16 * NT;
    static_assert(WARPS * PER * 4 <= WARPS * TILE * 2, "reduction space");
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        wmma::store_matrix_sync(red + warp * PER + t * 256, acc[t], 16, wmma::mem_col_major);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < ROWS * 16 * NT; e += WARPS * 32) {
        const int r = e % ROWS, j = e / ROWS;
        if (j >= p.n) {
            continue;
        }
        const int tr = r / 16, rr = r % 16;
        float s = 0.0f;
#pragma unroll
        for (int sl = 0; sl < SLICES; ++sl) {
            s += red[(sl * 2 + tr) * PER + j * 16 + rr];
        }
        p.dst[blockIdx.y * p.split_ld + (long long)j * p.dst_ld + blockIdx.x * ROWS + r] = s;
    }
}

// The K splits' sums added in split order: thread per output of `rows` x `n`.
__global__ void join(Params p) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)p.rows * p.n) {
        return;
    }
    const long long j = i / p.rows, r = i % p.rows;
    const float * src = p.dst + j * p.dst_ld + r;
    float s = src[0];
    for (int y = 1; y < p.splits; ++y) {
        s += src[y * p.split_ld];
    }
    reinterpret_cast<float *>(p.xh)[j * p.rows + r] = s;
}

}  // namespace

// The kernels as the CUDA runtime knows them (their host stubs), for Rust's cudaLaunchKernel:
// the F16 conversion, then `mm` with NT = 1, 2, 4 column tiles (16, 32, 64 columns), then the
// splits' join (its output at `xh`).
extern "C" const void * const legion_q40_wmma_kernels[5] = {
    reinterpret_cast<const void *>(&x_to_f16),
    reinterpret_cast<const void *>(&mm<1>),
    reinterpret_cast<const void *>(&mm<2>),
    reinterpret_cast<const void *>(&mm<4>),
    reinterpret_cast<const void *>(&join),
};
