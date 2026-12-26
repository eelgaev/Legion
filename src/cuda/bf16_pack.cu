// One-token matvec over BF16 weights packed losslessly to 12 bits a value (#1422; the layout and
// the CPU reference in src/model/core/bf16_pack.rs). The idea of keeping sign and mantissa as they
// are and storing the exponent in fewer bits is DFloat11's (arXiv 2504.11651); a fixed rate with an
// exception list instead of its Huffman codes keeps every value at a known place.
//
// Each row is computed as ggml-cuda's mul_mat_vec_f<nv_bfloat16, float, 1> computes it (mmvf.cu,
// MIT: one FMA per value in the thread's order, the warp sums and then the CTA's warp sums with
// ggml's warp_reduce_sum) from the same 16 bits per weight, so every output has its bits. A row's
// bytes are laid out by thread: one load gives a thread the sign and mantissa bytes of up to eight
// weights, a second one their exponent codes. Every load is aligned to its size (PTX requires it): a
// block has a multiple of 32 threads, and a row's bytes start at a multiple of 8.
//
// Steps of 2 to 16 tokens read the same bytes with mul_mat_f's bits: sm80/bf16_pack_mm.cuh.

#include "device_cache.cuh"
#include "launch_pdl.cuh"

#include <cstdint>

extern "C" {

struct legion_bf16_pack {
    const uint32_t * hdr;    // [rows]: lowest exponent of the row (8 bits), its first exception (24 bits)
    const uint8_t * body;    // [rows][k + k / 2]: sign and mantissa bytes, then the 4-bit exponent codes
    const uint16_t * exc;    // the exceptions' BF16 values
    const float * x;         // [k]
    float * dst;             // [rows]
    int32_t k, rows;
    int32_t rows_per_cta;    // 1 or 2 (the same bits)
};

int legion_bf16_pack_launch(const legion_bf16_pack * p, void * stream);

// 2 to 16 tokens, up to four packed weights with one input.
struct legion_bf16_pack_mm {
    const uint32_t * hdr[4];
    const uint8_t * body[4];
    const uint16_t * exc[4];
    float * dst[4];          // [n][rows]
    int64_t rows[4];         // multiples of 16
    const float * x;         // [n][x_ld]
    int64_t x_ld;            // even
    int32_t k, n, nw;
};

int legion_bf16_pack_mm_launch(const legion_bf16_pack_mm * p, void * stream);

// Whether the current device runs the op (compute capability 9.0+).
int legion_bf16_pack_supported(void);

}  // extern "C"

namespace {

// The weights a thread reads with one pair of loads: G pairs (1, 2 or 4).
template <int G> struct pack_words;
template <> struct pack_words<1> { using sm = uint16_t; using ex = uint8_t; };
template <> struct pack_words<2> { using sm = uint32_t; using ex = uint16_t; };
template <> struct pack_words<4> { using sm = uint2; using ex = uint32_t; };

__device__ __forceinline__ uint32_t pack_byte(const uint16_t v, const int i) { return (uint32_t(v) >> (8 * i)) & 0xffu; }
__device__ __forceinline__ uint32_t pack_byte(const uint32_t v, const int i) { return (v >> (8 * i)) & 0xffu; }
__device__ __forceinline__ uint32_t pack_byte(const uint2 v, const int i) {
    return ((i < 4 ? v.x : v.y) >> (8 * (i & 3))) & 0xffu;
}

// One group of G pairs for each of RPC rows: what a thread loads of it.
template <int G, int RPC> struct pack_group {
    typename pack_words<G>::sm sm[RPC];
    uint32_t ex[RPC];

    // `first`: the group's first round (a round is one pair for each thread of the block).
    __device__ __forceinline__ void load(const legion_bf16_pack & p, const int first, const int tid, const int bs) {
#pragma unroll
        for (int r = 0; r < RPC; r++) {
            const uint8_t * b = p.body + (int64_t) (blockIdx.x * RPC + r) * (p.k + p.k / 2);
            sm[r] = __ldg((const typename pack_words<G>::sm *) (b + 2 * first * bs) + tid);
            ex[r] = __ldg((const typename pack_words<G>::ex *) (b + p.k + first * bs) + tid);
        }
    }

    // Adds the group's products to the rows' sums, in ggml's order.
    __device__ __forceinline__ void add(
            const legion_bf16_pack & p, const uint32_t * hdr, const int first, const int tid, const int bs, float * sumf) const {
        float w[RPC][2 * G];
#pragma unroll
        for (int r = 0; r < RPC; r++) {
            const uint32_t base = hdr[r] << 23;  // the lowest exponent at bits 23-30 (bit 8 is dropped below)
            const uint32_t lo = base & 0x7f800000u;
#pragma unroll
            for (int j = 0; j < 2 * G; j++) {
                const uint32_t b = pack_byte(sm[r], j);
                const uint32_t e = (ex[r] >> (4 * j)) & 15u;
                w[r][j] = __uint_as_float(((b & 0x80u) << 24) | (((b & 0x7fu) << 16) + (e << 23) + lo));
            }
            // Code 15: the byte is the value's index in the row's exceptions.
            const uint32_t e = ex[r];
            const uint32_t hit = e & (e >> 1) & (e >> 2) & (e >> 3) & 0x11111111u;
            if (hit != 0) {
#pragma unroll
                for (int j = 0; j < 2 * G; j++) {
                    if ((hit >> (4 * j)) & 1u) {
                        w[r][j] = __uint_as_float(uint32_t(p.exc[(hdr[r] >> 8) + pack_byte(sm[r], j)]) << 16);
                    }
                }
            }
        }
        const float2 * y2 = (const float2 *) p.x;
#pragma unroll
        for (int i = 0; i < G; i++) {
            const float2 y = y2[tid + (first + i) * bs];
#pragma unroll
            for (int r = 0; r < RPC; r++) {
                ggml_cuda_mad(sumf[r], w[r][2 * i], y.x);
                ggml_cuda_mad(sumf[r], w[r][2 * i + 1], y.y);
            }
        }
    }
};

// FULL rounds that every thread has a pair in, read four at once, then two, then one; with PART
// one more that only the block's first threads have one in (rows no multiple of the block size).
// RPC rows per CTA.
template <int FULL, bool PART, int RPC>
__global__ void __launch_bounds__(256) bf16_pack_kernel(const legion_bf16_pack p) {
    constexpr int N4 = FULL / 4;
    constexpr bool HAS2 = (FULL & 2) != 0;
    constexpr bool HAS1 = (FULL & 1) != 0;
    const int tid = threadIdx.x;
    const int bs = blockDim.x;

    uint32_t hdr[RPC];
    pack_group<4, RPC> g4[N4 > 0 ? N4 : 1];
    pack_group<2, RPC> g2;
    pack_group<1, RPC> g1, gp;
    const bool part = PART && tid < p.k / 2 - FULL * bs;
#pragma unroll
    for (int g = 0; g < N4; g++) {
        g4[g].load(p, 4 * g, tid, bs);
    }
    if constexpr (HAS2) {
        g2.load(p, 4 * N4, tid, bs);
    }
    if constexpr (HAS1) {
        g1.load(p, FULL - 1, tid, bs);
    }
    if (part) {
        gp.load(p, FULL, tid, bs);
    }
#pragma unroll
    for (int r = 0; r < RPC; r++) {
        hdr[r] = __ldg(p.hdr + blockIdx.x * RPC + r);
    }

    __shared__ float buf[RPC * 32];
    if (bs > 32) {
        if (tid < RPC * 32) {
            buf[tid] = 0.0f;
        }
        __syncthreads();
    }

    float sumf[RPC];
#pragma unroll
    for (int r = 0; r < RPC; r++) {
        sumf[r] = 0.0f;
    }
#pragma unroll
    for (int g = 0; g < N4; g++) {
        g4[g].add(p, hdr, 4 * g, tid, bs, sumf);
    }
    if constexpr (HAS2) {
        g2.add(p, hdr, 4 * N4, tid, bs, sumf);
    }
    if constexpr (HAS1) {
        g1.add(p, hdr, FULL - 1, tid, bs, sumf);
    }
    if (part) {
        gp.add(p, hdr, FULL, tid, bs, sumf);
    }

#pragma unroll
    for (int r = 0; r < RPC; r++) {
        sumf[r] = warp_reduce_sum<32>(sumf[r]);
    }
    const int warp = tid / 32;
    const int lane = tid % 32;
    if (bs > 32) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RPC; r++) {
                buf[r * 32 + warp] = sumf[r];
            }
        }
        __syncthreads();
        if (warp < RPC) {
            const float v = warp_reduce_sum<32>(buf[tid]);
            if (lane == 0) {
                p.dst[blockIdx.x * RPC + warp] = v;
            }
        }
    } else if (tid == 0) {
#pragma unroll
        for (int r = 0; r < RPC; r++) {
            p.dst[blockIdx.x * RPC + r] = sumf[r];
        }
    }
}

#include "sm80/bf16_pack_mm.cuh"

template <int K>
int pack_mm_go(const legion_bf16_pack_mm & p, cudaStream_t s) {
    int64_t tiles = 0;
    for (int i = 0; i < p.nw; ++i) {
        tiles += p.rows[i] / 16;
    }
    const dim3 grid((unsigned) tiles), block(32, pack_warps<K>);
    if (p.n <= 8) {
        launch_pdl(bf16_pack_mm_kernel<K, 1>, grid, block, 0, s, p);
    } else {
        launch_pdl(bf16_pack_mm_kernel<K, 2>, grid, block, 0, s, p);
    }
    return (int) cudaGetLastError();
}

template <int K, int BS>
int pack_go(const legion_bf16_pack * p, cudaStream_t s) {
    constexpr int FULL = K / 2 / BS;
    constexpr bool PART = K / 2 % BS != 0;
    switch (p->rows_per_cta) {
        case 1: bf16_pack_kernel<FULL, PART, 1><<<p->rows, BS, 0, s>>>(*p); break;
        case 2: bf16_pack_kernel<FULL, PART, 2><<<p->rows / 2, BS, 0, s>>>(*p); break;
        default: return -1;
    }
    return (int) cudaGetLastError();
}

}  // namespace

int legion_bf16_pack_supported(void) {
    return legion_device::compute_capability() >= 90 ? 1 : 0;
}

int legion_bf16_pack_launch(const legion_bf16_pack * p, void * stream) {
    if (p->rows < 1 || p->rows_per_cta < 1 || p->rows % p->rows_per_cta != 0) {
        return -1;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    // The block sizes of ggml's mul_mat_vec_f for these row lengths (`block_size` in bf16_pack.rs).
    switch (p->k) {
        case 256:   return pack_go<256, 128>(p, s);
        case 320:   return pack_go<320, 160>(p, s);
        case 512:   return pack_go<512, 256>(p, s);
        case 640:   return pack_go<640, 160>(p, s);
        case 1024:  return pack_go<1024, 256>(p, s);
        case 2048:  return pack_go<2048, 256>(p, s);
        case 2560:  return pack_go<2560, 256>(p, s);
        case 4096:  return pack_go<4096, 256>(p, s);
        case 5376:  return pack_go<5376, 256>(p, s);
        case 6144:  return pack_go<6144, 256>(p, s);
        case 8192:  return pack_go<8192, 256>(p, s);
        case 10240: return pack_go<10240, 256>(p, s);
        case 16384: return pack_go<16384, 256>(p, s);
        default: return -1;
    }
}

int legion_bf16_pack_mm_launch(const legion_bf16_pack_mm * p, void * stream) {
    if (p->nw < 1 || p->nw > 4 || p->n < 2 || p->n > 16 || p->x_ld % 2 != 0) {
        return -1;
    }
    for (int i = 0; i < p->nw; ++i) {
        if (p->rows[i] < 1 || p->rows[i] % 16 != 0) {
            return -1;
        }
    }
    const cudaStream_t s = (cudaStream_t) stream;
    switch (p->k) {
        case 256:  return pack_mm_go<256>(*p, s);
        case 512:  return pack_mm_go<512>(*p, s);
        case 1024: return pack_mm_go<1024>(*p, s);
        case 2048: return pack_mm_go<2048>(*p, s);
        case 4096: return pack_mm_go<4096>(*p, s);
        case 8192: return pack_mm_go<8192>(*p, s);
        default: return -1;
    }
}
