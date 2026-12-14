// Quantized dense matmuls of 1-16 columns on a V100's tensor cores (#1210 phase B, opt-in
// `--q-small-m-hmma`): Q4_K and Q5_K weights decoded once into FP16 in registers, FP16
// activations, HMMA m8n8k4 with FP32 accumulation. Kernel bodies only: the host side, the
// shapes, the choice of variant and the CPU reference are in src/model/core/q_small_m/hmma.rs,
// which launches the kernels from `legion_q_small_m_hmma_kernels` with cudaLaunchKernel.
//
// - `prep`: one warp per 256-value block of a column (the weight's block). The block's largest
//   magnitude picks a power of two s that puts it in [2^13, 2^14); its values times s go to FP16
//   (round to nearest), in the weight's K order (below), and 1 / s to the block's scale. Powers
//   of two keep the scaling exact; a column's halves depend on that column alone. The columns
//   are interleaved by 16-byte word (8 halves), n padded with zero columns to NP = 8 or 16:
//   word g of column j at slot g NP + j, so the 8 columns a warp's B load reads are one
//   128-byte line; the scales likewise, block b of column j at b NP + j. (A scale per column
//   would need the whole column's maximum first: one CTA a column, which a V100 SM's few loads
//   in flight make ~10 us at 17K values.)
// - `mv<T, NT, KS>`: a warp computes 32 rows x 8 NT columns with mma.m8n8k4 (FP16 x FP16 ->
//   FP32, A = 8 weight rows x 4 values, B = 4 values x 8 columns). Its four quad pairs (QP q =
//   lanes 4q..4q+3 and 16+4q..16+4q+3) each run their own m8n8k4 on 8 rows of their own, on
//   the same values of K, so one load instruction of the activations serves all 32 rows. The
//   thread of A row r (lane r % 4 + 4 q + 16 (r / 4)) reads its row's whole block (the 16-byte
//   header, the 128 bytes of 4-bit values, Q5_K's 32 high-bit bytes) and decodes each 32-bit
//   word of a 64-value chunk c (4 bytes: values l..l+3 of sub-block 2c in the low nibbles, of
//   2c+1 in the high ones) into two A fragments, the four values of each in the order
//   (0, 2, 1, 3) (the bytes an and-mask picks): low nibbles as 1024 + q halves (magic 0x6400),
//   high nibbles left in place as 64 + q (magic 0x5400, no shift), one LOP3 each; minus the
//   bias (exact), times the sub-block's scale, minus its min in one HFMA2 (FP16: ggml's
//   dequantized value, rounded to FP16).
//   The B fragments are the prep's halves in the same order: one 16-byte word per word and
//   column, the 4 values of sub-block 2c then those of 2c + 1.
// - A K step is one 32-value sub-block: 8 mma from a zero fragment, chained in the tensor core
//   (8 x K=4), then times the block's 1 / s added into the FP32 total (one FFMA, the product
//   exact), so the V100's truncating accumulation never spans more than 32 products.
// - A row's sum: its sub-blocks in order over blocks b (KS = 1: every block; KS = 2, 4: warp w
//   of the KS sharing 32 rows the blocks w, w + KS, ...), then (KS > 1) the warps in order
//   through shared memory. Every column's products and their order are the same whatever the
//   column count, so a row's bits do not depend on M; only KS (picked by shape) changes them.
//
// Ideas from 1Cat-vLLM (Apache-2.0) `csrc/sm70_turbomind/ops/qpn_pair_sm70.cuh` and
// `gguf_native_pair_readers_sm70.cuh` (quad-pair HMMA over the GGUF blocks as they are), and
// NInfer's `volta_gm_qpn` (Apache-2.0): no code from either. The m8n8k4 fragment layouts are
// PTX ISA's. The Q4_K / Q5_K block layouts and scale unpacking are ggml's (MIT, ggml-quants.c
// get_scale_min_k4).
//
// Compiled for compute capability 7.x only (the Rust side takes the op on 7.0 alone); newer
// targets get a trap.

#include <cuda_fp16.h>
#include <cstdint>

extern "C" {
// The first fields as `legion_q_small_m` (q_small_m.cu); xq here holds NP k halves, then NP
// k / 256 F32 scales (see prep).
struct legion_q_small_m_hmma {
    const void *  w;       // rows of k values of the weight's type, w_ld bytes apart
    int64_t       w_ld;
    int32_t       rows;
    int32_t       k;       // a multiple of 256
    const float * x;       // F32 [n][k], x_ld floats between columns
    int64_t       x_ld;
    void *        xq;      // see prep
    float *       dst;     // F32 [n][rows], dst_ld floats between columns
    int64_t       dst_ld;
    int32_t       n;       // 1-16
};
}

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
#define LEGION_QSMH_BODY 1
#endif

constexpr int PREP_WARPS = 4;      // a prep CTA
constexpr int NW           = 4;     // warps a matvec CTA

// The weight's K order (src_k in the Rust side): within each 64-value chunk, word u's 8 halves
// are values 4u + (0, 2, 1, 3) of the chunk's first sub-block, then the same of its second (32
// on).

// Columns of the prep's output: n padded to the matvec's tiles (8 or 16).
__device__ __forceinline__ int pad_cols(int n) {
    return n > 8 ? 16 : 8;
}

__device__ __forceinline__ uint32_t h2u(half2 h) {
    return *reinterpret_cast<uint32_t *>(&h);
}

__device__ __forceinline__ half2 u2h(uint32_t u) {
    return *reinterpret_cast<half2 *>(&u);
}

// Four floats of x at i (a multiple of 4), with one 16-byte load when x is aligned to it.
__device__ __forceinline__ float4 load4(const float * x, int i, bool aligned) {
    if (aligned) {
        return *(const float4 *) (x + i);
    }
    return make_float4(x[i], x[i + 1], x[i + 2], x[i + 3]);
}

// A warp per (column j, block b) of the padded width, j fastest; lane l makes word 32 b + l
// (the columns past n are zeros, scale 0).
__global__ void __launch_bounds__(PREP_WARPS * 32) prep(const legion_q_small_m_hmma p) {
#ifdef LEGION_QSMH_BODY
    const int np = pad_cols(p.n), nb = p.k / 256;
    const int item = blockIdx.x * PREP_WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (item >= np * nb) {
        return;
    }
    const int j = item % np, b = item / np;
    uint4 * xw = (uint4 *) p.xq + (int64_t) (32 * b + lane) * np + j;
    float * inv = (float *) ((half *) p.xq + (int64_t) np * p.k) + b * np + j;
    if (j >= p.n) {
        *xw = make_uint4(0, 0, 0, 0);
        if (lane == 0) {
            *inv = 0.0f;
        }
        return;
    }
    const float * x = p.x + (int64_t) j * p.x_ld;
    const bool aligned = ((uintptr_t) x & 15) == 0;
    // Word u of chunk c (lane 8 c + u): values 4u + (0, 2, 1, 3) of the chunk, then 32 + the
    // same.
    const int base = 256 * b + 64 * (lane >> 3) + 4 * (lane & 7);
    const float4 lo = load4(x, base, aligned), hi = load4(x, base + 32, aligned);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(lo.z), fabsf(lo.w))),
                       fmaxf(fmaxf(fabsf(hi.x), fabsf(hi.y)), fmaxf(fabsf(hi.z), fabsf(hi.w))));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    }
    // amax = f 2^e, f in [0.5, 1): amax 2^(14 - e) in [2^13, 2^14).
    int e = 0;
    const bool ok = amax > 0.0f && amax <= 3.0e38f;
    if (ok) {
        frexpf(amax, &e);
    }
    const int sh = ok ? max(-100, min(100, 14 - e)) : 0;
    const float s = ldexpf(1.0f, sh);
    *xw = make_uint4(h2u(__floats2half2_rn(lo.x * s, lo.z * s)),
                     h2u(__floats2half2_rn(lo.y * s, lo.w * s)),
                     h2u(__floats2half2_rn(hi.x * s, hi.z * s)),
                     h2u(__floats2half2_rn(hi.y * s, hi.w * s)));
    if (lane == 0) {
        *inv = ldexpf(1.0f, -sh);
    }
#else
    __trap();
#endif
}

// d (8 floats) = a . b + 0.
__device__ __forceinline__ void mma_zero(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    const float z = 0.0f;
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%12,%12,%12,%12,%12,%12,%12,%12};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
          "=f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(z));
}

// d (8 floats) += a . b in the tensor core.
__device__ __forceinline__ void mma_acc(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0,
                                        uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
          "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Two 4-bit values q as halves 1024 + q (magic 0x6400, nibble in bits 0-3) or 64 + q (magic
// 0x5400, nibble in bits 4-7), minus that bias (exact), times s, plus nm (one rounding): q s - m.
__device__ __forceinline__ uint32_t deq(uint32_t magic, uint32_t bias, half2 s, half2 nm) {
    return h2u(__hfma2(__hsub2(u2h(magic), u2h(bias)), s, nm));
}

// (w & M) | m in one LOP3: m in a register the compiler cannot fold (an immediate there makes
// it two LOP3s, a LOP3 taking one immediate).
template <uint32_t M> __device__ __forceinline__ uint32_t and_or(uint32_t w, uint32_t m) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(w), "n"(M), "r"(m));
    return d;
}

// Byte i of a word.
__device__ __forceinline__ uint32_t byte_at(uint32_t w, int i) {
    return (w >> (8 * i)) & 0xffu;
}

// Weight types: bytes a block, offset of the 4-bit values, whether there are high bits (Q5_K,
// at byte 16).
template <int T> struct qsmh_type;
template <> struct qsmh_type<0> {  // Q4_K: d, dmin, scales[12], qs[128]
    static constexpr int bytes = 144, qs = 16;
    static constexpr bool high = false;
};
template <> struct qsmh_type<1> {  // Q5_K: d, dmin, scales[12], qh[32], qs[128]
    static constexpr int bytes = 176, qs = 48;
    static constexpr bool high = true;
};

__device__ __forceinline__ uint32_t word_of(const uint4 & v, int i) {
    switch (i & 3) {
        case 0: return v.x;
        case 1: return v.y;
        case 2: return v.z;
        default: return v.w;
    }
}

// One block of a 32-row group (staged in the warp's shared memory, this thread's row at
// sw[mine]) times its activations (xb, see mv) into acc: the block's sub-blocks in order.
template <int T, int NT>
__device__ __forceinline__ void block(const uint4 * sw, int mine, const uint4 * xb,
                                      const float * invb, int lane, float (&acc)[NT][8],
                                      uint32_t mag64, uint32_t mag54) {
    using ty = qsmh_type<T>;
    constexpr int NP = 8 * NT;
    // The block's 1 / s of this thread's D columns (see store): c0, c0 + 1 and c0 + 4, + 5.
    float sc[NT][8];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const float2 s01 = __ldg((const float2 *) (invb + 8 * nt + (lane & 2)));
        const float2 s45 = __ldg((const float2 *) (invb + 8 * nt + 4 + (lane & 2)));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sc[nt][i] = (i & 4) ? ((i & 1) ? s45.y : s45.x) : ((i & 1) ? s01.y : s01.x);
        }
    }
    const uint4 hdr = sw[mine];
    uint4 hb[2];
    if (ty::high) {
        hb[0] = sw[mine + 1];
        hb[1] = sw[mine + 2];
    }
    // (d, -dmin): times (sc, mn) as halves, one rounding of the exact product, as ggml's F32
    // d * sc rounded to FP16 would be.
    const half2 dmn = u2h(hdr.x ^ 0x80000000u);
    // CC chunks at a time: 2 CC independent chains a tile in flight (their sums are still
    // added in chunk order, so CC never changes the bits). Two tiles take one chunk at a
    // time, which keeps them within the register file (the decoded fragments serve both).
    constexpr int CC = NT == 1 ? 4 : 1;
#pragma unroll
    for (int c0 = 0; c0 < 4; c0 += CC) {
        // Scales and mins of sub-blocks 2c (lo) and 2c + 1 (hi), as FP16 pairs.
        half2 s2[CC][2], m2[CC][2];
#pragma unroll
        for (int cc = 0; cc < CC; ++cc) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int j = 2 * (c0 + cc) + s, jj = j & 3;
                const uint32_t A = byte_at(hdr.y, jj), B = byte_at(hdr.z, jj),
                               C = byte_at(hdr.w, jj);
                const uint32_t scv = j < 4 ? (A & 63) : ((C & 0xf) | ((A >> 6) << 4));
                const uint32_t mnv = j < 4 ? (B & 63) : ((C >> 4) | ((B >> 6) << 4));
                // (sc, mn) as 1024 + v halves minus 1024: exact.
                const half2 v = __hsub2(u2h(scv | (mnv << 16) | 0x64006400u), u2h(0x64006400u));
                const half2 sm = __hmul2_rn(dmn, v);
                s2[cc][s] = __low2half2(sm);
                m2[cc][s] = __high2half2(sm);
            }
        }
        float ch[CC][2][NT][8];
#pragma unroll
        for (int uh = 0; uh < 2; ++uh) {
            uint4 qw[CC];
#pragma unroll
            for (int cc = 0; cc < CC; ++cc) {
                qw[cc] = sw[mine + ty::qs / 16 + 2 * (c0 + cc) + uh];
            }
#pragma unroll
            for (int u = 4 * uh; u < 4 * uh + 4; ++u) {
#pragma unroll
                for (int cc = 0; cc < CC; ++cc) {
                    const int c = c0 + cc;
                    uint4 bx[NT];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        bx[nt] = __ldg(xb + NP * (8 * c + u) + 8 * nt);
                    }
                    // Low nibbles of bytes 0, 2 (a0) and 1, 3 (a1) under 0x6400; high
                    // nibbles of bytes 0, 2 (a2) and 1, 3 (a3) where they are, under 0x5400.
                    const uint32_t w = word_of(qw[cc], u), w8 = w >> 8;
                    uint32_t a0 = and_or<0x000f000fu>(w, mag64);
                    uint32_t a1 = and_or<0x000f000fu>(w8, mag64);
                    uint32_t a2 = and_or<0x00f000f0u>(w, mag54);
                    uint32_t a3 = and_or<0x00f000f0u>(w8, mag54);
                    if (ty::high) {
                        // Q5_K's fifth bit: 16 in either form (bit 4, resp. bit 8).
                        const uint32_t qh = word_of(hb[u >> 2], u);
                        const uint32_t hl = qh >> (2 * c), hh = qh >> (2 * c + 1);
                        a0 |= (hl << 4) & 0x00100010u;
                        a1 |= (hl >> 4) & 0x00100010u;
                        a2 |= (hh << 8) & 0x01000100u;
                        a3 |= hh & 0x01000100u;
                    }
                    a0 = deq(a0, 0x64006400u, s2[cc][0], m2[cc][0]);
                    a1 = deq(a1, 0x64006400u, s2[cc][0], m2[cc][0]);
                    a2 = deq(a2, 0x54005400u, s2[cc][1], m2[cc][1]);
                    a3 = deq(a3, 0x54005400u, s2[cc][1], m2[cc][1]);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        if (u == 0) {
                            mma_zero(ch[cc][0][nt], a0, a1, bx[nt].x, bx[nt].y);
                            mma_zero(ch[cc][1][nt], a2, a3, bx[nt].z, bx[nt].w);
                        } else {
                            mma_acc(ch[cc][0][nt], a0, a1, bx[nt].x, bx[nt].y);
                            mma_acc(ch[cc][1][nt], a2, a3, bx[nt].z, bx[nt].w);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int cc = 0; cc < CC; ++cc) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[nt][i] = fmaf(ch[cc][0][nt][i], sc[nt][i], acc[nt][i]);
                    acc[nt][i] = fmaf(ch[cc][1][nt][i], sc[nt][i], acc[nt][i]);
                }
            }
        }
    }
}

// A group's sums (rows row0 .. + 31) into dst. The accumulator
// layout: element i at row (lane & 1) + (i & 2) + 4 (lane >= 16) of QP (lane / 4) % 4's tile,
// column (i & 4) + (lane & 2) + (i & 1).
template <int NT>
__device__ __forceinline__ void store(const legion_q_small_m_hmma & p, const float (&acc)[NT][8],
                                      int row0, int lane) {
    const int q = (lane >> 2) & 3;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = row0 + 8 * q + (lane & 1) + (i & 2) + ((lane >> 4) << 2);
            const int col = 8 * nt + (i & 4) + (lane & 2) + (i & 1);
            if (row < p.rows && col < p.n) {
                p.dst[(int64_t) col * p.dst_ld + row] = acc[nt][i];
            }
        }
    }
}

// Rows [32 g, + 32) x columns [0, n) of dst for group g (see the file comment): QP q the rows
// 32 g + 8 q .. + 7, KS warps of a CTA a group, warp w of them the blocks w, w + KS, ...
template <int T, int NT, int KS>
__global__ void __launch_bounds__(NW * 32) mv(const legion_q_small_m_hmma p) {
#ifdef LEGION_QSMH_BODY
    using ty = qsmh_type<T>;
    constexpr int G = NW / KS;                          // groups a CTA
    const int lane  = threadIdx.x % 32;
    const int warp  = threadIdx.x / 32;
    const int q     = (lane >> 2) & 3;                  // this lane's QP
    const int ar    = (lane & 3) | ((lane >> 4) << 2);  // A row, B column within a tile
    const int kpart = warp % KS;
    const int row0  = (blockIdx.x * G + warp / KS) * 32;
    const bool live = row0 < p.rows;  // a whole group past the end (KS = 1 only)
    const int nb = p.k / 256;

    // A block of the group's 32 rows, V 16-byte pieces a row, is loaded by the warp's lanes in
    // turn (piece f = lane + 32 j: row f / V, piece f % V; coalesced, streaming), kept in
    // registers for a block ahead, then put in the warp's shared memory, where each row's
    // thread reads its own. The KS > 1 partial sums reuse that memory at the end.
    constexpr int V = ty::bytes / 16;
    constexpr int SM_STAGE = NW * 32 * V * 16, SM_PART = KS > 1 ? NW * NT * 8 * 32 * 4 : 0;
    __shared__ __align__(16) unsigned char smem_raw[SM_STAGE > SM_PART ? SM_STAGE : SM_PART];
    uint4 * sw = (uint4 *) smem_raw + warp * 32 * V;
    uint32_t off[V];
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const int f = lane + 32 * j;
        off[j] = (uint32_t) min(row0 + f / V, p.rows - 1) * (uint32_t) p.w_ld + 16 * (f % V);
    }
    const char * wbase = (const char *) p.w;
    const int mine = (8 * q + ar) * V;  // this thread's row in the shared block
    // The prep's words, NP columns each (see prep): this lane's B column of tile nt at
    // xc[NP g + 8 nt] for word g. Columns past n are zeros, and B column j only ever meets D
    // column j, which is not stored.
    constexpr int NP = 8 * NT;
    const uint4 * xc = (const uint4 *) p.xq + ar;
    const float * inv = (const float *) ((const half *) p.xq + (int64_t) NP * p.k);

    // The two magics in registers (see and_or).
    uint32_t mag64 = 0x64006400u, mag54 = 0x54005400u;
    asm volatile("" : "+r"(mag64), "+r"(mag54));

    float acc[NT][8];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[nt][i] = 0.0f;
        }
    }

    uint4 pre[V];
    if (live && kpart < nb) {
#pragma unroll
        for (int j = 0; j < V; ++j) {
            pre[j] = __ldcs((const uint4 *) (wbase + off[j] + (int64_t) kpart * ty::bytes));
        }
    }
    for (int b = kpart; live && b < nb; b += KS) {
        __syncwarp();
#pragma unroll
        for (int j = 0; j < V; ++j) {
            sw[lane + 32 * j] = pre[j];
        }
        __syncwarp();
        // The next block's loads in flight while this one computes.
        if (b + KS < nb) {
#pragma unroll
            for (int j = 0; j < V; ++j) {
                pre[j] = __ldcs((const uint4 *) (wbase + off[j] + (int64_t) (b + KS) * ty::bytes));
            }
        }
        // This block's activations: word u of chunk c of column tile nt at
        // xb[NP (8 c + u) + 8 nt].
        const uint4 * xb = xc + (int64_t) b * 32 * NP;
        block<T, NT>(sw, mine, xb, inv + b * NP, lane, acc, mag64, mag54);
    }

    if (KS > 1) {
        // Warps 1 .. KS - 1 of a group through shared memory (the staging area, once every
        // warp is done with it) into its first, in warp order.
        float (*part)[NT][8][32] = (float (*)[NT][8][32]) smem_raw;
        __syncthreads();
        if (kpart > 0) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    part[warp][nt][i][lane] = acc[nt][i];
                }
            }
        }
        __syncthreads();
        if (kpart > 0) {
            return;
        }
#pragma unroll
        for (int w = 1; w < KS; ++w) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[nt][i] += part[warp + w][nt][i][lane];
                }
            }
        }
    }
    if (!live) {
        return;
    }

    store<NT>(p, acc, row0, lane);
#else
    __trap();
#endif
}

}  // namespace

// The kernels as the CUDA runtime knows them (their host stubs), for Rust's cudaLaunchKernel:
// the prep, then for each type (Q4_K, Q5_K: the Rust side's TYPES), each column-tile count
// NT = 1, 2 (up to 8 and 16 columns) and each split KS = 1, 2, 4 (the Rust side's VARIANTS) at
// 1 + (type * 2 + NT - 1) * 3 + variant.
#define LEGION_QSMH_NT(T, NT)                                \
    reinterpret_cast<const void *>(&mv<T, NT, 1>),           \
    reinterpret_cast<const void *>(&mv<T, NT, 2>),           \
    reinterpret_cast<const void *>(&mv<T, NT, 4>)
#define LEGION_QSMH_T(T) LEGION_QSMH_NT(T, 1), LEGION_QSMH_NT(T, 2)

extern "C" const void * const legion_q_small_m_hmma_kernels[1 + 2 * 2 * 3] = {
    reinterpret_cast<const void *>(&prep),
    LEGION_QSMH_T(0),
    LEGION_QSMH_T(1),
};
