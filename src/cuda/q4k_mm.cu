// Q4_K and Q5_K prompt matmuls with ggml-cuda's MMQ bits from a pipelined main loop (most of the gain)
// in an order made to keep the input in L2 (#1460; src/model/q4k_mm.rs): the Q4_K sibling of q40_mm.cu, whose
// quantized input layout, 64 x 128 tiles, two-stage cp.async ring and groups of column tiles it
// takes over.
//
// The bits. For a Q4_K or Q5_K weight ggml's MMQ (MMA path, sm_75 and newer) sums, for every output, over
// the 32-value sub-blocks of K in order (mmq-vec-dot.cuh, ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma)
//     sum = fma(dA * dB, C, sum); sum = fma(mA, sB, sum)
// from sum = 0: C the exact integer dot product of the codes and the int8 activations, (dA, mA)
// = half2(d, -dmin) * half2(scale, min) in F16 (mmq-load-tiles.cuh), (dB, sB) the activation
// sub-block's scale and value sum as F16. Where ggml runs a CTA per tile (src/model/q4k_mm.rs
// takes only those plans) an output's whole chain runs in one thread in K order, so any tiling
// and raster order that keeps the chain gives the same bits. Here the integer dot product starts
// at 0x4B400000 (1.5 * 2^23 as a float's bits) in the MMA's accumulator: |C| <= 32 * 31 * 127 <
// 2^22, so its result read as a float less 1.5 * 2^23 is C exactly.
//
// A Q4_K stage is 128 K values, half a block: the block's 16-byte header (d, dmin, the packed
// scales and mins), which both halves read, and the half's 64 bytes of nibbles. Q5_K's blocks have
// the codes' fifth bits between the two, 32 bytes for all 256 values: its stage is a whole block,
// which reads them once and is faster there (half blocks are faster for Q4_K).

#include <cuda_fp16.h>

#include <cstdint>

extern "C" {

// The matmuls' launch arguments (src/model/q4k_mm.rs, `Params`).
struct legion_q4k_mm {
    const void * w;     // Q4_K or Q5_K weight, rows w_nb1 bytes apart, 16-byte aligned (the pair: the gate)
    const void * w2;    // the pair: the up weight, rows w_nb1 bytes apart too
    const int * yq;     // quantized input [k / 32][n_pad][8 words] (q40_mm.cu's layout 1)
    const float * yd;   // its (d, sum) as half2 [k / 32][n_pad]
    float * dst;        // F32 [n][rows], columns dst_ld floats apart
    int * oq;           // the pair: the quantization of its SwiGLU, as yq and yd, in place of dst
    float * od;
    long long w_nb1;
    long long dst_ld;
    int k;
    int n;
    int n_pad;          // columns of the quantized input: ntx * 128
    int ntx;            // column tiles
    int nty;            // row tiles
    int group;          // column tiles of a raster group
};

// The quantizations' (src/model/q4k_mm.rs, `QuantParams`).
struct legion_q4k_quant {
    const float * x;    // F32 columns, x_ld floats apart (norm: the residual)
    const float * w;    // norm: its weight [k]
    int * yq;
    float * yd;
    long long x_ld;
    float eps;          // norm: rms_norm's
    int k;
    int n;
    int n_pad;
};

}

namespace {

constexpr int   MAGIC_BITS = 0x4B400000;
constexpr float MAGIC      = 12582912.0f;

// ggml's quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4> values (quantize.cu, MIT) of values i0 .. i0 + 3
// (xi) of column col: the 8 lanes of an aligned group of 8 in a warp hold one 32-value block, every
// lane of the warp calls it; with `store` false (a column past the input's) it writes nothing.
// The layout is q40_mm.cu's layout 1 with half2(d, sum) in place of the F32 scale.
__device__ __forceinline__ void quant4(int * yq, float * yd, const int n_pad, const float4 xi, const int col,
                                       const int i0, const bool store = true) {
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, 32));
    }
    float sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, 32);
    }
    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = 1.0f / d_inv;

    if (store) {
        const int kb = i0 / 32;
        const int s  = (i0 / 4) % 8;
        const int w  = s < 4 ? 2 * s : 2 * (s - 4) + 1;
        const long long tile = (long long) kb * n_pad + (col & ~127);
        const int c = col & 127, nt = c / 8, g = c % 8;
        yq[tile * 8 + ((nt / 2 * 8 + g) * 4 + w / 2) * 4 + nt % 2 * 2 + w % 2] = *reinterpret_cast<const int *>(&q);
        if (s == 0) {
            reinterpret_cast<half2 *>(yd)[tile + (g / 2) * 32 + 2 * nt + g % 2] = make_half2(d, sum);
        }
    }
}

// 4 floats from src: one 16-byte load where aligned.
__device__ __forceinline__ float4 load4(const float * src) {
    return (reinterpret_cast<uintptr_t>(src) & 15) == 0 ? *reinterpret_cast<const float4 *>(src)
                                                        : make_float4(src[0], src[1], src[2], src[3]);
}

// Grid (n, k / 256), 64 threads.
__global__ void __launch_bounds__(64) quant(const legion_q4k_quant p) {
    const int i0  = blockIdx.y * 256 + threadIdx.x * 4;
    const int col = blockIdx.x;
    quant4(p.yq, p.yd, p.n_pad, load4(p.x + (long long) col * p.x_ld + i0), col, i0);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, 32);
    }
    return x;
}

// The quantization of mul(rms_norm(x, eps), w), one CTA of 256 threads a column, k >= 1024:
// the values of ggml-cuda's rms_norm_f32<1024, do_multiply> (norm.cu, MIT) as q40_mm.cu's
// q40_quant_norm<1024> computes them (lane l of warp wp plays threads l + 32 (wp + 8 j)).
__global__ void __launch_bounds__(256) quant_norm(const legion_q4k_quant p) {
    constexpr int BLOCK = 1024, V = BLOCK / 256;
    __shared__ float red[32];
    const int col = blockIdx.x;
    const float * xr = p.x + (long long) col * p.x_ld;
    const int k = p.k, lane = threadIdx.x % 32, wp = threadIdx.x / 32;
    float part[V];
#pragma unroll
    for (int j = 0; j < V; j++) {
        float tmp = 0.0f;
        for (int c = lane + 32 * (wp + 8 * j); c < k; c += BLOCK) {
            const float xi = xr[c];
            tmp += xi * xi;
        }
        part[j] = warp_sum(tmp);
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < V; j++) {
            red[wp + 8 * j] = part[j];
        }
    }
    __syncthreads();
    const float mean  = warp_sum(red[lane]) / k;
    const float scale = rsqrtf(mean + p.eps);
    for (int i0 = threadIdx.x * 4; i0 < k; i0 += 1024) {
        const float4 xi = load4(xr + i0);
        const float4 wi = load4(p.w + i0);
        float4 v;
        v.x = scale * xi.x * wi.x;
        v.y = scale * xi.y * wi.y;
        v.z = scale * xi.z * wi.z;
        v.w = scale * xi.w * wi.w;
        quant4(p.yq, p.yd, p.n_pad, v, col, i0);
    }
}

// The matmuls' helpers: device code for sm_80 and newer only (cp.async).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

__device__ __forceinline__ void cp16(void * smem, const void * gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// d = a x b + (MAGIC_BITS, ..), a unsigned 4- or 5-bit codes (which are s8 values too).
__device__ __forceinline__ void mma(int (&d)[4], const uint32_t (&a)[4], const int b0, const int b1) {
    const int m = MAGIC_BITS;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(m), "r"(m), "r"(m), "r"(m));
}

// ggml-cuda/mmq-load-tiles.cuh (MIT): a Q4_K or Q5_K block's 6-bit scales, four per int.
__device__ __forceinline__ uint32_t unpack_scales(const int * scales, const int ksc) {
    return ((scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F) |
           ((scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030);
}

#endif

// ggml-cuda's SiLU (ggml_cuda_op_silu_single in ggml-cuda/unary.cuh, MIT).
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

constexpr int BM = 64, BN = 128;           // the tile: 4 warps of 32 rows x 64 columns
constexpr int THREADS = 128, MT = 2, NT = 8;
constexpr int D_BL = 144;                  // scale words a sub-block: 4 rows of 32, 36 apart

// A weight type of BITS (4: Q4_K, 5: Q5_K) bits a code.
template <int BITS>
struct wt {
    static constexpr int SB = BITS == 5 ? 8 : 4;         // K sub-blocks a stage: a block or half
    static constexpr int Q_WORDS = SB * BN * 8, D_WORDS = SB * D_BL;
    static constexpr int BLOCK = BITS == 5 ? 176 : 144;  // bytes a block
    static constexpr int BOTH  = BITS == 5 ? 3 : 1;      // its 16-byte pieces before the nibbles
    static constexpr int CH    = BOTH + SB;               // a row's 16-byte copies a stage
    static constexpr int WRS   = CH * 4;                 // and words
    static constexpr int W_WORDS     = BM * WRS;
    static constexpr int STAGE_WORDS = W_WORDS + Q_WORDS + D_WORDS;
    static constexpr int WCH         = BM * CH;
    static constexpr int WCPT        = (WCH + THREADS - 1) / THREADS;  // weight copies a thread
};

// A CTA per tile (grid ntx * nty), STAGES * STAGE_WORDS * 4 bytes of dynamic shared memory: tiles
// in groups of p.group column tiles, row tiles slowest in a group (src/model/q40_mm.rs, `tile_of`).
//
// EPI 1, the FFN's gate and up over one input: row tile it holds gate rows 32 it .. 32 it + 31 in
// its first 32 rows and the same up rows in its last 32, so warp row 0 sums the gate's outputs and
// warp row 1 the up's, each output's chain as in EPI 0. The epilogue stages both in shared memory
// and writes the quantization of ggml's swiglu_split(gate, up), silu(gate) * up, as the down
// matmul's input.
template <int BITS, int STAGES, int MINB, int EPI>
__global__ void __launch_bounds__(THREADS, MINB) gemm(const legion_q4k_mm p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using W = wt<BITS>;
    constexpr int SB = W::SB;
    constexpr int HR = BM / 2, WRS = W::WRS, WCPT = W::WCPT, STAGE_WORDS = W::STAGE_WORDS;
    constexpr int QCPT = SB * BN * 2 / THREADS;  // 16-byte quant copies a thread a stage
    constexpr bool WHOLE = SB == 8;              // a stage is a whole block
    extern __shared__ __align__(16) uint32_t smem[];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, q = lane % 4;
    const int wm = warp % 2, wn = warp / 2;

    const int b         = blockIdx.x;
    const int per_group = p.group * p.nty;
    const int grp       = b / per_group;
    const int c0        = grp * p.group;
    const int gsz       = min(p.group, p.ntx - c0);
    const int in        = b - grp * per_group;
    const int it        = in / gsz;
    const int col0      = (c0 + in % gsz) * BN;
    const int nst       = p.k / (32 * SB);

    // This thread's weight copies: copy c = tid + i * THREADS is row c / CH's 16 bytes c % CH,
    // of those both halves read (the header first) or of the half's bytes of nibbles.
    const char * wp[WCPT];
    bool both[WCPT];
#pragma unroll
    for (int i = 0; i < WCPT; i++) {
        const int c = tid + i * THREADS, r = c / W::CH, ch = c % W::CH;
        const char * base = (const char *) (EPI && r >= HR ? p.w2 : p.w);
        const long long row = EPI ? (long long) it * HR + r % HR : (long long) it * BM + r;
        wp[i]   = base + row * p.w_nb1 + ch * 16;
        both[i] = ch < W::BOTH;
    }
    const long long qstep = (long long) p.n_pad * 8;  // words a sub-block
    const int * qg = p.yq + (long long) col0 * 8;
    // Scale copy tid: sub-block tid / 32, 4 scales tid % 32 of its 128.
    const float * dg = p.yd + (long long) (tid / 32) * p.n_pad + col0 + lane * 4;
    const int ds = tid / 32 * D_BL + lane / 8 * 36 + lane % 8 * 4;

    // Stage st's copies into ring slot st % STAGES (an empty group past the last stage).
    auto load = [&](const int st) {
        if (st < nst) {
            uint32_t * sw = smem + (st % STAGES) * STAGE_WORDS;
            uint32_t * sq = sw + W::W_WORDS;
            uint32_t * sd = sq + W::Q_WORDS;
            const long long blk = (long long) (WHOLE ? st : st >> 1) * W::BLOCK;
            const int half = WHOLE ? 0 : (st & 1) * 64;
#pragma unroll
            for (int i = 0; i < WCPT; i++) {
                const int c = tid + i * THREADS;
                if (c < W::WCH) {
                    cp16(sw + c * 4, wp[i] + blk + (both[i] ? 0 : half));
                }
            }
            const long long kb0 = (long long) st * SB;
#pragma unroll
            for (int i = 0; i < QCPT; i++) {
                const int c = tid + i * THREADS, bl = c / (2 * BN), wi = c % (2 * BN);
                cp16(sq + bl * BN * 8 + wi * 4, qg + (kb0 + bl) * qstep + wi * 4);
            }
#pragma unroll
            for (int i = 0; i < SB; i += 4) {
                cp16(sd + i * D_BL + ds, dg + (kb0 + i) * p.n_pad);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
#pragma unroll
            for (int l = 0; l < 4; l++) {
                acc[mt][nt][l] = 0.0f;
            }
        }
    }

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        load(s);
    }
    for (int st = 0; st < nst; st++) {
        cp_wait<STAGES - 2>();
        __syncthreads();  // stage st landed for all; slot (st - 1) % STAGES read by all
        load(st + STAGES - 1);

        const uint32_t * sw = smem + (st % STAGES) * STAGE_WORDS;
        const uint32_t * sq = sw + W::W_WORDS;
        const half2    * sd = (const half2 *) (sq + W::Q_WORDS);
        const uint32_t * sa = sw + (wm * 32 + g) * WRS;

        // The warp's rows wm * 32 + mt * 16 + g (+ 8): the half's scales and mins, (d, -dmin).
        uint32_t sc[SB / 4][MT][2], mn[SB / 4][MT][2];
        half2 dm[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int4 hdr = *reinterpret_cast<const int4 *>(sa + (mt * 16 + h * 8) * WRS);
                const int scales[3] = {hdr.y, hdr.z, hdr.w};
#pragma unroll
                for (int i = 0; i < SB / 4; i++) {
                    const bool hi = WHOLE ? i : st & 1;
                    sc[i][mt][h] = hi ? unpack_scales(scales, 1) : unpack_scales(scales, 0);
                    mn[i][mt][h] = hi ? unpack_scales(scales, 3) : unpack_scales(scales, 2);
                }
                dm[mt][h] = *reinterpret_cast<const half2 *>(&hdr.x) * make_half2(1.0f, -1.0f);
            }
        }
        // Q5_K: bit s of byte i of the block's 32 is the fifth of its value 32 s + i.
        uint32_t hb[MT][4];
        if constexpr (BITS == 5) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint32_t * hw = sa + (mt * 16 + h * 8) * WRS + 4 + q;
                    hb[mt][h]     = hw[0];
                    hb[mt][h + 2] = hw[4];
                }
            }
        }
#pragma unroll
        for (int bl = 0; bl < SB; bl++) {
            // Sub-blocks 2 j and 2 j + 1 are the low and high nibbles of the half's 32 bytes j.
            const int j = bl / 2, shift = 4 * (bl % 2);
            uint32_t a[MT][4];
            float2 dmA[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint32_t * rw = sa + (mt * 16 + h * 8) * WRS + W::BOTH * 4 + 8 * j + q;
                    a[mt][h]     = (rw[0] >> shift) & 0x0F0F0F0Fu;  // values 4 q .. 4 q + 3
                    a[mt][h + 2] = (rw[4] >> shift) & 0x0F0F0F0Fu;  // values 16 + 4 q ..
                    if constexpr (BITS == 5) {  // the shifts stay in range: one arm is constant
                        a[mt][h]     |= (bl < 5 ? hb[mt][h] << (4 - bl) : hb[mt][h] >> (bl - 4)) & 0x10101010u;
                        a[mt][h + 2] |= (bl < 5 ? hb[mt][h + 2] << (4 - bl) : hb[mt][h + 2] >> (bl - 4)) & 0x10101010u;
                    }
                    const unsigned s8 = (sc[bl / 4][mt][h] >> (8 * (bl % 4))) & 0xFF,
                                   m8 = (mn[bl / 4][mt][h] >> (8 * (bl % 4))) & 0xFF;
                    dmA[mt][h] = __half22float2(dm[mt][h] * make_half2((float) s8, (float) m8));
                }
            }
            const uint32_t * bq = sq + bl * BN * 8;
            const half2    * bd = sd + bl * D_BL;
#pragma unroll
            for (int pi = 0; pi < NT / 2; pi++) {
                const int pr = wn * (NT / 2) + pi;  // n8 tile pair among the 8
                const uint4 bv = *reinterpret_cast<const uint4 *>(bq + ((pr * 8 + g) * 4 + q) * 4);
                const int4  dv = *reinterpret_cast<const int4 *>(bd + q * 36 + pr * 4);
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int nt = 2 * pi + e;
                    const int b0 = (int) (e ? bv.z : bv.x), b1 = (int) (e ? bv.w : bv.y);
                    const int h0 = e ? dv.z : dv.x, h1 = e ? dv.w : dv.y;
                    const float2 dsB[2] = {__half22float2(*reinterpret_cast<const half2 *>(&h0)),
                                           __half22float2(*reinterpret_cast<const half2 *>(&h1))};
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        int d[4];
                        mma(d, a[mt], b0, b1);
#pragma unroll
                        for (int l = 0; l < 4; l++) {
                            const float2 da = dmA[mt][l / 2], db = dsB[l % 2];
                            const float cf = __fsub_rn(__int_as_float(d[l]), MAGIC);
                            acc[mt][nt][l] = __fmaf_rn(__fmul_rn(da.x, db.x), cf, acc[mt][nt][l]);
                            acc[mt][nt][l] = __fmaf_rn(da.y, db.y, acc[mt][nt][l]);
                        }
                    }
                }
            }
        }
    }
    cp_wait<0>();

    if constexpr (EPI) {
        // Column c's 32 gate sums at se[c * ES ..], its up sums at se[(BN + c) * ES ..] (ES 36:
        // the stores below and the 16-byte loads after hit distinct banks).
        constexpr int ES = 36;
        static_assert(2 * BN * ES <= STAGES * STAGE_WORDS, "SwiGLU staging");
        float * se = reinterpret_cast<float *>(smem);
        __syncthreads();  // every warp is done with the ring
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
#pragma unroll
                for (int l = 0; l < 4; l++) {
                    const int c = wn * 64 + nt * 8 + 2 * q + (l & 1);
                    se[(wm * BN + c) * ES + mt * 16 + g + (l >> 1) * 8] = acc[mt][nt][l];
                }
            }
        }
        __syncthreads();
        // 8 lanes a column (an aligned group of a warp), lane s of them values 4 s .. 4 s + 3 of
        // its block.
        for (int t = tid; t < BN * 8; t += THREADS) {
            const int c = t / 8, s = t % 8;
            const float4 gv = *reinterpret_cast<const float4 *>(se + c * ES + 4 * s);
            const float4 uv = *reinterpret_cast<const float4 *>(se + (BN + c) * ES + 4 * s);
            float4 v;
            v.x = silu(gv.x) * uv.x;
            v.y = silu(gv.y) * uv.y;
            v.z = silu(gv.z) * uv.z;
            v.w = silu(gv.w) * uv.w;
            quant4(p.oq, p.od, p.n_pad, v, col0 + c, it * HR + 4 * s, col0 + c < p.n);
        }
        return;
    }

    // The tile's sums to dst (columns past n are left out).
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const int i = it * BM + wm * 32 + mt * 16 + g + (l >> 1) * 8;
                const int j = col0 + wn * 64 + nt * 8 + 2 * q + (l & 1);
                if (j < p.n) {
                    p.dst[(long long) j * p.dst_ld + i] = acc[mt][nt][l];
                }
            }
        }
    }
#else
    __trap();
#endif
}

static_assert(2 * wt<4>::STAGE_WORDS * 4 == 47616 && 2 * wt<5>::STAGE_WORDS * 4 == 97280,
              "src/model/q4k_mm.rs, smem_bytes");

}  // namespace

extern "C" {

// src/model/q4k_mm.rs: the quantization (grid (n, k / 256), 64 threads), the norm's (grid n, 256
// threads), the matmul and the FFN pair (grid ntx * nty, 128 threads) of Q4_K weights, then of Q5_K.
extern const void * const legion_q4k_mm_kernels[6] = {
    reinterpret_cast<const void *>(&quant),
    reinterpret_cast<const void *>(&quant_norm),
    reinterpret_cast<const void *>(&gemm<4, 2, 2, 0>),
    reinterpret_cast<const void *>(&gemm<4, 2, 2, 1>),
    reinterpret_cast<const void *>(&gemm<5, 2, 2, 0>),
    reinterpret_cast<const void *>(&gemm<5, 2, 2, 1>),
};

}
