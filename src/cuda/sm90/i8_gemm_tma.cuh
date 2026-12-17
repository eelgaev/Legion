// sm_90 and newer: the W8A8 prompt GEMM fed by TMA (#1392), a port of Basalt's i8 gemm_kernel
// (github.com/jesdga95/basalt, MIT, Jesús Gulfo: src/prefill/i8_gemm.cu, itself adapted from
// NInfer's row-scaled A8 TMA schedule, Apache-2.0). One producer warp streams 128-byte-swizzled
// TMA boxes of the activations (BT tokens) and the weights (BR rows) through an mbarrier ring of
// ST stages of 128 bytes of K; the consumer warps (WT x WR) ping-pong their ldmatrix fragments
// over the k32 steps of a stage and keep the whole K in int32 registers. The tokens are the
// mma's M side and the weight rows its N side, so a lane's two neighbouring sums are two
// neighbouring outputs of one token: a quad swaps its pairs and every lane stores 16 bytes.
//
// With a grid smaller than the tiles, persistent CTAs loop over the tiles, so the producer
// loads the next tile's first stages while the consumers store this one. On a GB10 the 128 x 128
// tile with three stages and a CTA a tile measured fastest at every Qwen4-35B-A3B projection
// (src/model/i8_mm.rs tma_route); the others stay for `legion i8-mm-bench`.
//
// Bits: every output is the exact int32 sum over the whole K, then (float) sum * xs[t] *
// wscale[j] (two roundings, in that order), as i8_gemm and the CPU reference.
//
// Not a standalone header: included inside i8_mm.cu's anonymous namespace after its kernels
// (legion_i8_tma is declared there). The bodies exist only where __CUDA_ARCH__ >= 900.

namespace tma8 {

constexpr int BK = 128;  // K bytes a stage (one 128-byte swizzle row)

// The tile shape: BT tokens x BR rows a CTA, WT x WR consumer warps, ST stages.
template <int BT_, int BR_, int WT_, int WR_, int ST_> struct Cfg {
    static constexpr int BT = BT_, BR = BR_, WT = WT_, WR = WR_, ST = ST_;
    static constexpr int NT = WT * WR * 32 + 32;  // + the producer warp
    static constexpr int WTOK = BT / WT, WROW = BR / WR;
    static constexpr int MT = WTOK / 16, MR = WROW / 8;
    static constexpr int ACT = ST * BT * BK, WGT = ST * BR * BK;
    // The stages (1 KiB aligned: 1 KiB of slack), then the full and empty barriers.
    static constexpr int SMEM = 1024 + ACT + WGT + 2 * ST * 8;
    static_assert(WTOK % 16 == 0 && WROW % 16 == 0 && MR % 2 == 0, "warp tile");
    static_assert(SMEM <= 99 * 1024, "one CTA in 99 KiB");
};
using Big = Cfg<128, 256, 2, 4, 2>;  // Basalt's (NInfer's) 128 x 256 x 128, warps 2 x 4
using Mid = Cfg<128, 128, 4, 2, 2>;   // 128 x 128 x 128, warps 4 x 2
using Mid3 = Cfg<128, 128, 4, 2, 3>;  // the same with three stages

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ unsigned su(const void * p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void ldsm4(unsigned & r0, unsigned & r1, unsigned & r2, unsigned & r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

__device__ __forceinline__ void mma(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mb_init(unsigned long long * b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
}

__device__ __forceinline__ void mb_wait(unsigned long long * b, unsigned phase) {
    asm volatile(
        "{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra "
        "e_%=;\nbra w_%=;\ne_%=:\n}\n" ::"r"(su(b)),
        "r"(phase), "r"(0x989680u)
        : "memory");
}

__device__ __forceinline__ void mb_arrive(unsigned long long * b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory");
}

__device__ __forceinline__ void mb_expect(unsigned long long * b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void tma2d(void * dst, const void * map, int k, int row, unsigned long long * bar) {
    asm volatile(
        // The `.shared::cluster` destination (PTX ISA 8.0, as `tma.cuh`'s `tma_2d`): still this
        // CTA's shared memory; `.shared::cta` would need PTX ISA 8.6.
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
        "[%4];" ::"r"(su(dst)),
        "l"(map), "r"(k), "r"(row), "r"(su(bar))
        : "memory");
}

// Byte `byte` of row `row` of a [rows][128] box in the TMA's 128-byte swizzle.
__device__ __forceinline__ int sw(int row, int byte) {
    return row * BK + (byte ^ ((row & 7) << 4));
}
#endif

// Tile `tile`'s row and token tiles. group 0: every token tile of a row tile, then the next
// row tile (the resident CTAs share a row tile's weights from L2 while the step's activations
// stay in L2; Basalt's raster for L2s under 64 MB). Else, where the activations don't fit L2,
// i8_gemm's grouped_tile: groups of `group` row tiles, row tiles fastest, that share their
// token tiles.
__device__ __forceinline__ void tile_of(const legion_i8_tma & p, int tile, int & row0, int & tok0, int bt, int br) {
    if (p.group == 0) {
        row0 = tile / p.tok_tiles * br;
        tok0 = tile % p.tok_tiles * bt;
        return;
    }
    const int in_group = p.group * p.tok_tiles;
    const int first = tile / in_group * p.group;
    const int size = min(p.row_tiles - first, p.group);
    const int in = tile % in_group;
    row0 = (first + in % size) * br;
    tok0 = in / size * bt;
}

template <class C>
__global__ void __launch_bounds__(C::NT, 1) i8_gemm_tma(const __grid_constant__ legion_i8_tma p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char * base = smem_raw + ((1024 - (su(smem_raw) & 1023)) & 1023);
    unsigned char * act = base;
    unsigned char * wt = base + C::ACT;
    unsigned long long * full = reinterpret_cast<unsigned long long *>(base + C::ACT + C::WGT);
    unsigned long long * empty = full + C::ST;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < C::ST; ++s) {
            mb_init(full + s, 1);
            mb_init(empty + s, C::WT * C::WR);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        // The producer: every stage of every tile of this CTA, the ring's slot and phase running
        // on across tiles.
        if (threadIdx.x == 0) {
            int n = 0;
            for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {
                int row0, tok0;
                tile_of(p, tile, row0, tok0, C::BT, C::BR);
                for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
                    const int st = n % C::ST;
                    mb_wait(empty + st, 1u ^ ((n / C::ST) & 1u));
                    mb_expect(full + st, (C::BT + C::BR) * BK);
                    tma2d(act + st * C::BT * BK, &p.x, kt * BK, tok0, full + st);
                    tma2d(wt + st * C::BR * BK, &p.w, kt * BK, row0, full + st);
                }
            }
        }
        return;
    }
    const int tid = threadIdx.x - 32, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / C::WR, wrw = warp % C::WR;
    // A (tokens): matrices rows 0-7 / 8-15 of the m16 tile, bytes 0-15 / 16-31 of the k32 step.
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    // B (weight rows): two n8 tiles a ldmatrix.x4 (rows 0-7 then 8-15 of the pair, bytes 0-15
    // then 16-31 of the k32 step).
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, q = lane & 3, c2 = 2 * q;
    int n = 0;
    for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {
        int row0, tok0;
        tile_of(p, tile, row0, tok0, C::BT, C::BR);
        int acc[C::MT][C::MR][4];
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
            for (int mr = 0; mr < C::MR; ++mr) acc[mt][mr][0] = acc[mt][mr][1] = acc[mt][mr][2] = acc[mt][mr][3] = 0;
        for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
            const int st = n % C::ST;
            mb_wait(full + st, (n / C::ST) & 1u);
            const unsigned char * as = act + st * C::BT * BK;
            const unsigned char * ws = wt + st * C::BR * BK;
            unsigned af[2][C::MT][4], bf[2][C::MR][2];
            auto load = [&](int ks, unsigned (&a)[C::MT][4], unsigned (&b)[C::MR][2]) {
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt) {
                    ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                          su(as + sw(wtk * C::WTOK + mt * 16 + a_row, ks * 32 + a_col)));
                }
#pragma unroll
                for (int mr = 0; mr < C::MR; mr += 2) {
                    ldsm4(b[mr][0], b[mr][1], b[mr + 1][0], b[mr + 1][1],
                          su(ws + sw(wrw * C::WROW + mr * 8 + b_row, ks * 32 + b_col)));
                }
            };
            load(0, af[0], bf[0]);
#pragma unroll
            for (int ks = 0; ks < BK / 32; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < BK / 32) {
                    load(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
                }
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr) mma(acc[mt][mr], af[slot][mt], bf[slot][mr][0], bf[slot][mr][1]);
            }
            // The stage's reads (generic proxy) before the producer's refill (async proxy), and
            // every lane's reads before the warp's release.
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) {
                mb_arrive(empty + st);
            }
        }
        // The epilogue: a token's outputs in 16-byte runs. Lane q of a quad holds rows 2q, 2q + 1
        // of each 8-row tile mr; quads swap pairs so a lane stores 4 neighbouring rows.
        const int rw = row0 + wrw * C::WROW;
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tok0 + wtk * C::WTOK + mt * 16 + g + h * 8;
                const float sa = tk < p.n ? p.xs[tk] : 0.0f;
#pragma unroll
                for (int j = 0; j < C::MR; j += 2) {
                    const float2 s0 = *reinterpret_cast<const float2 *>(p.wscale + rw + j * 8 + c2);
                    const float2 s1 = *reinterpret_cast<const float2 *>(p.wscale + rw + (j + 1) * 8 + c2);
                    const float2 v0 = make_float2((float) acc[mt][j][2 * h] * sa * s0.x,
                                                  (float) acc[mt][j][2 * h + 1] * sa * s0.y);
                    const float2 v1 = make_float2((float) acc[mt][j + 1][2 * h] * sa * s1.x,
                                                  (float) acc[mt][j + 1][2 * h + 1] * sa * s1.y);
                    const bool odd = (q & 1) != 0;
                    const float2 send = odd ? v0 : v1;
                    const float2 got = make_float2(__shfl_xor_sync(0xffffffffu, send.x, 1),
                                                   __shfl_xor_sync(0xffffffffu, send.y, 1));
                    const float4 o = odd ? make_float4(got.x, got.y, v1.x, v1.y) : make_float4(v0.x, v0.y, got.x, got.y);
                    const int r = rw + (j + (odd ? 1 : 0)) * 8 + 4 * (q >> 1);
                    if (tk < p.n) {
                        *reinterpret_cast<float4 *>(p.dst + (int64_t) tk * p.m + r) = o;
                    }
                }
            }
    }
#else
    __trap();
#endif
}

}  // namespace tma8
