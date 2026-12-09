// nvfp4_a4.cu: the dense W4A4 GEMM with its stages filled by the tensor memory accelerator (TMA)
// instead of per-thread cp.async copies (#1133).
//
// Not a standalone header: nvfp4_a4.cu includes it inside its anonymous namespace, after
// nvfp4_a4_gemm (mma_fp4, a4_epilogue). The kernel body is built only with LEGION_FP4_MMA
// (sm_120a / sm_121a), as the other W4A4 kernels.
//
// nvfp4_a4_gemm's dense 16-byte-copy tile (Tile<2, 8, 4, 2, 1, true>: 128 weight rows x 128
// tokens, four NVFP4 blocks per stage) spends a large part of each stage issuing its copies:
// 9 bounds-checked 16-byte cp.async per weight row, 8 per token's codes and one per token's
// scales, then a CTA barrier at every step. Here one thread issues a stage as three or four TMA
// tiles that complete on the stage's "full" mbarrier: the weight rows as stored (KB 36-byte
// blocks, 144 bytes a row; SwiGLU: the gate's 64 rows, then the same 64 rows of the up weight),
// the tokens' codes (128 bytes a token, in the TMA's 128-byte swizzle) and their scale words (16
// bytes a token). Each warp arrives on the stage's counter when its reads of the stage are done,
// and the last warp to arrive refills it, so no warp waits for the others except on data.
//
// The fragments are nvfp4_a4_gemm's: A read a word at a time from the weight blocks as stored
// (the RAW tile; a 144-byte row pitch, as LDW there), B by ldmatrix from the swizzled codes (16-
// byte chunk c of token r at c ^ (r % 8): the eight token rows of each ldmatrix land in distinct
// bank groups, as the padded rows there), the scale words as stored. Rows past m and tokens past
// n are zero-filled by the TMA as cp.async's zero-size copies do. Every output takes the same
// MMAs in the same k order and the same epilogue: the same bits as nvfp4_a4_gemm.

namespace a4t {
// The tensor maps of a launch: the weight rows (SwiGLU: gate and up; w2 = w otherwise), the
// activation codes and their scale words.
struct Maps {
    CUtensorMap w, w2, xq, xs;
};
}  // namespace a4t

// The tile: 8 warps, 4 over the weight rows x 2 over the tokens, each 32 weight rows (MI 2) x
// 8 * NT tokens; 4 NVFP4 blocks (256 of k) per stage, ST stages, one CTA per SM.
template <int NT_, int ST_> struct TmaTile {
    static constexpr int MI = 2, NT = NT_, KB = 4, ST = ST_, WM = 4, WN = 2;
    static constexpr int BM = 16 * MI * WM, BN = 8 * NT * WN;
    static constexpr int LDW = KB * 36;                    // a weight row's blocks as stored
    static constexpr int X_OFF = BM * LDW;                 // the codes: BN rows of KB * 32 bytes
    static constexpr int XS_OFF = X_OFF + BN * KB * 32;    // the scale words: BN rows of KB * 4
    static constexpr uint32_t TX = BM * LDW + BN * KB * 36;  // bytes a stage receives
    static constexpr int STAGE = (XS_OFF + BN * KB * 4 + 1023) / 1024 * 1024;
    static constexpr int SMEM = ST * STAGE + 1024;  // + 1 KiB to align the stages
    static_assert(KB * 32 == 128 && X_OFF % 1024 == 0 && XS_OFF % 128 == 0, "swizzle and TMA alignment");
    static_assert(SMEM + 1024 <= 99 * 1024, "shared memory");
};

// legion_nvfp4_a4's variant bit 10: the outputs go to mapped host memory (the TP send buffer,
// #1133), through a4_epilogue_staged.
constexpr int32_t A4_STAGED = 0x400;

#ifdef LEGION_FP4_MMA
// a4_epilogue's dense F32 outputs without an act or a residual (each sum times sc times the
// token's decode scale) by whole runs of a token's rows (#1133), as fp8_gemm8_tma's
// gemm8_epilogue_staged: the MMA layout's 32-byte pieces go out alone into mapped host memory
// on the GB10, at about half the speed of whole lines. Each warp puts one n8 token tile of its
// 16 * MI rows at a time into its own piece of shared memory (`stage`, 8 x (16 * MI + 4)
// floats of the stages' memory, free once every warp is past the K loop) and writes it 16 bytes
// a lane, whole 128-byte runs. The same values at the same places: the same bits.
template <int MI, int NT>
__device__ __forceinline__ void a4_epilogue_staged(const legion_nvfp4_a4 & p, const float (&acc)[MI][NT][4],
                                                   int64_t m0, int64_t n0, int n_tok, const float * x_dec, float sc,
                                                   int wm, int wn, int lane, float * stage) {
    constexpr int R = 16 * MI, LDS = R + 4, Q = R / 4;  // a warp's rows; padded; float4s a token
    static_assert((8 * Q) % 32 == 0, "whole stores a lane");
    const int g = lane / 4, t = lane % 4;
    const int64_t rbase = m0 + wm * R;
    float * dst = (float *) p.dst;
    // All R rows exist and 16-byte stores are aligned.
    const bool whole = rbase + R <= p.m && p.m % 4 == 0 && ((uintptr_t) dst & 15) == 0;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tk0 = wn * 8 * NT + j * 8;
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = i * 16 + g + (e / 2) * 8, tl = t * 2 + e % 2, tk = tk0 + tl;
                stage[tl * LDS + r] = rbase + r < p.m && tk < n_tok ? acc[i][j][e] * sc * x_dec[tk] : 0.0f;
            }
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 8 * Q / 32; q++) {
            const int idx = q * 32 + lane, tl = idx / Q, c = idx % Q, tk = tk0 + tl;
            if (tk < n_tok) {
                float * o = dst + (n0 + tk) * p.m + rbase + c * 4;
                const float * v = stage + tl * LDS + c * 4;
                if (whole) {
                    *(float4 *) o = *(const float4 *) v;
                } else {
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        if (rbase + c * 4 + u < p.m) {
                            o[u] = v[u];
                        }
                    }
                }
            }
        }
        __syncwarp();
    }
}
#endif

// PROBE (legion nvfp4-a4-bench only; its outputs are not the GEMM's): 1 the loads alone (no
// MMAs, no stores), 2 no refills (the first ST stages' data computed on over and over: the MMAs
// and fragment reads without the memory system), 3 no epilogue stores.
// GEN: the stages' base aligned through an integer (the kernel before #1133 r12), which loses
// the pointer's state space: every A fragment and scale word is a generic load (LD.E) and each
// TMA issue checks its destination's window. Else the base is the shared array plus an offset,
// and those reads are LDS.
// STAGED: a4_epilogue_staged (a plain F32 product: no GLU, residual, act or probe).
template <int NT, int ST, bool GLU, bool RES, int PROBE = 0, bool GEN = false, bool STAGED = false>
__global__ void __launch_bounds__(256, 1) nvfp4_a4_gemm_tma(const legion_nvfp4_a4 p, const __grid_constant__ a4t::Maps maps) {
#ifdef LEGION_FP4_MMA
    using T = TmaTile<NT, ST>;
    using namespace legion_tma;
    constexpr int MI = T::MI, KB = T::KB, BM = T::BM, BN = T::BN, WN = T::WN, LDW = T::LDW;
    constexpr int STAGE = T::STAGE, X_OFF = T::X_OFF, XS_OFF = T::XS_OFF, WARPS = 8;
    constexpr int BM_OUT = GLU ? BM / 2 : BM;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char * smem;
    if (GEN) {
        smem = (unsigned char *) (((uintptr_t) smem_raw + 1023) & ~(uintptr_t) 1023);
    } else {
        // The static arrays below come first, so the dynamic base is not 1024-aligned whatever
        // its declaration says: the empty asm hides the declared alignment, which would fold the
        // offset to 0.
        uint32_t base = saddr(smem_raw);
        asm volatile("" : "+r"(base));
        smem = smem_raw + ((1024 - (base & 1023)) & 1023);
    }
    __shared__ uint64_t full[ST];
    __shared__ uint32_t released[ST];
    __shared__ float x_dec[BN];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int wm = warp / WN, wn = warp % WN;

    // nvfp4_a4_gemm's dense tile order: groups of group_m row tiles, token tiles inside a group.
    const int pid = blockIdx.x, in_group = p.group_m * p.tiles_n;
    const int first_m = pid / in_group * p.group_m;
    const int group = min(p.tiles_m - first_m, p.group_m);
    const int64_t m0 = (int64_t) (first_m + pid % in_group % group) * BM_OUT;
    const int64_t n0 = (int64_t) (pid % in_group / group) * BN;
    const int n_tok = (int) min((int64_t) BN, p.n - n0);
    for (int i = threadIdx.x; i < BN; i += 256) {
        x_dec[i] = i < n_tok ? p.xd[n0 + i] : 0.0f;
    }
    const float sc = p.scale ? *p.scale : 1.0f;
    const float sc2 = p.scale2 ? *p.scale2 : 1.0f;
    const int64_t nblk = p.k / 64, steps = nblk / KB;

    // Step `step` into stage `stage` (one thread).
    auto issue = [&](int64_t step, int stage) {
        unsigned char * s = smem + stage * STAGE;
        uint64_t * bar = full + stage;
        bar_expect_tx(bar, T::TX);
        tma_2d(s, &maps.w, (int) (step * KB * 36), (int) m0, bar);
        if (GLU) {
            tma_2d(s + BM / 2 * LDW, &maps.w2, (int) (step * KB * 36), (int) m0, bar);
        }
        tma_2d(s + X_OFF, &maps.xq, (int) (step * KB * 32), (int) n0, bar);
        tma_2d(s + XS_OFF, &maps.xs, (int) (step * KB * 4), (int) n0, bar);
    };

    // nvfp4_a4_gemm's L2 bulk prefetch of the weight rows (its DENSE16 tile: 8 blocks per run,
    // only from the first two token tiles of each group of row tiles).
    constexpr int PF = 8 / KB;
    const bool pf_on = n0 < 2 * BN;
    auto prefetch = [&](int64_t step) {
        if (!pf_on) {
            return;
        }
        for (int r = threadIdx.x; r < BM; r += 256) {
            if (step >= steps) {
                break;
            }
            // Row r of nvfp4_a4_gemm's tile (SwiGLU: 16-row tiles of the gate and the up weight).
            int64_t row;
            const uint8_t * wt = p.w;
            if (GLU) {
                const int in = r % (16 * MI);
                row = m0 + r / (16 * MI) * (8 * MI) + in % (8 * MI);
                wt = in >= 8 * MI ? p.w2 : p.w;
            } else {
                row = m0 + r;
            }
            if (row < p.m) {
                const uintptr_t a = (uintptr_t) (wt + row * p.w_ld + step * KB * 36);
                const uintptr_t e = (uintptr_t) (wt + row * p.w_ld + min(nblk, (step + PF) * KB) * 36);
                const uintptr_t a16 = a & ~(uintptr_t) 15;
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(a16),
                             "r"((uint32_t) ((e - a16 + 15) & ~(uintptr_t) 15)));
            }
        }
    };
    prefetch(0);
    prefetch(PF);

    if (threadIdx.x == 0) {
        prefetch_map(&maps.w);
        if (GLU) {
            prefetch_map(&maps.w2);
        }
        prefetch_map(&maps.xq);
        prefetch_map(&maps.xs);
#pragma unroll
        for (int s = 0; s < ST; s++) {
            bar_init(full + s, 1);
            released[s] = 0;
        }
        bar_init_fence();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < ST; s++) {
            if (s < steps) {
                issue(s, s);
            }
        }
    }

    float acc[MI][NT][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;

    // The stage row of this warp's row tile i (SwiGLU: tile 0 the gate's rows, tile 1 the same
    // rows of the up weight, BM / 2 rows further); B: tokens of the lane's ldmatrix rows, and
    // which 16 bytes of a block's 32 it reads; scale token g.
    auto a_base = [&](int i) { return GLU ? i * (BM / 2) + wm * 16 : wm * 16 * MI + i * 16; };
    const int b_tok = wn * 8 * NT + lane / 16 * 8 + lane % 8, b_hi = (lane / 8) % 2;
    const int sb_tok = wn * 8 * NT + g;

    struct Frag {
        uint32_t a[MI][4], b[NT][2], sa[MI], sb[NT];
    };
    auto fragments = [&](const unsigned char * st, int blk, Frag & f) {
#pragma unroll
        for (int i = 0; i < MI; i++) {
            const unsigned char * r = st + (a_base(i) + g) * LDW + blk * 36 + 4 + t * 4;
            f.a[i][0] = *(const uint32_t *) r;
            f.a[i][1] = *(const uint32_t *) (r + 8 * LDW);
            f.a[i][2] = *(const uint32_t *) (r + 16);
            f.a[i][3] = *(const uint32_t *) (r + 8 * LDW + 16);
            f.sa[i] = *(const uint32_t *) (st + (a_base(i) + g + (t % 2) * 8) * LDW + blk * 36);
        }
#pragma unroll
        for (int jj = 0; jj < NT / 2; jj++) {
            const int row = b_tok + jj * 16;
            const int chunk = (blk * 2 + b_hi) ^ (row % 8);
            const uint32_t addr = saddr(st + X_OFF + row * 128 + chunk * 16);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(f.b[2 * jj][0]), "=r"(f.b[2 * jj][1]), "=r"(f.b[2 * jj + 1][0]), "=r"(f.b[2 * jj + 1][1])
                         : "r"(addr));
        }
        const uint32_t * bs = (const uint32_t *) (st + XS_OFF);
#pragma unroll
        for (int j = 0; j < NT; j++) {
            f.sb[j] = bs[(sb_tok + j * 8) * KB + blk];
        }
    };

    for (int64_t step = 0; step < steps; step++) {
        const int stage = (int) (step % ST);
        if (step % PF == 0 && step > 0) {
            prefetch(step + PF);
        }
        if (PROBE != 2 || step < ST) {
            bar_wait(full + stage, (uint32_t) (step / ST) & 1);
        }
        const unsigned char * st = smem + stage * STAGE;
        if (PROBE != 1) {
            Frag f[2];
            fragments(st, 0, f[0]);
#pragma unroll
            for (int b = 0; b < KB; b++) {
                if (b + 1 < KB) {
                    fragments(st, b + 1, f[(b + 1) % 2]);
                }
                const Frag & c = f[b % 2];
#pragma unroll
                for (int i = 0; i < MI; i++)
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        mma_fp4(acc[i][j], c.a[i], c.b[j][0], c.b[j][1], c.sa[i], c.sb[j]);
                    }
            }
        }
        if (PROBE != 2 && step + ST < steps) {
            // This warp's reads of the stage are done (their values are in the MMAs above). The
            // acq_rel count orders every warp's reads before the last arrival, which refills
            // the stage with step + ST (after a proxy fence: the TMA writes through the async
            // proxy).
            __syncwarp();
            if (lane == 0) {
                uint32_t prev;
                asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;\n"
                             : "=r"(prev)
                             : "r"(saddr(released + stage))
                             : "memory");
                if (prev % WARPS == WARPS - 1) {
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    issue(step + ST, stage);
                }
            }
            __syncwarp();
        }
    }
    // The probes without stores keep their sums alive by a store no launch asks for.
    if constexpr (STAGED) {
        static_assert(PROBE == 0 && !GLU && !RES, "staged: a plain product");
        // Every warp's reads of the stages are done (and every stage's copy landed: each was
        // waited for), so their memory takes the staged outputs.
        __syncthreads();
        a4_epilogue_staged<MI, NT>(p, acc, m0, n0, n_tok, x_dec, sc, wm, wn, lane,
                                   (float *) smem + warp * 8 * (16 * MI + 4));
    } else if (PROBE == 0 || PROBE == 2 || p.act == 99) {
        a4_epilogue<MI, NT, false, GLU, RES>(p, acc, m0, n0, n_tok, x_dec, nullptr, sc, sc2, wm, wn, g, t);
    }
#else
    __trap();  // launched only where nvfp4_a4_probe answers 1
#endif
}

// The tensor map of `rows` rows of `row_bytes` bytes `ld` apart at `base`, in boxes of
// box_bytes x box_rows (zero-filled past the ends); false where the driver refuses it.
inline bool a4_tma_map(CUtensorMap * map, const void * base, int64_t row_bytes, int64_t rows, int64_t ld,
                       int box_bytes, int box_rows, CUtensorMapSwizzle swz) {
    if (((uintptr_t) base & 15) != 0 || ld % 16 != 0 || row_bytes <= 0 || rows <= 0 || row_bytes > ld) {
        return false;
    }
    const cuuint64_t dims[2]    = { (cuuint64_t) row_bytes, (cuuint64_t) rows };
    const cuuint64_t strides[1] = { (cuuint64_t) ld };
    const cuuint32_t box[2]     = { (cuuint32_t) box_bytes, (cuuint32_t) box_rows };
    const cuuint32_t elem[2]    = { 1, 1 };
    return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void *) base, dims, strides, box, elem,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// nvfp4_a4_gemm_tma for a dense GEMM (SwiGLU, residual or plain) of whole stages (k % 256 == 0);
// -1 when it does not apply or a tensor map cannot be made (nothing launched). PROBE: plain
// GEMMs only.
template <int NT, int ST, int PROBE = 0, bool GEN = false> int dense_tma(const legion_nvfp4_a4 & p0, cudaStream_t st) {
    using T = TmaTile<NT, ST>;
    if (p0.plan || p0.k % 256 != 0 || p0.n <= 0 || p0.m <= 0 || (PROBE != 0 && (p0.w2 || p0.res))) {
        return -1;
    }
    legion_nvfp4_a4 p = p0;
    p.tiles_n = (int32_t) ((p.n + T::BN - 1) / T::BN);
    a4t::Maps maps;
    const int64_t row_bytes = p.k / 64 * 36;
    const int w_rows = p.w2 ? T::BM / 2 : T::BM;
    if (!a4_tma_map(&maps.w, p.w, row_bytes, p.m, p.w_ld, T::LDW, w_rows, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        (p.w2 && !a4_tma_map(&maps.w2, p.w2, row_bytes, p.m, p.w_ld, T::LDW, w_rows, CU_TENSOR_MAP_SWIZZLE_NONE)) ||
        !a4_tma_map(&maps.xq, p.xq, p.xq_ld, p.n, p.xq_ld, T::KB * 32, T::BN, CU_TENSOR_MAP_SWIZZLE_128B) ||
        !a4_tma_map(&maps.xs, p.xs, p.xs_ld, p.n, p.xs_ld, T::KB * 4, T::BN, CU_TENSOR_MAP_SWIZZLE_NONE)) {
        return -1;
    }
    if (!p.w2) {
        maps.w2 = maps.w;
    }
    auto go = [&](auto kernel) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, T::SMEM);
        kernel<<<(unsigned) p.tiles_m * (unsigned) p.tiles_n, 256, T::SMEM, st>>>(p, maps);
    };
    if constexpr (PROBE != 0) {
        go(nvfp4_a4_gemm_tma<NT, ST, false, false, PROBE, GEN>);
    } else if (p.w2) {
        go(nvfp4_a4_gemm_tma<NT, ST, true, false, 0, GEN>);
    } else if (p.res) {
        go(nvfp4_a4_gemm_tma<NT, ST, false, true, 0, GEN>);
    } else if (!GEN && (p.variant & A4_STAGED) && p.act == 0) {
        if constexpr (!GEN) {
            go(nvfp4_a4_gemm_tma<NT, ST, false, false, 0, false, true>);
        }
    } else {
        go(nvfp4_a4_gemm_tma<NT, ST, false, false, 0, GEN>);
    }
    return status();
}

// The grouped (routed experts') W4A4 GEMM as a persistent, warp-specialized kernel fed by bulk
// copies (#1375, `legion serve --nvfp4-a4-expert-stream`). nvfp4_a4_gemm's grouped tiles stream
// the weights with 8-byte cp.async in stages of two blocks (72 bytes a row) and one CTA per tile;
// at a MoE expert's short k (Qwen4-35B-A3B: k 2048 gate/up, 512 down, 8 and 2 stages of four
// blocks) every tile fills and drains its pipeline, and the weight stream ran at ~140 GB/s on the
// GB10 against ~210 in long runs. Here one CTA per SM walks the tiles (the same linear order:
// row tiles fastest), and its producer warp (warp 8) streams the stages of tile after tile
// without a gap: one TMA box per weight operand and stage (128 rows, or the gate's and the up
// weight's 64, of four blocks as stored, 144 bytes a row) from a 2D map over all experts' rows,
// and the tile's tokens gathered by 1D bulk copies (128 code bytes and 16 scale bytes a token
// and stage, to rows of 144 bytes: ldmatrix's eight rows land in distinct bank groups). Each
// tile's weight rows are prefetched into L2 whole at the tile's start (PF), one bulk prefetch
// a row. The producer also resolves the tiles (find_tile) and hands each one's tokens' decode
// scales and output offsets to the 8 MMA warps through a two-slot ring; the MMA warps run
// nvfp4_a4_gemm's fragments and MMAs (MI 2, NT 4: 64 tokens) and its epilogue (a4_epilogue)
// while the producer already loads the next tile. Every output takes the same MMAs in the same
// k order and the same epilogue: the same bits as nvfp4_a4_gemm's grouped tiles.
namespace a4s {
constexpr int MI = 2, KB = 4, WN = 2, BM = 128, WARPS = 8, COPIERS = 4, THREADS = (WARPS + COPIERS) * 32;
constexpr int LDW = KB * 36;       // a weight row's four blocks as stored
constexpr int LDX = KB * 32 + 16;  // a token's codes, padded
constexpr int X_OFF = BM * LDW;    // 18432
// A stage of 16 * NT tokens: the weight rows, the codes, the scale words (KB * 4 bytes a token).
template <int NT> struct Geo {
    static constexpr int BN = 16 * NT, XS_OFF = X_OFF + BN * LDX;
    static constexpr int STAGE = (XS_OFF + BN * KB * 4 + 1023) / 1024 * 1024;
    static_assert(X_OFF % 128 == 0 && (BM / 2 * LDW) % 128 == 0, "TMA alignment");
};
template <int NT, int ST> __host__ __device__ constexpr int smem() {
    return ST * Geo<NT>::STAGE + 1024;
}
struct Maps {
    CUtensorMap w, w2;
};
}  // namespace a4s

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// `bytes` (a multiple of 16) from global `src` to shared `dst` (both 16-byte aligned), completing
// on `bar`.
__device__ __forceinline__ void a4_bulk_g2s(void * dst, const void * src, uint32_t bytes, uint64_t * bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                     legion_tma::saddr(dst)),
                 "l"((uint64_t) src), "r"(bytes), "r"(legion_tma::saddr(bar))
                 : "memory");
}
#endif

template <int NT, int ST, bool GLU, bool PF, int PROBE = 0>
__global__ void __launch_bounds__(a4s::THREADS, 1)
    nvfp4_a4_grouped_stream(const legion_nvfp4_a4 p, const __grid_constant__ a4s::Maps maps) {
#ifdef LEGION_FP4_MMA
    using namespace a4s;
    constexpr bool ACP = true;
    constexpr int BN = Geo<NT>::BN, XS_OFF = Geo<NT>::XS_OFF, STAGE = Geo<NT>::STAGE, XR = BN / 32;
    using namespace legion_tma;
    constexpr int BM_OUT = GLU ? BM / 2 : BM;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    uint32_t base = saddr(smem_raw);
    asm volatile("" : "+r"(base));
    unsigned char * smem = smem_raw + ((1024 - (base & 1023)) & 1023);
    __shared__ uint64_t full[ST], empty[ST], meta_full[2], meta_empty[2];
    __shared__ float x_dec[2][BN];
    __shared__ int64_t d_off[2][BN];
    __shared__ int64_t x_rows[2][BN];  // ACP: the tokens' activation rows (the producer's)
    __shared__ int32_t info[2][3];  // expert (-1: no more tiles), tokens, row tile
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int64_t nblk = p.k / 64, steps = nblk / KB;
    const int64_t total = (int64_t) p.tiles_m * p.tiles_n;

    if (threadIdx.x == 0) {
        prefetch_map(&maps.w);
        if (GLU) {
            prefetch_map(&maps.w2);
        }
#pragma unroll
        for (int s = 0; s < ST; s++) {
            bar_init(full + s, PROBE == 2 ? 1 : 1 + COPIERS * 32);
            bar_init(empty + s, WARPS);
        }
        for (int s = 0; s < 2; s++) {
            bar_init(meta_full + s, 1);
            bar_init(meta_empty + s, WARPS);
        }
        bar_init_fence();
    }
    __syncthreads();

    if (warp == WARPS) {
        // The producer.
        int it = 0;
        int64_t gstep = 0;
        for (int64_t tl = blockIdx.x;; tl += gridDim.x, it++) {
            const int slot = it & 1;
            int e = -1, first = 0, count = 0;
            const bool more = tl < total && find_tile(p.plan, p.n_expert, BN, (int) (tl / p.tiles_m), lane, e, first, count);
            if (it >= 2) {
                bar_wait(meta_empty + slot, (uint32_t) ((it >> 1) - 1) & 1);
            }
            if (!more) {
                if (lane == 0) {
                    info[slot][0] = -1;
                }
                __syncwarp();
                if (lane == 0) {
                    bar_arrive(meta_full + slot);
                }
                break;
            }
            const int64_t m0 = (int64_t) (tl % p.tiles_m) * BM_OUT;
            int64_t xr[XR];
#pragma unroll
            for (int h = 0; h < XR; h++) {
                const int i = lane + 32 * h;
                xr[h] = 0;
                if (i < count) {
                    const int q = p.plan[p.n_expert + 1 + first + i];  // token * n_used + slot
                    const int tk = q / p.n_used, sl = q % p.n_used;
                    xr[h] = (int64_t) tk * p.n_x + (p.n_x == 1 ? 0 : sl);
                    x_rows[slot][i] = xr[h];
                    x_dec[slot][i] = p.pw ? p.xd[xr[h]] * p.pw[q] : p.xd[xr[h]];
                    d_off[slot][i] = (int64_t) q * p.m;
                } else {
                    x_dec[slot][i] = 0.0f;
                    d_off[slot][i] = 0;
                }
            }
            if (lane == 0) {
                info[slot][0] = e;
                info[slot][1] = count;
                info[slot][2] = (int) (tl % p.tiles_m);
            }
            __syncwarp();
            if (lane == 0) {
                bar_arrive(meta_full + slot);
            }
            const int64_t row0 = (int64_t) e * p.m + m0;  // in the maps' rows of all experts
            if (PF) {
                // The tile's weight rows, whole, into L2.
                const int64_t row_bytes = nblk * 36;
                for (int r = lane; r < BM; r += 32) {
                    const uint8_t * wt = GLU && r >= BM / 2 ? p.w2 : p.w;
                    const int64_t row = GLU ? m0 + r % (BM / 2) : m0 + r;
                    if (row < p.m) {
                        const uint8_t * a = wt + (int64_t) e * p.w_e + row * p.w_ld;
                        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(a), "r"((uint32_t) row_bytes));
                    }
                }
            }
            const uint32_t tx = (uint32_t) (BM * LDW + (ACP ? 0 : count * (KB * 32 + KB * 4)));
            for (int64_t step = 0; step < steps; step++, gstep++) {
                const int stage = (int) (gstep % ST);
                if (gstep >= ST) {
                    bar_wait(empty + stage, (uint32_t) (gstep / ST - 1) & 1);
                }
                unsigned char * s = smem + stage * STAGE;
                uint64_t * bar = full + stage;
                if (lane == 0) {
                    // The MMA warps' reads of the stage (generic proxy) before the copies' writes.
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    bar_expect_tx(bar, tx);
                    tma_2d(s, &maps.w, (int) (step * LDW), (int) row0, bar);
                    if (GLU) {
                        tma_2d(s + BM / 2 * LDW, &maps.w2, (int) (step * LDW), (int) row0, bar);
                    }
                }
                __syncwarp();
                if (ACP) {
                    // 16-byte cp.async (8 of codes, 1 of scales a token), each lane's completing
                    // on the stage's barrier (its 32 arrivals besides the expect_tx one).
                    if (PROBE != 2)
    {                    for (int c = lane; c < count * 9; c += COPIERS * 32) {
                        const int i = c / 9, ch = c % 9;
                        const int64_t xrow = x_rows[slot][i];
                        if (ch < 8) {
                            cp_async16(s + X_OFF + i * LDX + ch * 16, p.xq + xrow * p.xq_ld + step * (KB * 32) + ch * 16, true);
                        } else {
                            cp_async16(s + XS_OFF + i * (KB * 4), p.xs + xrow * p.xs_ld + step * (KB * 4), true);
                        }
                    }
    }
                    if (PROBE != 2)
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(saddr(bar)) : "memory");
                }
            }
        }
        return;
    }
    if (warp > WARPS) {
        // ACP: the other copy warps, their shares of each stage's activation copies.
        if (PROBE != 2) {
            int64_t gstep = 0;
            const int c0 = (warp - WARPS) * 32 + lane;
            for (int it = 0;; it++) {
                const int slot = it & 1;
                bar_wait(meta_full + slot, (uint32_t) (it >> 1) & 1);
                if (info[slot][0] < 0) {
                    break;
                }
                const int count = info[slot][1];
                for (int64_t step = 0; step < steps; step++, gstep++) {
                    const int stage = (int) (gstep % ST);
                    if (gstep >= ST) {
                        bar_wait(empty + stage, (uint32_t) (gstep / ST - 1) & 1);
                    }
                    unsigned char * s = smem + stage * STAGE;
                    for (int c = c0; c < count * 9; c += COPIERS * 32) {
                        const int i = c / 9, ch = c % 9;
                        const int64_t xrow = x_rows[slot][i];
                        if (ch < 8) {
                            cp_async16(s + X_OFF + i * LDX + ch * 16, p.xq + xrow * p.xq_ld + step * (KB * 32) + ch * 16, true);
                        } else {
                            cp_async16(s + XS_OFF + i * (KB * 4), p.xs + xrow * p.xs_ld + step * (KB * 4), true);
                        }
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(saddr(full + stage)) : "memory");
                }
            }
        }
        return;
    }

    // The MMA warps: 4 over the weight rows x 2 over the tokens, as nvfp4_a4_gemm_tma's.
    const int g = lane / 4, t = lane % 4, wm = warp / WN, wn = warp % WN;
    auto a_base = [&](int i) { return GLU ? i * (BM / 2) + wm * 16 : wm * 16 * MI + i * 16; };
    const int b_tok = wn * 8 * NT + lane / 16 * 8 + lane % 8, b_col = (lane / 8) % 2 * 16;
    const int sb_tok = wn * 8 * NT + g;
    struct Frag {
        uint32_t a[MI][4], b[NT][2], sa[MI], sb[NT];
    };
    int n_tok = 0;
    auto live = [&](int j) { return wn * 8 * NT + j * 8 < n_tok; };
    auto fragments = [&](const unsigned char * st, int blk, Frag & f) {
#pragma unroll
        for (int i = 0; i < MI; i++) {
            const unsigned char * r = st + (a_base(i) + g) * LDW + blk * 36 + 4 + t * 4;
            f.a[i][0] = *(const uint32_t *) r;
            f.a[i][1] = *(const uint32_t *) (r + 8 * LDW);
            f.a[i][2] = *(const uint32_t *) (r + 16);
            f.a[i][3] = *(const uint32_t *) (r + 8 * LDW + 16);
            f.sa[i] = *(const uint32_t *) (st + (a_base(i) + g + (t % 2) * 8) * LDW + blk * 36);
        }
#pragma unroll
        for (int jj = 0; jj < NT / 2; jj++) {
            if (!live(2 * jj)) {
                break;
            }
            const uint32_t addr = saddr(st + X_OFF + (b_tok + jj * 16) * LDX + blk * 32 + b_col);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(f.b[2 * jj][0]), "=r"(f.b[2 * jj][1]), "=r"(f.b[2 * jj + 1][0]), "=r"(f.b[2 * jj + 1][1])
                         : "r"(addr));
        }
        const uint32_t * bs = (const uint32_t *) (st + XS_OFF);
#pragma unroll
        for (int j = 0; j < NT; j++) {
            if (live(j)) {
                f.sb[j] = bs[(sb_tok + j * 8) * KB + blk];
            }
        }
    };

    int64_t gstep = 0;
    for (int it = 0;; it++) {
        const int slot = it & 1;
        bar_wait(meta_full + slot, (uint32_t) (it >> 1) & 1);
        const int e = info[slot][0];
        if (e < 0) {
            break;
        }
        n_tok = info[slot][1];
        const int64_t m0 = (int64_t) info[slot][2] * BM_OUT;
        const float sc = p.scale ? p.scale[e] : 1.0f;
        const float sc2 = GLU && p.scale2 ? p.scale2[e] : 1.0f;
        float acc[MI][NT][4];
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int v = 0; v < 4; v++) acc[i][j][v] = 0.0f;
        for (int64_t step = 0; step < steps; step++, gstep++) {
            const int stage = (int) (gstep % ST);
            bar_wait(full + stage, (uint32_t) (gstep / ST) & 1);
            const unsigned char * st = smem + stage * STAGE;
            if (PROBE == 0 && live(0)) {
                Frag f[2];
                fragments(st, 0, f[0]);
#pragma unroll
                for (int b = 0; b < KB; b++) {
                    if (b + 1 < KB) {
                        fragments(st, b + 1, f[(b + 1) % 2]);
                    }
                    const Frag & c = f[b % 2];
#pragma unroll
                    for (int i = 0; i < MI; i++)
#pragma unroll
                        for (int j = 0; j < NT; j++) {
                            if (live(j)) {
                                mma_fp4(acc[i][j], c.a[i], c.b[j][0], c.b[j][1], c.sa[i], c.sb[j]);
                            }
                        }
                }
            }
            __syncwarp();
            if (lane == 0) {
                bar_arrive(empty + stage);
            }
        }
        a4_epilogue<MI, NT, true, GLU, false>(p, acc, m0, 0, n_tok, x_dec[slot], d_off[slot], sc, sc2, wm, wn, g, t);
        __syncwarp();
        if (lane == 0) {
            bar_arrive(meta_empty + slot);
        }
    }
    // The plan's skipped pairs (ids of -1; nvfp4_a4_gemm's CTAs past the last tile): zeros, the
    // pairs split over the CTAs, unless nothing reads them (#1176).
    const int routed = p.plan[p.n_expert];
    const int skipped = (int) p.n - routed;
    if (skipped > 0 && !p.unread_skips) {
        for (int j = blockIdx.x; j < skipped; j += gridDim.x) {
            const int64_t off = (int64_t) p.plan[p.n_expert + 1 + routed + j] * p.m;
            for (int64_t r = threadIdx.x; r < p.m; r += WARPS * 32) {
                if (p.act == 0) {
                    ((float *) p.dst)[off + r] = 0.0f;
                } else {
                    ((__nv_bfloat16 *) p.dst)[off + r] = __float2bfloat16_rn(0.0f);
                }
            }
        }
    }
#else
    __trap();  // launched only where nvfp4_a4_probe answers 1
#endif
}

// nvfp4_a4_grouped_stream for a grouped GEMM (SwiGLU or plain) of whole stages (k % 256 == 0),
// 16-byte aligned weight rows and experts stored back to back (w_e == m * w_ld); -1 when it does
// not apply or a tensor map cannot be made (nothing launched). One CTA per SM (or per tile when
// there are fewer).
template <int NT, int ST, bool PF, int PROBE = 0> int grouped_stream(const legion_nvfp4_a4 & p0, cudaStream_t st) {
    legion_nvfp4_a4 p = p0;
    const uint64_t bases = (uint64_t) (uintptr_t) p.w | (uint64_t) (uintptr_t) p.w2 | (uint64_t) p.w_ld;
    if (!p.plan || p.k % 256 != 0 || bases % 16 != 0 || p.w_e != p.m * p.w_ld || p.m <= 0 || p.n_expert <= 0) {
        return -1;
    }
    const bool glu = p.w2 != nullptr;
    const int rows = glu ? a4s::BM / 2 : a4s::BM;
    a4s::Maps maps;
    const int64_t row_bytes = p.k / 64 * 36;
    const int64_t all = p.m * p.n_expert;
    if (!a4_tma_map(&maps.w, p.w, row_bytes, all, p.w_ld, a4s::LDW, rows, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        (glu && !a4_tma_map(&maps.w2, p.w2, row_bytes, all, p.w_ld, a4s::LDW, rows, CU_TENSOR_MAP_SWIZZLE_NONE))) {
        return -1;
    }
    if (!glu) {
        maps.w2 = maps.w;
    }
    static int sms = 0;
    if (sms <= 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            cudaGetLastError();
            sms = 0;
            return -1;
        }
    }
    // Token tiles of 16 * NT pairs: the full ones, at most one partial one per expert, and a spare.
    constexpr int BN = a4s::Geo<NT>::BN;
    p.tiles_n = (int32_t) (p.n / BN + (p.n < p.n_expert ? p.n : p.n_expert) + 1);
    const int64_t tiles = (int64_t) p.tiles_m * p.tiles_n;
    const unsigned grid = (unsigned) (tiles < sms ? (tiles > 0 ? tiles : 1) : sms);
    constexpr int SMEM = a4s::smem<NT, ST>();
    static_assert(SMEM + 2048 <= 99 * 1024, "shared memory");
    auto go = [&](auto kernel) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        kernel<<<grid, a4s::THREADS, SMEM, st>>>(p, maps);
    };
    if (glu) {
        go(nvfp4_a4_grouped_stream<NT, ST, true, PF, PROBE>);
    } else {
        go(nvfp4_a4_grouped_stream<NT, ST, false, PF, PROBE>);
    }
    return status();
}

// dense_tma<NT, ST, probe, GEN> (legion nvfp4-a4-bench; probe 0 the GEMM).
template <int NT, int ST, bool GEN> int dense_tma_probe(const legion_nvfp4_a4 & p, cudaStream_t st, int probe) {
    switch (probe) {
        case 0: return dense_tma<NT, ST, 0, GEN>(p, st);
        case 1: return dense_tma<NT, ST, 1, GEN>(p, st);
        case 2: return dense_tma<NT, ST, 2, GEN>(p, st);
        case 3: return dense_tma<NT, ST, 3, GEN>(p, st);
        default: return -1;
    }
}
