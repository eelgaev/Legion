// Dense int8 copies of BF16 projections for small steps (`legion serve --dense-int8`, #1375): the
// weights as int8 codes with one F32 scale per 64 values of a row, F32 activations of 1-16
// tokens. Half of BF16's bytes, and an eighth of the squared rounding error of the FP8 copies'
// (E4M3 codes with one scale per row).
//
// Up to 4 matrices of one input in a launch (a DeltaNet layer's projections). A CTA of 8 warps
// an SM goes through tiles of 16 * NTA rows, the next tile's loads in flight while it ends one, so
// the memory stays busy; warp p
// takes the 64-value blocks p, p + 8, ... of the rows, D of them in flight in registers. A code
// is exact as BF16, so a block's products (m16n8k16, the activations rounded to BF16 as mmf
// rounds them) sum in F32 from 0 over exact weights / scale; the block's sums times its scales go
// to the warp's, the warps' are added in warp order.
//
// scale: a tile of 32 rows' scales together, [m / 32][k / 64][32], so a block's are one 128-byte
// line and a CTA's a run of lines.
//
// Shapes are checked in src/model/dense_i8.rs.

#include "device_cache.cuh"

#include <cuda_bf16.h>
#include <cstdint>

extern "C" {
struct legion_dense_i8_part {
    const int8_t * w;      // [m][k]
    const float *  scale;  // [m / 32][k / 64][32]
    float *        dst;    // F32 [n][m]
    int64_t        m;      // a multiple of 32
};

struct legion_dense_i8 {
    legion_dense_i8_part part[4];  // the matrices, `parts` of them
    const float *        x;        // F32 [n][x_ld], k values a row
    int64_t              x_ld;     // even
    int32_t              k;        // a multiple of 64
    int32_t              n;        // 1-16
    int32_t              parts;    // 1-4
};

// Enqueues dst = w . x on `stream`; a cudaError_t.
int legion_dense_i8_launch(const legion_dense_i8 * p, void * stream);
}

namespace {

constexpr int W   = 8;   // warps a CTA
constexpr int XPAD = 36; // words of a row of activations
constexpr int PAD = 36;  // words of a staged row: 32 and 4 of padding

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include "sm80/mma_bf16.cuh"
#endif

// The staging of W warps, then the warps' sums of a tile.
template <int NTA, int NTB> __host__ __device__ constexpr int fixed_bytes() {
    return W * NTA * 16 * PAD * 4 + NTB * 8 * W * NTA * 16 * 4;
}

// The activations' blocks staged at once: all (KEEP: each is converted once a CTA), or a warp's.
template <int NTA, int NTB> int smem_bytes(int blocks) {
    return fixed_bytes<NTA, NTB>() + blocks * NTB * 8 * XPAD * 4;
}

template <int NTA, int NTB, int D, bool KEEP>
__global__ void __launch_bounds__(W * 32) dense_i8(const legion_dense_i8 p, const int tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int R = NTA * 16, P = R / 8;  // rows a tile; 16-byte pieces a lane loads per block
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x, warp = threadIdx.y, n = p.n, nc = p.k / 64, step = gridDim.x;
    const int64_t wrow = p.k / 16;
    const float2 * const x2 = (const float2 *) p.x;
    const int64_t x_ld2 = p.x_ld / 2;
    uint32_t * const As  = (uint32_t *) smem + warp * R * PAD;
    float * const    buf = (float *) smem + W * R * PAD;
    uint32_t * const B0  = (uint32_t *) (smem + fixed_bytes<NTA, NTB>());

    // Tile t's matrix and its first row there.
    auto find = [&](int t, int64_t & row0) {
        int i  = 0;
        row0 = (int64_t) t * R;
        while (i < p.parts - 1 && row0 >= p.part[i].m) {
            row0 -= p.part[i++].m;
        }
        return i;
    };

    // The loads run ahead of the sums over the end of a tile: (lt, lc) is the next block to load,
    // w0 and s0 its tile's.
    int            lt = blockIdx.x, lc = warp;
    const uint4 *  w0 = nullptr;
    const float *  s0 = nullptr;
    auto aim = [&]() {
        if (lt < tiles) {
            int64_t   row0;
            const int i = find(lt, row0);
            // Piece i of a lane: row 8 i + lane / 4 of the tile, bytes 16 (lane % 4) .. + 15 of a
            // block. A lane's outputs are rows lane / 4 and lane / 4 + 8 of each 16.
            w0 = (const uint4 *) (p.part[i].w + (row0 + lane / 4) * p.k) + lane % 4;
            s0 = p.part[i].scale + row0 / 32 * 32 * nc + row0 % 32 + lane / 4;
        }
    };
    uint4 wr[D][P];
    float sr[D][NTA][2];
    auto load = [&](int d) {
        if (lt < tiles && lc < nc) {
#pragma unroll
            for (int i = 0; i < P; ++i) {
                wr[d][i] = __ldg(w0 + i * 8 * wrow + lc * 4);
            }
#pragma unroll
            for (int i = 0; i < 2 * NTA; ++i) {
                sr[d][i / 2][i % 2] = __ldg(s0 + 32 * lc + 8 * i);
            }
            lc += W;
            if (lc >= nc) {
                lc = warp;
                lt += step;
                aim();
            }
        }
    };
    aim();
#pragma unroll
    for (int d = 0; d < D; ++d) {
        load(d);
    }

    float C[NTA][NTB][4];
    auto zero = [&]() {
#pragma unroll
        for (int a = 0; a < NTA; ++a)
#pragma unroll
            for (int b = 0; b < NTB; ++b)
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    C[a][b][l] = 0.0f;
                }
    };
    zero();
    int  t = blockIdx.x, c = warp;
    // The end of tile t: the warps' sums added in warp order.
    auto finish = [&]() {
        __syncthreads();
#pragma unroll
        for (int b = 0; b < NTB; ++b)
#pragma unroll
            for (int a = 0; a < NTA; ++a)
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int i = a * 16 + lane / 4 + (l / 2) * 8, j = b * 8 + 2 * (lane % 4) + l % 2;
                    if (j < n) {
                        buf[(j * W + warp) * R + i] = C[a][b][l];
                    }
                }
        __syncthreads();
        int64_t   row0;
        const int k = find(t, row0);
        for (int q = warp * 32 + lane; q < n * R; q += W * 32) {
            const int j = q / R, i = q % R;
            float     s = 0.0f;
#pragma unroll
            for (int v = 0; v < W; ++v) {
                s += buf[(j * W + v) * R + i];
            }
            p.part[k].dst[(int64_t) j * p.part[k].m + row0 + i] = s;
        }
        zero();
        t += step;
        c = warp;
    };
    if (warp >= nc) {
        while (t < tiles) {
            finish();
        }
        return;
    }
    while (t < tiles) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            if (t >= tiles) {
                break;
            }
            __syncwarp();
#pragma unroll
            for (int i = 0; i < P; ++i) {
                const uint32_t q[4] = {wr[d][i].x, wr[d][i].y, wr[d][i].z, wr[d][i].w};
                uint32_t       v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t u = q[j / 2] >> (16 * (j % 2));
                    v[j] = __float_as_uint((float) (int8_t) (u & 0xff)) >> 16 |
                           (__float_as_uint((float) (int8_t) ((u >> 8) & 0xff)) & 0xffff0000u);
                }
                uint4 * at = (uint4 *) (As + (8 * i + lane / 4) * PAD + 8 * (lane % 4));
                at[0]      = make_uint4(v[0], v[1], v[2], v[3]);
                at[1]      = make_uint4(v[4], v[5], v[6], v[7]);
            }
            float s[NTA][2];
#pragma unroll
            for (int i = 0; i < 2 * NTA; ++i) {
                s[i / 2][i % 2] = sr[d][i / 2][i % 2];
            }
            load(d);
uint32_t * const Bs = B0 + (KEEP ? c : warp) * NTB * 8 * XPAD;
            if (!KEEP || t < step) {
#pragma unroll
                for (int j = 0; j < NTB * 8; ++j) {
                    const float2 v = j < n ? x2[j * x_ld2 + c * 32 + lane] : make_float2(0.0f, 0.0f);
                    const __nv_bfloat162 b = __float22bfloat162_rn(v);
                    Bs[j * XPAD + lane]    = *(const uint32_t *) &b;
                }
            }
            __syncwarp();
            uint32_t A[NTA][4][4];
            float    T[NTA][NTB][4];
#pragma unroll
            for (int a = 0; a < NTA; ++a) {
#pragma unroll
                for (int k0 = 0; k0 < 4; ++k0) {
                    ldsm_x4(A[a][k0], As + (a * 16 + lane % 16) * PAD + (lane / 16) * 4 + 8 * k0);
                }
#pragma unroll
                for (int b = 0; b < NTB; ++b)
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        T[a][b][l] = 0.0f;
                    }
            }
#pragma unroll
            for (int k0 = 0; k0 < 4; ++k0) {
#pragma unroll
                for (int b = 0; b < NTB; ++b) {
                    uint32_t B[2];
                    ldsm_x2(B, Bs + (b * 8 + lane % 8) * XPAD + ((lane / 8) * 4) % 8 + 8 * k0);
#pragma unroll
                    for (int a = 0; a < NTA; ++a) {
                        mma_bf16(T[a][b], A[a][k0], B);
                    }
                }
            }
#pragma unroll
            for (int a = 0; a < NTA; ++a)
#pragma unroll
                for (int b = 0; b < NTB; ++b)
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        C[a][b][l] += T[a][b][l] * s[a][l / 2];
                    }
            c += W;
            if (c >= nc) {
                finish();
            }
        }
    }
#else
    (void) p;
    (void) tiles;
    __trap();
#endif
}

// SMs of the current device (one CTA fills an SM's registers), 0 on an error.
int sms() {
    static std::atomic<int> count[GGML_CUDA_MAX_DEVICES];
    int dev = 0, v = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    v = count[dev].load(std::memory_order_relaxed);
    if (v == 0 && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
        count[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

constexpr int SMEM_MAX = 99 * 1024;  // sm_89's, the least of the GPUs that take this

template <int NTA, int NTB, int D, bool KEEP = true> int launch(const legion_dense_i8 & p, cudaStream_t st) {
    static std::atomic<int8_t> opt[GGML_CUDA_MAX_DEVICES];
    const int bytes = smem_bytes<NTA, NTB>(KEEP ? p.k / 64 : W);
    if constexpr (KEEP) {
        if (bytes > SMEM_MAX) {
            return launch<NTA, NTB, D, false>(p, st);
        }
    }
    int64_t       rows  = 0;
    for (int i = 0; i < p.parts; ++i) {
        rows += p.part[i].m;
    }
    const int tiles = (int) (rows / (16 * NTA)), n_sm = sms();
    if (n_sm <= 0 || !legion_device::smem_opt_in(opt, dense_i8<NTA, NTB, D, KEEP>, KEEP ? SMEM_MAX : bytes)) {
        return (int) cudaErrorInvalidValue;
    }
    dense_i8<NTA, NTB, D, KEEP><<<tiles < n_sm ? tiles : n_sm, dim3(32, W), bytes, st>>>(p, tiles);
    return (int) cudaGetLastError();
}

}  // namespace

extern "C" int legion_dense_i8_launch(const legion_dense_i8 * p, void * stream) {
    if (p->k < 64 || p->k % 64 != 0 || p->n < 1 || p->n > 16 || p->x_ld % 2 != 0 || p->parts < 1 || p->parts > 4) {
        return (int) cudaErrorInvalidValue;
    }
    for (int i = 0; i < p->parts; ++i) {
        if (p->part[i].m < 32 || p->part[i].m % 32 != 0) {
            return (int) cudaErrorInvalidValue;
        }
    }
    const cudaStream_t st = (cudaStream_t) stream;
    return p->n <= 8 ? launch<1, 1, 4>(*p, st) : launch<1, 2, 4>(*p, st);
}
