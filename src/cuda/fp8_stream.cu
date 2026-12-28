// The FP8 copy of a big BF16 matrix (`legion serve --head-fp8`'s output head) times 1-16 tokens on
// Ada, bound by the memory (#1375): a CTA of 8 warps an SM goes through tiles of 16 rows, warp p
// takes 256 codes a row of blocks p, p + 8, ..., the next two in flight in registers. Whole
// 256-byte runs read at 730 GB/s on an L40S, where fp8_gemm's 16-byte pieces of 128-row tiles
// read at 470: Qwen4-35B-A3B's head (248,320 x 2,048) at 16 tokens 1,077 -> 761 us.
//
// The products are fp8_gemm's (m16n8k16 BF16, codes exact, activations rounded to BF16), summed
// per warp from 0, then in warp order, then times the row's scale: not fp8_gemm's bits.
//
// Shapes, the shared memory they need (stream_smem there is smem_bytes here) and the GPU's code are
// checked in src/model/fp8.rs, which keeps the GEMMs where this kernel cannot run.

#include "device_cache.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

extern "C" {
struct legion_fp8_stream {
    const uint8_t * w;       // E4M3 [m][k]
    const float *   scale;   // [m], or one with scale_stride 0
    int64_t         scale_stride;
    const float *   x;       // F32 [n][x_ld], k values a row
    float *         dst;     // F32 [n][m]
    int64_t         x_ld;    // even
    int64_t         m;       // a multiple of 16
    int32_t         k;       // a multiple of 256
    int32_t         n;       // 1-16
};

// Enqueues dst = w . x on `stream`; a cudaError_t.
int legion_fp8_stream_launch(const legion_fp8_stream * p, void * stream);
}

namespace {

constexpr int W    = 8;    // warps a CTA
constexpr int R    = 16;   // rows a tile
constexpr int BK   = 256;  // codes of a row a warp takes at once
constexpr int CK   = 64;   // of them staged at once
constexpr int PAD  = CK / 2 + 4;  // words of a staged row
constexpr int XPAD = BK / 2 + 4;  // words of a block's row of activations

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include "sm80/mma_bf16.cuh"
#endif

template <int NTB> __host__ __device__ constexpr int fixed_bytes() {
    return W * R * PAD * 4 + NTB * 8 * W * R * 4;
}

template <int NTB> int smem_bytes(int blocks) {
    return fixed_bytes<NTB>() + blocks * NTB * 8 * XPAD * 4;
}

template <int NTB, int D>
__global__ void __launch_bounds__(W * 32) fp8_stream(const legion_fp8_stream p, const int tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int P = R * BK / 16 / 32;  // 16-byte pieces a lane loads per block
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x, warp = threadIdx.y, n = p.n, nc = p.k / BK, step = gridDim.x;
    uint32_t * const As  = (uint32_t *) smem + warp * R * PAD;
    float * const    buf = (float *) smem + W * R * PAD;
    uint32_t * const X   = (uint32_t *) (smem + fixed_bytes<NTB>());

    // The activations, once a CTA.
    for (int q = warp * 32 + lane; q < NTB * 8 * p.k / 2; q += W * 32) {
        const int            j = q / (p.k / 2), c = q % (p.k / 2);
        const float2         v = j < n ? ((const float2 *) (p.x + j * p.x_ld))[c] : make_float2(0.0f, 0.0f);
        const __nv_bfloat162 b = __float22bfloat162_rn(v);
        X[(c / (BK / 2) * NTB * 8 + j) * XPAD + c % (BK / 2)] = *(const uint32_t *) &b;
    }
    __syncthreads();

    // Lane l's piece i of a block: row i / (P / 4) * 8 + l / 4 .. of the tile, so the lanes' pieces
    // of one i are 64 bytes of 8 rows.
    int   lt = blockIdx.x, lc = warp;
    uint4 wr[D][P];
    auto  load = [&](int d) {
        if (lt < tiles && lc < nc) {
            const uint4 * at = (const uint4 *) (p.w + ((int64_t) lt * R + lane / 4) * p.k + lc * BK) + lane % 4;
#pragma unroll
            for (int i = 0; i < P; ++i) {
                wr[d][i] = __ldg(at + (i % 2) * 8 * (int64_t) (p.k / 16) + i / 2 * 4);
            }
            lc += W;
            if (lc >= nc) {
                lc = warp;
                lt += step;
            }
        }
    };
#pragma unroll
    for (int d = 0; d < D; ++d) {
        load(d);
    }
    for (int t = blockIdx.x; t < tiles; t += step) {
        float C[NTB][4];
#pragma unroll
        for (int b = 0; b < NTB; ++b)
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                C[b][l] = 0.0f;
            }
        for (int c = warp; c < nc; c += W) {
            uint4 cur[P];
#pragma unroll
            for (int i = 0; i < P; ++i) {
                cur[i] = wr[0][i];
            }
#pragma unroll
            for (int e = 0; e + 1 < D; ++e)
#pragma unroll
                for (int i = 0; i < P; ++i) {
                    wr[e][i] = wr[e + 1][i];
                }
            load(D - 1);
            const uint32_t * const Bs = X + c * NTB * 8 * XPAD;
#pragma unroll
            for (int s = 0; s < BK / CK; ++s) {
                __syncwarp();
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint4    u    = cur[s * 2 + i];
                    const uint32_t q[4] = {u.x, u.y, u.z, u.w};
                    uint32_t       v[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const __nv_fp8x2_storage_t h = (__nv_fp8x2_storage_t) (q[j / 2] >> (16 * (j % 2)));
                        const __half2              f = __nv_cvt_fp8x2_to_halfraw2(h, __NV_E4M3);
                        const float2               g = __half22float2(f);
                        v[j] = __float_as_uint(g.x) >> 16 | (__float_as_uint(g.y) & 0xffff0000u);
                    }
                    uint4 * at = (uint4 *) (As + (8 * i + lane / 4) * PAD + 8 * (lane % 4));
                    at[0]      = make_uint4(v[0], v[1], v[2], v[3]);
                    at[1]      = make_uint4(v[4], v[5], v[6], v[7]);
                }
                __syncwarp();
#pragma unroll
                for (int k0 = 0; k0 < CK / 16; ++k0) {
                    uint32_t A[4];
                    ldsm_x4(A, As + (lane % 16) * PAD + (lane / 16) * 4 + 8 * k0);
#pragma unroll
                    for (int b = 0; b < NTB; ++b) {
                        uint32_t B[2];
                        ldsm_x2(B, Bs + (b * 8 + lane % 8) * XPAD + ((lane / 8) * 4) % 8 + 8 * k0 + s * CK / 2);
                        mma_bf16(C[b], A, B);
                    }
                }
            }
        }
        // The warps' sums, added in warp order.
        __syncthreads();
#pragma unroll
        for (int b = 0; b < NTB; ++b)
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                buf[((b * 8 + 2 * (lane % 4) + l % 2) * W + warp) * R + lane / 4 + (l / 2) * 8] = C[b][l];
            }
        __syncthreads();
        for (int q = warp * 32 + lane; q < n * R; q += W * 32) {
            const int j = q / R, i = q % R;
            float     s = 0.0f;
#pragma unroll
            for (int v = 0; v < W; ++v) {
                s += buf[(j * W + v) * R + i];
            }
            const int64_t row           = (int64_t) t * R + i;
            p.dst[(int64_t) j * p.m + row] = s * p.scale[row * p.scale_stride];
        }
        __syncthreads();
    }
#else
    (void) p;
    (void) tiles;
    __trap();
#endif
}

template <int NTB, int D> int launch(const legion_fp8_stream & p, cudaStream_t st) {
    static std::atomic<int8_t> opt[GGML_CUDA_MAX_DEVICES];
    const int bytes = smem_bytes<NTB>(p.k / BK), tiles = (int) (p.m / R), sms = legion_device::sm_count();
    if (sms <= 0 || bytes > 99 * 1024 || !legion_device::smem_opt_in(opt, fp8_stream<NTB, D>, 99 * 1024)) {
        return (int) cudaErrorInvalidValue;
    }
    fp8_stream<NTB, D><<<tiles < sms ? tiles : sms, dim3(32, W), bytes, st>>>(p, tiles);
    return (int) cudaGetLastError();
}

}  // namespace

extern "C" int legion_fp8_stream_launch(const legion_fp8_stream * p, void * stream) {
    if (p->k < BK || p->k % BK != 0 || p->n < 1 || p->n > 16 || p->x_ld % 2 != 0 || p->m < R || p->m % R != 0) {
        return (int) cudaErrorInvalidValue;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    return p->n <= 8 ? launch<1, 2>(*p, st) : launch<2, 2>(*p, st);
}
