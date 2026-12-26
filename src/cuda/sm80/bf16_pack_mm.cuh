// bf16_pack.cu, sm_80 and newer: the matmul of 2 to 8 * NTB tokens over packed BF16 rows, up to
// four weights with one input in a launch. It is dense_mv.cuh's `mmf` (ggml-cuda's `mul_mat_f`,
// mmf.cuh, MIT, in its work split and order) computing on the same staged words, so every output
// has its bits:
// - a CTA of NW warps per tile of 16 rows; warp w takes the 32-pair chunks w, w + NW, ... of the
//   rows, m16n8k16 BF16 products with F32 sums, the warps' sums added in warp order from 0;
// - from 1,024 values a row on, NW * 32 is the one-token kernel's block size and lane l of warp w
//   needs the pairs its thread w * 32 + l reads, so the layout made for that kernel serves this
//   one: a load of sign and mantissa bytes and one of codes give a lane its pairs of G chunks of
//   a row. Rows of 256 and 512 values are packed in their plain order (G = 1). Each packed row
//   is read once for all tokens.
//
// Not a standalone header: bf16_pack.cu includes it inside its anonymous namespace.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include "mma_bf16.cuh"

// The two values of byte pair `i` of the word(s) `v`, one in the low byte of each half.
__device__ __forceinline__ uint32_t pack_pair(const uint16_t v, const int) { return __byte_perm(v, 0u, 0x4140u); }
__device__ __forceinline__ uint32_t pack_pair(const uint32_t v, const int i) {
    return __byte_perm(v, 0u, i == 0 ? 0x4140u : 0x4342u);
}
__device__ __forceinline__ uint32_t pack_pair(const uint2 v, const int i) { return pack_pair(i < 2 ? v.x : v.y, i & 1); }
#endif

// ggml's mul_mat_f takes the fewest warps, up to 8, that need the fewest chunk rounds
// (mmf_warps in dense_mv.cu) for rows of K values.
template <int K> constexpr int pack_warps = K >= 1024 ? 8 : K / 128;

// The pairs a thread reads at once in the packed layout (`place` in bf16_pack.rs).
template <int K> constexpr int pack_pairs = K >= 2048 ? 4 : K == 1024 ? 2 : 1;

// The row stride of the staging area in 4-byte words (ggml's 32 + padding 4).
constexpr int PACK_PAD = 36;

// K: values a row; NTB: tiles of 8 tokens. blockDim = (32, NW).
template <int K, int NTB>
__global__ void __launch_bounds__(256) bf16_pack_mm_kernel(const legion_bf16_pack_mm p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int R = 16;
    constexpr int NW = pack_warps<K>;
    constexpr int G = pack_pairs<K>;          // chunks per load
    constexpr int NG = K / 2 / (NW * 32) / G;  // loads per row and lane
    constexpr int FL = NG < 2 ? NG : 2;       // of them in flight
    using W = pack_words<G>;
    constexpr int STAGE = NW * (R + NTB * 8) * PACK_PAD, SUMS = NTB * 8 * (NW * R + 4);
    __shared__ __align__(16) uint32_t smem[STAGE > SUMS ? STAGE : SUMS];

    const int lane = threadIdx.x, w = threadIdx.y, n = p.n;
    const int tid = w * 32 + lane;
    int64_t row0 = (int64_t) blockIdx.x * R;
    int wi = 0;
    while (wi + 1 < p.nw && row0 >= p.rows[wi]) {
        row0 -= p.rows[wi];
        ++wi;
    }
    const uint8_t * body = p.body[wi] + row0 * (K + K / 2);
    const auto * bsm = (const typename W::sm *) body + tid;
    const auto * bex = (const typename W::ex *) (body + K) + tid;

    typename W::sm sm[FL][R];
    uint32_t ex[FL][R];
    auto load = [&](const int g) {
        if (g < NG) {
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const int64_t o = (int64_t) i * (K + K / 2);
                sm[g % FL][i] = __ldg((const typename W::sm *) ((const uint8_t *) (bsm + g * NW * 32) + o));
                ex[g % FL][i] = __ldg((const typename W::ex *) ((const uint8_t *) (bex + g * NW * 32) + o));
            }
        }
    };
#pragma unroll
    for (int g = 0; g < FL; ++g) {
        load(g);
    }
    uint32_t hdr[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        hdr[i] = __ldg(p.hdr[wi] + row0 + i);
    }
    // The exceptions of the tile's rows (one list) into L2: they are read one by one below. No
    // line past the start of the last row's: the list may end there.
    const uint32_t line = (hdr[0] >> 8) + tid * 64;
    if (line < (hdr[R - 1] >> 8)) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p.exc[wi] + line));
    }
    // The weights (no kernel's output) are on their way before the wait for the kernel ahead,
    // which may write the activations.
    pdl_enter();

    const float2 * y2 = (const float2 *) p.x;
    const int64_t y_ld2 = p.x_ld / 2;
    uint32_t * As = smem + w * (R + NTB * 8) * PACK_PAD;
    __nv_bfloat162 * Bs = (__nv_bfloat162 *) (As + R * PACK_PAD);
    float C[NTB][4];
#pragma unroll
    for (int b = 0; b < NTB; ++b) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            C[b][l] = 0.0f;
        }
    }
#pragma unroll
    for (int g = 0; g < NG; ++g) {
#pragma unroll
        for (int c = 0; c < G; ++c) {
            __syncwarp();
            uint32_t any = 0;
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const uint32_t v = pack_pair(sm[g % FL][i], c);
                const uint32_t e = ex[g % FL][i] >> (8 * c);
                // Sign and mantissa in place, the exponents (row's lowest plus code) at bits 7 and 23.
                As[i * PACK_PAD + lane] = ((v & 0x007f007fu) | ((v & 0x00800080u) << 8)) +
                                          (((e & 0x0fu) << 7) | ((e & 0xf0u) << 19)) + (hdr[i] & 0xffu) * 0x00800080u;
                any |= e & (e >> 1) & (e >> 2) & (e >> 3) & 0x11u;
            }
            if (any != 0) {
                // Code 15: the byte is the value's index in the row's exceptions.
                for (int i = 0; i < R; ++i) {
                    const uint32_t v = pack_pair(sm[g % FL][i], c);
                    const uint32_t e = ex[g % FL][i] >> (8 * c);
                    if ((e & (e >> 1) & (e >> 2) & (e >> 3) & 0x11u) == 0) {
                        continue;
                    }
                    uint32_t word = 0;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t b = (v >> (16 * h)) & 0xffu, q = (e >> (4 * h)) & 15u;
                        const uint32_t x = q == 15u ? (uint32_t) p.exc[wi][(hdr[i] >> 8) + b] :
                                                      ((b & 0x80u) << 8 | (b & 0x7fu)) + (((hdr[i] & 0xffu) + q) << 7);
                        word |= x << (16 * h);
                    }
                    As[i * PACK_PAD + lane] = word;
                }
            }
            const int col = (w + (g * G + c) * NW) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NTB * 8; ++j) {
                const float2 t = j < n ? y2[j * y_ld2 + col] : make_float2(0.0f, 0.0f);
                Bs[j * PACK_PAD + lane] = __float22bfloat162_rn(t);
            }
            if (c == G - 1) {
                load(g + FL);
            }
            __syncwarp();
            uint32_t A[4][4];
#pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 8) {
                ldsm_x4(A[k0 / 8], As + (lane % 16) * PACK_PAD + (lane / 16) * 4 + k0);
            }
#pragma unroll
            for (int b = 0; b < NTB; ++b) {
#pragma unroll
                for (int k0 = 0; k0 < 32; k0 += 8) {
                    uint32_t B[2];
                    ldsm_x2(B, Bs + (b * 8 + lane % 8) * PACK_PAD + ((lane / 8) * 4) % 8 + k0);
                    mma_bf16(C[b], A[k0 / 8], B);
                }
            }
        }
    }
    // The warps' sums, added in warp order as ggml's epilogue adds them.
    float * buf = (float *) smem;
    constexpr int KIW = NW * R + 4;
    __syncthreads();
#pragma unroll
    for (int b = 0; b < NTB; ++b) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int i = w * R + lane / 4 + (l / 2) * 8;
            const int j = b * 8 + 2 * (lane % 4) + (l % 2);
            if (j < n) {
                buf[j * KIW + i] = C[b][l];
            }
        }
    }
    __syncthreads();
    float * dst = p.dst[wi] + row0;
    const int64_t dst_ld = p.rows[wi];
    for (int q = tid; q < n * R; q += NW * 32) {
        const int j = q / R, i = q % R;
        float s = 0.0f;
#pragma unroll
        for (int pw = 0; pw < NW; ++pw) {
            s += buf[j * KIW + pw * R + i];
        }
        dst[j * dst_ld + i] = s;
    }
#else
    __trap();
#endif
}
