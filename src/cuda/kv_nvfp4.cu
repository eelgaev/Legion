// The write of an nvfp4 KV cache (#1516): a step's F32 K or V rows as ggml's NVFP4 blocks (64
// values in 36 bytes: the UE4M3 scales of four groups of 16, then each group's E2M1 codes, value j
// in the low and j + 8 in the high nibble of its byte j). The CPU reference is
// src/model/core/nvfp4_kv.rs: the same operations in the same order, so the same bytes.
//
// A group's scale: of the UE4M3 codes around that of its largest magnitude / 6 (NVFP4's usual
// rule) the one whose rounded values have the least squared error, ties to the first. Codes above
// it let the largest value round to 4 or 3 instead of 6, codes below it clip it.

#include <cuda_runtime.h>

#include <cstdint>

extern "C" {
// Rows of `row` values (a multiple of 64; x_nb1 bytes apart) to cells `cells` (negative: skipped)
// of the cache at `cache` (nb1 bytes a cell).
int legion_kv_nvfp4_write(const float * x, int64_t x_nb1, const int32_t * cells, int32_t n, int32_t row,
                          uint8_t * cache, int64_t nb1, void * stream);
}

namespace {
constexpr int UP = 8, TRIES = 12;  // the codes tried: UP above max / 6's, then down

// The UE4M3 code nearest to x >= 0 (ties to even, at most 126: 448), and a code's value.
__device__ __forceinline__ int ue4m3(float x) {
    x = fminf(x, 448.0f);
    if (x < 0x1p-6f) {
        return (int) rintf(__fmul_rn(x, 512.0f));
    }
    uint32_t u = __float_as_uint(x);
    u += 0x7ffffu + ((u >> 20) & 1u);
    return (int) (u >> 20) - 960;
}
__device__ __forceinline__ float ue4m3_value(int c) {
    return c < 8 ? (float) c * 0x1p-9f : __uint_as_float((uint32_t) (c + 960) << 20);
}

// |x| / s as the nearest E2M1 magnitude code (0 .. 7: 0, 0.5, 1, 1.5, 2, 3, 4, 6; ties to even).
__device__ __forceinline__ int e2m1(float q) {
    q = fminf(q, 6.0f);
    return q < 2.0f ? (int) rintf(__fmul_rn(q, 2.0f)) : q < 4.0f ? (int) rintf(q) + 2 : (int) rintf(__fmul_rn(q, 0.5f)) + 4;
}
__device__ __forceinline__ float e2m1_value(int c) {
    return c < 4 ? 0.5f * (float) c : c < 6 ? (float) (c - 2) : (float) (2 * (c - 4));
}

// 128 threads: 8 groups of a row; grid (row / 128 rounded up, n).
__global__ void __launch_bounds__(128) write_kernel(const float * x, int64_t x_nb1, const int32_t * cells, int row,
                                                    uint8_t * cache, int64_t nb1) {
    const int cell = cells[blockIdx.y], i = blockIdx.x * 128 + threadIdx.x;
    if (cell < 0 || i / 32 * 32 >= row) {
        return;
    }
    const int j = i % 16, g = i / 16;
    const float v = ((const float *) ((const char *) x + blockIdx.y * x_nb1))[i], a = fabsf(v);
    float m = a;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        const float y = __shfl_xor_sync(0xffffffffu, m, o);
        m = fmaxf(m, y);
    }
    const int c0 = ue4m3(__fmul_rn(m, 1.0f / 6.0f));
    int best = 0, code = 0;
    float least = INFINITY;
#pragma unroll 1
    for (int k = 0; k < TRIES; ++k) {
        const int c = c0 + UP - k;
        const float s = ue4m3_value(min(max(c, 1), 126));
        const int q = e2m1(__fdiv_rn(a, s));
        const float d = __fsub_rn(a, __fmul_rn(e2m1_value(q), s));
        float e = __fmul_rn(d, d);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const float y = __shfl_xor_sync(0xffffffffu, e, o);
            e = __fadd_rn(e, y);
        }
        if (c >= 1 && c <= 126 && e < least) {
            least = e;
            best = c;
            code = q;
        }
    }
    code |= signbit(v) ? 8 : 0;
    const int hi = __shfl_xor_sync(0xffffffffu, code, 8);
    uint8_t * blk = cache + (int64_t) cell * nb1 + (int64_t) (g / 4) * 36;
    if (j < 8) {
        blk[4 + 8 * (g % 4) + j] = (uint8_t) (code | (hi << 4));
    }
    if (j == 0) {
        blk[g % 4] = (uint8_t) best;
    }
}
}  // namespace

int legion_kv_nvfp4_write(const float * x, int64_t x_nb1, const int32_t * cells, int32_t n, int32_t row,
                          uint8_t * cache, int64_t nb1, void * stream) {
    if (row % 64 != 0) {
        return 1;
    }
    // The grid's y dimension ends at 65,535.
    for (int at = 0; at < n; at += 32768) {
        const int m = min(n - at, 32768);
        write_kernel<<<dim3((row + 127) / 128, m), 128, 0, (cudaStream_t) stream>>>(
            (const float *) ((const char *) x + at * x_nb1), x_nb1, cells + at, row, cache, nb1);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
