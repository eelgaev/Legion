// 32 warp sums at once, shared by hc_fp8.cu (where #1418 introduced it) and fp8_mm.cu (#1456).

#pragma once

namespace {

// The xor-shuffle sum over the warp of 32 values a lane, value l's sum to lane l: each step keeps
// half of the values a lane has and adds the other lane's to them, so every value is summed in
// the tree of `for (o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o)` (the same bits) with
// 31 shuffles instead of 5 a value.
__device__ __forceinline__ float warp_sums32(float * v, int lane) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const bool hi = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < o; ++i) {
            const float keep = hi ? v[i + o] : v[i], send = hi ? v[i] : v[i + o];
            v[i] = keep + __shfl_xor_sync(0xffffffff, send, o);
        }
    }
    return v[0];
}

}  // namespace
