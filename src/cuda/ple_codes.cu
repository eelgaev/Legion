// ple_codes (#1375): the FP8 (E4M3) rows of the n-gram table as F32, on the GPU: every code
// through a table of its 256 values, which the host computed (`E4M3[code] * scale`), so the
// rows are the host gather's bit for bit while a quarter of the bytes cross the link.

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

struct ple_codes_args {
    const uint32_t * codes;  // [n], four codes each
    float4 * out;            // [n]
    int64_t n;
    float lut[256];
};

__global__ void ple_codes_kernel(ple_codes_args p) {
    const int64_t step = (int64_t) blockDim.x * gridDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += step) {
        const uint32_t c = p.codes[i];
        p.out[i] = make_float4(p.lut[c & 255], p.lut[(c >> 8) & 255], p.lut[(c >> 16) & 255],
                               p.lut[c >> 24]);
    }
}

}  // namespace

extern "C" int legion_ple_codes_launch(const void * codes, float * out, int64_t n_codes,
                                       const float * lut, void * stream) {
    ple_codes_args p;
    p.codes = (const uint32_t *) codes;
    p.out = (float4 *) out;
    p.n = n_codes / 4;
    for (int i = 0; i < 256; i++) {
        p.lut[i] = lut[i];
    }
    const int64_t blocks = (p.n + 255) / 256;
    const int grid = (int) (blocks < 4096 ? blocks : 4096);
    ple_codes_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(p);
    return (int) cudaGetLastError();
}
