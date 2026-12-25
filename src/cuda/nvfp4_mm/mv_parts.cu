// nvfp4_mm's mv kernel over several dense weights at once (nvfp4_mvs_parts in common.cuh): its own
// translation unit, compiled in parallel with the other parts.
#include "common.cuh"

namespace {

template <int NT> int parts(const legion_nvfp4_mm * p, int n_parts, cudaStream_t st) {
    constexpr int RTW = 2, KW = 8, ROWS = 16 * RTW;
    constexpr int STAGES_SMEM = mvs_smem<RTW, MV_SB, MV_NS>(), RED = mvs_red<NT, RTW, KW>();
    constexpr int SMEM = STAGES_SMEM > RED ? STAGES_SMEM : RED;
    nvfp4_parts q{};
    q.p       = p[0];
    q.n_parts = n_parts;
    int64_t tiles = 0;
    for (int i = 0; i < n_parts; i++) {
        if (p[i].w_ld % 16 != 0 || (uintptr_t) p[i].w % 16 != 0) {
            return -1;
        }
        q.part[i] = {p[i].w, p[i].scale, p[i].dst, p[i].m, tiles};
        tiles += (p[i].m + ROWS - 1) / ROWS;
    }
    auto kernel = nvfp4_mvs_parts<NT, RTW, KW, MV_SB, MV_NS>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    kernel<<<dim3((unsigned) tiles, (unsigned) ((p[0].n + 8 * NT - 1) / (8 * NT))), KW * 32, SMEM, st>>>(q);
    return status();
}

}  // namespace

// Dense matmuls p[0..n_parts] of the same x, n, k and w_ld in one launch, each into its own dst with
// the bits legion_nvfp4_mv_launch gives it. sm_80+.
extern "C" int legion_nvfp4_mv_parts_launch(const legion_nvfp4_mm * p, int n_parts, int nt, void * stream) {
    if (n_parts < 1 || n_parts > MV_PARTS) {
        return -1;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    switch (nt) {
        case 1: return parts<1>(p, n_parts, st);
        case 2: return parts<2>(p, n_parts, st);
        case 4: return parts<4>(p, n_parts, st);
        case 8: return parts<8>(p, n_parts, st);
        default: return -1;
    }
}
