// expert_mv's kernels for IQ1_S and IQ2_XS (see common.cuh; DeepSeek-V4.1-Flash's experts, #1408):
// their own translation unit, compiled in parallel with the other types'. ggml's vec_dot_iq1_s_q8_1
// and vec_dot_iq2_xs_q8_1 (vecdotq.cuh, MIT), their grids in global memory as ggml's mmvq reads them.
#include "kernels.cuh"

template <> int legion_emv::launch_type<GGML_TYPE_IQ1_S>(const legion_expert_mv & p, int smem, cudaStream_t stream) {
    return launch_any<GGML_TYPE_IQ1_S>(p, smem, stream);
}

template <> int legion_emv::launch_type<GGML_TYPE_IQ2_XS>(const legion_expert_mv & p, int smem, cudaStream_t stream) {
    return launch_any<GGML_TYPE_IQ2_XS>(p, smem, stream);
}
