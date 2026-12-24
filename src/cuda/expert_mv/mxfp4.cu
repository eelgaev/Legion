// expert_mv's kernels for MXFP4 (see common.cuh; the experts of DeepSeek-V4.1-Flash's DSpark
// drafter, #1408): their own translation unit. ggml's vec_dot_mxfp4_q8_1 (vecdotq.cuh, MIT), whose
// byte loads (get_int_b1) take the 17-byte blocks at any offset.
#include "kernels.cuh"

template <> int legion_emv::launch_type<GGML_TYPE_MXFP4>(const legion_expert_mv & p, int smem, cudaStream_t stream) {
    return launch_any<GGML_TYPE_MXFP4>(p, smem, stream);
}
