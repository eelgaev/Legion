//! The build-time symbol interposition that installs Legion's dequantizers and its CUDA graph
//! calls' out-of-memory fallback.

#[path = "../build/cuda_wrap.rs"]
mod cuda_wrap;

#[test]
fn wraps_the_dequant_dispatchers_and_the_graph_calls() {
    assert_eq!(
        cuda_wrap::link_args().collect::<Vec<_>>(),
        [
            "-Wl,--wrap=_Z21ggml_get_to_fp16_cuda9ggml_type",
            "-Wl,--wrap=_Z21ggml_get_to_bf16_cuda9ggml_type",
            "-Wl,--wrap=_Z21ggml_get_to_fp32_cuda9ggml_type",
            "-Wl,--wrap=cudaGraphInstantiate",
            "-Wl,--wrap=cudaGraphLaunch",
            "-Wl,--wrap=cudaGraphExecUpdate",
            "-Wl,--wrap=cudaGraphExecDestroy",
        ]
    );
}
