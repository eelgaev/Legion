// NemoChonk's soft-clamped squared ReLU, relu(c * tanh(x / c))^2 (llama.cpp's build_relu_clamp then
// sqr, #1414), as ggml-cuda computes the five nodes: its fused softcap (scale, tanh, scale:
// `tanhf(inv * x) * c`) and fused relu_sqr (`fmaxf(x, 0)` squared), or the separate nodes
// (scale_f32 is `scale * x + bias`, bias 0). Under the same flags as ggml-cuda (--use_fast_math)
// each value gets ggml's bits: the zero bias only moves the sign of a zero, which the ReLU and the
// square drop. `c <= 0`: no clamp.

#pragma once

static __device__ __forceinline__ float relu_clamp_sqr(float x, const float inv, const float c) {
    if (c > 0.0f) {
        x = c * tanhf(inv * x + 0.0f) + 0.0f;
    }
    const float r = fmaxf(x, 0.0f);
    return r * r;
}
