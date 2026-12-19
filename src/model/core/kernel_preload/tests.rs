use super::*;

#[test]
fn modules_are_counted_once_in_first_seen_order() {
    assert_eq!(distinct(&[0x10, 0x10, 0x20, 0x10]), vec![0x10, 0x20]);
    // A failed lookup (null) is no module.
    assert_eq!(distinct(&[0, 0x30, 0]), vec![0x30]);
    assert!(distinct(&[]).is_empty());
}

#[test]
fn no_devices_loads_nothing() {
    all(&[], &Filter::default());
}

// Kernel names as nvcc writes them (from a build's module).
const GLM: &str = "_ZN52_GLOBAL__N__4392e154_11_glm5next_cu_1a2b3c4d_21844096kernelEv";
const Q4K_HEAD: &str = "__nv_static_44__c31a7bcf_11_q4k_head_cu_12345678_2184__ZN4headEv";
const Q4_K: &str = "_ZN56_GLOBAL__N__34b9fe1e_7_q4_k_cu_9abcdef0_218440310expert_mvEv";
const IQ3: &str = "_ZN56_GLOBAL__N__1179467c_6_iq3_cu_9abcdef0_218440310expert_mvEv";
const NVFP4_ONCE: &str = "_ZN56_GLOBAL__N__0a10e744_13_nvfp4_once_cu_9abcdef0_2184403onceEv";
const QSA: &str = "_ZN56_GLOBAL__N__b0fd81f3_11_qsa_attn_cu_9abcdef0_2184403attnEv";

fn flash_next() -> Filter {
    Filter {
        arch: "qwen4exp".into(),
        types: vec![t::F32, t::Q4_K, t::Q5_K, t::Q6_K, t::Q8_0],
        gb10: false,
    }
}

#[test]
fn a_kernels_file_is_in_its_name() {
    assert!(from_file(Q4_K, "q4_k"));
    // Not another file whose name it is part of.
    assert!(!from_file(Q4K_HEAD, "q4_k"));
    assert!(!from_file(Q4_K, "q4k_head"));
    assert!(from_file(Q4K_HEAD, "q4k_head"));
    assert!(from_file(GLM, "glm5next"));
}

#[test]
fn kernels_the_model_cannot_launch_are_left_out() {
    let f = flash_next();
    // Its own kernels and its weights' expert types load.
    assert!(!skips(QSA, &f));
    assert!(!skips(Q4_K, &f));
    // Another model's, a GB10's, NVFP4's without NVFP4 weights, a type it has no weight of.
    assert!(skips(GLM, &f));
    assert!(skips(Q4K_HEAD, &f));
    assert!(skips(NVFP4_ONCE, &f));
    assert!(skips(IQ3, &f));
}

#[test]
fn kernels_the_model_can_launch_stay() {
    // A GLM model loads GLM's kernels, a GB10 its own, NVFP4 weights NVFP4's, IQ4_XS iq3's.
    let glm = Filter {
        arch: "glm5-next".into(),
        ..flash_next()
    };
    assert!(!skips(GLM, &glm));
    let gb10 = Filter {
        gb10: true,
        ..flash_next()
    };
    assert!(!skips(Q4K_HEAD, &gb10));
    let mut types = flash_next();
    types.types.extend([t::NVFP4, t::IQ4_XS]);
    assert!(!skips(NVFP4_ONCE, &types));
    assert!(!skips(IQ3, &types));
    // Not a known architecture: every other model's kernels stay.
    let other = Filter {
        arch: "something-new".into(),
        ..flash_next()
    };
    assert!(!skips(GLM, &other));
}
