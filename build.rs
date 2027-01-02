//! Builds the pinned ggml in `third_party/ggml` as static libraries and generates
//! bindings for ggml, gguf and ggml-backend (plus ggml-cuda with the `cuda` feature).

use std::env;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

// Shared with tests/git_watch.rs so the tests run the build script's own code.
#[path = "build/git_watch.rs"]
mod git_watch;
// Shared with tests/cmake_env.rs.
#[path = "build/cmake_env.rs"]
mod cmake_env;
#[path = "build/cuda_wrap.rs"]
mod cuda_wrap;
#[path = "build/stb.rs"]
mod stb;

/// ggml's x86 instruction-set switches, passed to its CMake build when set in the environment.
const X86_ISA_OPTIONS: [&str; 11] = [
    "GGML_SSE42",
    "GGML_AVX",
    "GGML_AVX_VNNI",
    "GGML_AVX2",
    "GGML_BMI2",
    "GGML_AVX512",
    "GGML_AVX512_VBMI",
    "GGML_AVX512_VNNI",
    "GGML_AVX512_BF16",
    "GGML_FMA",
    "GGML_F16C",
];

/// Short git commit of the checkout at `dir`, or `unknown` when there is no git
/// metadata (tarball builds, no git on PATH, empty repo), so `--version` always
/// prints an honest build identity.
fn git_hash(dir: &str) -> String {
    // Without this check `git` would walk up to whatever repo contains the tarball.
    if !Path::new(dir).join(".git").exists() {
        return "unknown".into();
    }
    std::process::Command::new("git")
        // A length of our own: core.abbrev may ask for four digits, too few for a benchmark file.
        .args(["rev-parse", "--short=8", "HEAD"])
        .current_dir(dir)
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn main() {
    stb::build();
    let ggml = PathBuf::from("third_party/ggml");
    if !ggml.join("CMakeLists.txt").exists() {
        panic!("third_party/ggml is empty: run `git submodule update --init third_party/ggml`");
    }
    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();

    // Build identity for `legion --version` and the `serve` startup log (src/cli/version.rs).
    println!("cargo:rustc-env=LEGION_GIT_HASH={}", git_hash("."));
    println!(
        "cargo:rustc-env=LEGION_GGML_HASH={}",
        git_hash("third_party/ggml")
    );
    println!(
        "cargo:rustc-env=LEGION_CUDA={}",
        if cuda { "on" } else { "off" }
    );
    // Re-run when a commit moves HEAD or its ref file, so `--version` never
    // keeps printing a stale hash until something else triggers a rebuild.
    for dir in [".", "third_party/ggml"] {
        for line in git_watch::rerun_lines(Path::new(dir)) {
            println!("{line}");
        }
    }

    let mut cfg = cmake::Config::new(&ggml);
    cfg.define("BUILD_SHARED_LIBS", "OFF")
        .define("GGML_BUILD_TESTS", "OFF")
        .define("GGML_BUILD_EXAMPLES", "OFF")
        // The CPU backend is only a fallback here; skipping OpenMP keeps linking simple.
        .define("GGML_OPENMP", "OFF")
        // llamafile's sgemm for F32/F16/Q8_0 CPU matmuls: faster, and what llama.cpp builds
        // with by default, so CPU results match it bit for bit (ggml alone defaults to OFF).
        .define("GGML_LLAMAFILE", "ON")
        .define("GGML_CUDA", if cuda { "ON" } else { "OFF" })
        // Replays a decode step's kernels as one captured CUDA graph when the step's ggml graph
        // is unchanged (the engine reuses it); llama.cpp builds with this on, ggml alone off.
        .define("GGML_CUDA_GRAPHS", if cuda { "ON" } else { "OFF" })
        .profile("Release");
    if let Ok(archs) = env::var("CMAKE_CUDA_ARCHITECTURES") {
        cfg.define("CMAKE_CUDA_ARCHITECTURES", archs);
    }
    // GGML_NATIVE tunes the CPU backend for the build machine (-march=native or the
    // POWER/ARM equivalent). Default ON for local builds; set it to OFF for binaries
    // that run on other CPUs.
    let native = env::var("GGML_NATIVE").unwrap_or_else(|_| "ON".into());
    cfg.define(
        "GGML_NATIVE",
        cmake_env::cmake_bool(&native).unwrap_or_else(|e| panic!("GGML_NATIVE: {e}")),
    );
    // With GGML_NATIVE=OFF, ggml's x86 build turns AVX2, FMA and BMI2 on by default, which an
    // AVX-only CPU (Sandy/Ivy Bridge) cannot run. Its instruction-set switches pass through when
    // set (e.g. GGML_AVX2=OFF GGML_FMA=OFF GGML_BMI2=OFF for such a CPU, plus GGML_F16C=OFF on
    // Sandy Bridge, which has no F16C).
    // The switches ggml leaves OFF by default are set OFF when unset, so an ON cached by an
    // earlier build in the same target directory (e.g. a znver4 build before an x86-64-v4 one)
    // does not leak into this one. The ones ggml turns on stay unset: their default depends on
    // GGML_NATIVE and SOURCE_DATE_EPOCH.
    const OFF_BY_DEFAULT: [&str; 5] = [
        "GGML_AVX_VNNI",
        "GGML_AVX512",
        "GGML_AVX512_VBMI",
        "GGML_AVX512_VNNI",
        "GGML_AVX512_BF16",
    ];
    for var in X86_ISA_OPTIONS {
        if let Some(v) = env::var_os(var).filter(|v| !v.is_empty()) {
            let v = v.to_string_lossy();
            cfg.define(
                var,
                cmake_env::cmake_bool(&v).unwrap_or_else(|e| panic!("{var}: {e}")),
            );
        } else if OFF_BY_DEFAULT.contains(&var) {
            cfg.define(var, "OFF");
        }
    }
    // A newer host toolchain (e.g. a gcc-toolset on RHEL) is selected with CC/CXX/CUDAHOSTCXX.
    for (var, define) in [
        ("CC", "CMAKE_C_COMPILER"),
        ("CXX", "CMAKE_CXX_COMPILER"),
        ("CUDAHOSTCXX", "CMAKE_CUDA_HOST_COMPILER"),
    ] {
        if let Some(v) = env::var_os(var).filter(|v| !v.is_empty()) {
            cfg.define(define, v);
        }
    }
    let dst = cfg.build();

    for dir in ["lib", "lib64"] {
        println!("cargo:rustc-link-search=native={}", dst.join(dir).display());
    }
    if cuda {
        build_cuda_kernels(&ggml);
        for arg in cuda_wrap::link_args() {
            println!("cargo:rustc-link-arg={arg}");
        }
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        for arg in cuda_wrap::buffer_link_args() {
            println!("cargo:rustc-link-arg={arg}");
        }
    }
    // ggml's POWER9 dot product of IQ1_S is wrong (#1492): src/ggml/power_iq1s.rs takes its place.
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("powerpc64") {
        println!("cargo:rustc-link-arg=-Wl,--wrap=ggml_vec_dot_iq1_s_q8_K");
    }
    let mut libs = vec!["ggml", "ggml-base", "ggml-cpu"];
    if cuda {
        libs.push("ggml-cuda");
    }
    for lib in libs {
        println!("cargo:rustc-link-lib=static={lib}");
    }
    if cuda {
        // CUDA_PATH / CUDA_HOME, else the usual install locations: /usr/local/cuda (NVIDIA's
        // installers, most distros), then /opt/cuda (Arch).
        let cuda_root = env::var("CUDA_PATH")
            .or_else(|_| env::var("CUDA_HOME"))
            .unwrap_or_else(|_| {
                ["/usr/local/cuda", "/opt/cuda"]
                    .into_iter()
                    .find(|d| Path::new(d).exists())
                    .unwrap_or("/usr/local/cuda")
                    .into()
            });
        for dir in [
            "lib64",
            "lib",
            "targets/x86_64-linux/lib",
            "targets/sbsa-linux/lib",
            "targets/ppc64le-linux/lib",
        ] {
            println!("cargo:rustc-link-search=native={cuda_root}/{dir}");
        }
        for lib in ["cudart", "cublas", "cublasLt", "cuda"] {
            println!("cargo:rustc-link-lib={lib}");
        }
        // ggml-cuda uses NCCL for multi-GPU all-reduce when cmake finds it.
        let cache = std::fs::read_to_string(dst.join("build/CMakeCache.txt")).unwrap_or_default();
        if let Some(lib) = cache
            .lines()
            .find_map(|l| l.strip_prefix("NCCL_LIBRARY:FILEPATH="))
            .filter(|p| !p.ends_with("-NOTFOUND"))
        {
            let lib = PathBuf::from(lib);
            if let Some(dir) = lib.parent() {
                println!("cargo:rustc-link-search=native={}", dir.display());
            }
            println!("cargo:rustc-link-lib=nccl");
        }
    }
    println!("cargo:rustc-link-lib=stdc++");

    let mut builder = bindgen::Builder::default()
        .header("src/ggml/wrapper.h")
        .clang_arg(format!("-I{}", ggml.join("include").display()))
        // ggml-backend-impl.h: the buffer interfaces Rust implements (src/residency).
        .clang_arg(format!("-I{}", ggml.join("src").display()))
        .allowlist_function("(ggml|gguf)_.*")
        .allowlist_type("(ggml|gguf)_.*")
        .allowlist_var("(GGML|GGUF)_.*")
        .layout_tests(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()));
    if cuda {
        builder = builder.clang_arg("-DLEGION_CUDA");
    }
    let bindings = builder
        .generate()
        .expect("bindgen failed on src/ggml/wrapper.h");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("ggml_bindings.rs");
    bindings.write_to_file(out).expect("writing ggml bindings");

    println!("cargo:rerun-if-changed=src/ggml/wrapper.h");
    println!("cargo:rerun-if-changed=src/cuda");
    println!("cargo:rerun-if-changed=third_party/ggml/include");
    for var in [
        "CMAKE_CUDA_ARCHITECTURES",
        "GGML_NATIVE",
        "CC",
        "CXX",
        "CUDAHOSTCXX",
        "CUDA_PATH",
        "CUDA_HOME",
    ]
    .into_iter()
    .chain(X86_ISA_OPTIONS)
    {
        println!("cargo:rerun-if-env-changed={var}");
    }
}

/// nvcc flags for a CMake-style architecture list ("89", "86-real;90-virtual", "native").
fn cuda_arch_flags(archs: &str) -> Vec<String> {
    let mut flags = Vec::new();
    for a in archs
        .split([';', ','])
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .map(cmake_env::arch_specific)
    {
        let a = a.as_str();
        if a == "native" || a == "all" || a == "all-major" {
            flags.push(format!("-arch={a}"));
            continue;
        }
        let (num, kind) = a.split_once('-').unwrap_or((a, ""));
        match kind {
            "real" => flags.push(format!("-gencode=arch=compute_{num},code=sm_{num}")),
            "virtual" => flags.push(format!("-gencode=arch=compute_{num},code=compute_{num}")),
            _ => flags.push(format!(
                "-gencode=arch=compute_{num},code=[sm_{num},compute_{num}]"
            )),
        }
    }
    flags
}

/// Legion's own CUDA code (src/cuda): kernels that run between ggml graph segments, and the
/// shim into ggml's CUDA backend they need. Built against the pinned ggml's headers, for the
/// architectures ggml is built for (`CMAKE_CUDA_ARCHITECTURES`, default `native`).
fn build_cuda_kernels(ggml: &Path) {
    let mut archs = env::var("CMAKE_CUDA_ARCHITECTURES").unwrap_or_else(|_| "native".into());
    // nvcc's -arch=native picks 12X, not 12Xa, for consumer Blackwell (GB10, RTX 50): name the
    // build machine's GPUs instead when nvidia-smi can.
    if archs == "native" {
        let caps = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| cmake_env::archs_from_compute_caps(&s))
            .unwrap_or_default();
        if !caps.is_empty() {
            archs = caps.join(";");
        }
    }
    if cmake_env::hopper_image_warning(&archs) {
        println!(
            "cargo:warning=Hopper WGMMA is unavailable unless this build includes sm_90a: use CMAKE_CUDA_ARCHITECTURES=90a (or include 90a-real in a portable list). Plain 90 and unresolved native/all targets can leave --hopper-gemm and --hopper-attn on fallback kernels."
        );
    }
    // The slowest translation units first, so the parallel build starts them first (#955:
    // expert_mv and paged_attn are split by weight type and head size, nvfp4_mm by kernel and
    // tile width).
    let files = [
        "src/cuda/paged_attn/d512.cu",
        "src/cuda/expert_mv/iq2.cu",
        "src/cuda/expert_mv/iq3.cu",
        "src/cuda/expert_mv/iq_low.cu",
        "src/cuda/expert_mv/mxfp4.cu",
        "src/cuda/nc_hc.cu",
        "src/cuda/nc_ops.cu",
        "src/cuda/cvec.cu",
        "src/cuda/expert_mv/q4_k.cu",
        "src/cuda/expert_mv/q5_k.cu",
        "src/cuda/expert_mv/q5_1.cu",
        "src/cuda/expert_mv/q6_k.cu",
        "src/cuda/expert_mv/q8_0.cu",
        "src/cuda/paged_attn/d256.cu",
        "src/cuda/paged_attn/d512_compact.cu",
        "src/cuda/paged_attn/d128.cu",
        "src/cuda/expert_mv/k_low.cu",
        "src/cuda/expert_mv/dispatch.cu",
        "src/cuda/paged_attn/dispatch.cu",
        "src/cuda/shim.cu",
        "src/cuda/kv_unpack.cu",
        "src/cuda/qsa_attn.cu",
        "src/cuda/moe_gemm.cu",
        "src/cuda/qwen4_hc.cu",
        "src/cuda/fp8_mm.cu",
        "src/cuda/fp8_act.cu",
        "src/cuda/i8_mm.cu",
        "src/cuda/fp8_block.cu",
        "src/cuda/bf16_experts.cu",
        "src/cuda/nvfp4_mm/mvg_nt1.cu",
        "src/cuda/nvfp4_mm/mv_nt4.cu",
        "src/cuda/nvfp4_mm/gemm_mi2.cu",
        "src/cuda/nvfp4_mm/mv_nt2.cu",
        "src/cuda/nvfp4_mm/gemm_mi1.cu",
        "src/cuda/nvfp4_mm/gemm_glu.cu",
        "src/cuda/nvfp4_mm/mv_nt1.cu",
        "src/cuda/nvfp4_mm/mv_nt8.cu",
        "src/cuda/nvfp4_mm/mv_parts.cu",
        "src/cuda/nvfp4_mm/swiglu_mv.cu",
        "src/cuda/nvfp4_mm/mvg_nt4.cu",
        "src/cuda/nvfp4_mm/mvg_nt2.cu",
        "src/cuda/nvfp4_mm/dispatch.cu",
        "src/cuda/nvfp4_mm/sm70.cu",
        "src/cuda/fused.cu",
        "src/cuda/norm_add.cu",
        "src/cuda/ple_codes.cu",
        "src/cuda/router_mv.cu",
        "src/cuda/legion_router.cu",
        "src/cuda/router_tf32.cu",
        "src/cuda/mvf_bf16.cu",
        "src/cuda/bf16_pack.cu",
        "src/cuda/l2_prefetch.cu",
        "src/cuda/read_ahead.cu",
        "src/cuda/mmq_preq.cu",
        "src/cuda/mmq_ids.cu",
        "src/cuda/mmq_few.cu",
        "src/cuda/relu_clamp.cu",
        "src/cuda/mmid_group.cu",
        "src/cuda/whole_experts.cu",
        "src/cuda/hc_up_mix.cu",
        "src/cuda/hc_down.cu",
        "src/cuda/hc_mix16.cu",
        "src/cuda/hc_chain.cu",
        "src/cuda/hc_mv1.cu",
        "src/cuda/hc_fp8.cu",
        "src/cuda/hc_pack8.cu",
        "src/cuda/mma_peak.cu",
        "src/cuda/gate_q8.cu",
        "src/cuda/decode_fuse.cu",
        "src/cuda/node_fuse.cu",
        "src/cuda/dense_i8.cu",
        "src/cuda/dense_i8_gemm.cu",
        "src/cuda/fp8_stream.cu",
        "src/cuda/shexp.cu",
        "src/cuda/ple.cu",
        "src/cuda/mtp_in.cu",
        "src/cuda/gdn_scan.cu",
        "src/cuda/gdn_mma.cu",
        "src/cuda/gdn.cu",
        "src/cuda/norm_rope.cu",
        "src/cuda/sm120/nvfp4_a4.cu",
        "src/cuda/sm120/nvfp4_mvq.cu",
        "src/cuda/dequant.cu",
        "src/cuda/cpu_share.cu",
        "src/cuda/dense_mv.cu",
        "src/cuda/q8_mv.cu",
        "src/cuda/q8_group.cu",
        "src/cuda/nvfp4_once.cu",
        "src/cuda/q8_head.cu",
        "src/cuda/q4k_head.cu",
        "src/cuda/q_small_m.cu",
        "src/cuda/q4k_mv.cu",
        "src/cuda/q4k_mmq.cu",
        "src/cuda/head_mm.cu",
        "src/cuda/q8_mmq.cu",
        "src/cuda/q40_mm.cu",
        "src/cuda/q4k_mm.cu",
        "src/cuda/dflash_draft.cu",
        "src/cuda/tu_mmq.cu",
        "src/cuda/sm90/cluster_select.cu",
        "src/cuda/glm5next.cu",
        "src/cuda/deepseek41.cu",
        "src/cuda/kimik3.cu",
        "src/cuda/glm_dsa.cu",
        "src/cuda/inkling2.cu",
        "src/cuda/vision.cu",
        "src/cuda/glm_exchange.cu",
        "src/cuda/glm_prefetch.cu",
        "src/cuda/pair_link.cu",
        "src/cuda/pair_sum.cu",
        "src/cuda/mtp_cond.cu",
        "src/cuda/stage_pull.cu",
        "src/cuda/input_pack.cu",
        "src/cuda/turboquant.cu",
        "src/cuda/kv_nvfp4.cu",
        "src/cuda/tp_net.cu",
    ];
    let objects = whole_program_objects(ggml, &archs, &files);
    cc::Build::new()
        .cuda(true)
        .cudart("shared")
        .objects(objects)
        .compile("legion_cuda");
    // The Hopper wgmma kernels (#1215), each a library of its own: relocatable device code would
    // also make ptxas ignore their setmaxnreg (C7504). Neither file shares device symbols.
    for (file, lib) in [
        ("src/cuda/sm90/wgmma_gemm.cu", "legion_cuda_wgmma_gemm"),
        (
            "src/cuda/sm90/paged_attn_wgmma.cu",
            "legion_cuda_hopper_attn",
        ),
    ] {
        cuda_build(ggml, &archs).file(file).compile(lib);
    }
}

/// The objects of `files`, each compiled whole-program by a cc build of its own, in parallel and
/// in the given order. One cc build of several CUDA files compiles them as relocatable device code
/// (`--device-c`), and there nvcc spills registers in the big kernels: the fused NVFP4 SwiGLU
/// GEMM ran 1.6x slower on an L40S. No file may use another's device symbols.
fn whole_program_objects(ggml: &Path, archs: &str, files: &[&str]) -> Vec<PathBuf> {
    let jobs = env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(1usize)
        .clamp(1, files.len());
    let next = AtomicUsize::new(0);
    let objects = Mutex::new(vec![PathBuf::new(); files.len()]);
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                while let Some((i, file)) = {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    files.get(i).map(|f| (i, f))
                } {
                    let mut o = cuda_build(ggml, archs).file(file).compile_intermediates();
                    objects.lock().unwrap()[i] = o.pop().expect("one object per CUDA file");
                }
            });
        }
    });
    objects.into_inner().unwrap()
}

/// A cc build of CUDA files with Legion's nvcc flags, for `archs` (a CMake-style list).
fn cuda_build(ggml: &Path, archs: &str) -> cc::Build {
    let mut b = cc::Build::new();
    b.cuda(true)
        .cudart("shared")
        .include(ggml.join("include"))
        .include(ggml.join("src"))
        // As ggml-cuda is built: CUDA graphs on (it changes ggml_backend_cuda_context).
        .define("GGML_CUDA_USE_GRAPHS", None)
        .flag("-std=c++17")
        .flag("-O3")
        .flag("--use_fast_math")
        // Whole-program objects hold their machine code uncompressed otherwise (+95 MB for one
        // architecture).
        .flag("-Xfatbin")
        .flag("-compress-all")
        // No device debug code (cc passes nvcc -G whenever the profile has debug info, as the
        // dev and test profiles do): -G kernels need more registers than their
        // __launch_bounds__ allow and nvlink refuses them, so `cargo test --features cuda`
        // never linked. Release builds have no debug info and are unchanged.
        .debug(false)
        .warnings(false);
    for f in cuda_arch_flags(archs) {
        b.flag(&f);
    }
    if let Some(host) = env::var_os("CUDAHOSTCXX").filter(|v| !v.is_empty()) {
        // Instead of cc's own -ccbin (the C++ compiler), which nvcc would warn about twice.
        b.ccbin(false);
        b.flag(format!("-ccbin={}", host.to_string_lossy()));
    }
    b
}
