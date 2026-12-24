# Building Legion

Legion builds the pinned ggml in `third_party/ggml` through `build.rs`. A CPU-only build needs
a C/C++ toolchain, cmake and git:

```sh
git clone --recursive https://github.com/eelgaev/Legion.git
cd Legion
cargo build --release
```

In a checkout made without `--recursive`, fetch ggml with `git submodule update --init third_party/ggml`.

`rust-toolchain.toml` pins the Rust version, so `cargo clippy -- -D warnings` gives the same
result on every machine; rustup fetches that version on first use (or run
`rustup toolchain install` in the checkout). A version bump is its own PR: change the pin,
fix the new lints.

The CUDA build adds `--features cuda` and needs a CUDA toolkit. `scripts/build.sh <target>`
wraps the per-target settings below:

```sh
scripts/build.sh spark    # or: ac922
```

Extra arguments go to `cargo build`. Variables you export beforehand override the defaults.

## Environment variables read by `build.rs`

| Variable | Effect |
|---|---|
| `CMAKE_CUDA_ARCHITECTURES` | GPU architectures to compile for (e.g. `70`, `120` or `121`; a `12x` gets its `a` suffix automatically). Always set it explicitly: without it ggml uses `native`, which needs a visible GPU at build time, or falls back to a long list of architectures. |
| `GGML_NATIVE` | `ON` (default) tunes the CPU backend for the build machine. Set `OFF` for binaries that must run on other CPUs. |
| `GGML_SSE42`, `GGML_AVX`, `GGML_AVX2`, `GGML_FMA`, `GGML_F16C`, `GGML_BMI2`, `GGML_AVX_VNNI`, `GGML_AVX512`, `GGML_AVX512_VBMI`, `GGML_AVX512_VNNI`, `GGML_AVX512_BF16` | ggml's x86 instruction sets, passed through when set (`ON`/`OFF`). With `GGML_NATIVE=OFF` ggml turns AVX2, FMA and BMI2 on by default; per x86-64 level see [Building for a given x86 CPU](#building-for-a-given-x86-cpu). |
| `CC`, `CXX` | C and C++ compiler for ggml. |
| `CUDAHOSTCXX` | Host compiler nvcc uses (cmake `CMAKE_CUDA_HOST_COMPILER`). Must be compatible with the CUDA version. |
| `CUDA_PATH` / `CUDA_HOME` | CUDA toolkit root used for linking (default `/opt/cuda`). The `lib64`, `lib` and `targets/{x86_64,sbsa,ppc64le}-linux/lib` directories are searched. |

`build.rs` re-runs when any of these change.

## IBM AC922 (POWER9 ppc64le, V100)

The full machine setup (RHEL 8, kernel, driver, NVLink) is in [ac922.md](ac922.md).

- RHEL 8, CUDA 12.x, V100 = `sm_70`, so `CMAKE_CUDA_ARCHITECTURES=70`.
- Recommended kernel: a current mainline kernel with the [power9-nvidia-nvlink2](https://github.com/eelgaev/power9-nvidia-nvlink2) patches. Linux dropped the
  POWER9 NVLink2 / NPU support in 5.3 and 5.13; these patches bring it back (CPU-GPU NVLink, ATS,
  GPU memory as coherent NUMA nodes, unified memory) with NVIDIA's last ppc64le driver,
  550.54.15. Legion's host-resident experts read host memory over this link. The AC922 numbers
  in the README were measured on a 6.12 kernel with these patches. Smaller memory blocks there
  also leave each V100 about 0.75 GiB more usable VRAM than RHEL 8's 4.18 kernel.
- The system gcc is too old. Install `gcc-toolset-12` and enable it in every shell that builds:
  `source /opt/rh/gcc-toolset-12/enable`.
- ggml's CPU backend on POWER uses the VSX `vector` keyword, which needs GNU C++ (`gnu++17`).
  ggml sets `CMAKE_CXX_STANDARD 17` with cmake's default GNU extensions, so nothing extra is
  needed, but do not force `CMAKE_CXX_EXTENSIONS=OFF`.
- `GGML_NATIVE=ON` (default) enables the POWER9 flags for the build machine.
- CI (`power9 ppc64le CUDA12.4 ci`) builds this on IBM's POWER10 GitHub runner with every compiler
  pinned to POWER9 and fails on any POWER10-only instruction in the binary; see
  `.github/workflows/ppc64le.yml` and `.github/ci/`.
- The machine has two NUMA nodes; GPUs 0-1 are attached to node 0 and GPUs 2-3 to node 8.
  This matters at run time (pin threads and memory next to the GPUs in use), not at build time.

```sh
scripts/build.sh ac922
# equivalent:
source /opt/rh/gcc-toolset-12/enable
CC=gcc CXX=g++ CUDAHOSTCXX=g++ CMAKE_CUDA_ARCHITECTURES=70 cargo build --release --features cuda
```

## DGX Spark (GB10, aarch64)

- Ubuntu on aarch64 (sbsa), CUDA 13, GB10 = `sm_121`, so `CMAKE_CUDA_ARCHITECTURES=121`.
- Packages: `build-essential cmake git` and the CUDA 13 toolkit (`/usr/local/cuda`).
- CPU and GPU share unified memory.
- CUDA libraries live under `targets/sbsa-linux/lib`, which `build.rs` searches.

```sh
export CUDA_PATH=/usr/local/cuda
scripts/build.sh spark
# equivalent:
CMAKE_CUDA_ARCHITECTURES=121 cargo build --release --features cuda
```

## Desktop Blackwell (RTX 50, sm_120)

- RTX 5090 / 5080 / 5070 = `sm_120`, so `CMAKE_CUDA_ARCHITECTURES=120`. CUDA 12.8 or newer
  (12.9 or newer when the list also has `121`).
- `build.rs` turns any `12x` into the architecture-specific `12xa` (`120` builds `sm_120a`), as
  ggml does: the FP4 tensor-core kernels (`--nvfp4-a4`) exist only there. Do not add the `a`
  yourself.
- An `sm_121a` (DGX Spark) binary does not run on an RTX 50, and an `sm_120a` one does not run
  on a GB10. `CMAKE_CUDA_ARCHITECTURES="120;121"` puts both GPUs' code in one binary. The list
  names GPU targets only: the host side is still built for the build machine's CPU, so an x86
  RTX 50 PC and an aarch64 Spark each need their own build (with `GGML_NATIVE=OFF` if the
  binary must run on other CPUs of the same architecture).
- The two share the SM, so an RTX 50 takes the same kernels as the GB10 where the choice is
  about the instructions (the hyper-connection mixer, GLM's MLA prompt kernel, programmatic
  dependent launch). Choices tuned to the GB10's memory (unified LPDDR5X) stay GB10-only.
- `--q8-group` is opt-in on an RTX 50 for now (unmeasured there).
- If `--nvfp4-a4` is set and the binary has no FP4 code for the GPU, the load log says so and the
  NVFP4 matmuls stay W4A16.

```sh
CMAKE_CUDA_ARCHITECTURES=120 cargo build --release --features cuda
# RTX 50 and GB10 code in one binary (one host architecture):
CMAKE_CUDA_ARCHITECTURES="120;121" cargo build --release --features cuda
```

## Turing (sm_75: RTX 20, GTX 16, T4)

- `CMAKE_CUDA_ARCHITECTURES=75`. Turing runs the V100's kernels (an `sm_70` binary runs too),
  with 64 KB of shared memory a block instead of 96: the WMMA prompt attention takes 32 query
  rows a CTA where 64 do not fit (head size 512, Gemma 4's global layers), with the same bits.
- GTX 16 cards (TU11x) have no tensor cores, but the WMMA and ggml's MMA kernels still run on them
  (checked on a GTX 1660 Ti), slowly: int8 MMA runs at about a seventh of dp4a's rate there. Prompt
  matmuls of Q4_K, Q5_K, Q6_K and Q8_0 weights run on Legion's dp4a op instead, with ggml's bits
  (`--tu-mmq-ggml` keeps ggml's MMQ). `--tu-attn-ffma` runs prompt attention on FP32 FMAs
  instead of the WMMA kernel (3.3x faster attention there, an 8K-token Qwen3.5-4B prompt
  15.3 -> 10.7 s; not the default's bits, so opt-in).
- Quantized KV caches (q8_0, q4_0) take the gather path by default, as on the V100: each step
  copies the cache to F16 first, so its scratch grows with the context. `--paged-quant-prefill`
  reads them in place for every step, prompt and decode (#468), and `--paged-quant-decode` for
  decode steps only (a GTX
  1660 Ti, Qwen3.5-4B, q8_0: 40.4 -> 62.1 tok/s at an 8K context); both are opt-in, since their
  bits differ from the default's.

```sh
CMAKE_CUDA_ARCHITECTURES=75 cargo build --release --features cuda
# for an Ivy Bridge host CPU (other x86 levels: "Building for a given x86 CPU" below):
GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=ON GGML_F16C=ON GGML_AVX2=OFF GGML_FMA=OFF GGML_BMI2=OFF CMAKE_CUDA_ARCHITECTURES=75 \
  cargo build --release --features cuda
```

## Building for a given x86 CPU

The GPU does the model's work, but the host CPU still runs Legion and ggml's CPU code (tokenizer,
sampling, the CPU reference paths, host-side experts). By default the build is tuned for the machine
that builds it (`GGML_NATIVE=ON`). To build a binary for another machine, set `GGML_NATIVE=OFF` and
name the instruction sets the target has. A binary that uses one the CPU lacks stops at start with
"illegal instruction".

Check which level the target supports (glibc 2.33 or newer):

```sh
/lib64/ld-linux-x86-64.so.2 --help | grep supported
# or the flags themselves:
grep -o -w 'avx512vbmi\|avx512_vnni\|avx512_bf16\|avx512f\|avx2\|fma\|bmi2\|f16c\|avx\|sse4_2' /proc/cpuinfo | sort -u
```

| Target | CPUs | Environment for `cargo build` |
|---|---|---|
| x86-64 (v1, SSE2) | any 64-bit x86 | `GGML_NATIVE=OFF GGML_SSE42=OFF GGML_AVX=OFF GGML_F16C=OFF GGML_AVX2=OFF GGML_FMA=OFF GGML_BMI2=OFF` |
| x86-64-v2 (SSE4.2, POPCNT) | Nehalem (2008), AMD Bulldozer and newer | `GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=OFF GGML_F16C=OFF GGML_AVX2=OFF GGML_FMA=OFF GGML_BMI2=OFF` |
| v2 + AVX | Sandy Bridge | `GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=ON GGML_F16C=OFF GGML_AVX2=OFF GGML_FMA=OFF GGML_BMI2=OFF` |
| v2 + AVX + F16C | Ivy Bridge | `GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=ON GGML_F16C=ON GGML_AVX2=OFF GGML_FMA=OFF GGML_BMI2=OFF` |
| x86-64-v3 (AVX2, FMA, BMI2, F16C) | Haswell (2013), AMD Zen 1 and newer | `GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=ON GGML_F16C=ON GGML_AVX2=ON GGML_FMA=ON GGML_BMI2=ON` |
| x86-64-v4 (AVX-512 F/CD/VL/DQ/BW) | Skylake-SP/X, Ice Lake, Sapphire Rapids, AMD Zen 4 and newer | `GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=ON GGML_F16C=ON GGML_AVX2=ON GGML_FMA=ON GGML_BMI2=ON GGML_AVX512=ON` |
| znver4 (v4 + AVX-512 VBMI, VNNI, BF16) | AMD Zen 4, Zen 5 (also Intel Sapphire Rapids and newer) | `GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=ON GGML_F16C=ON GGML_AVX2=ON GGML_FMA=ON GGML_BMI2=ON GGML_AVX512=ON GGML_AVX512_VBMI=ON GGML_AVX512_VNNI=ON GGML_AVX512_BF16=ON` |

The znver4 line is the same instruction-set list as ggml's own `zen4` CPU variant. Add the target's
GPU in `CMAKE_CUDA_ARCHITECTURES` as usual.

Two things to watch:

- Give each CPU target its own build directory (`CARGO_TARGET_DIR=target-v2` and so on). CMake keeps
  the switches of the previous build in its cache, and a switch you leave out of the next command
  keeps its old value. (`build.rs` resets the AVX-512 and AVX-VNNI switches to OFF when unset, but
  not the ones ggml turns on by default.)
- Every line above names all of ggml's x86 switches on purpose: ggml's own defaults for them change
  with `GGML_NATIVE` and with `SOURCE_DATE_EPOCH` (reproducible-build environments turn them off), so
  a line that relies on defaults can build a different target than it says.

```sh
# x86-64 (v1): runs on any 64-bit x86
GGML_NATIVE=OFF GGML_SSE42=OFF GGML_AVX=OFF GGML_F16C=OFF GGML_AVX2=OFF GGML_FMA=OFF GGML_BMI2=OFF \
  CMAKE_CUDA_ARCHITECTURES=75 cargo build --release --features cuda

# x86-64-v2
GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=OFF GGML_F16C=OFF GGML_AVX2=OFF GGML_FMA=OFF GGML_BMI2=OFF \
  CMAKE_CUDA_ARCHITECTURES=75 cargo build --release --features cuda

# Ivy Bridge (v2 + AVX + F16C), e.g. a GTX 1660 Ti in an Ivy Bridge box
GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=ON GGML_F16C=ON GGML_AVX2=OFF GGML_FMA=OFF GGML_BMI2=OFF \
  CMAKE_CUDA_ARCHITECTURES=75 cargo build --release --features cuda

# x86-64-v3
GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=ON GGML_F16C=ON GGML_AVX2=ON GGML_FMA=ON GGML_BMI2=ON \
  CMAKE_CUDA_ARCHITECTURES=89 cargo build --release --features cuda

# x86-64-v4
GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=ON GGML_F16C=ON GGML_AVX2=ON GGML_FMA=ON GGML_BMI2=ON GGML_AVX512=ON \
  CMAKE_CUDA_ARCHITECTURES=89 cargo build --release --features cuda

# znver4 (Zen 4 / Zen 5)
GGML_NATIVE=OFF GGML_SSE42=ON GGML_AVX=ON GGML_F16C=ON GGML_AVX2=ON GGML_FMA=ON GGML_BMI2=ON GGML_AVX512=ON GGML_AVX512_VBMI=ON GGML_AVX512_VNNI=ON GGML_AVX512_BF16=ON \
  CMAKE_CUDA_ARCHITECTURES=120 cargo build --release --features cuda
```

A lower level runs on every newer CPU. The level only changes the speed of work the CPU does
itself (host-side experts, CPU-only runs); GPU speed is the same.

## Hopper (H100, H200, GH200: sm_90a), not run on hardware yet

- `CMAKE_CUDA_ARCHITECTURES=90a`. The wgmma kernels behind `--hopper-gemm` and `--hopper-attn`
  are `sm_90a` code: a plain `90` build (what `native` gives on a Hopper) has trap stubs there,
  so both flags fall back to the default kernels, with a warning. The build warns
  when the list can reach a Hopper without `90a` (`90`, `native`, `all`); a portable list can
  add `90a-real`.
- The cluster top-k and argmax (on by default on compute capability 9.0+) launch only when the
  GPU admits an eight-CTA cluster of their kernel (an occupancy query, cached per device), else
  they take their one-CTA and split forms, with the same bits.
- `--numa <node>` on a machine with one CPU node and a separate memory node (a GH200's HBM
  exposed to Linux) binds memory to that CPU node; `auto` leaves such machines alone.
- First checks on a Hopper: the ignored GPU tests of `wgmma_gemm`, `core::paged::hopper` and
  `cluster_select` (the long-row top-k under `compute-sanitizer --tool memcheck`), and
  `dense_mv`'s `cuda_matches_ggml_bits`: the default 16- and 48-row chains replay an order
  matched on the GPUs above, so the bits on a Hopper's cuBLAS are not known yet. The GPU
  tests skip on GPUs they do not cover: check their output for `skipped`.

```sh
CMAKE_CUDA_ARCHITECTURES=90a cargo build --release --features cuda
```

## Status

The AC922 and DGX Spark profiles are the ones the project builds and benchmarks on; fix this page
if a step differs on your machine.
