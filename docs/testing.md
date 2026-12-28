# Testing

`cargo test` runs the CPU tests. The tests that need a GPU are `#[ignore]`d; one command builds and
runs them all:

```sh
scripts/gpu-tests                    # every GPU test this machine can run
scripts/gpu-tests qsa_attn fp8       # those whose name (binary::module::test) contains one of these
scripts/gpu-tests --list             # what would run, what not and why
scripts/gpu-tests --timings fp8      # the timings too, one at a time at the end
```

It runs one process per test, spread over all idle GPUs, as many at once as the CPU cores and the
free memory allow. Do not run them with `cargo test -- --ignored --test-threads 1`: many spend most
of their time in a reference on the CPU, and the GPU waits.

- A GPU another process is computing on is left out (`--force` takes it). `CUDA_VISIBLE_DEVICES`
  limits it to some GPUs (on a shared machine: to those you hold), `--jobs` to fewer tests at once.
- `--only lib,fp8` builds and runs just the library's tests and `tests/fp8.rs`; without
  it, it builds every test file that has a test to run here (0.2 to 0.4 GB each).
- Ctrl-C, SIGTERM (`timeout`) and a closed terminal end the tests too, with everything they started.
- It asks nvidia-smi for the use and the memory of the GPUs every second; `--no-poll` turns that off.
- It builds for the GPUs of the machine unless `CMAKE_CUDA_ARCHITECTURES` is set.
- A test that fails runs again alone. Failed twice is a failure; passed alone is listed as "only
  fails next to others", which mostly means memory.
- The summary has the failures, the skipped tests with their reasons, the ten slowest and the mean
  use of the GPUs and the CPU, with a warning when the GPUs were idle most of the time.
- Every test's output is in `<target>/gpu-tests/run-<time>-<pid>/` (the last ten runs stay).
  `last.json` beside them has the time and the memory each test took, from which the next run plans:
  the first run on a machine is a little slower.

## Ignore reasons

The script decides from the ignore reason whether a test can run, so reasons are made of these
clauses, joined with `; `. CI checks them (`scripts/gpu-tests --check-reasons`).

| Clause | Runs |
|---|---|
| `needs a GPU` | always |
| `needs a GPU (compute capability 8.0+)`, `(... 12.x)`, `(... 7.0)` | on a GPU of 8.0 or newer, of any 12.x, of exactly 7.0 |
| `needs two GPUs`, `needs two GPUs (peer access)` | alone, after the others, where there are two GPUs of one kind |
| `needs a model (which files)` | no: by hand, as the test's comment says |
| `timing` | with `--timings`, alone, at the end |
| `writes files (what for)` | no: a tool |
| `run by another test (why)` | no: that test starts it in a process of its own |
| `needs a build without the cuda feature` | no: the script builds with it |
| `known failure (why)` | no; inside a `cfg_attr` that limits it to where it fails |
| `note: ...` | says something to the reader only |

A test that can only find out by itself that this GPU is not for it prints `skipped: why` and returns.

## A CPU reference that takes long

Compute independent rows over the machine's threads: `test_threads::rows` in the library's tests,
`ggml::quantize_threaded` for random weights, `test_threads::noise` (or `xorshift_parts`) for a long
random stream. All give the bits of one thread.

## Tiny engines on the CPU take one ggml thread

A test that runs a tiny model on the CPU sets `threads: 1` (`set_threads(1)` on a backend of its own).
ggml's threads spin at a barrier after every op and never give their CPU away. With as many of them as
CPUs, each one that has to wait for a CPU holds up all the others: on CI's 4 shared CPUs the same test
file took 6 seconds in one run and 16 minutes in another. One thread has no barrier, and models
this small gain little from more. `set_threads` on a meta device (two CPU devices as ranks) sets every
rank's. Tests of an op that splits its work over the threads keep several.
