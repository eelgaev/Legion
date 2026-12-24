use super::*;
use crate::ggml::{Context, backend_by_name, types};
use crate::model::core::pair::link::{can_access, enable_peers};

const MIB: usize = 1 << 20;
const SIZE: usize = 128 * MIB;

/// `SIZE` bytes in `buft`, and their address.
fn buffer(buft: BufferType) -> (Context, usize) {
    let ctx = Context::new(1, 0);
    let t = ctx.new_tensor(types::I8, &[SIZE as i64]);
    ctx.alloc_tensors(buft).unwrap();
    // SAFETY: reading the data pointer of a live tensor.
    let at = unsafe { (*t.raw()).data } as usize;
    (ctx, at)
}

/// A step buffer on `gpu`, about half in VRAM and half in host memory.
fn half_spilled(gpu: usize) -> Option<(Context, usize)> {
    let keep = free_vram(gpu).unwrap().checked_sub(SIZE / 2)?;
    let (ctx, at) = buffer(spill::spill_type_keeping(gpu, keep)?);
    let m = ends(at, at).expect("a mapped step buffer")[0].unwrap();
    println!(
        "GPU {gpu}: {} MiB VRAM of {} MiB, peers {:#b}",
        m.vram / MIB,
        m.size / MIB,
        m.peers
    );
    assert!(m.vram > 0 && m.vram < SIZE, "it straddles");
    Some((ctx, at))
}

fn noise(seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    let mut v = Vec::with_capacity(SIZE);
    while v.len() < SIZE {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

fn write(gpu: usize, at: usize, v: &[u8]) {
    // SAFETY: a live buffer of `SIZE` bytes on `gpu`.
    unsafe { copy_on(gpu, at, v.as_ptr() as usize, v.len()) }.unwrap();
}

fn read(gpu: usize, at: usize) -> Vec<u8> {
    let mut v = vec![0u8; SIZE];
    // SAFETY: as above.
    unsafe { copy_on(gpu, v.as_mut_ptr() as usize, at, SIZE) }.unwrap();
    v
}

/// Runs `f(a, b, peer, n)` on GPU 0 and every other one of the `n`: without peer access first,
/// then with it where the GPUs have it.
fn each_pair(f: impl Fn(usize, usize, bool, usize)) {
    let n = crate::ggml::cuda_device_count();
    if n < 2 {
        println!("skipped: {n} CUDA GPUs");
        return;
    }
    for peer in [false, true] {
        for b in 1..n {
            let a = 0;
            if peer {
                if !(can_access(a, b) && can_access(b, a)) {
                    println!("GPUs {a} and {b}: no peer access on this machine");
                    continue;
                }
                enable_peers(&[(a, b)]).unwrap();
                share_lent_steps(&[(a, b)]);
            }
            f(a, b, peer, n);
        }
    }
}

/// `SIZE` bytes in ordinary memory of `gpu`.
fn plain(gpu: usize) -> (Context, usize) {
    buffer(
        backend_by_name(&format!("CUDA{gpu}"))
            .unwrap()
            .buffer_type(),
    )
}

/// #648: a step buffer half in host memory, copied to and from every other GPU whichever GPU
/// is current, and queued on its own GPU.
#[test]
#[ignore = "needs two GPUs"]
fn a_straddling_buffer_is_copied_between_gpus_with_and_without_peer_access() {
    each_pair(|a, b, peer, n| {
        let Some((_keep, mapped)) = half_spilled(a) else {
            println!("skipped: no mapped host memory here");
            return;
        };
        let ((_keep_a, near), (_keep_b, far)) = (plain(a), plain(b));
        let v = noise(7 + b as u64);
        for current in 0..n {
            let what = format!("GPUs {a} and {b}, peer {peer}, GPU {current} current");
            write(a, mapped, &v);
            write(b, far, &vec![0; SIZE]);
            rt(unsafe { cudaSetDevice(current as c_int) }, "set").unwrap();
            // SAFETY: as above.
            unsafe { super::super::copy_now(far, mapped, SIZE) }.unwrap();
            assert!(read(b, far) == v, "{what}: out of the step buffer");

            write(a, mapped, &vec![0; SIZE]);
            rt(unsafe { cudaSetDevice(current as c_int) }, "set").unwrap();
            // SAFETY: as above.
            unsafe { super::super::copy_now(mapped, far, SIZE) }.unwrap();
            assert!(read(a, mapped) == v, "{what}: into the step buffer");
        }

        // Queued on its own GPU, as `--long-dataflow-async` does.
        let mut copier = Copier::new(a).unwrap();
        // SAFETY: live buffers, and the copier's stream.
        unsafe {
            super::super::copy_async(a, near, mapped, SIZE, copier.stream).unwrap();
            copier.mark().unwrap();
            rt(cudaStreamSynchronize(copier.stream), "sync").unwrap();
        }
        assert!(read(a, near) == v, "GPU {a}: queued");

        // Past the end: an error that names both ranges, not a way round.
        // SAFETY: refused before anything is copied.
        let e = unsafe { super::super::copy_now(far, mapped + 4 * MIB, SIZE) }.unwrap_err();
        assert!(e.contains("past the end") && e.contains("dst") && e.contains("src"));
    });
}

/// What one plain `cudaMemcpy` does with such a buffer, printed for each pair and current GPU
/// (#648's diagnosis; nothing to pass or fail).
#[test]
#[ignore = "needs two GPUs; a measurement"]
fn what_a_plain_copy_does_with_a_straddling_buffer() {
    each_pair(|a, b, peer, n| {
        let Some((_keep, mapped)) = half_spilled(a) else {
            return;
        };
        let ((_keep_a, near), (_keep_b, far)) = (plain(a), plain(b));
        write(a, mapped, &noise(3));
        for current in 0..n {
            for (name, dst, src) in [
                ("mapped to far", far, mapped),
                ("far to mapped", mapped, far),
                ("near to mapped", mapped, near),
            ] {
                // SAFETY: live buffers of `SIZE` bytes.
                let r = unsafe { copy_on(current, dst, src, SIZE) };
                println!("GPUs {a} and {b}, peer {peer}, GPU {current} current, {name}: {r:?}");
            }
        }
    });
}
