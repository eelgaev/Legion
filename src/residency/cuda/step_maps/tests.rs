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

/// The GPU that is current on this thread.
fn current_gpu() -> usize {
    let mut gpu: c_int = -1;
    // SAFETY: writes one int.
    rt(unsafe { cudaGetDevice(&mut gpu) }, "get").unwrap();
    gpu as usize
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
            assert_eq!(current_gpu(), current, "{what}: GPU put back");
            assert!(read(b, far) == v, "{what}: out of the step buffer");

            write(a, mapped, &vec![0; SIZE]);
            rt(unsafe { cudaSetDevice(current as c_int) }, "set").unwrap();
            // SAFETY: as above.
            unsafe { super::super::copy_now(mapped, far, SIZE) }.unwrap();
            assert_eq!(current_gpu(), current, "{what}: GPU put back");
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

/// What one plain `cudaMemcpy` does with such a buffer on GPU 0 (#648's diagnosis; nothing to
/// pass or fail). Between it and the last GPU, or on GPU 0 alone (`near`), `into` the buffer or
/// out of it, with GPU `current` current. One case per test, each to run in a process of its
/// own: without peer access the driver may crash (signal 11, driver 550 on an AC922).
fn plain_copy(peer: bool, into: bool, near: bool, current: impl Fn(usize) -> Option<usize>) {
    let n = crate::ggml::cuda_device_count();
    let Some(current) = current(n).filter(|&c| n > 1 && c < n) else {
        println!("skipped: {n} CUDA GPUs");
        return;
    };
    let b = n - 1;
    if peer {
        if !(can_access(0, b) && can_access(b, 0)) {
            println!("skipped: GPUs 0 and {b} have no peer access");
            return;
        }
        enable_peers(&[(0, b)]).unwrap();
        share_lent_steps(&[(0, b)]);
    }
    let Some((_keep, mapped)) = half_spilled(0) else {
        println!("skipped: no mapped host memory here");
        return;
    };
    let on = if near { 0 } else { b };
    let (_keep_other, other) = plain(on);
    let (to, from) = if into { (0, on) } else { (on, 0) };
    let (dst, src) = if into {
        (mapped, other)
    } else {
        (other, mapped)
    };
    let v = noise(3);
    write(from, src, &v);
    // SAFETY: live buffers of `SIZE` bytes.
    let r = unsafe { copy_on(current, dst, src, SIZE) };
    let same = r.is_ok().then(|| read(to, dst) == v);
    println!("RESULT GPU {from} to {to}, GPU {current} current: {r:?}, right bytes {same:?}");
}

macro_rules! plain_copies {
    ($($name:ident: $peer:expr, $into:expr, $near:expr, $current:expr;)*) => {$(
        #[test]
        #[ignore = "needs two GPUs; a measurement that may crash"]
        fn $name() {
            plain_copy($peer, $into, $near, $current);
        }
    )*};
}

/// Neither GPU of the pair: needs three.
fn third(n: usize) -> Option<usize> {
    (n > 2).then_some(1)
}

plain_copies! {
    plain_out_peer_owner: true, false, false, |_| Some(0);
    plain_out_peer_far: true, false, false, |n| n.checked_sub(1);
    plain_out_peer_third: true, false, false, third;
    plain_into_peer_owner: true, true, false, |_| Some(0);
    plain_into_peer_far: true, true, false, |n| n.checked_sub(1);
    plain_near_peer_owner: true, true, true, |_| Some(0);
    plain_near_peer_far: true, true, true, |n| n.checked_sub(1);
    plain_near_peer_third: true, true, true, third;
    plain_out_alone_owner: false, false, false, |_| Some(0);
    plain_out_alone_far: false, false, false, |n| n.checked_sub(1);
    plain_into_alone_owner: false, true, false, |_| Some(0);
    plain_into_alone_far: false, true, false, |n| n.checked_sub(1);
    plain_near_alone_owner: false, true, true, |_| Some(0);
    plain_near_alone_far: false, true, true, |n| n.checked_sub(1);
}
