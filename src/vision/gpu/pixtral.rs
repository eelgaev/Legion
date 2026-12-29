//! Pixtral's vision tower on a CUDA GPU (#1489): [`crate::vision::Encoder`]'s `pixtral` graph on
//! the kernels of `src/cuda/vision.cu`, with GLM-5.3-Flash's helpers ([`super::glm5v`]).
//!
//! The weights are taken once from the CPU tower's ([`Weights`]), matrices F16, put so that the
//! kernels of the other towers take them: the patch kernel's rows padded with zeros to a multiple
//! of 8 values; `q`, `k` and `v` stacked into one matrix, the rows of `q` and `k` ordered so that
//! the pairs the rotation turns (neighbours in the file) are half a head apart, as Qwen3-VL's
//! rotation kernel has them (the scores do not change: both sides move alike); the gate and up
//! matrices stacked; the merger's columns ordered patch by patch, so a block's four rows side by
//! side are its input. The columns rotate by a table of their own, after the rows' (`Op::cs2`).
//!
//! The residual stays F32 from the first norm to the last: the last block's passes F16's range.
//! So does its SwiGLU's output on some pictures, a product's F16 input: it is stored divided by a
//! power of two the weights give ([`crate::vision::pixtral::ff_scales`]), which the product undoes.
//! Everything else in F16 is a product of a normed row with one matrix: a few thousand at most.
//! The CPU tower is the oracle: the rows are close to its rows, not the same bits.

use std::os::raw::{c_int, c_void};

use super::glm5v::{Dims, Lin, Run, Scratch};
use super::{
    Build, CC_MAJOR, GELU, Kernel, OUT_F16, Op, Pinned, Rooms, Stream, TILE, Vector, Weights,
    cudaDeviceGetAttribute, cudaSetDevice, cudaStreamDestroy, ok, sm_count, values, vector,
};
use crate::vision::hold::MmprojMode;
use crate::vision::pixtral::{ROPE_THETA, break_row, column_scale, rows, with_breaks};
use crate::vision::qwen3vl::{Encoder, EncoderConfig, ImageEmbedding};
use crate::vision::share::{Caps, Turns};
use crate::vision::{Preprocessed, VisionError, VisionHparams};

/// The patches of a block's wide products at a time: whole tiles, so the bits are those of one
/// product over all of them. The largest picture's q, k and v alone took 284 MiB at once, more
/// than a loaded server has free. Where the scratch is in host memory all the same, an image takes
/// its patches at once: parts would only read more over the link.
pub(super) const STEP: usize = 8 * TILE;

struct Block {
    ln1: Vector,
    ln2: Vector,
    qkv: Lin,
    out: Lin,
    gate_up: Lin,
    down: Lin,
    /// What the SwiGLU's output is divided by to fit F16 ([`Encoder::ff_scale`]).
    ff_scale: f32,
}

/// Pixtral's tower on one GPU.
pub struct PixtralGpu {
    pub(super) cfg: EncoderConfig,
    pub(super) hp: VisionHparams,
    pub(super) device: i32,
    stream: *mut c_void,
    pub(super) weights: Weights,
    /// The patch kernel, `e` rows of `3 p p` padded to a multiple of 8.
    patch: Lin,
    pre_ln: Vector,
    blocks: Vec<Block>,
    input_norm: Vector,
    /// Rows of `4 e`: a block's four patches (its merge order) side by side.
    merger: Lin,
    mm1: Lin,
    mm2: Lin,
    /// The `[IMG_BREAK]` row.
    brk: Vec<f32>,
    n_ff: usize,
    pin_in: Pinned,
    pin_out: Pinned,
    pub(super) rooms: Rooms,
    /// The shares of the GPU to encode with, in turn ([`crate::vision::share`]).
    pub(super) turns: Turns,
    /// The share of the encode under way.
    caps: Caps,
}

// SAFETY: as `QwenGpu`: device / pinned allocations and a stream owned by the encoder, used by
// one thread at a time.
unsafe impl Send for PixtralGpu {}

/// The parts of `n` patches the wide products take, `step` at a time (`None`: all at once): each
/// one's first patch and its patches.
fn steps(n: usize, step: Option<usize>) -> impl Iterator<Item = (usize, usize)> {
    let step = step.unwrap_or(n.max(1));
    (0..n).step_by(step).map(move |i| (i, step.min(n - i)))
}

/// `rows` of `k` values (a `q` or `k` matrix: the outputs of heads of `d` values) with each
/// head's outputs `2 j` and `2 j + 1` moved to `j` and `j + d / 2`.
fn split_pairs(rows: &[f32], k: usize, d: usize) -> Vec<f32> {
    let half = d / 2;
    let mut out = Vec::with_capacity(rows.len());
    for head in rows.chunks(d * k) {
        for j in 0..d {
            let from = if j < half { 2 * j } else { 2 * (j - half) + 1 };
            out.extend_from_slice(&head[from * k..][..k]);
        }
    }
    out
}

/// The merger's rows of `4 e` values, from value by value (each value's four patches) to patch
/// by patch.
fn by_patch(rows: &[f32], e: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows.chunks(4 * e) {
        for q in 0..4 {
            out.extend((0..e).map(|c| row[4 * c + q]));
        }
    }
    out
}

/// `rows` of `from` values, each padded with zeros to `to`.
fn padded(rows: &[f32], from: usize, to: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() / from * to);
    for row in rows.chunks(from) {
        out.extend_from_slice(row);
        out.resize(out.len() + to - from, 0.0);
    }
    out
}

/// The (cos, sin) of `side` rows' angles, then of `side` columns', `d / 4` a position for heads
/// of `d` values: ggml's `ggml_rope_cache_init`, each angle the one before it times the same
/// factor, scaled for the columns.
fn rotation(side: usize, d: usize) -> Vec<f32> {
    let quarter = d / 4;
    let step = ROPE_THETA.powf(-2.0 / (d / 2) as f32);
    let mut cs = Vec::with_capacity(4 * side * quarter);
    for scale in [1.0, column_scale(d)] {
        for pos in 0..side {
            let mut theta = pos as f32;
            for _ in 0..quarter {
                cs.push((theta * scale).cos());
                cs.push((theta * scale).sin());
                theta *= step;
            }
        }
    }
    cs
}

impl PixtralGpu {
    pub(super) fn new(
        enc: &Encoder,
        device: usize,
        mode: MmprojMode,
    ) -> Result<Option<Self>, VisionError> {
        let c = enc.config().clone();
        let (e, d) = (c.n_embd, c.d_head());
        let pp3 = 3 * c.patch_size * c.patch_size;
        let ld = pp3.next_multiple_of(8);
        let mut major = 0;
        // SAFETY: plain device queries and the calling thread's current device.
        unsafe {
            ok(cudaSetDevice(device as c_int), "cudaSetDevice")?;
            ok(
                cudaDeviceGetAttribute(&mut major, CC_MAJOR, device as c_int),
                "cudaDeviceGetAttribute",
            )?;
        }
        let sms = sm_count(device)?;
        let shape = |name: &str| -> Result<(usize, usize), VisionError> {
            let s = enc.weight(&format!("{name}.weight"))?.shape();
            Ok((s[0] as usize, s.get(1).map_or(1, |&n| n as usize)))
        };
        let n_ff = shape("v.blk.0.ffn_gate")?.1;
        let mw = shape("mm.1")?.1;
        // Tensor cores (sm_70+), rows of a multiple of 8 halves (every GEMM's input).
        if major < 7 || [e, d, n_ff, mw].iter().any(|v| !v.is_multiple_of(8)) || c.merge != 2 {
            return Ok(None);
        }
        // Every matrix's width is the width of what feeds it (an mmproj's shapes are not
        // checked on load), before anything indexes by them.
        let mut want = vec![
            ("mm.patch_merger".to_string(), (4 * e, e)),
            ("mm.1".to_string(), (e, mw)),
            ("mm.2".to_string(), (mw, c.n_out)),
        ];
        for il in 0..c.n_layer {
            for (m, k, n) in [
                ("attn_q", e, e),
                ("attn_k", e, e),
                ("attn_v", e, e),
                ("attn_out", e, e),
                ("ffn_gate", e, n_ff),
                ("ffn_up", e, n_ff),
                ("ffn_down", n_ff, e),
            ] {
                want.push((format!("v.blk.{il}.{m}"), (k, n)));
            }
        }
        for (name, (k, n)) in want {
            let got = shape(&name)?;
            if got != (k, n) {
                return Err(VisionError::Unsupported(format!(
                    "`{name}`: {} x {}, not {n} x {k}",
                    got.1, got.0
                )));
            }
        }
        let kernel = values(enc.weight("v.patch_embd.weight")?)?;
        if kernel.len() != e * pp3 {
            return Err(VisionError::Unsupported(format!(
                "`v.patch_embd.weight`: {} values, not {e} x {pp3}",
                kernel.len()
            )));
        }
        let mut to = Build::default();
        let norm = |to: &mut Build, name: &str| -> Result<Vector, VisionError> {
            let t = enc.weight(&format!("{name}.weight"))?;
            if t.elements() as usize != e {
                return Err(VisionError::Unsupported(format!("`{name}`: width")));
            }
            vector(to, t)
        };
        let mut blocks = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let t = |s: &str| format!("v.blk.{il}.{s}");
            let m = |s: &str| values(enc.weight(&format!("{}.weight", t(s)))?);
            let mut qkv = split_pairs(&m("attn_q")?, e, d);
            qkv.extend(split_pairs(&m("attn_k")?, e, d));
            qkv.extend(m("attn_v")?);
            blocks.push(Block {
                ln1: norm(&mut to, &t("ln1"))?,
                ln2: norm(&mut to, &t("ln2"))?,
                qkv: Lin {
                    w: to.matrix(&qkv),
                    b: None,
                    n: 3 * e,
                    k: e,
                },
                out: Lin::one(&mut to, enc, &t("attn_out"))?,
                ff_scale: enc.ff_scale[il],
                gate_up: Lin::stacked(&mut to, enc, &[&t("ffn_gate"), &t("ffn_up")])?,
                down: Lin::one(&mut to, enc, &t("ffn_down"))?,
            });
        }
        let patch = Lin {
            w: to.matrix(&padded(&kernel, pp3, ld)),
            b: None,
            n: e,
            k: ld,
        };
        drop(kernel);
        let merger = Lin {
            w: to.matrix(&by_patch(
                &values(enc.weight("mm.patch_merger.weight")?)?,
                e,
            )),
            b: None,
            n: e,
            k: 4 * e,
        };
        let pre_ln = norm(&mut to, "v.pre_ln")?;
        let input_norm = norm(&mut to, "mm.input_norm")?;
        let mm1 = Lin::one(&mut to, enc, "mm.1")?;
        let mm2 = Lin::one(&mut to, enc, "mm.2")?;
        let hp = enc.hparams().clone();
        let max_px = hp.image_max_pixels as usize;
        let max_patches = max_px / (c.patch_size * c.patch_size);
        let mut pin_in = Pinned(std::ptr::null_mut(), 0);
        let mut pin_out = Pinned(std::ptr::null_mut(), 0);
        // The rotation's two tables: at most a row per two patches each (a grid is at least two
        // patches wide and high).
        pin_in.reserve((3 * max_px + max_patches * d / 2) * 4)?;
        pin_out.reserve(max_patches / 4 * c.n_out * 4)?;
        let stream = Stream::new()?;
        let rooms = Rooms::new(device as c_int, stream.0)?;
        let weights = Weights::new(to, mode, device, rooms.integrated, stream.0)?;
        Ok(Some(Self {
            weights,
            patch,
            pre_ln,
            blocks,
            input_norm,
            merger,
            mm1,
            mm2,
            brk: break_row(enc)?,
            n_ff,
            cfg: c,
            hp,
            device: device as i32,
            stream: stream.keep(),
            pin_in,
            pin_out,
            rooms,
            turns: Turns::new(sms),
            caps: Caps::default(),
        }))
    }

    /// What the scratch layout depends on.
    fn dims(&self) -> Dims {
        Dims {
            e: self.cfg.n_embd,
            heads: self.cfg.n_head,
            patch_k: self.patch.k,
            n_ff: self.n_ff,
            merger: self.merger.n,
            mw: self.mm1.n,
            // No SwiGLU in the projector: a block's four patches of pixels, which go where its
            // output would.
            mff: 4 * self.patch.k,
            n_out: self.cfg.n_out,
            step: Some(STEP),
        }
    }

    /// The scratch image `p` takes.
    pub(super) fn scratch_of(&self, p: &Preprocessed) -> usize {
        let (gx, gy) = (p.grid_w as usize, p.grid_h as usize);
        self.dims()
            .scratch(gx * gy, p.pixels.len(), gx.max(gy) * self.cfg.d_head())
            .total
    }

    /// The scratch any image the preprocessing gives can need (up to `image_max_pixels`).
    pub(super) fn scratch_bytes(&self) -> usize {
        let c = &self.cfg;
        self.dims()
            .scratch_bound(self.hp.image_max_pixels as usize, c.patch_size, c.d_head())
    }

    /// The tower's output for `p`; `alone`: nothing else runs on the GPU meanwhile.
    pub(super) fn encode(
        &mut self,
        p: &Preprocessed,
        alone: bool,
    ) -> Result<ImageEmbedding, VisionError> {
        self.encode_tapped(p, alone, None)
    }

    /// [`Self::encode`], and with `taps` each stage's rows as the CPU tower names them
    /// ([`crate::vision::pixtral`]'s `encode_tapped`), for tests: the stream is drained after
    /// each one.
    pub(super) fn encode_tapped(
        &mut self,
        p: &Preprocessed,
        alone: bool,
        mut taps: Option<&mut Vec<(String, Vec<f32>)>>,
    ) -> Result<ImageEmbedding, VisionError> {
        let c = self.cfg.clone();
        let (gx, gy) = (p.grid_w as usize, p.grid_h as usize);
        if gx % 2 != 0 || gy % 2 != 0 || gx == 0 || gy == 0 {
            return Err(VisionError::Dimensions);
        }
        let (w_px, h_px) = (p.width as usize, p.height as usize);
        // Within the pixel budget too, which the scratch is reserved for (`scratch_bytes`).
        if w_px != gx * c.patch_size
            || h_px != gy * c.patch_size
            || p.pixels.len() != 3 * w_px * h_px
            || w_px * h_px > self.hp.image_max_pixels as usize
        {
            return Err(VisionError::Dimensions);
        }
        let n = gx * gy;
        let (e, heads, d) = (c.n_embd, c.n_head, c.d_head());
        let kpad = n.next_multiple_of(8);
        let n_tok = n / 4;
        let n_out = c.n_out;
        let side = gx.max(gy);
        let cs = rotation(side, d);

        let in_bytes = (p.pixels.len() + cs.len()) * 4;
        let out_bytes = n_tok * n_out * 4;
        // SAFETY: the calling thread's current device.
        unsafe { ok(cudaSetDevice(self.device), "cudaSetDevice")? };
        self.caps = self.turns.next_caps(alone);
        let pin_in = self.pin_in.reserve(in_bytes)?;
        let pin_out = self.pin_out.reserve(out_bytes)?;
        // SAFETY: the pinned buffers hold at least these many bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(p.pixels.as_ptr(), pin_in.cast::<f32>(), p.pixels.len());
            std::ptr::copy_nonoverlapping(
                cs.as_ptr(),
                pin_in.cast::<f32>().add(p.pixels.len()),
                cs.len(),
            );
        }

        // In parts where that brings the scratch into VRAM, beside the weights brought there.
        let mut dims = self.dims();
        let parts = dims.scratch(n, p.pixels.len(), cs.len());
        self.weights.bring(parts.total, &self.rooms)?;
        if !self.rooms.fits(parts.total, parts.out - parts.s) {
            dims.step = None;
        }
        let Scratch {
            pix: o_pix,
            cs: o_cs,
            x: o_x,
            h: o_h,
            big: o_big,
            ff: o_ff,
            q: o_q,
            k: o_k,
            vt: o_vt,
            s: o_s,
            p: o_p,
            out: o_out,
            total,
            chunk,
        } = dims.scratch(n, p.pixels.len(), cs.len());

        // The host memory is made for the largest image with its patches at once.
        let largest = Dims {
            step: None,
            ..self.dims()
        }
        .scratch_bound(self.hp.image_max_pixels as usize, c.patch_size, d);
        // The scores and probabilities are one range, up to the rows' offset.
        let room = self.rooms.take(total, o_s..o_out, largest)?;
        let ptr = |o: usize| room.at(o);
        let run = Run {
            stream: self.stream,
            caps: self.caps,
            weights: &self.weights,
        };
        let result = (|| -> Result<(), VisionError> {
            // SAFETY: into the scratch from the pinned buffers, the pixels and the rotation
            // tables each to their own (aligned) offset; the padded values start as zeros, and
            // the residual too, which the first norm adds to.
            unsafe {
                let px_bytes = p.pixels.len() * 4;
                room.put(o_pix, pin_in, px_bytes)?;
                let table = pin_in.cast::<u8>().add(px_bytes).cast();
                room.put(o_cs, table, in_bytes - px_bytes)?;
                room.zero(o_vt, heads * d * kpad * 2)?;
                room.zero(o_x, n * e * 4)?;
            }
            let x = ptr(o_x).cast::<f32>();
            let h = ptr(o_h).cast::<u16>();
            let bigp = ptr(o_big);
            let ffp = ptr(o_ff);
            let (q, k, vt) = (
                ptr(o_q).cast::<u16>(),
                ptr(o_k).cast::<u16>(),
                ptr(o_vt).cast::<u16>(),
            );
            let geo = Op {
                n: n as i32,
                e: e as i32,
                heads: heads as i32,
                d: d as i32,
                gx: gx as i32,
                gy: gy as i32,
                p: c.patch_size as i32,
                w_px: w_px as i32,
                h_px: h_px as i32,
                kpad: kpad as i32,
                chunk: chunk as i32,
                eps: c.eps,
                // The SwiGLU has no clamp here.
                lim: f32::INFINITY,
                cs2: side as i32,
                ..Op::default()
            };
            let null = std::ptr::null::<f32>();
            let mut tap = |name: String, src: *mut c_void, count: usize, half: bool| match taps
                .as_deref_mut()
            {
                Some(t) => run.read_back(src, count, half).map(|v| t.push((name, v))),
                None => Ok(()),
            };
            let norm = |w: Vector| -> Result<(), VisionError> {
                let mut o = Op {
                    x,
                    w: self.weights.vector(w),
                    h0: h,
                    ..geo
                };
                run.rows(Kernel::Rms, n, &mut o)
            };

            // Patches (merge order, rows of ld), their products with the kernel, and the norm.
            let mut o = Op {
                x: ptr(o_pix).cast(),
                h0: ffp.cast(),
                ld: self.patch.k as i32,
                ..geo
            };
            run.launch(Kernel::Im2col, n, 256, &mut o)?;
            let w = self.weights.matrix(self.patch.w)?;
            for (i, m) in steps(n, dims.step) {
                // SAFETY: rows of the `n` patches', here and in the blocks' parts below.
                let (from, y) = unsafe { (ffp.cast::<u16>().add(i * self.patch.k), x.add(i * e)) };
                run.linear_at(&self.patch, w, 1.0, from.cast(), m, bigp, null, 0)?;
                let mut o = Op {
                    x: bigp.cast(),
                    w: self.weights.vector(self.pre_ln),
                    y,
                    n: m as i32,
                    ..geo
                };
                run.rows(Kernel::RmsAdd, m, &mut o)?;
            }
            tap("patches".into(), x.cast::<c_void>(), n * e, false)?;

            for (il, blk) in self.blocks.iter().enumerate() {
                norm(blk.ln1)?;
                let w = self.weights.matrix(blk.qkv.w)?;
                for (i, m) in steps(n, dims.step) {
                    // SAFETY: as above.
                    let from = unsafe { h.add(i * e) };
                    run.linear_at(&blk.qkv, w, 1.0, from.cast(), m, bigp, null, 0)?;
                    let mut o = Op {
                        x: bigp.cast(),
                        cs: ptr(o_cs).cast(),
                        h0: q,
                        h1: k,
                        h2: vt,
                        i0: i as i32,
                        cm: m as i32,
                        ..geo
                    };
                    run.launch(Kernel::Rope, m, 256, &mut o)?;
                }
                run.attend(&geo, q, k, vt, ptr(o_s), ptr(o_p), h)?;
                run.linear(&blk.out, h.cast(), n, x.cast(), x, 0)?;
                tap(format!("blk.{il}.attn"), x.cast::<c_void>(), n * e, false)?;
                norm(blk.ln2)?;
                let w = self.weights.matrix(blk.gate_up.w)?;
                for (i, m) in steps(n, dims.step) {
                    // SAFETY: as above.
                    let (from, to) =
                        unsafe { (h.add(i * e), ffp.cast::<u16>().add(i * self.n_ff)) };
                    run.linear_at(&blk.gate_up, w, 1.0, from.cast(), m, bigp, null, OUT_F16)?;
                    let mut o = Op {
                        h1: bigp.cast(),
                        h0: to,
                        n: m as i32,
                        e: self.n_ff as i32,
                        sfx: 1.0 / blk.ff_scale,
                        ..geo
                    };
                    run.rows(Kernel::SwigluClamp, m, &mut o)?;
                }
                run.linear_scaled(&blk.down, blk.ff_scale, ffp, n, x.cast(), x, 0)?;
                tap(format!("blk.{il}"), x.cast::<c_void>(), n * e, false)?;
            }
            // The merger: each block's four normed rows (merge order) are one row of 4 e.
            norm(self.input_norm)?;
            run.linear(&self.merger, h.cast(), n_tok, ffp, null, OUT_F16)?;
            tap("merger".into(), ffp, n_tok * e, true)?;
            run.linear(&self.mm1, ffp, n_tok, bigp, null, GELU | OUT_F16)?;
            tap("gelu".into(), bigp, n_tok * self.mm1.n, true)?;
            run.linear(&self.mm2, bigp, n_tok, ptr(o_out), null, 0)?;
            // SAFETY: into the pinned output buffer, which holds the rows.
            unsafe { room.fetch(pin_out, o_out, out_bytes) }
        })();
        let done = room.release();
        result?;
        ok(done, "the vision tower's stream")?;
        // SAFETY: the stream finished writing `out_bytes` into the pinned buffer.
        let data = unsafe { std::slice::from_raw_parts(pin_out.cast::<f32>(), n_tok * n_out) };
        if let Some(t) = taps {
            t.push(("out".into(), data.to_vec()));
        }
        let (nx, ny) = (gx / 2, gy / 2);
        Ok(ImageEmbedding {
            nx: rows(nx, ny),
            ny: 1,
            n_embd: n_out,
            data: with_breaks(data, nx, &self.brk),
        })
    }
}

impl Drop for PixtralGpu {
    fn drop(&mut self) {
        // SAFETY: our own stream, idle after every encode.
        unsafe {
            cudaSetDevice(self.device);
            let _ = self.weights.give_back();
            cudaStreamDestroy(self.stream);
        }
    }
}

#[cfg(test)]
mod tests;
