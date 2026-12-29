use super::*;

/// Qwen's placeholder repeats per image token; Gemma 4's too, between `<|image>` and
/// `<image|>`, its tokens starting after `<|image>`.
#[test]
fn placeholders_expand_to_image_tokens() {
    let qwen = Marks {
        pad: 9,
        open: None,
        close: None,
        line_break: None,
        layout: ImageLayout::MRope,
    };
    let (t, starts) = expand_tokens(&[1, 9, 2, 9], &qwen, &[(2, 1), (1, 3)]);
    assert_eq!(t, [1, 9, 9, 2, 9, 9, 9]);
    assert_eq!(starts, [1, 4]);
    let gemma = Marks {
        pad: 9,
        open: Some(7),
        close: Some(8),
        line_break: None,
        layout: ImageLayout::Sequential,
    };
    let (t, starts) = expand_tokens(&[1, 9, 2, 9], &gemma, &[(2, 1), (1, 3)]);
    assert_eq!(t, [1, 7, 9, 9, 8, 2, 7, 9, 9, 9, 8]);
    assert_eq!(starts, [2, 7]);
    assert_eq!(expand_tokens(&[1, 2], &gemma, &[]), (vec![1, 2], vec![]));
}

/// GLM-5.3-Flash (#1219): its template's `<|begin_of_image|><|image|><|end_of_image|>` keeps
/// its own marks and `<|image|>` repeats once per image token, positions one per token; with one
/// image and with two (text between them), each image's tokens start right after its
/// `<|begin_of_image|>`. A tokenizer without `<|image|>` is refused, and the architecture takes
/// the `glm5v` tower.
#[test]
fn glm_images_expand_between_their_marks() {
    use crate::gguf::{GgufFile, GgufWriter};
    let dir = tempfile::tempdir().unwrap();
    let vocab = |name: &str, user: &[&str]| {
        let path = dir.path().join(name);
        let mut w = GgufWriter::new();
        crate::model::qwen35::tiny::byte_tokenizer_with(&mut w, user, None).unwrap();
        w.write(&path).unwrap();
        Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
    };
    let tok = vocab(
        "glm.gguf",
        &["<|begin_of_image|>", "<|image|>", "<|end_of_image|>"],
    );
    let marks = Marks::of(Projector::Glm5v, &tok).unwrap();
    let id = |t: &str| tok.token_id(t).unwrap();
    let (open, pad, close) = (
        id("<|begin_of_image|>"),
        id("<|image|>"),
        id("<|end_of_image|>"),
    );
    assert_eq!(
        marks,
        Marks {
            pad,
            open: None,
            close: None,
            line_break: None,
            layout: ImageLayout::Sequential,
        }
    );
    let image = "<|begin_of_image|><|image|><|end_of_image|>";
    let one = tok.encode_with(&format!("a{image}b"), false, true);
    assert_eq!(one, [u32::from(b'a'), open, pad, close, u32::from(b'b')]);
    let (t, starts) = expand_tokens(&one, &marks, &[(3, 2)]);
    let mut want = vec![u32::from(b'a'), open];
    want.extend([pad; 6]);
    want.extend([close, u32::from(b'b')]);
    assert_eq!(t, want);
    assert_eq!(starts, [2]);
    let two = tok.encode_with(&format!("{image}c{image}"), false, true);
    let (t, starts) = expand_tokens(&two, &marks, &[(2, 1), (1, 3)]);
    let c = u32::from(b'c');
    assert_eq!(t, [open, pad, pad, close, c, open, pad, pad, pad, close]);
    assert_eq!(starts, [1, 6]);
    let err = Marks::of(Projector::Glm5v, &vocab("plain.gguf", &[])).unwrap_err();
    assert!(err.contains("<|image|>"), "{err}");
    assert_eq!(projector_of(GLM_ARCH), Some(Projector::Glm5v));
}

/// Pixtral (#1489): one `[IMG]` a picture becomes its lines of `[IMG]` with `[IMG_BREAK]` between
/// them and `[IMG_END]` after the last; the rows the tower gives cover the breaks, not the end. A
/// tokenizer without one of the three is refused with its name; the tower goes with any language
/// model that has no other one.
#[test]
fn pixtral_images_expand_line_by_line() {
    use crate::gguf::{GgufFile, GgufWriter};
    let dir = tempfile::tempdir().unwrap();
    let vocab = |user: &[&str]| {
        let path = dir.path().join(format!("{}.gguf", user.len()));
        let mut w = GgufWriter::new();
        crate::model::qwen35::tiny::byte_tokenizer_with(&mut w, user, None).unwrap();
        w.write(&path).unwrap();
        Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
    };
    let tok = vocab(&["[IMG]", "[IMG_BREAK]", "[IMG_END]"]);
    let marks = Marks::of(Projector::Pixtral, &tok).unwrap();
    let [i, b, e] = ["[IMG]", "[IMG_BREAK]", "[IMG_END]"].map(|t| tok.token_id(t).unwrap());
    assert_eq!(marks.layout, ImageLayout::Sequential);
    let (t, starts) = expand_tokens(&[1, i, 2, i, i], &marks, &[(3, 2), (2, 1), (1, 3)]);
    let want = [1, i, i, i, b, i, i, i, e, 2, i, i, e, i, b, i, b, i, e];
    assert_eq!(t, want);
    assert_eq!(starts, [1, 10, 13]);
    for (user, missing) in [
        (&[][..], "[IMG]"),
        (&["[IMG]"], "[IMG_END]"),
        (&["[IMG]", "[IMG_END]"], "[IMG_BREAK]"),
    ] {
        let err = Marks::of(Projector::Pixtral, &vocab(user)).unwrap_err();
        assert!(err.ends_with(missing), "{err}");
    }
    assert!(check_pair("some-other-model", Projector::Pixtral).is_ok());
    assert!(check_pair("some-other-model", Projector::Qwen3vl).is_err());
    assert!(check_pair(GEMMA_ARCH, Projector::Pixtral).is_err());
    assert!(check_pair(GEMMA_ARCH, Projector::Gemma4v).is_ok());
}

/// Image keys sit above any vocabulary, differ between the tokens of an image and between
/// images, and are the same for the same image.
#[test]
fn image_keys_tell_images_apart() {
    let a: Vec<u32> = (0..300).map(|i| image_key(1, i)).collect();
    let b: Vec<u32> = (0..300).map(|i| image_key(2, i)).collect();
    assert!(a.iter().chain(&b).all(|&k| k >= 0x8000_0000));
    let mut distinct = a.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), a.len());
    assert!(a.iter().zip(&b).all(|(x, y)| x != y));
    assert_eq!(a, (0..300).map(|i| image_key(1, i)).collect::<Vec<_>>());
}

/// The row cache finds an image by its hash and grid, drops the least recently used images to
/// stay within its bytes, and skips one larger than all of them.
#[test]
fn row_cache_keeps_recent_images_within_its_bytes() {
    let rows = |n: usize, v: f32| -> Arc<[f32]> { vec![v; n].into() };
    let mut c = RowCache::default();
    c.put(1, 2, 2, rows(4, 1.0), 32);
    c.put(2, 2, 2, rows(4, 2.0), 32);
    assert_eq!(c.get(1, 2, 2).unwrap()[0], 1.0);
    assert!(c.get(1, 4, 1).is_none(), "another grid is another image");
    // 1 was used last, so 2 goes.
    c.put(3, 2, 2, rows(4, 3.0), 32);
    assert!(c.get(2, 2, 2).is_none());
    assert_eq!(c.get(3, 2, 2).unwrap()[0], 3.0);
    assert_eq!(c.get(1, 2, 2).unwrap()[0], 1.0);
    assert_eq!(c.bytes, 32);
    c.put(4, 4, 4, rows(16, 4.0), 32);
    assert!(c.get(4, 4, 4).is_none());
    assert_eq!(c.bytes, 32);
}

/// Nemotron 3.5 Bolt's prompts (#1220, Gemma 4's marks and sequential positions) with one and
/// two images: each placeholder becomes `<|image>`, the image's tokens, `<image|>`; every token
/// sits at its own index; image tokens read their tower rows and the padding token's (0)
/// per-layer embedding row, as llama.cpp's image batches, and every other token (the marks
/// too) its own; a prompt chunk that starts past the first image reads the same rows.
#[test]
fn gemma_image_tokens_with_one_and_two_images() {
    use crate::model::core::{Logits, SeqInput};
    // Illustrative ids: the image placeholder, its open and close marks.
    let (pad, open, close) = (258_880, 255_999, 256_000);
    let marks = Marks {
        pad,
        open: Some(open),
        close: Some(close),
        line_break: None,
        layout: ImageLayout::Sequential,
    };
    let n_embd = 2;
    let image = |start: usize, nx: usize, ny: usize, v: f32| ImageSpan {
        start,
        nx,
        ny,
        rows: vec![v; nx * ny * n_embd].into(),
    };
    for grids in [&[(3, 2)][..], &[(3, 2), (2, 2)]] {
        let prompt: Vec<u32> = if grids.len() == 1 {
            vec![2, 105, pad, 50, 51]
        } else {
            vec![2, 105, pad, 50, pad, 51]
        };
        let (tokens, starts) = expand_tokens(&prompt, &marks, grids);
        let mut want = vec![2, 105, open];
        want.extend([pad; 6]);
        want.extend([close, 50]);
        if grids.len() == 2 {
            want.extend([open, pad, pad, pad, pad, close]);
        }
        want.push(51);
        assert_eq!(tokens, want);
        assert_eq!(
            starts,
            if grids.len() == 1 {
                vec![3]
            } else {
                vec![3, 12]
            }
        );
        let spans = (starts.iter().zip(grids))
            .enumerate()
            .map(|(k, (&s, &(nx, ny)))| image(s, nx, ny, k as f32 + 1.0))
            .collect();
        let media = Media::with_layout(spans, n_embd, marks.layout);
        assert_eq!(media, Media::sequential(media.spans().to_vec(), n_embd));
        let seq = |n_past: usize| SeqInput {
            tokens: &tokens[n_past..],
            n_past,
            blocks: &[],
            ring: 0,
            logits: Logits::Last,
            media: Some(&media),
            tree: None,
        };
        let rows: Vec<usize> = crate::model::gemma4::ple_rows(&seq(0)).collect();
        for (i, (&t, &r)) in tokens.iter().zip(&rows).enumerate() {
            assert_eq!(media.rope(i), [i as i32, i as i32, i as i32, 0]);
            if t == pad {
                assert_eq!(r, 0, "image token {i}");
                let k = (starts.iter().rposition(|&s| s <= i).unwrap() + 1) as f32;
                assert_eq!(media.row(i), Some(&[k, k][..]), "token {i}");
            } else {
                assert_eq!(r, t as usize, "token {i}");
                assert_eq!(media.row(i), None, "token {i}");
            }
        }
        let later: Vec<usize> = crate::model::gemma4::ple_rows(&seq(5)).collect();
        assert_eq!(later, rows[5..]);
        // Text only: every token's own row, as before.
        let text = SeqInput {
            media: None,
            ..seq(0)
        };
        let own: Vec<usize> = crate::model::gemma4::ple_rows(&text).collect();
        assert_eq!(own, tokens.iter().map(|&t| t as usize).collect::<Vec<_>>());
    }
}

/// #1488: in the default mode a tower without a host copy keeps its weights in VRAM before the
/// CPU gets it; a mode asked for is not swapped for another.
#[test]
fn a_tower_without_a_host_copy_stays_in_vram() {
    use MmprojMode::{Ram, Swap, Vram};
    let tried = |mode, works: &[MmprojMode]| {
        let mut asked = Vec::new();
        let got = first_that_loads(mode, |m| {
            asked.push(m);
            let ok = works.contains(&m);
            ok.then_some(Some(m)).ok_or(format!("no {}", m.name()))
        });
        (got, asked)
    };
    assert_eq!(tried(Swap, &[Swap, Vram]), (Ok(Swap), vec![Swap]));
    assert_eq!(tried(Swap, &[Vram]), (Ok(Vram), vec![Swap, Vram]));
    let (got, asked) = tried(Swap, &[]);
    assert_eq!(asked, [Swap, Vram]);
    let why = got.unwrap_err();
    assert!(why.contains("no swap") && why.contains("no vram"), "{why}");
    assert_eq!(tried(Ram, &[Vram]), (Err("no ram".into()), vec![Ram]));
    assert_eq!(tried(Vram, &[]), (Err("no vram".into()), vec![Vram]));
    // Kernels that do not take the tower take it in no mode.
    let mut asked = 0;
    let got = first_that_loads(Swap, |_| {
        asked += 1;
        Ok::<Option<()>, String>(None)
    });
    assert!(got.is_err() && asked == 1);
}

/// #1488: without a CUDA GPU the CPU runs the tower in `swap` and `cpu`; `ram` and `vram` never
/// fall back to it.
#[test]
fn a_mode_asked_for_needs_a_gpu() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mmproj.gguf");
    let kind = crate::vision::tiny::GEMMA_31B;
    crate::vision::tiny::write_gemma4v_as(&path, 24, 11, kind).unwrap();
    for (mode, runs) in [
        (MmprojMode::Swap, true),
        (MmprojMode::Cpu, true),
        (MmprojMode::Ram, false),
        (MmprojMode::Vram, false),
    ] {
        let enc = Encoder::load(&path, crate::ggml::Backend::cpu().unwrap()).unwrap();
        match Tower::place(enc, None, mode) {
            Ok(t) => assert!(runs && t.mode() == MmprojMode::Cpu),
            Err(e) => assert!(!runs && e.contains(mode.name()), "{e}"),
        }
    }
}

/// Rows with a NaN or an infinity end the request; they never reach the row cache or the KV.
#[test]
fn rows_that_are_not_finite_are_an_error() {
    let rows = |bad: f32| ImageEmbedding {
        nx: 3,
        ny: 1,
        n_embd: 2,
        data: vec![0.0, 1.0, 2.0, bad, 4.0, 5.0],
    };
    assert_eq!(finite(rows(3.0)).unwrap(), rows(3.0));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let e = finite(rows(bad)).unwrap_err().to_string();
        assert!(e.contains("row 1 of 3"), "{e}");
    }
}
