use super::*;
use crate::gguf::{GgufFile, GgufWriter, Value};
use crate::tokenizer::byte_to_char_table;

mod engine;

/// Every GPT-2-style pre-tokenizer expression, and Gemma 4.
const PRES: [&str; 10] = [
    "qwen2",
    "qwen35",
    "qwen4",
    "llama3",
    "llama4",
    "tekken",
    "tekken-num3",
    "deepseek-v3",
    "kimi-k2",
    "gemma4",
];

const TURN: &str = "<|im_start|>";
const PAD: &str = "<|pad|>";

/// Special tokens, some of which overlap or hold others.
const SPECIALS: [(&str, i32); 9] = [
    (TURN, 3),
    ("<|im_end|>", 3),
    (PAD, 3),
    ("<|", 4),
    ("|><|im", 4),
    ("<think>", 4),
    ("    ", 4),
    ("nk>ab", 4),
    ("<unk>", 2),
];

/// A vocabulary with every byte (Gemma 4: some characters and `<0xXX>`), merges and special
/// tokens.
fn tokenizer(pre: &str) -> Tokenizer {
    let gemma = pre == "gemma4";
    let mut tokens: Vec<(String, i32)> = if gemma {
        (0..256)
            .map(|b| (format!("<0x{b:02X}>"), 6))
            .chain((' '..='~').map(|c| (c.to_string().replace(' ', "▁"), 1)))
            .chain(["\n", "\n\n", "\n\n\n", "日", "本"].map(|t| (t.into(), 1)))
            .collect()
    } else {
        (byte_to_char_table().iter())
            .map(|c| (c.to_string(), 1))
            .collect()
    };
    let merges = [
        "Ġ t",
        "h e",
        "Ġt he",
        "Ġ a",
        "n d",
        "Ġa nd",
        "1 2",
        "12 3",
        "Ġ w",
        "o r",
        "Ġw or",
        "l d",
        "Ġ Ġ",
        "ĠĠ ĠĠ",
        ". Ċ",
        "Ċ Ċ",
        "a Ġ",
        ", Ġ",
        "æ Ĺ",
        "' s",
        "Ġ (",
        "d .",
        "e ,",
    ]
    .map(|m| match gemma {
        true => m.replace('Ġ', "▁").replace('Ċ', "\n"),
        false => m.into(),
    });
    tokens.extend(merges.iter().map(|m| (m.replacen(' ', "", 1), 1)));
    tokens.extend(SPECIALS.map(|(t, k)| (t.into(), k)));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vocab.gguf");
    let mut writer = GgufWriter::new();
    let id = |t: &str| tokens.iter().position(|(x, _)| x == t).unwrap() as u32;
    let model = if gemma { "gemma4" } else { "gpt2" };
    for (key, value) in [
        ("model", Value::String(model.into())),
        ("pre", Value::String(pre.into())),
        ("bos_token_id", Value::U32(id("<unk>"))),
        ("eos_token_id", Value::U32(id("<|im_end|>"))),
        ("add_bos_token", Value::Bool(pre.len().is_multiple_of(2))),
        ("add_eos_token", Value::Bool(pre == "llama3")),
        (
            "token_type",
            Value::Array(tokens.iter().map(|t| Value::I32(t.1)).collect()),
        ),
        (
            "merges",
            Value::Array(merges.iter().map(|m| Value::String(m.clone())).collect()),
        ),
        (
            "tokens",
            Value::Array(tokens.iter().map(|t| Value::String(t.0.clone())).collect()),
        ),
    ] {
        writer
            .set(&format!("tokenizer.ggml.{key}"), &value)
            .unwrap();
    }
    writer.write(&path).unwrap();
    Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
}

/// Random texts, from a fixed LCG.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = (self.0)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }

    fn piece(&mut self) -> String {
        const PIECES: [&str; 56] = [
            "the",
            " the",
            " and",
            "World",
            "HTTPServer",
            "it's",
            "'S",
            "'",
            "’s",
            "x",
            "12",
            "1234567",
            "٣",
            "½",
            ".",
            ",",
            "...",
            ", ",
            ". ",
            ".\n",
            "\n",
            "\n\n",
            "\r\n",
            "\t",
            " ",
            "  ",
            "/",
            " (",
            ")",
            "!?",
            "//\n",
            "_a",
            "é",
            "e\u{301}",
            "\u{300}",
            "\u{200b}",
            "\u{a0}",
            "\u{3000}",
            "\u{85}",
            "👍🏽",
            "👩\u{200d}💻",
            "日本語",
            "价格是",
            "。",
            "，",
            "、",
            "カー",
            "한국어",
            "<",
            "|>",
            "<|im_",
            "start|>",
            "nk>ab",
            "<think>",
            "\u{fdd0}",
            "\0",
        ];
        match self.below(24) {
            0 => " ".repeat(self.below(70)),
            1 => "\n".repeat(self.below(9)),
            2 => "7".repeat(self.below(40)),
            3 => "あ".repeat(self.below(60)),
            4 => SPECIALS[self.below(SPECIALS.len())].0.into(),
            _ => PIECES[self.below(PIECES.len())].into(),
        }
    }

    fn text(&mut self, pieces: usize) -> String {
        (0..pieces).map(|_| self.piece()).collect()
    }

    /// A place in `text` between two characters.
    fn place(&mut self, text: &str) -> usize {
        let mut at = self.below(text.len() + 1);
        while !text.is_char_boundary(at) {
            at -= 1;
        }
        at
    }
}

fn cache(limit: usize, chunk: usize) -> Arc<RecentPrompts> {
    Arc::new(RecentPrompts {
        chunk,
        ..Arc::into_inner(RecentPrompts::new(limit).unwrap()).unwrap()
    })
}

/// `text`'s ids through `cache` are those without it; how many chunks were found, and kept.
fn check(t: &Tokenizer, cache: &Arc<RecentPrompts>, text: &str) -> (usize, usize) {
    check_plain(t, cache, text, &[])
}

/// [`check`] with the special tokens spelled over `plain` read as text.
fn check_plain(
    t: &Tokenizer,
    cache: &Arc<RecentPrompts>,
    text: &str,
    plain: &[std::ops::Range<usize>],
) -> (usize, usize) {
    let mut chunks = (0, 0);
    for chat in [true, false] {
        let (want, none) = t.encode_prompt(text, chat, plain, None, Context::default());
        assert!(none.is_none());
        if chat {
            assert_eq!(want, t.encode_chat_text(text, plain));
        }
        let (got, seen) = t.encode_prompt(text, chat, plain, Some(cache), Context::default());
        assert_eq!(got, want, "{text:?}");
        if chat && let Some(seen) = seen {
            chunks = (seen.found, seen.chunks.len());
            seen.keep();
        }
    }
    chunks
}

/// The claim [`Cuts`] makes, at every place it allows in random plain text.
#[test]
fn text_can_be_cut_where_cuts_says() {
    for pre in PRES {
        let t = tokenizer(pre);
        let places = t.cuts.expect(pre);
        let mut r = Random(1509);
        let ids = |text: &str| {
            let (mut scratch, mut out) = (Scratch::default(), Vec::new());
            t.encode_text(text, &mut scratch, &mut out);
            assert!(!scratch.gave_up);
            out
        };
        let mut cuts = 0;
        for _ in 0..1500 {
            let text = r.text(12);
            let whole = ids(&text);
            let mut from = 0;
            while let Some(at) = places.next(&text, from) {
                let mut parts = ids(&text[..at]);
                parts.extend(ids(&text[at..]));
                assert_eq!(parts, whole, "{pre}: {text:?} at {at}");
                cuts += 1;
                from = at + 1;
            }
        }
        assert!(cuts > 500, "{pre}: {cuts}");
    }
}

#[test]
fn an_unknown_tokenizer_reads_every_prompt_whole() {
    assert_eq!(crate::tokenizer::cuts(r"\w+|\s+", false), None);
    let mut t = tokenizer("qwen35");
    let (cache, text) = (cache(1 << 20, 64), "some words. ".repeat(100));
    assert!(
        t.encode_recent(&text, &[], &cache, Context::default())
            .is_some()
    );
    t.cuts = None;
    assert!(
        t.encode_recent(&text, &[], &cache, Context::default())
            .is_none()
    );
}

/// Chats growing turn by turn, with special tokens anywhere, changed or cut short on the way.
#[test]
fn growing_chats_get_the_ids_of_the_whole_text() {
    for pre in PRES {
        let t = tokenizer(pre);
        let mut r = Random(9);
        let (mut found, mut kept) = (0, 0);
        for chunk in [1, 40, 300] {
            let cache = cache(1 << 20, chunk);
            for _ in 0..12 {
                let mut chat = String::new();
                for turn in 0..12 {
                    if r.below(3) > 0 {
                        chat += TURN;
                    }
                    let pieces = r.below(60);
                    chat += &r.text(pieces);
                    if r.below(6) == 0 && turn > 0 {
                        // Edited: something in, out or changed.
                        let (a, b) = (r.place(&chat), r.place(&chat));
                        let end = a.max(b).min(a.min(b) + 30);
                        let end = (end..=chat.len()).find(|&e| chat.is_char_boundary(e));
                        let new = r.piece();
                        chat.replace_range(a.min(b)..end.unwrap(), &new);
                    }
                    let (f, k) = check(&t, &cache, &chat);
                    (found, kept) = (found + f, kept + k);
                    // The prompt cut anywhere, as when a reply is written again.
                    let at = r.place(&chat);
                    check(&t, &cache, &chat[..at]);
                }
            }
        }
        // Most of what a growing chat holds was there the turn before.
        assert!(found * 2 > kept, "{pre}: {found} of {kept}");
    }
}

/// Only the new part is tokenized: with the default chunk, in a chat with turns and in one long
/// text without any.
#[test]
fn a_next_turn_finds_all_but_the_end() {
    for pre in PRES {
        let t = tokenizer(pre);
        for turn in [TURN, "\n"] {
            let cache = RecentPrompts::new(1 << 20).unwrap();
            let mut chat: String = (0..4000)
                .map(|i| match i % 40 {
                    0 => format!("{turn}user {i}"),
                    _ => format!(" word {i},"),
                })
                .collect();
            let (found, kept) = check(&t, &cache, &chat);
            assert!(found == 0 && kept >= 8, "{pre}: {found} of {kept}");
            chat += &format!("{turn}and more");
            assert_eq!(check(&t, &cache, &chat).0, kept, "{pre}");
        }
    }
}

/// A run of spaces past the regex's backtracking limit: read whole, as before.
#[test]
fn a_regex_that_gives_up_reads_the_whole_text() {
    let t = tokenizer("llama3");
    let cache = cache(1 << 30, 64);
    let text = format!(
        "{}{}x",
        "some words. ".repeat(20),
        " \u{a0}".repeat(700_000)
    );
    assert!(
        t.encode_recent(&text, &[], &cache, Context::default())
            .is_none()
    );
    assert!(cache.lock().map.is_empty());
}

/// The maps agree, and the bytes are what the entries hold.
fn sound(cache: &RecentPrompts) -> usize {
    let e = cache.lock();
    assert_eq!(e.map.len(), e.order.len());
    assert!(e.order.iter().all(|(used, k)| e.map[k].used == *used));
    let bytes: usize = e.map.values().map(|x| x.chunk.bytes()).sum();
    assert_eq!(e.bytes, bytes);
    // An entry is newer than those behind it, so none stays that cannot be found.
    for ((before, _), x) in &e.map {
        assert!(
            *before == 0
                || e.map
                    .values()
                    .any(|p| p.number == *before && p.used > x.used)
        );
    }
    assert!(e.bytes <= cache.limit, "{}", e.bytes);
    e.bytes
}

#[test]
fn the_least_recently_used_goes_first() {
    let t = tokenizer("qwen35");
    let chat = |i: usize| format!("{i} and the world. ").repeat(200);
    let cache = cache(100_000, 256);
    check(&t, &cache, &chat(0));
    let one = sound(&cache);
    let fit = 100_000 / one;
    assert!(fit >= 3, "{one}");
    for i in 1..3 * fit {
        check(&t, &cache, &chat(i));
        sound(&cache);
        // Used all along: still whole.
        let (found, kept) = check(&t, &cache, &chat(0));
        assert_eq!(found, kept, "after {i}");
    }
    assert_eq!(check(&t, &cache, &chat(1)).0, 0);
    // One prompt over the limit keeps its start.
    let long = "the world and more. ".repeat(20_000);
    check(&t, &cache, &long);
    assert!(sound(&cache) > 90_000);
    assert!(check(&t, &cache, &long).0 > 0);
    assert!(RecentPrompts::new(0).is_none());
}

/// Nothing is found but behind the same start, under the same control vector and pictures, and
/// only once its request was taken: what the KV prefix cache tells too.
#[test]
fn a_chunk_is_found_only_behind_the_same_start() {
    let t = tokenizer("qwen35");
    let cache = cache(1 << 20, 64);
    let secret = "the secret plan, in words. ".repeat(20);
    let pad = t.token_id(PAD).unwrap();
    let found = |text: &str, salt: &[u64], pictures: &[u64], keep: bool| {
        let context = Context {
            salt,
            pictures: Some((pad, pictures)),
        };
        let (ids, seen) = t.encode_recent(text, &[], &cache, context).unwrap();
        assert_eq!(ids, t.encode_with(text, false, true));
        let n = (seen.found, seen.chunks.len());
        if keep {
            seen.keep();
        }
        n
    };
    let first = format!("{}{TURN}{secret}", "system one. ".repeat(10));
    assert_eq!(found(&first, &[], &[], false).0, 0);
    let (n, all) = found(&first, &[], &[], true);
    assert_eq!(n, 0, "kept before the request was taken");
    assert_eq!(found(&first, &[], &[], false), (all, all));
    let other = format!("{}{TURN}{secret}", "system two. ".repeat(10));
    assert_eq!(found(&other, &[], &[], false).0, 0);
    assert_eq!(found(&secret, &[], &[], false).0, 0);
    // Another control vector.
    assert_eq!(found(&first, &[7], &[], false).0, 0);
    // Another picture: found up to it.
    let picture = format!("{secret}{PAD}{secret}");
    let (_, all) = found(&picture, &[], &[1], true);
    assert_eq!(found(&picture, &[], &[1], false).0, all);
    let n = found(&picture, &[], &[2], false).0;
    assert!(n > 0 && n < all, "{n} of {all}");
}

/// Text that spells a special token has other chunks than the token.
#[test]
fn special_tokens_are_part_of_a_chunk() {
    let chunk = Chunk {
        text: "<think>".into(),
        specials: [(0, 9)].into(),
        marks: [].into(),
        ids: [9].into(),
    };
    assert!(chunk.is("<think>", &[(0, 9)], &[]));
    assert!(!chunk.is("<think>", &[], &[]));
    assert!(!chunk.is("<think>", &[(0, 8)], &[]));
    assert!(!chunk.is("<think>", &[(0, 9)], &[1]));
}

/// Growing chats where the client spelled special tokens in some turns (#1500): those stay text
/// with the cache too, and a chunk with the token is not taken for one that spells it.
#[test]
fn spelled_tokens_stay_text() {
    for pre in PRES {
        let t = tokenizer(pre);
        let mut r = Random(1500);
        let (mut found, mut differ) = (0, 0);
        for chunk in [1, 40, 300] {
            let cache = cache(1 << 20, chunk);
            for _ in 0..12 {
                let (mut chat, mut plain) = (String::new(), Vec::new());
                for _ in 0..12 {
                    chat += TURN;
                    let start = chat.len();
                    let pieces = r.below(40);
                    chat += &r.text(pieces);
                    chat += SPECIALS[r.below(SPECIALS.len())].0;
                    match r.below(3) {
                        0 => {}
                        // A place no token reaches over.
                        1 => plain.push(start..start),
                        _ => plain.push(start..chat.len()),
                    }
                    // The same text both ways, on one cache.
                    found += check_plain(&t, &cache, &chat, &plain).0;
                    check(&t, &cache, &chat);
                    differ +=
                        usize::from(t.encode_chat_text(&chat, &plain) != t.encode_chat(&chat));
                }
            }
        }
        assert!(found > 0 && differ > 0, "{pre}: {found}, {differ}");
    }
}

/// Many requests at once on a cache too small for them.
#[test]
fn threads_share_a_small_cache() {
    let t = tokenizer("llama4");
    let cache = cache(60_000, 128);
    std::thread::scope(|s| {
        for i in 0..8 {
            let (t, cache) = (&t, &cache);
            s.spawn(move || {
                // Pairs of threads send the same chats.
                let mut r = Random(i / 2);
                for _ in 0..6 {
                    let mut chat = String::new();
                    for _ in 0..10 {
                        chat += TURN;
                        chat += &r.text(40);
                        check(t, cache, &chat);
                    }
                }
            });
        }
    });
    assert!(sound(&cache) > 0);
}

/// Long prompts, whose new chunks are tokenized on several threads.
#[test]
fn long_prompts_on_several_threads() {
    for pre in ["qwen35", "deepseek-v3", "gemma4"] {
        let t = tokenizer(pre);
        let cache = RecentPrompts::new(64 << 20).unwrap();
        let mut r = Random(3);
        let mut chat = String::new();
        for _ in 0..3 {
            while !chat.len().is_multiple_of(7) || chat.len() < 3 * parallel::MIN_BYTES {
                chat += TURN;
                chat += &r.text(200);
            }
            check(&t, &cache, &chat);
            chat += &r.text(20_000);
        }
    }
}

/// One pass over the text finds the special tokens that asking for each does.
#[test]
fn present_is_contains() {
    let t = tokenizer("qwen35");
    let short = ["<", "é", "", "\n", "ab", "abc", "é!"];
    let texts: Vec<&str> = (SPECIALS.iter().map(|s| s.0)).chain(short).collect();
    // A short list is searched for one by one, a long one in one pass.
    let more: Vec<String> = (0..200).map(|i| format!("<|more_{i}|>")).collect();
    let long: Vec<&str> = (texts.iter().copied())
        .chain(more.iter().map(String::as_str))
        .collect();
    let mut r = Random(77);
    for (n, texts) in (0..6000).zip([&texts, &long].into_iter().cycle()) {
        let starts = crate::tokenizer::present::Starts::new(texts.iter().copied());
        let mut text = r.text(n % 12);
        if n % 5 == 0 {
            text += &more[n % 200];
        }
        let want: Vec<u32> = (0..texts.len() as u32)
            .filter(|&i| text.contains(texts[i as usize]))
            .collect();
        assert_eq!(
            starts.present(&text, |i| texts[i as usize]),
            want,
            "{text:?}"
        );
    }
    assert_eq!(t.specials.len(), SPECIALS.len());
}
