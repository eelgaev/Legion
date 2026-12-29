use super::*;
use serde_json::json;

/// Expressions written for the library's engine mean the same here.
#[test]
fn expressions_keep_their_meaning() {
    let same = r"(?i:'s|'t)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}]++[\r\n]*|\s+(?!\S)";
    assert_eq!(onig(same).unwrap(), same);
    assert_eq!(onig("^a$|[^$]").unwrap(), "(?m:^)a(?m:$)|[^$]");
    assert_eq!(onig(r"\h[\h]").unwrap(), "[0-9A-Fa-f][0-9A-Fa-f]");
    // A count behind which `+` is one repetition more, not a possessive one.
    assert_eq!(onig(r"\p{N}{3}+\z").unwrap(), r"(?:\p{N}{3})+\z");
    assert_eq!(onig("x(ab[c)]){2,}+").unwrap(), "x(?:(ab[c)]){2,})+");
    assert_eq!(onig("(?m:.)").unwrap(), "(?s:.)");
    assert_eq!(onig("[]a]").unwrap(), r"[\]a]");
    assert!(onig(r"\X").is_err() && onig("[[:alpha:]]").is_err());
    let words = compile(&onig(r"\w+").unwrap()).unwrap();
    assert_eq!(words.find("-a²\u{200d}b").unwrap().unwrap().as_str(), "a²");
}

/// Forms by the library's Unicode tables: a newer mark is not moved past another one.
#[test]
fn newer_characters_stay_where_they_are() {
    let nfc = [Change::Nfc];
    assert_eq!(change::apply(&nfc, "e\u{301}"), "é");
    assert_eq!(change::apply(&nfc, "q\u{301}\u{323}"), "q\u{323}\u{301}");
    // Of Unicode 10.
    assert_eq!(change::apply(&nfc, "b\u{301}\u{1DF9}"), "b\u{301}\u{1DF9}");
    assert_eq!(
        change::apply(&nfc, "e\u{301}\u{1DF9}e\u{301}"),
        "é\u{1DF9}é"
    );
}

/// "In front of the first word" goes by the first character's own place in the text: where it is
/// dropped, no word is the first one.
#[test]
fn the_front_of_a_text_is_where_it_was() {
    let read = |j: Json| change::read(Some(&j)).unwrap();
    let drop = json!({"type": "Replace", "pattern": {"Regex": "\\r"}, "content": ""});
    let prepend = json!({"type": "Prepend", "prepend": "_"});
    let wide = json!({"type": "Replace", "pattern": {"String": "a"}, "content": "xyz"});
    let some = json!({"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "});
    let strip = json!({"type": "Strip", "strip_left": true, "strip_right": true});
    for (j, text, new, front) in [
        (&drop, "\r\n", "\n", 0),
        (&drop, "\n\r", "\n", 1),
        (&prepend, "ab", "_ab", 2),
        (&wide, "ab", "xyzb", 3),
        // Several characters became one: it counts as the last of them.
        (&some, "  a", " a", 0),
        (&strip, " a", "a", 0),
        (&strip, "a ", "a", 1),
        (&json!({"type": "NFC"}), "e\u{301}a", "éa", 2),
        (&json!({"type": "NFKC"}), "ﬁa", "fia", 2),
    ] {
        let first = text.chars().next().unwrap().len_utf8();
        let (t, n) = change::apply_from(&read(j.clone()), text, first);
        assert_eq!((&*t, n), (new, front), "{text:?} by {j}");
    }
    let first = json!({"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": "\\n"}, "behavior": "Isolated"},
        {"type": "Metaspace", "replacement": "_", "prepend_scheme": "first", "split": false}]});
    let cuts = Cuts::read(Some(&first)).unwrap();
    for (front, want) in [(1, ["_\n", "b"]), (0, ["\n", "b"])] {
        let all = cuts.words(Cow::Borrowed("\nb"), front);
        let words: Vec<_> = all.iter().map(|w| &*w.text).collect();
        assert_eq!(words, want);
    }
}

/// A table with `a` and `ab`: the library takes the shortest beginning it knows, sentencepiece
/// itself (`longest`) the longest.
#[test]
fn a_table_is_read_from_the_shortest_or_the_longest() {
    use base64::Engine;
    let mut trie = vec![0u32; 769];
    let node = |at: usize, next: usize| ((at ^ next) as u32) << 10 | 1 << 8;
    trie[0] = 256 << 10;
    let (a, b) = (256 ^ usize::from(b'a'), 512 ^ usize::from(b'b'));
    trie[a] = node(a, 512) | u32::from(b'a');
    trie[512] = 1 << 31;
    trie[b] = node(b, 768) | u32::from(b'b');
    trie[768] = 1 << 31 | 2;
    let mut bytes = (trie.len() as u32 * 4).to_le_bytes().to_vec();
    bytes.extend(trie.iter().flat_map(|u| u.to_le_bytes()));
    bytes.extend(b"x\0y\0");
    let map = base64::engine::general_purpose::STANDARD.encode(bytes);
    let read = |longest: bool| {
        let n = json!({"type": "Precompiled", "precompiled_charsmap": map, "longest": longest});
        change::read(Some(&n)).unwrap()
    };
    assert_eq!(change::apply(&read(false), "abacé"), "xbxcé");
    assert_eq!(change::apply(&read(true), "abacé"), "yxcé");
}
