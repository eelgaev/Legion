use super::*;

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
