use std::io::Cursor;

use legion::server::setup::Weights;

use super::*;

fn file(setup: &Setup) -> Submission {
    super::super::draft(setup, None, None, None, None).unwrap()
}

fn setup() -> Setup {
    let mut s = Setup::default();
    s.machine.name = "RTX 4090".into();
    s.model.file = "a-Q4_0.gguf".into();
    s
}

/// Runs the questions with `typed` as the answers; what they printed.
fn answer(f: &mut Submission, s: &Setup, known: &mut Answers, typed: &str) -> String {
    let mut a = Asker {
        input: Cursor::new(typed.to_string()),
        output: Vec::new(),
    };
    fill(f, s, known, Some(&mut a)).unwrap();
    String::from_utf8(a.output).unwrap()
}

#[test]
fn asks_for_what_is_missing_and_keeps_it() {
    let s = setup();
    let (mut f, mut known) = (file(&s), Answers::default());
    // A name without a slash and a speed that is no number are asked again.
    let typed = "wrong\nunsloth/A-GGUF\nDDR5\nfast\n6000\n\n\nmy note\n";
    let out = answer(&mut f, &s, &mut known, typed);
    assert_eq!(f.model, "unsloth/A-GGUF");
    assert_eq!(f.machine.ram_type.as_deref(), Some("DDR5"));
    assert_eq!((f.machine.ram_mts, &f.machine.cooling), (Some(6000), &None));
    // Enter keeps the proposed title.
    assert_eq!(f.title, "a Q4_0 on RTX 4090");
    assert_eq!(f.description, "my note");
    assert!(out.contains("Title (Enter: a Q4_0 on RTX 4090)"), "{out}");
    // Known now, an empty answer too: the second time only the result's own questions come.
    assert_eq!(known.cooling.as_deref(), Some(""));
    let mut again = file(&s);
    let out = answer(&mut again, &s, &mut known, "unsloth/A-GGUF\nMine\n\n");
    assert!(!out.contains("DDR4") && !out.contains("Cooling"), "{out}");
    assert_eq!(again.title, "Mine");
    assert_eq!(again.machine.ram_mts, Some(6000));
}

#[test]
fn asks_nothing_the_server_knows() {
    let mut s = setup();
    s.model.name = "unsloth/A-GGUF".into();
    s.drafter = Some(Weights {
        name: "unsloth/D-GGUF".into(),
        ..Default::default()
    });
    s.machine.ram_type = Some("LPDDR5".into());
    s.machine.ram_mts = Some(8533);
    let (mut f, mut known) = (file(&s), Answers::default());
    f.title = "Given".into();
    let out = answer(&mut f, &s, &mut known, "\n\n");
    assert!(out.starts_with("Cooling"), "{out}");
    assert_eq!((known.ram_type, known.ram_mts), (None, None));
    assert_eq!(f.machine.ram_mts, Some(8533));
}

#[test]
fn private_answers_are_asked_again() {
    let s = setup();
    let mut f = file(&s);
    f.model = "a/b".into();
    let mut known = Answers {
        ram_type: Some(String::new()),
        ram_mts: Some(0),
        cooling: None,
    };
    let typed = "/home/john\nair\nbox at 10.0.0.1\nFine\nsee /mnt/x\n\n";
    let out = answer(&mut f, &s, &mut known, typed);
    assert_eq!(f.machine.cooling.as_deref(), Some("air"));
    assert_eq!((f.title.as_str(), f.description.as_str()), ("Fine", ""));
    assert!(
        out.contains("an address") && out.contains("a path"),
        "{out}"
    );
}

#[test]
fn without_a_terminal_nothing_is_asked() {
    let s = setup();
    let none: Option<&mut Asker<Cursor<String>, Vec<u8>>> = None;
    let e = fill(&mut file(&s), &s, &mut Answers::default(), none).unwrap_err();
    assert!(e.to_string().contains("--hf-name"), "{e}");
    let mut f = file(&s);
    f.model = "a/b".into();
    let mut known = Answers {
        ram_mts: Some(3200),
        ..Default::default()
    };
    let none: Option<&mut Asker<Cursor<String>, Vec<u8>>> = None;
    fill(&mut f, &s, &mut known, none).unwrap();
    assert_eq!((f.machine.ram_mts, f.machine.ram_type), (Some(3200), None));
    assert_eq!(f.title, "a Q4_0 on RTX 4090");
}

/// Two servers with the same GPU keep their own answers.
#[test]
fn servers_are_told_apart() {
    let pc = |cpu: &str| Machine {
        name: "RTX 4090".into(),
        cpu: Some(cpu.into()),
        ram_gb: Some(64),
        ..Default::default()
    };
    let (a, b) = (pc("Intel Core i7-3770"), pc("AMD Ryzen 9 7950X3D"));
    let here = "http://127.0.0.1:8090";
    assert_eq!(
        profile(here, &a),
        "RTX 4090, Intel Core i7-3770, 64 GB, at 127.0.0.1:8090"
    );
    assert_eq!(profile(here, &a), profile("http://127.0.0.1:8090/v1/", &a));
    assert_ne!(profile(here, &a), profile(here, &b));
    assert_ne!(profile(here, &a), profile("http://other:8090", &a));
    // A login in the address is not written down.
    assert!(!profile("http://me:secret@box:1", &a).contains("secret"));
}

#[test]
fn answers_used_again_are_shown() {
    let a = Answers {
        ram_type: Some("DDR5".into()),
        ram_mts: Some(0),
        cooling: Some("air".into()),
    };
    assert_eq!(a.shown().as_deref(), Some("memory DDR5, cooling air"));
    let nothing = Answers {
        ram_type: Some(String::new()),
        ..Default::default()
    };
    assert_eq!(nothing.shown(), None);
}

#[test]
fn the_kept_file_reads_back() {
    let mut k = Known::default();
    let a = Answers {
        ram_type: Some("DDR4".into()),
        ram_mts: Some(0),
        cooling: None,
    };
    k.machine.insert("AC922, 4x V100 16GB".into(), a);
    let text = toml::to_string(&k).unwrap();
    assert_eq!(toml::from_str::<Known>(&text).unwrap(), k);
}
