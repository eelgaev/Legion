use super::*;
use crate::cli::Command;

/// Every example of both texts parses as a `bench` command.
#[test]
fn the_examples_parse() {
    let examples: Vec<&str> = [SHORT, LONG]
        .iter()
        .flat_map(|text| text.lines())
        .map(str::trim)
        .filter(|line| line.starts_with("legion bench "))
        .collect();
    assert_eq!(examples.len(), 12, "{examples:?}");
    for line in examples {
        let cli = crate::cli::try_parse(line.split_whitespace())
            .unwrap_or_else(|e| panic!("{line}: {e}"));
        assert!(matches!(cli.command, Command::Bench(_)), "{line}");
    }
}

/// The texts fit a terminal without wrapping, and name every workload.
#[test]
fn the_texts_are_narrow_and_complete() {
    use clap::ValueEnum;
    for line in [ABOUT, SHORT, LONG].iter().flat_map(|text| text.lines()) {
        assert!(line.chars().count() <= 95, "{line}");
    }
    for w in super::super::Workload::value_variants() {
        let value = w.to_possible_value().unwrap();
        let name = format!("\n  {} ", value.get_name());
        assert!(ABOUT.contains(&name), "{name}");
    }
}
