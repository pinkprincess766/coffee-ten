//! A bad `--space` value is a usage error like any other: `search` and `curve` print their
//! usage after it, as `space` already does (`tests/space_args.rs`).
use std::process::Command;

use coffee_ten_bench::{curves, search::SEARCH_USAGE};

fn stderr_and_code(args: &[&str]) -> (String, Option<i32>) {
    let out = Command::new(env!("CARGO_BIN_EXE_coffee-ten-bench"))
        .args(args)
        .output()
        .unwrap();
    assert!(out.stdout.is_empty(), "{args:?}");
    (String::from_utf8(out.stderr).unwrap(), out.status.code())
}

#[test]
fn search_prints_its_usage_after_a_bad_space() {
    for value in ["v3", "V2", ""] {
        let (stderr, code) =
            stderr_and_code(&["search", "--n", "8", "--budget", "1", "--space", value]);
        assert_eq!(code, Some(2), "{value:?}");
        assert_eq!(
            stderr,
            format!("error: --space must be v1 or v2, got {value:?}\n{SEARCH_USAGE}\n")
        );
    }
}

#[test]
fn curve_prints_its_usage_after_a_bad_space() {
    let (stderr, code) = stderr_and_code(&[
        "curve", "--n", "8", "--budget", "1", "--replay", "t.jsonl", "--space", "v3",
    ]);
    assert_eq!(code, Some(2));
    assert_eq!(
        stderr,
        format!(
            "error: curve: --space must be v1 or v2, got \"v3\"\n{}\n",
            curves::USAGE
        )
    );
}
