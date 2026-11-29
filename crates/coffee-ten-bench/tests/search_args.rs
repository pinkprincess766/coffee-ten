//! `search` argument errors: each rejected combination of modes says which flags clash, and
//! every message ends with the `search` usage. `search.rs` only checks that they are errors.
use coffee_ten_bench::BenchError;
use coffee_ten_bench::cli::MAX_N;
use coffee_ten_bench::search::{SEARCH_USAGE, parse_search_args};

#[track_caller]
fn assert_usage_error(extra: &[&str], first_line: &str) {
    let args = ["--n", "16", "--budget", "3"]
        .iter()
        .chain(extra)
        .map(|a| a.to_string());
    match parse_search_args(args) {
        Err(BenchError::Usage(msg)) => {
            assert_eq!(msg, format!("{first_line}\n{SEARCH_USAGE}"), "{extra:?}");
        }
        other => panic!("{extra:?}: expected a usage error, got {other:?}"),
    }
}

#[test]
fn mode_conflicts_name_the_clashing_flags() {
    assert_usage_error(
        &["--local", "--model-top", "2", "--from", "p.jsonl"],
        "--local and --model-top are different experiments",
    );
    assert_usage_error(
        &["--local"],
        "--local needs --from (the machine of the model)",
    );
    for extra in [&["--model-top", "2"][..], &["--from", "p.jsonl"]] {
        assert_usage_error(
            extra,
            "--model-top and --from (the machine of the model) go together",
        );
    }
    assert_usage_error(
        &["--replay", "t.jsonl", "--local", "--from", "p.jsonl"],
        "--replay currently supports random search only",
    );
    assert_usage_error(
        &[
            "--replay",
            "t.jsonl",
            "--model-top",
            "2",
            "--from",
            "p.jsonl",
        ],
        "--replay currently supports random search only",
    );
    assert_usage_error(
        &["--space", "v2", "--local", "--from", "p.jsonl"],
        "--space v2 currently supports random search/replay only",
    );
    assert_usage_error(
        &["--model-top", "0", "--from", "p.jsonl"],
        "--model-top must be at least 1",
    );
}

#[test]
fn value_errors_name_the_flag_and_the_value() {
    assert_usage_error(
        &["--seed", "-3"],
        "--seed needs a non-negative integer, got \"-3\"",
    );
    assert_usage_error(
        &["--model-top", "x", "--from", "p.jsonl"],
        "--model-top needs a non-negative integer, got \"x\"",
    );
    assert_usage_error(&["--samples", "0"], "--samples must be at least 1");
    assert_usage_error(&["--budget", "0"], "--budget must be at least 1");
    // A repeated flag keeps its last value, so this replaces the base `--n 16`.
    assert_usage_error(
        &["--n", &(MAX_N + 1).to_string()],
        &format!("--n must be in 1..={MAX_N}, got {}", MAX_N + 1),
    );
}

#[test]
fn replay_and_space_v2_alone_are_accepted() {
    let config = parse_search_args(
        [
            "--n", "16", "--budget", "3", "--replay", "t.jsonl", "--space", "v2",
        ]
        .map(str::to_string),
    )
    .unwrap();
    assert!(config.replay.is_some() && !config.local && config.model_top.is_none());
}
