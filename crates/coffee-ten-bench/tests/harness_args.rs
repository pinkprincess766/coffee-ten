//! Harness argument errors name the flag and the offending value and end with the usage;
//! `cli.rs` only checks that they are errors.
use coffee_ten_bench::cli::{MAX_N, USAGE};
use coffee_ten_bench::{BenchError, parse_args};

#[track_caller]
fn assert_usage_error(args: &[&str], first_line: &str) {
    match parse_args(args.iter().map(|a| a.to_string())) {
        Err(BenchError::Usage(msg)) => {
            assert_eq!(msg, format!("{first_line}\n{USAGE}"), "{args:?}");
        }
        other => panic!("{args:?}: expected a usage error, got {other:?}"),
    }
}

#[test]
fn errors_name_the_flag_and_the_value() {
    let base = ["--kernel", "matmul", "--n", "8", "--variant", ""];
    let with = |extra: &[&'static str]| -> Vec<&'static str> {
        base.iter().copied().chain(extra.iter().copied()).collect()
    };
    assert_usage_error(
        &["--kernel", "conv", "--n", "8", "--variant", ""],
        "unknown kernel \"conv\", expected matmul or relu-matmul-bias",
    );
    assert_usage_error(
        &["--kernel", "matmul", "--n", "-1", "--variant", ""],
        "--n needs a non-negative integer, got \"-1\"",
    );
    assert_usage_error(
        &with(&["--samples", "1.5"]),
        "--samples needs a non-negative integer, got \"1.5\"",
    );
    assert_usage_error(
        &with(&["--min-sample-ms", "ten"]),
        "--min-sample-ms needs a non-negative integer, got \"ten\"",
    );
    assert_usage_error(
        &with(&["--seed", ""]),
        "--seed needs a non-negative integer, got \"\"",
    );
    assert_usage_error(&with(&["--bogus", "1"]), "unknown argument --bogus");
    assert_usage_error(&with(&["--samples", "0"]), "--samples must be at least 1");
}

#[test]
fn range_and_required_flag_errors_say_what_is_expected() {
    assert_usage_error(
        &["--kernel", "matmul", "--n", "0", "--variant", ""],
        &format!("--n must be in 1..={MAX_N}, got 0"),
    );
    let too_big = (MAX_N + 1).to_string();
    assert_usage_error(
        &["--kernel", "matmul", "--n", &too_big, "--variant", ""],
        &format!("--n must be in 1..={MAX_N}, got {too_big}"),
    );
    assert_usage_error(&["--n", "8", "--variant", ""], "--kernel is required");
    assert_usage_error(&["--kernel", "matmul", "--variant", ""], "--n is required");
    assert_usage_error(
        &["--kernel", "matmul", "--n", "8"],
        "at least one --variant is required",
    );
}

#[test]
fn quick_replaces_a_zero_sample_count() {
    // `--quick` replaces `--samples`, so `--samples 0 --quick` is valid: 3 samples.
    let config = parse_args(
        [
            "--kernel",
            "matmul",
            "--n",
            "8",
            "--variant",
            "",
            "--samples",
            "0",
            "--quick",
        ]
        .map(str::to_string),
    )
    .unwrap();
    assert_eq!(config.samples, coffee_ten_bench::cli::QUICK_SAMPLES);
}
