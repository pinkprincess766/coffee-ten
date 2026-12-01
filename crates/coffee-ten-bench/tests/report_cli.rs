//! Command-line errors of `coffee-ten-bench report`.
use coffee_ten_bench::report;

const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/report.jsonl");

fn error(args: &[&str]) -> String {
    report::command(args.iter().map(|s| s.to_string()))
        .unwrap_err()
        .to_string()
}

#[test]
fn numeric_flag_errors_name_the_flag_and_the_value() {
    for flag in ["--top", "--seed", "--resamples"] {
        for value in ["abc", "-1", "1.5", "", "99999999999999999999999"] {
            let err = error(&[PATH, flag, value]);
            let expected = format!("report: {flag} needs a non-negative integer, got {value:?}\n");
            assert!(err.starts_with(&expected), "{flag} {value:?}: {err}");
            assert!(err.ends_with(report::USAGE), "{err}");
        }
    }
    for flag in ["--seed", "--resamples"] {
        let err = error(&["--compare", PATH, PATH, flag, "x"]);
        assert!(
            err.starts_with(&format!(
                "report: {flag} needs a non-negative integer, got \"x\""
            )),
            "{err}"
        );
    }
}

#[test]
fn valid_values_and_other_errors_are_unchanged() {
    assert!(
        report::command(
            [PATH, "--top", "1", "--seed", "0", "--resamples", "3"].map(str::to_string)
        )
        .is_ok()
    );
    // Zero parses but is refused as a command-line error, with the usage.
    for (args, message) in [
        (
            &[PATH, "--top", "0"][..],
            "report: --top must be positive\n",
        ),
        (
            &[PATH, "--resamples", "0"],
            "report: --resamples must be positive\n",
        ),
        (
            &["--compare", PATH, PATH, "--resamples", "0"],
            "report: --resamples must be positive\n",
        ),
    ] {
        let err = error(args);
        assert!(err.starts_with(message), "{args:?}: {err}");
        assert!(err.ends_with(report::USAGE), "{err}");
    }
    assert!(error(&[PATH, "--top"]).starts_with("report: --top needs a value\n"));
    assert!(
        error(&["--compare", PATH, PATH, "--top", "1"])
            .starts_with("report: unknown argument --top\n")
    );
}

#[test]
fn paired_without_compare_says_it_belongs_to_compare() {
    for args in [
        &[PATH, "--paired"][..],
        &[PATH, "--paired", "--top", "3"],
        &[PATH, "--top", "3", "--paired"],
    ] {
        let err = error(args);
        assert!(
            err.starts_with("report: --paired is only for report --compare\n"),
            "{args:?}: {err}"
        );
        assert!(err.ends_with(report::USAGE), "{err}");
    }
    assert!(
        report::command(
            ["--compare", PATH, PATH, "--paired", "--resamples", "3"].map(str::to_string)
        )
        .is_ok()
    );
}
