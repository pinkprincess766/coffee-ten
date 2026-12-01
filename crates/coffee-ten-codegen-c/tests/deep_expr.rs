//! Expressions nested deeper than clang's bracket depth (256): graph -> loop IR -> C with
//! temporaries -> clang with the unchanged flags -> result, against the reference interpreter.

use std::path::PathBuf;

use coffee_ten_codegen_c::{BENCH_FLAGS, compile, compile_with_flags, emit_c};
use coffee_ten_interp::{Tensor, run_f32};
use coffee_ten_ir::{BinaryOp, Graph, NodeId, Shape, UnaryOp};
use coffee_ten_loop::{MAX_EXPR_NODES, lower};

const LEN: usize = 8;

/// `levels` ops over inputs `X` and `S`, cycling through every op but `exp` (whose libm
/// result is not exact), with the deep operand on the left and on the right.
fn deep_graph(levels: usize) -> (Graph, NodeId) {
    let mut g = Graph::new();
    let x = g.input("X", Shape::new(vec![LEN])).unwrap();
    let s = g.input("S", Shape::new(vec![LEN])).unwrap();
    let mut y = x;
    for level in 0..levels {
        y = match level % 7 {
            0 => g.unary(UnaryOp::Neg, y),
            1 => g.binary(BinaryOp::Add, y, s),
            2 => g.binary(BinaryOp::Sub, s, y),
            3 => {
                let c = g.constant(0.75);
                g.binary(BinaryOp::Mul, c, y)
            }
            4 => {
                let c = g.constant(1.25);
                g.binary(BinaryOp::Div, y, c)
            }
            5 => g.binary(BinaryOp::Max, s, y),
            _ => g.unary(UnaryOp::Relu, y),
        }
        .unwrap();
    }
    (g, y)
}

/// Inputs that do not add exactly in f32, some negative.
fn data(name: &str) -> Vec<f32> {
    let shift = if name == "X" { 0.3 } else { -0.45 };
    (0..LEN)
        .map(|n| (n as f32 - 3.0) * 0.37 + shift + 1.0 / 3.0)
        .collect()
}

fn run(
    compiled: &coffee_ten_codegen_c::CompiledKernel,
    kernel: &coffee_ten_loop::Kernel,
) -> Vec<f32> {
    let mut buffers: Vec<Vec<f32>> = kernel
        .buffers
        .iter()
        .map(|b| match b.name.as_str() {
            "X" | "S" => data(&b.name),
            _ => vec![f32::NAN; LEN],
        })
        .collect();
    let out = kernel.nests.last().unwrap().body.target.buffer;
    let mut refs: Vec<&mut [f32]> = buffers.iter_mut().map(|b| b.as_mut_slice()).collect();
    compiled.run(&mut refs).unwrap();
    buffers.swap_remove(out)
}

#[test]
fn a_400_level_expression_compiles_and_matches_the_interpreter_bit_for_bit() {
    let dir = TempDir::new("deep-400");
    let (graph, y) = deep_graph(400);
    let kernel = lower(&graph, y, "deep_expr_test").unwrap();
    let source = emit_c(&kernel).unwrap();
    // One parenthesis level per op: without temporaries clang would refuse this.
    assert!(source.contains("float ct_t0 = "), "{source}");
    let compiled = compile(&kernel, &dir.0).unwrap();
    let got = run(&compiled, &kernel);
    let x = Tensor::new(Shape::new(vec![LEN]), data("X")).unwrap();
    let s = Tensor::new(Shape::new(vec![LEN]), data("S")).unwrap();
    let want = run_f32(&graph, y, &[("X", &x), ("S", &s)]).unwrap();
    assert_eq!(got.len(), LEN);
    for (n, (got, want)) in got.iter().zip(want.data()).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "element {n}: {got} vs {want}"
        );
    }
    // The values are not all equal or zero, so the test does compare something.
    assert!(got.iter().any(|v| *v != got[0]));
}

#[test]
fn the_deepest_lowerable_chain_compiles_and_runs() {
    // Negations only: MAX_EXPR_NODES nodes, the input plus 999 negations, the deepest
    // expression lowering accepts.
    let dir = TempDir::new("deep-negs");
    let mut graph = Graph::new();
    let mut y = graph.input("X", Shape::new(vec![LEN])).unwrap();
    for _ in 0..MAX_EXPR_NODES - 1 {
        y = graph.unary(UnaryOp::Neg, y).unwrap();
    }
    let kernel = lower(&graph, y, "deep_negs_test").unwrap();
    let compiled = compile(&kernel, &dir.0).unwrap();
    let got = run(&compiled, &kernel);
    for (got, x) in got.iter().zip(data("X")) {
        assert_eq!(got.to_bits(), (-x).to_bits()); // an odd number of negations
    }
}

#[test]
fn a_deep_expression_also_builds_with_the_bench_flags() {
    // FMA contraction may round differently from the interpreter here, so only the build
    // and a finite result are checked.
    let dir = TempDir::new("deep-bench");
    let (graph, y) = deep_graph(400);
    let kernel = lower(&graph, y, "deep_expr_bench").unwrap();
    let compiled = compile_with_flags(&kernel, &dir.0, BENCH_FLAGS).unwrap();
    assert!(run(&compiled, &kernel).iter().all(|v| v.is_finite()));
}

/// A fresh cache dir, removed when dropped (also if the test panics).
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "coffee-ten-deep-expr-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create cache dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
