//! Dump real coffee-ten evaluation, lowering/CSE, and C temps for conformance.

use std::env;
use std::fs;

use coffee_ten_codegen_c::emit_c;
use coffee_ten_interp::{run_f32, Tensor};
use coffee_ten_ir::{BinaryOp, Graph, NodeId, Shape, UnaryOp};
use coffee_ten_loop::{lower, BinaryOp as LoopBinary, Expr, UnaryOp as LoopUnary};

struct Case {
    name: String,
    nodes: Vec<NodeSpec>,
    output: usize,
    env: Vec<(usize, i32)>,
}

enum NodeSpec {
    Input(String),
    Const(i32),
    Unary(String, usize),
    Binary(String, usize, usize),
}

fn parse_cases(text: &str) -> Result<Vec<Case>, String> {
    let mut cases = Vec::new();
    let mut cur: Option<Case> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["case", name] => {
                if cur.is_some() {
                    return Err(format!("case {name}: previous case not ended"));
                }
                cur = Some(Case {
                    name: (*name).to_string(),
                    nodes: Vec::new(),
                    output: 0,
                    env: Vec::new(),
                });
            }
            ["end"] => {
                let case = cur.take().ok_or_else(|| "end without case".to_string())?;
                cases.push(case);
            }
            ["input", name] => {
                cur.as_mut()
                    .ok_or_else(|| "input outside case".to_string())?
                    .nodes
                    .push(NodeSpec::Input((*name).to_string()));
            }
            ["const", n] => {
                let v: i32 = n.parse().map_err(|_| format!("bad const {n}"))?;
                cur.as_mut()
                    .ok_or_else(|| "const outside case".to_string())?
                    .nodes
                    .push(NodeSpec::Const(v));
            }
            ["unary", op, x] => {
                let i: usize = x.parse().map_err(|_| format!("bad unary {line}"))?;
                cur.as_mut()
                    .ok_or_else(|| "unary outside case".to_string())?
                    .nodes
                    .push(NodeSpec::Unary((*op).to_string(), i));
            }
            ["binary", op, a, b] => {
                let i: usize = a.parse().map_err(|_| format!("bad binary {line}"))?;
                let j: usize = b.parse().map_err(|_| format!("bad binary {line}"))?;
                cur.as_mut()
                    .ok_or_else(|| "binary outside case".to_string())?
                    .nodes
                    .push(NodeSpec::Binary((*op).to_string(), i, j));
            }
            ["output", n] => {
                let i: usize = n.parse().map_err(|_| format!("bad output {n}"))?;
                cur.as_mut()
                    .ok_or_else(|| "output outside case".to_string())?
                    .output = i;
            }
            ["env", node, v] => {
                let i: usize = node.parse().map_err(|_| format!("bad env {line}"))?;
                let val: i32 = v.parse().map_err(|_| format!("bad env {line}"))?;
                cur.as_mut()
                    .ok_or_else(|| "env outside case".to_string())?
                    .env
                    .push((i, val));
            }
            _ => return Err(format!("unrecognized line: {line}")),
        }
    }
    if cur.is_some() {
        return Err("unterminated case".into());
    }
    Ok(cases)
}

fn unary_op(name: &str) -> Result<UnaryOp, String> {
    match name {
        "neg" => Ok(UnaryOp::Neg),
        "relu" => Ok(UnaryOp::Relu),
        "exp" => Ok(UnaryOp::Exp),
        _ => Err(format!("unknown unary {name}")),
    }
}

fn binary_op(name: &str) -> Result<BinaryOp, String> {
    match name {
        "add" => Ok(BinaryOp::Add),
        "sub" => Ok(BinaryOp::Sub),
        "mul" => Ok(BinaryOp::Mul),
        "div" => Ok(BinaryOp::Div),
        "max" => Ok(BinaryOp::Max),
        _ => Err(format!("unknown binary {name}")),
    }
}

fn build_graph(case: &Case) -> Result<(Graph, NodeId, Vec<(String, Tensor<f32>)>), String> {
    let mut g = Graph::new();
    let mut ids = Vec::new();
    let shape = Shape::new(vec![1]);
    for node in &case.nodes {
        let id = match node {
            NodeSpec::Input(name) => g
                .input(name, shape.clone())
                .map_err(|e| format!("input: {e:?}"))?,
            NodeSpec::Const(v) => g.constant(*v as f32),
            NodeSpec::Unary(op, x) => g
                .unary(unary_op(op)?, ids[*x])
                .map_err(|e| format!("unary: {e:?}"))?,
            NodeSpec::Binary(op, a, b) => g
                .binary(binary_op(op)?, ids[*a], ids[*b])
                .map_err(|e| format!("binary: {e:?}"))?,
        };
        ids.push(id);
    }
    let output = *ids
        .get(case.output)
        .ok_or_else(|| format!("bad output {}", case.output))?;
    let mut inputs = Vec::new();
    for (index, node) in case.nodes.iter().enumerate() {
        if let NodeSpec::Input(name) = node {
            let value = case
                .env
                .iter()
                .find(|(i, _)| *i == index)
                .map(|(_, v)| *v)
                .unwrap_or(0);
            let tensor = Tensor::new(shape.clone(), vec![value as f32])
                .map_err(|e| format!("tensor: {e:?}"))?;
            inputs.push((name.clone(), tensor));
        }
    }
    Ok((g, output, inputs))
}

fn sexpr(e: &Expr) -> String {
    match e {
        Expr::Load(access) => format!("(load {})", access.buffer),
        Expr::Const(v) => {
            let n = *v as i32;
            format!("(const {n})")
        }
        Expr::Unary(LoopUnary::Neg, x) => format!("(neg {})", sexpr(x)),
        Expr::Unary(LoopUnary::Relu, x) => format!("(relu {})", sexpr(x)),
        Expr::Unary(LoopUnary::Exp, x) => format!("(exp {})", sexpr(x)),
        Expr::Binary(LoopBinary::Add, a, b) => format!("(add {} {})", sexpr(a), sexpr(b)),
        Expr::Binary(LoopBinary::Sub, a, b) => format!("(sub {} {})", sexpr(a), sexpr(b)),
        Expr::Binary(LoopBinary::Mul, a, b) => format!("(mul {} {})", sexpr(a), sexpr(b)),
        Expr::Binary(LoopBinary::Div, a, b) => format!("(div {} {})", sexpr(a), sexpr(b)),
        Expr::Binary(LoopBinary::Max, a, b) => format!("(max {} {})", sexpr(a), sexpr(b)),
    }
}

fn dump_case(case: &Case) -> Result<String, String> {
    let (graph, output, inputs) = build_graph(case)?;
    let refs: Vec<(&str, &Tensor<f32>)> = inputs.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let value = run_f32(&graph, output, &refs).map_err(|e| format!("run_f32: {e:?}"))?;
    let scalar = value.data()[0];
    if scalar.fract() != 0.0 {
        return Err(format!("non-integral result {scalar}"));
    }
    let kernel = lower(&graph, output, "k").map_err(|e| format!("lower: {e}"))?;
    let source = emit_c(&kernel).map_err(|e| format!("emit_c: {e}"))?;
    let ctemps = source.matches("float ct_t").count();
    let mut out = String::new();
    out.push_str(&format!("CASE {}\n", case.name));
    out.push_str(&format!("VALUE {}\n", scalar as i32));
    out.push_str(&format!("NESTS {}\n", kernel.nests.len()));
    for nest in &kernel.nests {
        out.push_str(&format!("NEST {}\n", sexpr(&nest.body.value)));
    }
    out.push_str(&format!("CTEMPS {ctemps}\n"));
    Ok(out)
}

fn main() {
    let path = env::args().nth(1).expect("usage: dump CASES.txt");
    let text = fs::read_to_string(&path).expect("read cases");
    let cases = parse_cases(&text).unwrap_or_else(|e| panic!("{e}"));
    for case in &cases {
        print!("{}", dump_case(case).unwrap_or_else(|e| panic!("{}: {e}", case.name)));
    }
}
