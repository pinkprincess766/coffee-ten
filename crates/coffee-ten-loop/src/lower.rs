//! Lowering of elementwise graphs to loop IR.

use std::fmt;

use coffee_ten_ir::{Graph, Node, NodeId, Op, ReduceOp};

use crate::{Access, AffineExpr, BinaryOp, Buffer, Expr, Kernel, Loop, LoopNest, Store, UnaryOp};

/// Largest expression tree of one loop nest. Shared graph nodes are repeated in the tree,
/// so a DAG can blow up exponentially (`x = x + x`, k times, gives 2^(k+1) - 1 nodes); the
/// limit also bounds the recursion depth of everything that walks the tree. Real
/// elementwise chains have tens of nodes.
///
/// `lower_elementwise` builds one nest and refuses such a DAG. `lower` instead gives the
/// shared nodes of a too-large tree their own temporaries (see `shared_to_materialize`), so
/// the limit applies to each nest after that; a tree that fits is lowered as before.
pub const MAX_EXPR_NODES: usize = 1000;

/// Lowers the elementwise graph ending at `output` into a kernel with one loop nest.
pub fn lower_elementwise(graph: &Graph, output: NodeId, name: &str) -> Result<Kernel, LowerError> {
    if let Some(non_elementwise) = find_non_elementwise(graph, output)? {
        return Err(LowerError::NotElementwise(non_elementwise));
    }
    let out_dims = node(graph, output)?.shape.dims().to_vec();
    if out_dims.contains(&0) {
        return Err(LowerError::ZeroSizedOutput);
    }
    check_tree_size(graph, output, &|_| false)?;
    let mut reserved = vec!["out".to_string()];
    reserved.extend((0..out_dims.len()).map(loop_name));

    let is_reachable = reachable_nodes(graph, output);
    let (mut buffers, buffer_of) = input_buffers(graph, &is_reachable, &reserved)?;
    let out_buffer = buffers.len();
    buffers.push(Buffer {
        name: "out".to_string(),
        shape: out_dims,
    });
    let nest = elementwise_nest(graph, output, &buffer_of, out_buffer)?;
    Ok(Kernel {
        name: name.to_string(),
        buffers,
        nests: vec![nest],
    })
}

/// Lowers the graph ending at `output`: every reachable matmul and reduction gets an init
/// nest and an update nest; the elementwise part, if any, becomes one more nest.
///
/// A matmul or reduce operand that is neither an input nor a matmul nor a reduce (say `A + 1`
/// in `(A + 1) @ B`) is materialized: it gets its own elementwise nest, written to a
/// temporary, right before the nests of the first matmul or reduce that reads it. Matmuls and
/// reductions are processed in node order, so one can feed the other.
///
/// Buffers are the reachable inputs in node order, then the temporaries `t0`, `t1`, ... in
/// the order they are created (a kernel parameter: the caller provides the scratch memory),
/// then `out`. A matmul that is the output writes `out` and has no temporary. The update
/// nest of a matmul runs `i, k, j` with `k` ascending for every element of the result, which
/// is exactly the order of the interpreter's `run_f32` (`acc = 0; acc += a[i, k] * b[k, j]`),
/// so the two agree bit for bit.
///
/// A reduction over one axis of `x` writes a temporary of the same rank with that axis
/// set to 1, or `out` if it is the output. See `reduce_nests` for its nests; they follow
/// the interpreter's order too, so the results agree bit for bit.
///
/// Common subexpressions: if the expression tree of an elementwise nest (an operand nest or
/// the final one) would have more than `MAX_EXPR_NODES` nodes, every graph node it uses more
/// than once (other than inputs, constants and nodes that already have a buffer) is
/// materialized too, in node order, right before that nest: `y = x + x; y + y` stores `y`
/// once and reads it twice. Each node is still one f32 operation on the same operands, so
/// with `-ffp-contract=off` the results are unchanged bit for bit; only kernels whose tree
/// exceeds the limit get these temporaries, so every kernel that lowered before is lowered
/// to the same loop IR and C.
pub fn lower(graph: &Graph, output: NodeId, name: &str) -> Result<Kernel, LowerError> {
    let out_dims = node(graph, output)?.shape.dims().to_vec();
    if out_dims.contains(&0) {
        return Err(LowerError::ZeroSizedOutput);
    }
    let stages = reachable_stages(graph, output)?;
    let mut operands = Vec::new();
    for stage in &stages {
        for &operand in stage.operands() {
            if !matches!(
                node(graph, operand)?.op,
                Op::Input { .. } | Op::MatMul(..) | Op::Reduce { .. }
            ) {
                operands.push(operand);
            }
        }
    }
    operands.sort();
    operands.dedup();

    let output_is_stage = matches!(node(graph, output)?.op, Op::MatMul(..) | Op::Reduce { .. });
    let shared_count = count_shared_temps(graph, output, &stages, output_is_stage)?;
    let temp_count = operands.len() + stages.len() - usize::from(output_is_stage) + shared_count;
    let mut loop_rank = if output_is_stage { 0 } else { out_dims.len() };
    for &operand in &operands {
        loop_rank = loop_rank.max(node_dims(graph, operand)?.len());
    }
    for stage in &stages {
        if let Stage::Reduce(reduce) = stage {
            let rank = node_dims(graph, reduce.x)?.len();
            // A last-axis reduction names its kept loops `_i0` .. `_i{rank-2}`. Any other
            // axis also names the last kept loop `_i{rank-1}`.
            let names = if reduce.axis + 1 == rank {
                rank - 1
            } else {
                rank
            };
            loop_rank = loop_rank.max(names);
        }
    }
    let mut reserved = vec!["out".to_string()];
    reserved.extend((0..loop_rank).map(loop_name));
    if stages.iter().any(|stage| matches!(stage, Stage::MatMul(_))) {
        reserved.extend(["i", "j", "k"].map(String::from));
    }
    if stages.iter().any(|stage| matches!(stage, Stage::Reduce(_))) {
        reserved.push("r".to_string());
    }
    reserved.extend((0..temp_count).map(temp_name));

    let is_reachable = reachable_nodes(graph, output);
    let (mut buffers, mut buffer_of) = input_buffers(graph, &is_reachable, &reserved)?;
    let input_count = buffers.len();
    let out_buffer = input_count + temp_count;

    let mut nests = Vec::new();
    for stage in &stages {
        for &operand in stage.operands() {
            // Inputs and earlier matmuls and reductions have a buffer; so has an operand
            // shared with an earlier stage.
            if buffer_of[operand.index()].is_some() {
                continue;
            }
            materialize_shared(
                graph,
                operand,
                &mut buffers,
                &mut buffer_of,
                input_count,
                &mut nests,
            )?;
            let temp = push_temp(graph, &mut buffers, input_count, operand)?;
            nests.push(checked_elementwise_nest(graph, operand, &buffer_of, temp)?);
            buffer_of[operand.index()] = Some(temp);
        }
        let target = if stage.id() == output {
            out_buffer
        } else {
            let temp = push_temp(graph, &mut buffers, input_count, stage.id())?;
            buffer_of[stage.id().index()] = Some(temp);
            temp
        };
        let buffer_in =
            |operand: NodeId| buffer_of[operand.index()].expect("invariant: operands have buffers");
        match stage {
            Stage::MatMul(matmul) => nests.extend(matmul_nests(
                matmul.dims,
                buffer_in(matmul.operands[0]),
                buffer_in(matmul.operands[1]),
                target,
            )),
            Stage::Reduce(reduce) => nests.extend(reduce_nests(
                reduce.op,
                node_dims(graph, reduce.x)?,
                reduce.axis,
                buffer_in(reduce.x),
                target,
            )),
        }
    }
    if !output_is_stage {
        materialize_shared(
            graph,
            output,
            &mut buffers,
            &mut buffer_of,
            input_count,
            &mut nests,
        )?;
        nests.push(checked_elementwise_nest(
            graph, output, &buffer_of, out_buffer,
        )?);
    }
    buffers.push(Buffer {
        name: "out".to_string(),
        shape: out_dims,
    });
    assert_eq!(
        buffers.len(),
        out_buffer + 1,
        "invariant: count_shared_temps plans every temporary"
    );
    Ok(Kernel {
        name: name.to_string(),
        buffers,
        nests,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub enum LowerError {
    UnknownNode(NodeId),
    /// An input is named like the output buffer `out` or like a generated loop variable.
    NameClash(String),
    /// The output has a dimension of size 0; a loop of extent 0 is not valid loop IR.
    ZeroSizedOutput,
    /// The expression tree would have more than `MAX_EXPR_NODES` nodes.
    ExpressionTooLarge {
        nodes: usize,
    },
    /// A matmul or reduce is reachable from the output; only elementwise graphs lower to one
    /// nest.
    NotElementwise(NodeId),
    /// `lower` cannot handle this node.
    Unsupported {
        node: NodeId,
        reason: &'static str,
    },
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LowerError::UnknownNode(id) => write!(f, "unknown node %{}", id.index()),
            LowerError::NotElementwise(id) => write!(f, "node %{} is not elementwise", id.index()),
            LowerError::Unsupported { node, reason } => {
                write!(f, "node %{} is not supported: {reason}", node.index())
            }
            LowerError::NameClash(name) => {
                write!(f, "input {name} clashes with the output or a loop variable")
            }
            LowerError::ZeroSizedOutput => write!(f, "output has a dimension of size 0"),
            LowerError::ExpressionTooLarge { nodes } => {
                write!(f, "expression has {nodes} nodes, limit {MAX_EXPR_NODES}")
            }
        }
    }
}

impl std::error::Error for LowerError {}

fn node(graph: &Graph, id: NodeId) -> Result<&Node, LowerError> {
    graph.get(id).ok_or(LowerError::UnknownNode(id))
}

fn node_dims(graph: &Graph, id: NodeId) -> Result<&[usize], LowerError> {
    Ok(node(graph, id)?.shape.dims())
}

/// The first MatMul or Reduce reachable from `output`. Each node is expanded once, so a
/// shared subgraph is not walked once per use.
fn find_non_elementwise(graph: &Graph, output: NodeId) -> Result<Option<NodeId>, LowerError> {
    let mut seen = vec![false; graph.nodes().len()];
    let mut stack = vec![output];
    while let Some(id) = stack.pop() {
        let node = node(graph, id)?;
        if std::mem::replace(&mut seen[id.index()], true) {
            continue;
        }
        match &node.op {
            Op::MatMul(..) | Op::Reduce { .. } => return Ok(Some(id)),
            Op::Input { .. } | Op::Const(_) => {}
            Op::Unary(_, x) => stack.push(*x),
            Op::Binary(_, a, b) => stack.extend([*a, *b]),
        }
    }
    Ok(None)
}

/// A matmul reachable from the output: `operands` are `a` `(m, k)` and `b` `(k, n)`,
/// `dims = (m, k, n)`.
struct MatMulNode {
    id: NodeId,
    operands: [NodeId; 2],
    dims: (usize, usize, usize),
}

/// A reduction reachable from the output: `axis` of `x` is reduced and kept at size 1.
struct ReduceNode {
    id: NodeId,
    op: ReduceOp,
    x: NodeId,
    /// Counted from the start.
    axis: usize,
}

/// A node that gets its own nests: a matmul or a reduction.
enum Stage {
    MatMul(MatMulNode),
    Reduce(ReduceNode),
}

impl Stage {
    fn id(&self) -> NodeId {
        match self {
            Stage::MatMul(matmul) => matmul.id,
            Stage::Reduce(reduce) => reduce.id,
        }
    }

    fn operands(&self) -> &[NodeId] {
        match self {
            Stage::MatMul(matmul) => &matmul.operands,
            Stage::Reduce(reduce) => std::slice::from_ref(&reduce.x),
        }
    }
}

/// The matmuls and reductions reachable from `output` in node order; none of their dims may
/// be 0.
fn reachable_stages(graph: &Graph, output: NodeId) -> Result<Vec<Stage>, LowerError> {
    let mut seen = vec![false; graph.nodes().len()];
    let mut stack = vec![output];
    let mut stages = Vec::new();
    while let Some(id) = stack.pop() {
        let node = node(graph, id)?;
        if std::mem::replace(&mut seen[id.index()], true) {
            continue;
        }
        match &node.op {
            Op::MatMul(a, b) => {
                let (a_dims, b_dims) = (node_dims(graph, *a)?, node_dims(graph, *b)?);
                let dims = (a_dims[0], a_dims[1], b_dims[1]);
                if dims.0 == 0 || dims.1 == 0 || dims.2 == 0 {
                    return Err(LowerError::Unsupported {
                        node: id,
                        reason: "matmul has a zero-sized dimension",
                    });
                }
                stages.push(Stage::MatMul(MatMulNode {
                    id,
                    operands: [*a, *b],
                    dims,
                }));
                stack.extend([*a, *b]);
            }
            Op::Reduce { op, x, axis } => {
                stages.push(Stage::Reduce(ReduceNode {
                    id,
                    op: *op,
                    x: *x,
                    axis: *axis,
                }));
                stack.push(*x);
            }
            Op::Input { .. } | Op::Const(_) => {}
            Op::Unary(_, x) => stack.push(*x),
            Op::Binary(_, a, b) => stack.extend([*a, *b]),
        }
    }
    stages.sort_by_key(Stage::id);
    Ok(stages)
}

fn check_tree_size(
    graph: &Graph,
    output: NodeId,
    is_leaf: &dyn Fn(usize) -> bool,
) -> Result<(), LowerError> {
    let nodes = tree_size(graph, output, is_leaf);
    if nodes > MAX_EXPR_NODES {
        return Err(LowerError::ExpressionTooLarge { nodes });
    }
    Ok(())
}

/// One buffer per reachable input in node order, and the buffer index of each node.
/// An input named like one of `reserved` is a name clash.
fn input_buffers(
    graph: &Graph,
    is_reachable: &[bool],
    reserved: &[String],
) -> Result<(Vec<Buffer>, Vec<Option<usize>>), LowerError> {
    let mut buffers = Vec::new();
    let mut buffer_of = vec![None; graph.nodes().len()];
    for (index, node) in graph.nodes().iter().enumerate() {
        let Op::Input { name: input_name } = &node.op else {
            continue;
        };
        if !is_reachable[index] {
            continue;
        }
        if reserved.contains(input_name) {
            return Err(LowerError::NameClash(input_name.clone()));
        }
        buffer_of[index] = Some(buffers.len());
        buffers.push(Buffer {
            name: input_name.clone(),
            shape: node.shape.dims().to_vec(),
        });
    }
    Ok((buffers, buffer_of))
}

/// Appends the temporary for node `id` to `buffers`, which start with `input_count` input
/// buffers. Returns its buffer index.
fn push_temp(
    graph: &Graph,
    buffers: &mut Vec<Buffer>,
    input_count: usize,
    id: NodeId,
) -> Result<usize, LowerError> {
    buffers.push(Buffer {
        name: temp_name(buffers.len() - input_count),
        shape: node_dims(graph, id)?.to_vec(),
    });
    Ok(buffers.len() - 1)
}

/// Graph nodes to materialize before the elementwise nest of `root`, in node order: none if
/// the tree of `root` fits in `MAX_EXPR_NODES`; otherwise every node of the tree, other than
/// `root`, that is used more than once in the DAG under `root` and is not a leaf (an input,
/// a constant, a matmul, a reduce, or a node for which `has_buffer` holds).
///
/// The tree is cut at leaves, so after materializing these nodes in order (operands come
/// before their users in node order), no node is shared within the nest of `root` or of any
/// of them: each nest's tree has as many nodes as the distinct graph nodes it covers, and a
/// genuinely large tree is still refused by the size check.
fn shared_to_materialize(
    graph: &Graph,
    root: NodeId,
    has_buffer: &dyn Fn(usize) -> bool,
) -> Result<Vec<NodeId>, LowerError> {
    node(graph, root)?;
    if tree_size(graph, root, has_buffer) <= MAX_EXPR_NODES {
        return Ok(Vec::new());
    }
    let nodes = graph.nodes();
    let is_leaf = |index: usize| {
        has_buffer(index)
            || matches!(
                nodes[index].op,
                Op::Input { .. } | Op::Const(_) | Op::MatMul(..) | Op::Reduce { .. }
            )
    };
    // Uses of each node by the expanded (non-leaf) nodes under `root`; operands have lower
    // indices than their users, so one backward pass sees every user before its operands.
    let mut uses = vec![0usize; root.index() + 1];
    let mut ids = vec![None; root.index() + 1];
    uses[root.index()] = 1;
    for index in (0..=root.index()).rev() {
        if uses[index] == 0 || (index != root.index() && is_leaf(index)) {
            continue;
        }
        let operands: &[NodeId] = match &nodes[index].op {
            Op::Unary(_, x) => std::slice::from_ref(x),
            Op::Binary(_, a, b) => &[*a, *b],
            Op::Input { .. } | Op::Const(_) | Op::MatMul(..) | Op::Reduce { .. } => &[],
        };
        for &operand in operands {
            uses[operand.index()] += 1;
            ids[operand.index()] = Some(operand);
        }
    }
    Ok((0..root.index())
        .filter(|&index| uses[index] > 1 && !is_leaf(index))
        .map(|index| ids[index].expect("invariant: a used node has its id recorded"))
        .collect())
}

/// Gives each node of `shared_to_materialize(root)` a temporary and its own nest, in order,
/// appending to `buffers` and `nests`.
fn materialize_shared(
    graph: &Graph,
    root: NodeId,
    buffers: &mut Vec<Buffer>,
    buffer_of: &mut [Option<usize>],
    input_count: usize,
    nests: &mut Vec<LoopNest>,
) -> Result<(), LowerError> {
    let shared = shared_to_materialize(graph, root, &|index| buffer_of[index].is_some())?;
    for id in shared {
        let temp = push_temp(graph, buffers, input_count, id)?;
        nests.push(checked_elementwise_nest(graph, id, buffer_of, temp)?);
        buffer_of[id.index()] = Some(temp);
    }
    Ok(())
}

/// How many temporaries `materialize_shared` will add in `lower`, replaying its order:
/// matmul and reduce operands in stage order, then the output. Needed up front so that
/// inputs named like those temporaries are a name clash.
fn count_shared_temps(
    graph: &Graph,
    output: NodeId,
    stages: &[Stage],
    output_is_stage: bool,
) -> Result<usize, LowerError> {
    let mut has_buffer = vec![false; graph.nodes().len()];
    for (index, node) in graph.nodes().iter().enumerate() {
        has_buffer[index] = matches!(node.op, Op::Input { .. });
    }
    let mut count = 0;
    let mut plan = |root: NodeId, has_buffer: &mut Vec<bool>| -> Result<(), LowerError> {
        let shared = shared_to_materialize(graph, root, &|index| has_buffer[index])?;
        count += shared.len();
        for id in shared {
            has_buffer[id.index()] = true;
        }
        has_buffer[root.index()] = true;
        Ok(())
    };
    for stage in stages {
        for &operand in stage.operands() {
            if !has_buffer[operand.index()] {
                plan(operand, &mut has_buffer)?;
            }
        }
        has_buffer[stage.id().index()] = true;
    }
    if !output_is_stage {
        plan(output, &mut has_buffer)?;
    }
    Ok(count)
}

/// `elementwise_nest` after the size check; a node that has a buffer counts as one leaf.
fn checked_elementwise_nest(
    graph: &Graph,
    output: NodeId,
    buffer_of: &[Option<usize>],
    out_buffer: usize,
) -> Result<LoopNest, LowerError> {
    check_tree_size(graph, output, &|index| buffer_of[index].is_some())?;
    elementwise_nest(graph, output, buffer_of, out_buffer)
}

/// The nest that stores the elementwise expression of `output` into buffer `out_buffer`.
fn elementwise_nest(
    graph: &Graph,
    output: NodeId,
    buffer_of: &[Option<usize>],
    out_buffer: usize,
) -> Result<LoopNest, LowerError> {
    let out_dims = node_dims(graph, output)?;
    let out_rank = out_dims.len();
    let loop_names: Vec<String> = (0..out_rank).map(loop_name).collect();
    let value = lower_value(graph, buffer_of, out_rank, output)?;
    let loops = out_dims
        .iter()
        .zip(&loop_names)
        .map(|(&extent, loop_name)| Loop {
            name: loop_name.clone(),
            extent,
            vectorize: false,
            unroll: false,
        })
        .collect();
    let target = Access {
        buffer: out_buffer,
        index: loop_names.iter().map(|loop_name| var(loop_name)).collect(),
    };
    Ok(LoopNest {
        loops,
        guards: Vec::new(),
        body: Store { target, value },
    })
}

fn temp_name(n: usize) -> String {
    format!("t{n}")
}

/// Init and update nest of `target = A @ B`, `dims = (m, k, n)`.
fn matmul_nests(
    (m, k, n): (usize, usize, usize),
    buffer_a: usize,
    buffer_b: usize,
    target: usize,
) -> [LoopNest; 2] {
    let lp = |name: &str, extent| Loop {
        name: name.to_string(),
        extent,
        vectorize: false,
        unroll: false,
    };
    let at = |buffer, names: [&str; 2]| Access {
        buffer,
        index: names.map(var).to_vec(),
    };
    let load = |access| Box::new(Expr::Load(access));
    let init = LoopNest {
        loops: vec![lp("i", m), lp("j", n)],
        guards: Vec::new(),
        body: Store {
            target: at(target, ["i", "j"]),
            value: Expr::Const(0.0),
        },
    };
    let product = Expr::Binary(
        BinaryOp::Mul,
        load(at(buffer_a, ["i", "k"])),
        load(at(buffer_b, ["k", "j"])),
    );
    let update = LoopNest {
        loops: vec![lp("i", m), lp("k", k), lp("j", n)],
        guards: Vec::new(),
        body: Store {
            target: at(target, ["i", "j"]),
            value: Expr::Binary(
                BinaryOp::Add,
                load(at(target, ["i", "j"])),
                Box::new(product),
            ),
        },
    };
    [init, update]
}

/// Init and update nests of `target = reduce(op, X)` over `axis` of `X`. `target` has the
/// same rank as `X` with that axis set to 1. Loops over the other axes are named `_i{axis}`
/// and run outside `r`, so the last axis (the only one the old kernels use) still prints
/// `_i0`, `_i1`, ... with `r` innermost. Rank 1 over its only axis has no `i` loops.
///
/// The order is the interpreter's (`reduce` in `coffee-ten-interp`), so results agree bit
/// for bit:
///
/// - sum: `T[..., 0, ...] = 0.0`, then `T = T + X[..., r, ...]` for `r` ascending;
/// - max: `T[..., 0, ...] = X[..., 0, ...]`, then `T = max(T, X[..., r + 1, ...])` for
///   `r` in `0..n - 1`, so the accumulator is the first argument. For `n == 1` there is
///   no update.
fn reduce_nests(
    op: ReduceOp,
    x_dims: &[usize],
    axis: usize,
    buffer_x: usize,
    target: usize,
) -> Vec<LoopNest> {
    let n = x_dims[axis];
    let rank = x_dims.len();
    let lp = |name: String, extent| Loop {
        name,
        extent,
        vectorize: false,
        unroll: false,
    };
    let kept_loops: Vec<Loop> = (0..rank)
        .filter(|&kept| kept != axis)
        .map(|kept| lp(loop_name(kept), x_dims[kept]))
        .collect();
    let constant = |constant| AffineExpr {
        constant,
        terms: Vec::new(),
    };
    let r_plus = |constant| AffineExpr {
        constant,
        terms: vec![("r".to_string(), 1)],
    };
    let at = |buffer, reduced: AffineExpr| Access {
        buffer,
        index: (0..rank)
            .map(|kept| {
                if kept == axis {
                    reduced.clone()
                } else {
                    var(&loop_name(kept))
                }
            })
            .collect(),
    };
    let load = |access| Box::new(Expr::Load(access));
    let nest = |loops: Vec<Loop>, value| LoopNest {
        loops,
        guards: Vec::new(),
        body: Store {
            target: at(target, constant(0)),
            value,
        },
    };
    let with_r = |extent| {
        let mut loops = kept_loops.clone();
        loops.push(lp("r".to_string(), extent));
        loops
    };
    match op {
        ReduceOp::Sum => {
            let init = nest(kept_loops.clone(), Expr::Const(0.0));
            let sum = Expr::Binary(
                BinaryOp::Add,
                load(at(target, constant(0))),
                load(at(buffer_x, r_plus(0))),
            );
            vec![init, nest(with_r(n), sum)]
        }
        ReduceOp::Max => {
            let init = nest(kept_loops.clone(), Expr::Load(at(buffer_x, constant(0))));
            if n == 1 {
                return vec![init];
            }
            let max = Expr::Binary(
                BinaryOp::Max,
                load(at(target, constant(0))),
                load(at(buffer_x, r_plus(1))),
            );
            vec![init, nest(with_r(n - 1), max)]
        }
    }
}

/// Marks the nodes that `output` depends on. Operands are added before their users,
/// so one backward pass from `output` finds them all.
fn reachable_nodes(graph: &Graph, output: NodeId) -> Vec<bool> {
    let nodes = graph.nodes();
    let mut is_reachable = vec![false; nodes.len()];
    is_reachable[output.index()] = true;
    for index in (0..=output.index()).rev() {
        if !is_reachable[index] {
            continue;
        }
        match &nodes[index].op {
            Op::Input { .. } | Op::Const(_) => {}
            Op::Unary(_, x) | Op::Reduce { x, .. } => is_reachable[x.index()] = true,
            Op::Binary(_, a, b) | Op::MatMul(a, b) => {
                is_reachable[a.index()] = true;
                is_reachable[b.index()] = true;
            }
        }
    }
    is_reachable
}

/// Number of nodes in the expression tree of `output`, with shared nodes counted once per
/// use; a matmul, a reduce and a node for which `is_leaf(index)` holds count as one leaf. Saturates
/// instead of overflowing.
fn tree_size(graph: &Graph, output: NodeId, is_leaf: &dyn Fn(usize) -> bool) -> usize {
    let nodes = graph.nodes();
    let mut size = vec![0usize; output.index() + 1];
    for index in 0..=output.index() {
        size[index] = match &nodes[index].op {
            _ if is_leaf(index) => 1,
            Op::Input { .. } | Op::Const(_) | Op::MatMul(..) | Op::Reduce { .. } => 1,
            Op::Unary(_, x) => size[x.index()].saturating_add(1),
            Op::Binary(_, a, b) => size[a.index()]
                .saturating_add(size[b.index()])
                .saturating_add(1),
        };
    }
    size[output.index()]
}

/// Expression for node `id` at each point of the output loop nest.
fn lower_value(
    graph: &Graph,
    buffer_of: &[Option<usize>],
    out_rank: usize,
    id: NodeId,
) -> Result<Expr, LowerError> {
    let node = node(graph, id)?;
    let buffer = buffer_of[id.index()];
    let expr = match (&node.op, buffer) {
        // A node with a buffer (input, matmul, reduce, materialized temporary) is read, not
        // expanded.
        (Op::Input { .. } | Op::MatMul(..) | Op::Reduce { .. }, _) | (_, Some(_)) => {
            let buffer =
                buffer.expect("invariant: reachable inputs, matmuls and reduces have buffers");
            // Right-aligned broadcasting: input dim `dim` follows output loop `dim + offset`.
            let offset = out_rank
                .checked_sub(node.shape.rank())
                .expect("invariant: output rank is at least the operand rank");
            let index = node
                .shape
                .dims()
                .iter()
                .enumerate()
                .map(|(dim, &size)| {
                    if size == 1 {
                        AffineExpr {
                            constant: 0,
                            terms: Vec::new(),
                        }
                    } else {
                        var(&loop_name(dim + offset))
                    }
                })
                .collect();
            Expr::Load(Access { buffer, index })
        }
        (Op::Const(value), None) => Expr::Const(*value),
        (Op::Unary(op, x), None) => Expr::Unary(
            unary_op(*op),
            Box::new(lower_value(graph, buffer_of, out_rank, *x)?),
        ),
        (Op::Binary(op, a, b), None) => Expr::Binary(
            binary_op(*op),
            Box::new(lower_value(graph, buffer_of, out_rank, *a)?),
            Box::new(lower_value(graph, buffer_of, out_rank, *b)?),
        ),
    };
    Ok(expr)
}

fn loop_name(axis: usize) -> String {
    format!("_i{axis}")
}

fn var(name: &str) -> AffineExpr {
    AffineExpr {
        constant: 0,
        terms: vec![(name.to_string(), 1)],
    }
}

fn unary_op(op: coffee_ten_ir::UnaryOp) -> UnaryOp {
    match op {
        coffee_ten_ir::UnaryOp::Neg => UnaryOp::Neg,
        coffee_ten_ir::UnaryOp::Relu => UnaryOp::Relu,
        coffee_ten_ir::UnaryOp::Exp => UnaryOp::Exp,
    }
}

fn binary_op(op: coffee_ten_ir::BinaryOp) -> BinaryOp {
    match op {
        coffee_ten_ir::BinaryOp::Add => BinaryOp::Add,
        coffee_ten_ir::BinaryOp::Sub => BinaryOp::Sub,
        coffee_ten_ir::BinaryOp::Mul => BinaryOp::Mul,
        coffee_ten_ir::BinaryOp::Div => BinaryOp::Div,
        coffee_ten_ir::BinaryOp::Max => BinaryOp::Max,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coffee_ten_ir::Shape;

    fn shape(dims: &[usize]) -> Shape {
        Shape::new(dims.to_vec())
    }

    /// Lowers as kernel `k`, checks that the kernel validates, and returns its text.
    fn lowered_text(graph: &Graph, output: NodeId) -> String {
        let kernel = lower_elementwise(graph, output, "k").unwrap();
        assert_eq!(kernel.validate(), Ok(()));
        kernel.to_string()
    }

    #[test]
    fn plain_i_names_no_longer_clash_with_generated_loops() {
        let mut g = Graph::new();
        let x = g.input("i1", shape(&[2, 3])).unwrap();
        let y = g.reduce_axis(coffee_ten_ir::ReduceOp::Max, x, 0).unwrap();
        let k = lower(&g, y, "k").unwrap();
        assert_eq!(k.validate(), Ok(()));
        assert!(k.to_string().contains("for _i1 in 0..3:"));
    }

    #[test]
    fn relu_of_broadcast_add_is_one_nest() {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 3])).unwrap();
        let bias = g.input("bias", shape(&[3])).unwrap();
        let sum = g.binary(coffee_ten_ir::BinaryOp::Add, a, bias).unwrap();
        let out = g.unary(coffee_ten_ir::UnaryOp::Relu, sum).unwrap();
        assert_eq!(
            lowered_text(&g, out),
            concat!(
                "kernel k(A: f32[2, 3], bias: f32[3], out: f32[2, 3])\n",
                "for _i0 in 0..2:\n",
                "  for _i1 in 0..3:\n",
                "    out[_i0, _i1] = relu(A[_i0, _i1] + bias[_i1])\n",
            )
        );
    }

    #[test]
    fn exp_divided_by_input_is_one_nest() {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 3])).unwrap();
        let b = g.input("B", shape(&[3])).unwrap();
        let e = g.unary(coffee_ten_ir::UnaryOp::Exp, a).unwrap();
        let out = g.binary(coffee_ten_ir::BinaryOp::Div, e, b).unwrap();
        assert_eq!(
            lowered_text(&g, out),
            concat!(
                "kernel k(A: f32[2, 3], B: f32[3], out: f32[2, 3])\n",
                "for _i0 in 0..2:\n",
                "  for _i1 in 0..3:\n",
                "    out[_i0, _i1] = exp(A[_i0, _i1]) / B[_i1]\n",
            )
        );
    }

    #[test]
    fn size_one_dims_index_zero() {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 1])).unwrap();
        let b = g.input("B", shape(&[3])).unwrap();
        let prod = g.binary(coffee_ten_ir::BinaryOp::Mul, a, b).unwrap();
        assert_eq!(
            lowered_text(&g, prod),
            concat!(
                "kernel k(A: f32[2, 1], B: f32[3], out: f32[2, 3])\n",
                "for _i0 in 0..2:\n",
                "  for _i1 in 0..3:\n",
                "    out[_i0, _i1] = A[_i0, 0] * B[_i1]\n",
            )
        );
    }

    #[test]
    fn constant_operand_is_printed_inline() {
        let mut g = Graph::new();
        let two = g.constant(2.0);
        let a = g.input("A", shape(&[4])).unwrap();
        let sum = g.binary(coffee_ten_ir::BinaryOp::Add, two, a).unwrap();
        assert_eq!(
            lowered_text(&g, sum),
            concat!(
                "kernel k(A: f32[4], out: f32[4])\n",
                "for _i0 in 0..4:\n",
                "  out[_i0] = 2.0 + A[_i0]\n",
            )
        );
    }

    #[test]
    fn rank_zero_output_has_no_loops() {
        let mut g = Graph::new();
        let s = g.input("s", Shape::scalar()).unwrap();
        let out = g.unary(coffee_ten_ir::UnaryOp::Neg, s).unwrap();
        assert_eq!(
            lowered_text(&g, out),
            "kernel k(s: f32[], out: f32[])\nout[] = -(s[])\n"
        );
    }

    #[test]
    fn shared_input_is_one_buffer() {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[4])).unwrap();
        let out = g.binary(coffee_ten_ir::BinaryOp::Add, a, a).unwrap();
        assert_eq!(
            lowered_text(&g, out),
            concat!(
                "kernel k(A: f32[4], out: f32[4])\n",
                "for _i0 in 0..4:\n",
                "  out[_i0] = A[_i0] + A[_i0]\n",
            )
        );
    }

    #[test]
    fn input_not_reachable_from_output_is_not_a_buffer() {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2])).unwrap();
        g.input("unused", shape(&[5])).unwrap();
        let out = g.unary(coffee_ten_ir::UnaryOp::Neg, a).unwrap();
        assert_eq!(
            lowered_text(&g, out),
            concat!(
                "kernel k(A: f32[2], out: f32[2])\n",
                "for _i0 in 0..2:\n",
                "  out[_i0] = -(A[_i0])\n",
            )
        );
    }

    #[test]
    fn unknown_output_node_is_an_error() {
        let mut big = Graph::new();
        let ids: Vec<NodeId> = (0..6).map(|_| big.constant(0.0)).collect();
        let foreign = ids[5];

        let mut g = Graph::new();
        g.input("A", shape(&[2])).unwrap();
        g.constant(1.0);
        let err = lower_elementwise(&g, foreign, "k").unwrap_err();
        assert_eq!(err, LowerError::UnknownNode(foreign));
        assert_eq!(err.to_string(), "unknown node %5");
    }

    #[test]
    fn input_named_out_is_a_name_clash() {
        let mut g = Graph::new();
        let x = g.input("out", shape(&[2])).unwrap();
        let y = g.unary(coffee_ten_ir::UnaryOp::Neg, x).unwrap();
        let err = lower_elementwise(&g, y, "k").unwrap_err();
        assert_eq!(err, LowerError::NameClash("out".to_string()));
        assert_eq!(
            err.to_string(),
            "input out clashes with the output or a loop variable"
        );
    }

    #[test]
    fn input_named_like_a_loop_variable_is_a_name_clash() {
        let mut g = Graph::new();
        let x = g.input("_i0", shape(&[2])).unwrap();
        let y = g.unary(coffee_ten_ir::UnaryOp::Neg, x).unwrap();
        let err = lower_elementwise(&g, y, "k").unwrap_err();
        assert_eq!(err, LowerError::NameClash("_i0".to_string()));
    }

    #[test]
    fn zero_sized_output_is_an_error() {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[0])).unwrap();
        let y = g.unary(coffee_ten_ir::UnaryOp::Neg, a).unwrap();
        let err = lower_elementwise(&g, y, "k").unwrap_err();
        assert_eq!(err, LowerError::ZeroSizedOutput);
        assert_eq!(err.to_string(), "output has a dimension of size 0");
    }

    /// `A` followed by `negs` neg nodes: a tree of `negs + 1` nodes.
    fn neg_chain(negs: usize) -> (Graph, NodeId) {
        let mut g = Graph::new();
        let mut x = g.input("A", shape(&[2])).unwrap();
        for _ in 0..negs {
            x = g.unary(coffee_ten_ir::UnaryOp::Neg, x).unwrap();
        }
        (g, x)
    }

    #[test]
    fn expression_at_the_node_limit_lowers() {
        let (g, y) = neg_chain(MAX_EXPR_NODES - 1);
        let kernel = lower_elementwise(&g, y, "k").unwrap();
        assert_eq!(kernel.validate(), Ok(()));
    }

    #[test]
    fn expression_over_the_node_limit_is_an_error() {
        let (g, y) = neg_chain(MAX_EXPR_NODES);
        assert_eq!(
            lower_elementwise(&g, y, "k"),
            Err(LowerError::ExpressionTooLarge {
                nodes: MAX_EXPR_NODES + 1
            })
        );
    }

    #[test]
    fn doubling_dag_is_caught_before_the_tree_is_built() {
        // x = x + x ten times: 2^11 - 1 = 2047 tree nodes from 11 graph nodes.
        let mut g = Graph::new();
        let mut x = g.input("A", shape(&[2])).unwrap();
        for _ in 0..10 {
            x = g.binary(coffee_ten_ir::BinaryOp::Add, x, x).unwrap();
        }
        assert_eq!(
            lower_elementwise(&g, x, "k"),
            Err(LowerError::ExpressionTooLarge { nodes: 2047 })
        );
    }

    #[test]
    fn matmul_under_elementwise_ops_is_not_elementwise() {
        // relu(A @ B + bias): the matmul is node %3.
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 3])).unwrap();
        let b = g.input("B", shape(&[3, 2])).unwrap();
        let bias = g.input("bias", shape(&[2])).unwrap();
        let prod = g.matmul(a, b).unwrap();
        let sum = g.binary(coffee_ten_ir::BinaryOp::Add, prod, bias).unwrap();
        let out = g.unary(coffee_ten_ir::UnaryOp::Relu, sum).unwrap();
        assert_eq!(prod.index(), 3);
        let err = lower_elementwise(&g, out, "k").unwrap_err();
        assert_eq!(err, LowerError::NotElementwise(prod));
        assert_eq!(err.to_string(), "node %3 is not elementwise");
    }

    #[test]
    fn matmul_outside_the_output_does_not_block_lowering() {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 2])).unwrap();
        let b = g.input("B", shape(&[2, 2])).unwrap();
        g.matmul(a, b).unwrap();
        let out = g.unary(coffee_ten_ir::UnaryOp::Neg, a).unwrap();
        assert_eq!(
            lowered_text(&g, out),
            concat!(
                "kernel k(A: f32[2, 2], out: f32[2, 2])\n",
                "for _i0 in 0..2:\n",
                "  for _i1 in 0..2:\n",
                "    out[_i0, _i1] = -(A[_i0, _i1])\n",
            )
        );
    }

    #[test]
    fn matmul_is_reported_before_expression_size() {
        // A @ A, then x = x + x twelve times: far over the node limit.
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 2])).unwrap();
        let mm = g.matmul(a, a).unwrap();
        let mut x = mm;
        for _ in 0..12 {
            x = g.binary(coffee_ten_ir::BinaryOp::Add, x, x).unwrap();
        }
        assert_eq!(
            lower_elementwise(&g, x, "k"),
            Err(LowerError::NotElementwise(mm))
        );
    }

    #[test]
    fn shared_elementwise_dag_is_walked_once_for_the_matmul_check() {
        // x = x + x sixty times: 2^61 - 1 tree nodes from 61 graph nodes. The matmul check
        // must visit each graph node once, or this test does not finish.
        let mut g = Graph::new();
        let mut x = g.input("A", shape(&[2])).unwrap();
        for _ in 0..60 {
            x = g.binary(coffee_ten_ir::BinaryOp::Add, x, x).unwrap();
        }
        assert_eq!(
            lower_elementwise(&g, x, "k"),
            Err(LowerError::ExpressionTooLarge {
                nodes: (1 << 61) - 1
            })
        );
    }

    /// `lower` as kernel `k`, checks that the kernel validates, and returns its text.
    fn full_text(graph: &Graph, output: NodeId) -> String {
        let kernel = lower(graph, output, "k").unwrap();
        assert_eq!(kernel.validate(), Ok(()));
        kernel.to_string()
    }

    /// `A (4, 3)`, `B (3, 2)` and their product.
    fn matmul_graph() -> (Graph, NodeId, NodeId, NodeId) {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[4, 3])).unwrap();
        let b = g.input("B", shape(&[3, 2])).unwrap();
        let prod = g.matmul(a, b).unwrap();
        (g, a, b, prod)
    }

    /// `relu(A @ B + bias_name)` with the bias of shape `(2,)`.
    fn relu_matmul_bias(bias_name: &str) -> (Graph, NodeId) {
        let (mut g, _, _, prod) = matmul_graph();
        let bias = g.input(bias_name, shape(&[2])).unwrap();
        let sum = g.binary(coffee_ten_ir::BinaryOp::Add, prod, bias).unwrap();
        let out = g.unary(coffee_ten_ir::UnaryOp::Relu, sum).unwrap();
        (g, out)
    }

    #[test]
    fn matmul_output_gets_init_and_update_nests() {
        let (g, _, _, prod) = matmul_graph();
        assert_eq!(
            full_text(&g, prod),
            concat!(
                "kernel k(A: f32[4, 3], B: f32[3, 2], out: f32[4, 2])\n",
                "for i in 0..4:\n",
                "  for j in 0..2:\n",
                "    out[i, j] = 0.0\n",
                "for i in 0..4:\n",
                "  for k in 0..3:\n",
                "    for j in 0..2:\n",
                "      out[i, j] = out[i, j] + (A[i, k] * B[k, j])\n",
            )
        );
    }

    #[test]
    fn relu_of_matmul_plus_bias_uses_a_temporary() {
        let (g, out) = relu_matmul_bias("bias");
        assert_eq!(
            full_text(&g, out),
            concat!(
                "kernel k(A: f32[4, 3], B: f32[3, 2], bias: f32[2], t0: f32[4, 2], out: f32[4, 2])\n",
                "for i in 0..4:\n",
                "  for j in 0..2:\n",
                "    t0[i, j] = 0.0\n",
                "for i in 0..4:\n",
                "  for k in 0..3:\n",
                "    for j in 0..2:\n",
                "      t0[i, j] = t0[i, j] + (A[i, k] * B[k, j])\n",
                "for _i0 in 0..4:\n",
                "  for _i1 in 0..2:\n",
                "    out[_i0, _i1] = relu(t0[_i0, _i1] + bias[_i1])\n",
            )
        );
    }

    #[test]
    fn two_matmuls_get_temporaries_in_node_order() {
        // A @ B + C @ D: the matmuls are %4 and %5, both read through t0 and t1.
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 2])).unwrap();
        let b = g.input("B", shape(&[2, 2])).unwrap();
        let c = g.input("C", shape(&[2, 2])).unwrap();
        let d = g.input("D", shape(&[2, 2])).unwrap();
        let left = g.matmul(a, b).unwrap();
        let right = g.matmul(c, d).unwrap();
        let sum = g.binary(coffee_ten_ir::BinaryOp::Add, left, right).unwrap();
        let text = full_text(&g, sum);
        assert!(text.starts_with(
            "kernel k(A: f32[2, 2], B: f32[2, 2], C: f32[2, 2], D: f32[2, 2], \
             t0: f32[2, 2], t1: f32[2, 2], out: f32[2, 2])\n"
        ));
        assert!(text.contains("      t0[i, j] = t0[i, j] + (A[i, k] * B[k, j])\n"));
        assert!(text.contains("      t1[i, j] = t1[i, j] + (C[i, k] * D[k, j])\n"));
        assert!(text.ends_with("    out[_i0, _i1] = t0[_i0, _i1] + t1[_i0, _i1]\n"));
        assert_eq!(text.matches("for i in").count(), 4);
    }

    #[test]
    fn pure_elementwise_graph_lowers_like_lower_elementwise() {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 3])).unwrap();
        let bias = g.input("bias", shape(&[3])).unwrap();
        let sum = g.binary(coffee_ten_ir::BinaryOp::Add, a, bias).unwrap();
        let out = g.unary(coffee_ten_ir::UnaryOp::Relu, sum).unwrap();
        assert_eq!(
            lower(&g, out, "k").unwrap(),
            lower_elementwise(&g, out, "k").unwrap()
        );
    }

    #[test]
    fn elementwise_matmul_operand_is_materialized_before_the_matmul() {
        // (A + 1) @ B: the matmul is the output, so it writes `out`.
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 3])).unwrap();
        let b = g.input("B", shape(&[3, 2])).unwrap();
        let one = g.constant(1.0);
        let shifted = g.binary(coffee_ten_ir::BinaryOp::Add, a, one).unwrap();
        let prod = g.matmul(shifted, b).unwrap();
        assert_eq!(
            full_text(&g, prod),
            concat!(
                "kernel k(A: f32[2, 3], B: f32[3, 2], t0: f32[2, 3], out: f32[2, 2])\n",
                "for _i0 in 0..2:\n",
                "  for _i1 in 0..3:\n",
                "    t0[_i0, _i1] = A[_i0, _i1] + 1.0\n",
                "for i in 0..2:\n",
                "  for j in 0..2:\n",
                "    out[i, j] = 0.0\n",
                "for i in 0..2:\n",
                "  for k in 0..3:\n",
                "    for j in 0..2:\n",
                "      out[i, j] = out[i, j] + (t0[i, k] * B[k, j])\n",
            )
        );
    }

    #[test]
    fn matmul_of_a_matmul_reads_the_inner_temporary() {
        // (A @ B) @ C
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 3])).unwrap();
        let b = g.input("B", shape(&[3, 2])).unwrap();
        let c = g.input("C", shape(&[2, 2])).unwrap();
        let inner = g.matmul(a, b).unwrap();
        let outer = g.matmul(inner, c).unwrap();
        assert_eq!(
            full_text(&g, outer),
            concat!(
                "kernel k(A: f32[2, 3], B: f32[3, 2], C: f32[2, 2], t0: f32[2, 2], out: f32[2, 2])\n",
                "for i in 0..2:\n",
                "  for j in 0..2:\n",
                "    t0[i, j] = 0.0\n",
                "for i in 0..2:\n",
                "  for k in 0..3:\n",
                "    for j in 0..2:\n",
                "      t0[i, j] = t0[i, j] + (A[i, k] * B[k, j])\n",
                "for i in 0..2:\n",
                "  for j in 0..2:\n",
                "    out[i, j] = 0.0\n",
                "for i in 0..2:\n",
                "  for k in 0..2:\n",
                "    for j in 0..2:\n",
                "      out[i, j] = out[i, j] + (t0[i, k] * C[k, j])\n",
            )
        );
    }

    #[test]
    fn materialized_operand_can_read_a_matmul_temporary() {
        // relu(A @ B) @ C: t0 = A @ B, t1 = relu(t0), out = t1 @ C.
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 3])).unwrap();
        let b = g.input("B", shape(&[3, 2])).unwrap();
        let c = g.input("C", shape(&[2, 2])).unwrap();
        let inner = g.matmul(a, b).unwrap();
        let activated = g.unary(coffee_ten_ir::UnaryOp::Relu, inner).unwrap();
        let outer = g.matmul(activated, c).unwrap();
        let text = full_text(&g, outer);
        assert!(text.starts_with(
            "kernel k(A: f32[2, 3], B: f32[3, 2], C: f32[2, 2], \
             t0: f32[2, 2], t1: f32[2, 2], out: f32[2, 2])\n"
        ));
        let relu_nest =
            "for _i0 in 0..2:\n  for _i1 in 0..2:\n    t1[_i0, _i1] = relu(t0[_i0, _i1])\n";
        let update_of_t0 = "      t0[i, j] = t0[i, j] + (A[i, k] * B[k, j])\n";
        let (relu_at, update_at) = (text.find(relu_nest), text.find(update_of_t0));
        assert!(update_at < relu_at && relu_at.is_some(), "{text}");
        assert!(text.ends_with("      out[i, j] = out[i, j] + (t1[i, k] * C[k, j])\n"));
    }

    #[test]
    fn relu_of_input_times_weights_plus_bias_uses_two_temporaries() {
        // relu(X) @ W + bias: t0 = relu(X), t1 = t0 @ W, out = t1 + bias.
        let mut g = Graph::new();
        let x = g.input("X", shape(&[4, 3])).unwrap();
        let w = g.input("W", shape(&[3, 2])).unwrap();
        let bias = g.input("bias", shape(&[2])).unwrap();
        let activated = g.unary(coffee_ten_ir::UnaryOp::Relu, x).unwrap();
        let prod = g.matmul(activated, w).unwrap();
        let out = g.binary(coffee_ten_ir::BinaryOp::Add, prod, bias).unwrap();
        assert_eq!(
            full_text(&g, out),
            concat!(
                "kernel k(X: f32[4, 3], W: f32[3, 2], bias: f32[2], t0: f32[4, 3], t1: f32[4, 2], out: f32[4, 2])\n",
                "for _i0 in 0..4:\n",
                "  for _i1 in 0..3:\n",
                "    t0[_i0, _i1] = relu(X[_i0, _i1])\n",
                "for i in 0..4:\n",
                "  for j in 0..2:\n",
                "    t1[i, j] = 0.0\n",
                "for i in 0..4:\n",
                "  for k in 0..3:\n",
                "    for j in 0..2:\n",
                "      t1[i, j] = t1[i, j] + (t0[i, k] * W[k, j])\n",
                "for _i0 in 0..4:\n",
                "  for _i1 in 0..2:\n",
                "    out[_i0, _i1] = t1[_i0, _i1] + bias[_i1]\n",
            )
        );
    }

    #[test]
    fn operand_used_by_two_matmuls_is_materialized_once() {
        // relu(X) @ W + relu(X) @ V with one relu node.
        let mut g = Graph::new();
        let x = g.input("X", shape(&[2, 2])).unwrap();
        let w = g.input("W", shape(&[2, 2])).unwrap();
        let v = g.input("V", shape(&[2, 2])).unwrap();
        let activated = g.unary(coffee_ten_ir::UnaryOp::Relu, x).unwrap();
        let left = g.matmul(activated, w).unwrap();
        let right = g.matmul(activated, v).unwrap();
        let sum = g.binary(coffee_ten_ir::BinaryOp::Add, left, right).unwrap();
        let text = full_text(&g, sum);
        assert!(text.starts_with(
            "kernel k(X: f32[2, 2], W: f32[2, 2], V: f32[2, 2], \
             t0: f32[2, 2], t1: f32[2, 2], t2: f32[2, 2], out: f32[2, 2])\n"
        ));
        assert_eq!(
            text.matches("t0[_i0, _i1] = relu(X[_i0, _i1])\n").count(),
            1
        );
        assert!(text.contains("      t1[i, j] = t1[i, j] + (t0[i, k] * W[k, j])\n"));
        assert!(text.contains("      t2[i, j] = t2[i, j] + (t0[i, k] * V[k, j])\n"));
        assert!(text.ends_with("    out[_i0, _i1] = t1[_i0, _i1] + t2[_i0, _i1]\n"));
    }

    #[test]
    fn square_of_one_operand_node_is_materialized_once() {
        // relu(X) @ relu(X): both operands are the same node.
        let mut g = Graph::new();
        let x = g.input("X", shape(&[2, 2])).unwrap();
        let activated = g.unary(coffee_ten_ir::UnaryOp::Relu, x).unwrap();
        let prod = g.matmul(activated, activated).unwrap();
        let text = full_text(&g, prod);
        assert!(text.starts_with("kernel k(X: f32[2, 2], t0: f32[2, 2], out: f32[2, 2])\n"));
        assert!(text.ends_with("      out[i, j] = out[i, j] + (t0[i, k] * t0[k, j])\n"));
    }

    #[test]
    fn input_named_like_a_materialized_temporary_is_a_name_clash() {
        // (A + 1) @ B has t0 only because of the operand.
        let mut g = Graph::new();
        let a = g.input("t0", shape(&[2, 2])).unwrap();
        let b = g.input("B", shape(&[2, 2])).unwrap();
        let one = g.constant(1.0);
        let shifted = g.binary(coffee_ten_ir::BinaryOp::Add, a, one).unwrap();
        let prod = g.matmul(shifted, b).unwrap();
        assert_eq!(
            lower(&g, prod, "k"),
            Err(LowerError::NameClash("t0".to_string()))
        );
    }

    /// `X = neg^x_negs(A)` with `A` of shape `(2, 2)`, `M = X @ B`, and
    /// `neg^out_negs(X) + M`. `X` is materialized and read as one leaf by the final nest.
    fn operand_chain_graph(x_negs: usize, out_negs: usize) -> (Graph, NodeId) {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 2])).unwrap();
        let b = g.input("B", shape(&[2, 2])).unwrap();
        let mut x = a;
        for _ in 0..x_negs {
            x = g.unary(coffee_ten_ir::UnaryOp::Neg, x).unwrap();
        }
        let prod = g.matmul(x, b).unwrap();
        let mut y = x;
        for _ in 0..out_negs {
            y = g.unary(coffee_ten_ir::UnaryOp::Neg, y).unwrap();
        }
        let out = g.binary(coffee_ten_ir::BinaryOp::Add, y, prod).unwrap();
        (g, out)
    }

    #[test]
    fn materialized_operand_counts_as_one_leaf_at_the_node_limit() {
        // Operand nest: MAX_EXPR_NODES nodes. Final nest: (MAX - 3) negs + X + M + add.
        let (g, out) = operand_chain_graph(MAX_EXPR_NODES - 1, MAX_EXPR_NODES - 3);
        assert_eq!(lower(&g, out, "k").unwrap().validate(), Ok(()));
    }

    #[test]
    fn final_nest_over_the_node_limit_is_an_error_with_a_materialized_operand() {
        let (g, out) = operand_chain_graph(MAX_EXPR_NODES - 1, MAX_EXPR_NODES - 2);
        assert_eq!(
            lower(&g, out, "k"),
            Err(LowerError::ExpressionTooLarge {
                nodes: MAX_EXPR_NODES + 1
            })
        );
    }

    #[test]
    fn operand_nest_over_the_node_limit_is_an_error() {
        let (g, out) = operand_chain_graph(MAX_EXPR_NODES, 0);
        assert_eq!(
            lower(&g, out, "k"),
            Err(LowerError::ExpressionTooLarge {
                nodes: MAX_EXPR_NODES + 1
            })
        );
    }

    #[test]
    fn matmul_with_an_empty_inner_dim_is_unsupported() {
        // (2, 0) @ (0, 3) is a valid (2, 3) zero matrix, but a loop of extent 0 is not valid.
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 0])).unwrap();
        let b = g.input("B", shape(&[0, 3])).unwrap();
        let prod = g.matmul(a, b).unwrap();
        assert_eq!(
            lower(&g, prod, "k"),
            Err(LowerError::Unsupported {
                node: prod,
                reason: "matmul has a zero-sized dimension"
            })
        );
    }

    fn reduce_of_input(op: coffee_ten_ir::ReduceOp, dims: &[usize]) -> (Graph, NodeId, NodeId) {
        let mut g = Graph::new();
        let x = g.input("x", shape(dims)).unwrap();
        let reduced = g.reduce(op, x).unwrap();
        (g, x, reduced)
    }

    #[test]
    fn sum_over_the_last_axis_gets_init_and_update_nests() {
        let (g, _, sum) = reduce_of_input(coffee_ten_ir::ReduceOp::Sum, &[2, 3]);
        assert_eq!(
            full_text(&g, sum),
            concat!(
                "kernel k(x: f32[2, 3], out: f32[2, 1])\n",
                "for _i0 in 0..2:\n",
                "  out[_i0, 0] = 0.0\n",
                "for _i0 in 0..2:\n",
                "  for r in 0..3:\n",
                "    out[_i0, 0] = out[_i0, 0] + x[_i0, r]\n",
            )
        );
    }

    #[test]
    fn max_over_the_last_axis_starts_at_the_first_element() {
        let (g, _, max) = reduce_of_input(coffee_ten_ir::ReduceOp::Max, &[2, 3]);
        assert_eq!(
            full_text(&g, max),
            concat!(
                "kernel k(x: f32[2, 3], out: f32[2, 1])\n",
                "for _i0 in 0..2:\n",
                "  out[_i0, 0] = x[_i0, 0]\n",
                "for _i0 in 0..2:\n",
                "  for r in 0..2:\n",
                "    out[_i0, 0] = max(out[_i0, 0], x[_i0, r + 1])\n",
            )
        );
    }

    #[test]
    fn sum_over_axis_zero_keeps_the_column_loops() {
        let mut g = Graph::new();
        let x = g.input("x", shape(&[2, 3])).unwrap();
        let sum = g.reduce_axis(coffee_ten_ir::ReduceOp::Sum, x, 0).unwrap();
        assert_eq!(
            full_text(&g, sum),
            concat!(
                "kernel k(x: f32[2, 3], out: f32[1, 3])\n",
                "for _i1 in 0..3:\n",
                "  out[0, _i1] = 0.0\n",
                "for _i1 in 0..3:\n",
                "  for r in 0..2:\n",
                "    out[0, _i1] = out[0, _i1] + x[r, _i1]\n",
            )
        );
    }

    #[test]
    fn sum_over_a_middle_axis_names_the_kept_axes() {
        let mut g = Graph::new();
        let x = g.input("x", shape(&[2, 3, 4])).unwrap();
        let sum = g.reduce_axis(coffee_ten_ir::ReduceOp::Sum, x, 1).unwrap();
        assert_eq!(
            full_text(&g, sum),
            concat!(
                "kernel k(x: f32[2, 3, 4], out: f32[2, 1, 4])\n",
                "for _i0 in 0..2:\n",
                "  for _i2 in 0..4:\n",
                "    out[_i0, 0, _i2] = 0.0\n",
                "for _i0 in 0..2:\n",
                "  for _i2 in 0..4:\n",
                "    for r in 0..3:\n",
                "      out[_i0, 0, _i2] = out[_i0, 0, _i2] + x[_i0, r, _i2]\n",
            )
        );
    }

    #[test]
    fn input_named_like_a_kept_axis_loop_is_a_name_clash() {
        // Reducing axis 0 reserves `_i1`, which a last-axis reduction of a matrix does not use
        // as a reduction loop (its only `i` loop is `_i0`).
        let mut g = Graph::new();
        let x = g.input("_i1", shape(&[2, 3])).unwrap();
        let sum = g.reduce_axis(coffee_ten_ir::ReduceOp::Sum, x, 0).unwrap();
        assert_eq!(
            lower(&g, sum, "k"),
            Err(LowerError::NameClash("_i1".to_string()))
        );
    }

    #[test]
    fn reduce_of_a_vector_has_no_leading_loops() {
        let (g, _, max) = reduce_of_input(coffee_ten_ir::ReduceOp::Max, &[4]);
        assert_eq!(
            full_text(&g, max),
            concat!(
                "kernel k(x: f32[4], out: f32[1])\n",
                "out[0] = x[0]\n",
                "for r in 0..3:\n",
                "  out[0] = max(out[0], x[r + 1])\n",
            )
        );
        let (g, _, sum) = reduce_of_input(coffee_ten_ir::ReduceOp::Sum, &[4]);
        assert_eq!(
            full_text(&g, sum),
            concat!(
                "kernel k(x: f32[4], out: f32[1])\n",
                "out[0] = 0.0\n",
                "for r in 0..4:\n",
                "  out[0] = out[0] + x[r]\n",
            )
        );
    }

    #[test]
    fn max_over_one_element_has_no_update_nest() {
        let (g, _, max) = reduce_of_input(coffee_ten_ir::ReduceOp::Max, &[2, 1]);
        assert_eq!(
            full_text(&g, max),
            concat!(
                "kernel k(x: f32[2, 1], out: f32[2, 1])\n",
                "for _i0 in 0..2:\n",
                "  out[_i0, 0] = x[_i0, 0]\n",
            )
        );
        // Sum over one element still adds it to 0.0 (-0.0 + 0.0 is +0.0, as in the interpreter).
        let (g, _, sum) = reduce_of_input(coffee_ten_ir::ReduceOp::Sum, &[2, 1]);
        assert_eq!(full_text(&g, sum).matches("for r in 0..1:").count(), 1);
    }

    #[test]
    fn x_minus_max_x_is_two_reduce_nests_and_an_elementwise_nest() {
        let (mut g, x, max) = reduce_of_input(coffee_ten_ir::ReduceOp::Max, &[2, 3]);
        let shifted = g.binary(coffee_ten_ir::BinaryOp::Sub, x, max).unwrap();
        assert_eq!(
            full_text(&g, shifted),
            concat!(
                "kernel k(x: f32[2, 3], t0: f32[2, 1], out: f32[2, 3])\n",
                "for _i0 in 0..2:\n",
                "  t0[_i0, 0] = x[_i0, 0]\n",
                "for _i0 in 0..2:\n",
                "  for r in 0..2:\n",
                "    t0[_i0, 0] = max(t0[_i0, 0], x[_i0, r + 1])\n",
                "for _i0 in 0..2:\n",
                "  for _i1 in 0..3:\n",
                "    out[_i0, _i1] = x[_i0, _i1] - t0[_i0, 0]\n",
            )
        );
    }

    #[test]
    fn reduce_of_a_computed_operand_materializes_it_first() {
        // sum(A * 2): t0 = A * 2, out = row sums of t0.
        let mut g = Graph::new();
        let a = g.input("A", shape(&[2, 3])).unwrap();
        let two = g.constant(2.0);
        let doubled = g.binary(coffee_ten_ir::BinaryOp::Mul, a, two).unwrap();
        let sum = g.reduce(coffee_ten_ir::ReduceOp::Sum, doubled).unwrap();
        assert_eq!(
            full_text(&g, sum),
            concat!(
                "kernel k(A: f32[2, 3], t0: f32[2, 3], out: f32[2, 1])\n",
                "for _i0 in 0..2:\n",
                "  for _i1 in 0..3:\n",
                "    t0[_i0, _i1] = A[_i0, _i1] * 2.0\n",
                "for _i0 in 0..2:\n",
                "  out[_i0, 0] = 0.0\n",
                "for _i0 in 0..2:\n",
                "  for r in 0..3:\n",
                "    out[_i0, 0] = out[_i0, 0] + t0[_i0, r]\n",
            )
        );
    }

    #[test]
    fn matmul_feeds_a_reduce_which_feeds_a_matmul() {
        // sum(A @ B) is (4, 1); (that) @ C with C (1, 2) is (4, 2).
        let (mut g, _, _, prod) = matmul_graph();
        let sum = g.reduce(coffee_ten_ir::ReduceOp::Sum, prod).unwrap();
        let c = g.input("C", shape(&[1, 2])).unwrap();
        let out = g.matmul(sum, c).unwrap();
        let text = full_text(&g, out);
        assert!(text.starts_with(
            "kernel k(A: f32[4, 3], B: f32[3, 2], C: f32[1, 2], \
             t0: f32[4, 2], t1: f32[4, 1], out: f32[4, 2])\n"
        ));
        let positions = [
            "      t0[i, j] = t0[i, j] + (A[i, k] * B[k, j])\n",
            "    t1[_i0, 0] = t1[_i0, 0] + t0[_i0, r]\n",
            "      out[i, j] = out[i, j] + (t1[i, k] * C[k, j])\n",
        ]
        .map(|line| text.find(line).unwrap_or_else(|| panic!("{line}\n{text}")));
        assert!(
            positions[0] < positions[1] && positions[1] < positions[2],
            "{text}"
        );
    }

    #[test]
    fn two_reduces_of_one_operand_share_it() {
        // max(relu(X)) + sum(relu(X)) with one relu node: one materialized operand.
        let mut g = Graph::new();
        let x = g.input("X", shape(&[2, 3])).unwrap();
        let activated = g.unary(coffee_ten_ir::UnaryOp::Relu, x).unwrap();
        let max = g.reduce(coffee_ten_ir::ReduceOp::Max, activated).unwrap();
        let sum = g.reduce(coffee_ten_ir::ReduceOp::Sum, activated).unwrap();
        let out = g.binary(coffee_ten_ir::BinaryOp::Add, max, sum).unwrap();
        let text = full_text(&g, out);
        assert!(text.starts_with(
            "kernel k(X: f32[2, 3], t0: f32[2, 3], t1: f32[2, 1], t2: f32[2, 1], \
             out: f32[2, 1])\n"
        ));
        assert_eq!(
            text.matches("t0[_i0, _i1] = relu(X[_i0, _i1])\n").count(),
            1
        );
        assert!(
            text.ends_with("    out[_i0, _i1] = t1[_i0, 0] + t2[_i0, 0]\n"),
            "{text}"
        );
    }

    #[test]
    fn reduce_is_not_elementwise() {
        let (mut g, x, max) = reduce_of_input(coffee_ten_ir::ReduceOp::Max, &[2, 3]);
        assert_eq!(
            lower_elementwise(&g, max, "k"),
            Err(LowerError::NotElementwise(max))
        );
        let shifted = g.binary(coffee_ten_ir::BinaryOp::Sub, x, max).unwrap();
        assert_eq!(
            lower_elementwise(&g, shifted, "k"),
            Err(LowerError::NotElementwise(max))
        );
    }

    #[test]
    fn input_named_like_a_reduce_loop_variable_is_a_name_clash() {
        for clash in ["r", "_i0", "out", "t0"] {
            let mut g = Graph::new();
            let x = g.input(clash, shape(&[2, 3])).unwrap();
            let neg = g.unary(coffee_ten_ir::UnaryOp::Neg, x).unwrap();
            let sum = g.reduce(coffee_ten_ir::ReduceOp::Sum, neg).unwrap();
            let out = g.unary(coffee_ten_ir::UnaryOp::Relu, sum).unwrap();
            assert_eq!(
                lower(&g, out, "k"),
                Err(LowerError::NameClash(clash.to_string())),
                "input {clash}"
            );
        }
        // A reduce that reads the input directly still reserves its loop `_i0`.
        let mut g = Graph::new();
        let x = g.input("_i0", shape(&[2, 3])).unwrap();
        let sum = g.reduce(coffee_ten_ir::ReduceOp::Sum, x).unwrap();
        assert_eq!(
            lower(&g, sum, "k"),
            Err(LowerError::NameClash("_i0".to_string()))
        );
    }

    #[test]
    fn r_is_free_without_a_reduce() {
        let mut g = Graph::new();
        let r = g.input("r", shape(&[2])).unwrap();
        let out = g.unary(coffee_ten_ir::UnaryOp::Neg, r).unwrap();
        assert_eq!(
            lower(&g, out, "n").unwrap(),
            lower_elementwise(&g, out, "n").unwrap()
        );
    }

    #[test]
    fn reduce_counts_as_one_leaf_at_the_node_limit() {
        let (mut g, _, mut y) = reduce_of_input(coffee_ten_ir::ReduceOp::Sum, &[2, 3]);
        for _ in 0..MAX_EXPR_NODES - 1 {
            y = g.unary(coffee_ten_ir::UnaryOp::Neg, y).unwrap();
        }
        assert_eq!(lower(&g, y, "k").unwrap().validate(), Ok(()));
        let over = g.unary(coffee_ten_ir::UnaryOp::Neg, y).unwrap();
        assert_eq!(
            lower(&g, over, "k"),
            Err(LowerError::ExpressionTooLarge {
                nodes: MAX_EXPR_NODES + 1
            })
        );
    }

    #[test]
    fn zero_sized_matmul_output_is_an_error() {
        let mut g = Graph::new();
        let a = g.input("A", shape(&[0, 3])).unwrap();
        let b = g.input("B", shape(&[3, 2])).unwrap();
        let prod = g.matmul(a, b).unwrap();
        assert_eq!(lower(&g, prod, "k"), Err(LowerError::ZeroSizedOutput));
    }

    #[test]
    fn unknown_output_node_is_an_error_in_lower() {
        let mut big = Graph::new();
        let ids: Vec<NodeId> = (0..6).map(|_| big.constant(0.0)).collect();
        let g = Graph::new();
        assert_eq!(lower(&g, ids[5], "k"), Err(LowerError::UnknownNode(ids[5])));
    }

    #[test]
    fn input_named_like_a_used_temporary_is_a_name_clash() {
        let (g, out) = relu_matmul_bias("t0");
        assert_eq!(
            lower(&g, out, "k"),
            Err(LowerError::NameClash("t0".to_string()))
        );
    }

    #[test]
    fn input_named_like_an_unused_temporary_is_fine() {
        // Here the matmul is the output, so there is no t0.
        let mut g = Graph::new();
        let a = g.input("t0", shape(&[2, 2])).unwrap();
        let b = g.input("B", shape(&[2, 2])).unwrap();
        let prod = g.matmul(a, b).unwrap();
        assert!(full_text(&g, prod).starts_with("kernel k(t0: f32[2, 2], B"));
    }

    #[test]
    fn input_named_like_a_matmul_loop_variable_is_a_name_clash() {
        for clash in ["i", "j", "k", "out"] {
            let (g, out) = relu_matmul_bias(clash);
            assert_eq!(
                lower(&g, out, "k"),
                Err(LowerError::NameClash(clash.to_string())),
                "input {clash}"
            );
        }
    }

    #[test]
    fn input_named_like_an_elementwise_loop_variable_is_a_name_clash() {
        let (g, out) = relu_matmul_bias("_i1");
        assert_eq!(
            lower(&g, out, "k"),
            Err(LowerError::NameClash("_i1".to_string()))
        );
    }

    #[test]
    fn matmul_loop_variable_names_are_free_without_a_matmul() {
        let mut g = Graph::new();
        let k = g.input("k", shape(&[2])).unwrap();
        let out = g.unary(coffee_ten_ir::UnaryOp::Neg, k).unwrap();
        assert_eq!(
            lower(&g, out, "n").unwrap(),
            lower_elementwise(&g, out, "n").unwrap()
        );
    }

    /// `matmul` followed by `negs` neg nodes: a tree of `negs + 1` nodes.
    fn neg_chain_over_matmul(negs: usize) -> (Graph, NodeId) {
        let (mut g, _, _, mut x) = matmul_graph();
        for _ in 0..negs {
            x = g.unary(coffee_ten_ir::UnaryOp::Neg, x).unwrap();
        }
        (g, x)
    }

    #[test]
    fn matmul_counts_as_one_leaf_at_the_node_limit() {
        let (g, out) = neg_chain_over_matmul(MAX_EXPR_NODES - 1);
        assert_eq!(lower(&g, out, "k").unwrap().validate(), Ok(()));
    }

    #[test]
    fn matmul_expression_over_the_node_limit_is_an_error() {
        let (g, out) = neg_chain_over_matmul(MAX_EXPR_NODES);
        assert_eq!(
            lower(&g, out, "k"),
            Err(LowerError::ExpressionTooLarge {
                nodes: MAX_EXPR_NODES + 1
            })
        );
    }

    /// `x` (input named `input`, shape `[2]`) doubled `times` times: `y = y + y`.
    fn doubling(input: &str, times: usize) -> (Graph, NodeId) {
        let mut g = Graph::new();
        let mut y = g.input(input, shape(&[2])).unwrap();
        for _ in 0..times {
            y = g.binary(coffee_ten_ir::BinaryOp::Add, y, y).unwrap();
        }
        (g, y)
    }

    #[test]
    fn doubling_under_the_node_limit_has_no_temporaries() {
        // 8 doublings: 511 tree nodes, lowered exactly as before (one nest, no temporaries).
        let (g, y) = doubling("x", 8);
        let kernel = lower(&g, y, "k").unwrap();
        assert_eq!(kernel, lower_elementwise(&g, y, "k").unwrap());
        assert_eq!(kernel.buffers.len(), 2);
    }

    #[test]
    fn doubling_over_the_node_limit_materializes_shared_nodes() {
        // 9 doublings were refused as 1023 nodes; each shared node now gets one temporary.
        let (g, y) = doubling("x", 9);
        assert_eq!(
            lower_elementwise(&g, y, "k"),
            Err(LowerError::ExpressionTooLarge { nodes: 1023 })
        );
        let mut expected = String::from("kernel k(x: f32[2], ");
        for t in 0..8 {
            expected += &format!("t{t}: f32[2], ");
        }
        expected += "out: f32[2])\n";
        let mut previous = "x".to_string();
        for target in (0..8).map(|t| format!("t{t}")).chain(["out".to_string()]) {
            expected +=
                &format!("for _i0 in 0..2:\n  {target}[_i0] = {previous}[_i0] + {previous}[_i0]\n");
            previous = target;
        }
        assert_eq!(full_text(&g, y), expected);
    }

    #[test]
    fn deep_doubling_is_linear_in_graph_nodes() {
        // 2^61 - 1 tree nodes, 61 graph nodes: 59 temporaries and 60 nests of one add.
        let (g, y) = doubling("x", 60);
        let kernel = lower(&g, y, "k").unwrap();
        assert_eq!(kernel.validate(), Ok(()));
        assert_eq!(kernel.buffers.len(), 61);
        assert_eq!(kernel.nests.len(), 60);
    }

    #[test]
    fn shared_nodes_are_materialized_only_past_the_node_limit() {
        // 8 doublings (511 nodes) under `negs` negations: the tree has 511 + negs nodes.
        let graph = |negs: usize| {
            let (mut g, mut y) = doubling("x", 8);
            for _ in 0..negs {
                y = g.unary(coffee_ten_ir::UnaryOp::Neg, y).unwrap();
            }
            (g, y)
        };
        let (g, y) = graph(MAX_EXPR_NODES - 511);
        let at_limit = lower(&g, y, "k").unwrap();
        assert_eq!(at_limit, lower_elementwise(&g, y, "k").unwrap());
        assert_eq!(at_limit.nests.len(), 1);

        let (g, y) = graph(MAX_EXPR_NODES - 510);
        let past = lower(&g, y, "k").unwrap();
        assert_eq!(past.validate(), Ok(()));
        // The 7 shared doublings get temporaries; the last doubling is used once.
        assert_eq!(past.nests.len(), 8);
        assert_eq!(past.buffers.len(), 9);
    }

    #[test]
    fn a_large_tree_without_sharing_is_still_refused() {
        // After the shared doublings get temporaries, the nest of the output is the negation
        // chain over the last doubling `t7 + t7` (used once): negs + 3 nodes.
        let graph = |negs: usize| {
            let (mut g, mut y) = doubling("x", 9);
            for _ in 0..negs {
                y = g.unary(coffee_ten_ir::UnaryOp::Neg, y).unwrap();
            }
            (g, y)
        };
        let (g, y) = graph(MAX_EXPR_NODES - 2);
        assert_eq!(
            lower(&g, y, "k"),
            Err(LowerError::ExpressionTooLarge {
                nodes: MAX_EXPR_NODES + 1
            })
        );
        let (g, y) = graph(MAX_EXPR_NODES - 3);
        assert_eq!(lower(&g, y, "k").unwrap().validate(), Ok(()));
    }

    #[test]
    fn inputs_named_like_shared_temporaries_clash() {
        // 9 doublings make temporaries t0 .. t7.
        let (g, y) = doubling("t7", 9);
        assert_eq!(
            lower(&g, y, "k"),
            Err(LowerError::NameClash("t7".to_string()))
        );
        let (g, y) = doubling("t8", 9);
        assert_eq!(lower(&g, y, "k").unwrap().validate(), Ok(()));
    }

    #[test]
    fn materialized_nodes_keep_operand_order_and_identity() {
        // s = a - b and d = b - a are different nodes with the same operands; neither may
        // stand in for the other, and neither subtraction may be swapped. u = s / d is shared.
        // out = (u - (u max d)) after a chain that pushes the tree over the limit.
        use coffee_ten_ir::BinaryOp::{Div, Max, Sub};
        let mut g = Graph::new();
        let a = g.input("a", shape(&[2])).unwrap();
        let b = g.input("b", shape(&[2])).unwrap();
        let s = g.binary(Sub, a, b).unwrap();
        let d = g.binary(Sub, b, a).unwrap();
        let mut u = g.binary(Div, s, d).unwrap();
        for _ in 0..8 {
            u = g.binary(Sub, u, u).unwrap();
        }
        let m = g.binary(Max, u, d).unwrap();
        let out = g.binary(Sub, u, m).unwrap();
        let text = full_text(&g, out);
        let lines: Vec<&str> = text
            .lines()
            .skip(1)
            .filter(|l| !l.starts_with("for "))
            .collect();
        // `s` is used once and stays inline; `d` and the chain of `u` are shared.
        assert_eq!(
            lines[..3],
            [
                "  t0[_i0] = b[_i0] - a[_i0]",
                "  t1[_i0] = (a[_i0] - b[_i0]) / t0[_i0]",
                "  t2[_i0] = t1[_i0] - t1[_i0]",
            ]
        );
        assert_eq!(lines[9], "  t9[_i0] = t8[_i0] - t8[_i0]");
        assert_eq!(lines[10], "  out[_i0] = t9[_i0] - max(t9[_i0], t0[_i0])");
        assert_eq!(lines.len(), 11);
    }

    #[test]
    fn matmul_operand_with_a_doubling_dag_lowers() {
        // (A doubled 9 times) @ B: the operand's shared nodes get temporaries before it.
        let mut g = Graph::new();
        let mut a = g.input("A", shape(&[2, 3])).unwrap();
        let b = g.input("B", shape(&[3, 2])).unwrap();
        for _ in 0..9 {
            a = g.binary(coffee_ten_ir::BinaryOp::Add, a, a).unwrap();
        }
        let prod = g.matmul(a, b).unwrap();
        let kernel = lower(&g, prod, "k").unwrap();
        assert_eq!(kernel.validate(), Ok(()));
        // 8 shared temporaries, the operand temporary, then the matmul init and update.
        assert_eq!(kernel.nests.len(), 11);
        assert_eq!(kernel.buffers.len(), 2 + 9 + 1);
        assert_eq!(kernel.buffers[10].name, "t8");
    }
}
