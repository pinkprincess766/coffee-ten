# Formal verification of expression CSE and lowering

This note describes the Lean 4 model in [`formal/`](../formal/). The proofs are
machine-checked. They are not a verification of the Rust compiler as a whole.

Build and check:

```text
cd formal
lake build
python3 conformance/check.py
```

`conformance/check.py` runs the real interpreter (`run_f32`), `lower`, and
`emit_c` on a fixed case list and compares the results with the Lean executable
`coffee_eval`.

## What is modelled

The model covers the scalar expression language that lowering CSE and C
expression lowering operate on.

| Model | Real code |
| --- | --- |
| `Expr` (`load`, `const`, `unary`, `binary`) | `coffee_ten_loop::Expr` in `crates/coffee-ten-loop/src/lib.rs` |
| `UnaryOp` / `BinaryOp` | the same enums in the loop IR and in `coffee_ten_ir` |
| `Graph` / `Node` | the elementwise fragment of `coffee_ten_ir::Graph` (`Input`, `Const`, `Unary`, `Binary`) |
| `evalGraph` | `coffee_ten_interp::evaluate`: each reachable node once, in arena order |
| `treeSize`, `sharedToMaterialize`, `materializeShared`, `lowerValue`, `cse` | `tree_size`, `shared_to_materialize`, `materialize_shared`, `lower_value`, and the elementwise path of `lower` in `crates/coffee-ten-loop/src/lower.rs` |
| `maxExprNodes = 1000` | `MAX_EXPR_NODES` |
| `lowerANF` / `lowerProgram` | sequential lowering of an expression to temporaries; the proved lowered form |
| `hoistDeep`, `lowerHoist`, `maxParenDepth = 200` | `hoisted_c`, `hoisted_operand_c`, `fit_one_more`, `hoist`, and the `MAX_PAREN_DEPTH` test in `nest_c` (`crates/coffee-ten-codegen-c/src/lib.rs`) |

A load is a buffer index at one loop point. That is the part of `Access` that
CSE and expression lowering inspect: they treat a buffered node as a leaf and
do not rewrite the operator.

### Semantics

Evaluation is parametric in an `Interp`: a value type plus interpretations of
constants and of `neg`, `relu`, `exp`, `add`, `sub`, `mul`, `div`, and `max`.
The theorems therefore apply to every such interpretation, including IEEE-754
binary32 as used by `run_f32` and by the C backend.

CSE and lowering are sound for floats because they reuse identical
computations and only name already-computed subexpressions. They do not
reassociate, commute, or apply identities such as `x * 1`. Operand order is
preserved, matching `materialized_nodes_keep_operand_order_and_identity` in
`lower.rs`.

The executable checker instantiates `Interp` with integers. Conformance cases
use integer-valued `f32` inputs and avoid `div` and `exp`, so `run_f32` agrees
with that instantiation. `relu` and `max` follow the real tests
`x > 0 ? x : 0` and `a > b ? a : b`.

## Theorems

All four statements are in namespace `CoffeeTen`. They are proved with no
`sorry`, no `admit`, and no custom `axiom`. `#print axioms` reports only Lean's
standard axioms `propext`, `Classical.choice`, and `Quot.sound`.

### Expansion

`expand_preserves_semantics`:

```lean
theorem expand_preserves_semantics (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (hwf : g.wf = true) (output : Nat) (hout : output < g.nodes.size) :
    evalExpr I (inputEnv I g inputs) (expand g output) =
      evalGraph I g inputs output
```

Expanding a well-formed elementwise DAG to a tree (`lower_value` with only
input buffers) preserves the value.

### CSE

`cse_preserves_semantics`:

```lean
theorem cse_preserves_semantics (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (output : Nat) (p : Program)
    (hwf : g.wf = true) (hout : output < g.nodes.size)
    (hok : cse g output = .ok p) :
    evalProgram I (inputEnv I g inputs) p = evalGraph I g inputs output
```

When the model's `cse` succeeds, evaluating the resulting program — stores of
materialized shared nodes, then the output expression — equals evaluating the
original graph. If the expanded tree has at most `MAX_EXPR_NODES` nodes, `cse`
emits that tree and no extra stores, matching `lower` on graphs that already
fit. If the tree is larger, shared non-leaf nodes are materialized in node
order, matching `shared_to_materialize` and `materialize_shared`.

### Lowering

`lower_preserves_semantics`:

```lean
theorem lower_preserves_semantics (I : Interp) (e : Expr) (env : Nat → I.Val)
    (tempBase : Nat) (hloads : loadsBelow e tempBase) :
    evalProgram I env (lowerANF e tempBase) = evalExpr I env e
```

ANF lowering stores every non-atomic subexpression in a fresh temporary, left
to right, and preserves the value. `hloads` says every load of `e` names a
buffer below `tempBase`, so the fresh temporaries cannot alias existing
buffers.

`lowerProgram_preserves_semantics` lifts the same fact to a program of stores.

The C backend does not always emit this ANF form. `nest_c` keeps the original
expression when its parenthesis depth is at most 200, and otherwise runs
`hoisted_c`. The model implements that depth-triggered hoist as `lowerHoist`.
The conformance check compares the number of temporaries `lowerHoist`
introduces with the number of `float ct_t…` declarations `emit_c` prints. The
preservation theorem is proved for ANF lowering, which names the same
subexpressions `hoisted_c` may name; both only introduce stores of
already-computed values.

### Pipeline

`pipeline_preserves_semantics`:

```lean
theorem pipeline_preserves_semantics (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (output : Nat) (p : Program) (tempBase : Nat)
    (hwf : g.wf = true) (hout : output < g.nodes.size)
    (hok : cse g output = .ok p)
    (hloads : programLoadsBelow p tempBase)
    (hfresh : ∀ b e, (b, e) ∈ p.binds → b < tempBase) :
    evalProgram I (inputEnv I g inputs) (lowerProgram p tempBase) =
      evalGraph I g inputs output
```

CSE followed by ANF lowering of every store and of the result preserves the
graph value.

## Trust base

The trusted items are:

- Lean 4.37.1, pinned by `formal/lean-toolchain`
- the Lean kernel, including the standard axioms listed above
- the definitions in `formal/CoffeeTen/`

The correspondence between those definitions and the Rust sources is not
itself proved. It is checked by reading the sources named above and by the
differential test in `formal/conformance/`. That test is deterministic: fixed
cases, integer values, no randomness.

CI builds the Lean project with `lake build`, fails if any `.lean` file under
`formal/` contains `sorry`, `admit`, or `axiom`, and runs the differential
check.

## What is not proved

- The Rust compiler, interpreter, and C backend are not verified. A bug in
  those programs is outside the Lean theorems. The differential check can
  catch a drift between the model and the current sources on the committed
  cases; it is not a proof for every graph.
- Matmul, reductions, broadcasting, shapes, affine indices, loop nests,
  schedules, and clang are not modelled. The theorems are about the scalar
  expression at one point of an elementwise computation.
- `lower_elementwise` still refuses a tree past `MAX_EXPR_NODES` and does not
  run this CSE. The model follows `lower`.
- Floating-point rounding, NaN payloads, signed zeros, and the platform
  `exp`/`expf` are not modelled as IEEE operations. The proofs do not need
  those details: they hold for an arbitrary interpretation of the operators.
- Codegen's parenthesis count treats each scalar load as depth 0. Real C
  indices such as `A[i + 1]` add parentheses; the model matches `expr_c` on
  the expression tree, not on affine indices.
- `tree_size` in Rust saturates at `usize::MAX`. The model uses unbounded
  `Nat`. Graphs that lower are far below that limit.
- The model rejects a CSE result whose shared-node indices fall outside the
  graph. The real `shared_to_materialize` only returns indices below the
  output, so this check does not change successful lowerings.
- No claim is made about compilation time, code size, or the 1000-node and
  200-parenthesis limits beyond the fact that the model uses the same
  constants when deciding whether to materialize or hoist.

## Conformance cases

`formal/conformance/cases.txt` includes a plain add, a shared `x + x` tree
under the node limit, mixed `neg`/`sub`/`mul`/`relu`/`max`, a constant,
nine doublings (the CSE path that materializes eight shared adds), and 201
negations (the C hoist path). Each case compares the interpreter value, the
lowered nest expressions, and the C temporary count.
