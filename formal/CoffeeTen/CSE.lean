import CoffeeTen.Syntax
import CoffeeTen.Semantics

namespace CoffeeTen

/-!
Lowering of a graph DAG to a loop-IR expression tree, and the CSE that
`lower` applies when that tree would exceed `MAX_EXPR_NODES`.

Corresponds to:
- `tree_size`, `lower_value`, `shared_to_materialize`, `materialize_shared`,
  `checked_elementwise_nest` in `crates/coffee-ten-loop/src/lower.rs`
- `MAX_EXPR_NODES`

`lower_elementwise` refuses a tree past the limit and does not CSE; this model
follows `lower`, which materializes shared nodes.

The tree is cut at leaves: inputs, constants, and nodes that already have a
buffer. A node used more than once (and not a leaf, and not the root) is
materialized, in node order.
-/

/-- `hasBuffer i` is true when node `i` already has a kernel buffer. -/
abbrev HasBuffer := Nat → Bool

def Graph.nodeIsLeaf (g : Graph) (hasBuffer : HasBuffer) (i : Nat) : Bool :=
  hasBuffer i ||
    match g.get? i with
    | some n => n.isLeafOp
    | none => true

/-- Number of nodes in the expanded expression tree of `root`.
Matches `tree_size`: shared nodes count once per use; leaves count as 1.
Uses unbounded `Nat` rather than `usize` saturating add; graphs that lower
are far below `usize::MAX`. -/
def treeSize (g : Graph) (hasBuffer : HasBuffer) (root : Nat) : Nat :=
  Id.run do
    let mut size : Array Nat := Array.replicate (root + 1) 0
    for index in [: root + 1] do
      let s :=
        if g.nodeIsLeaf hasBuffer index then
          1
        else
          match g.get? index with
          | some (.unary _ x) => size.getD x 0 + 1
          | some (.binary _ a b) => size.getD a 0 + size.getD b 0 + 1
          | _ => 1
      size := size.set! index s
    size.getD root 0

/-- Shared nodes to materialize before the nest of `root`, in node order.
Matches `shared_to_materialize`. -/
def sharedToMaterialize (g : Graph) (root : Nat) (hasBuffer : HasBuffer) : List Nat :=
  if treeSize g hasBuffer root ≤ maxExprNodes then
    []
  else
    Id.run do
      let n := root + 1
      let mut uses : Array Nat := Array.replicate n 0
      uses := uses.set! root 1
      for offset in [: n] do
        let index := root - offset
        if uses.getD index 0 == 0 then
          continue
        if index != root && g.nodeIsLeaf hasBuffer index then
          continue
        match g.get? index with
        | some (.unary _ x) =>
          if x < n then
            uses := uses.set! x (uses.getD x 0 + 1)
        | some (.binary _ a b) =>
          if a < n then
            uses := uses.set! a (uses.getD a 0 + 1)
          if b < n then
            uses := uses.set! b (uses.getD b 0 + 1)
        | _ =>
          pure ()
      let mut out : List Nat := []
      for index in [: root] do
        if uses.getD index 0 > 1 && !g.nodeIsLeaf hasBuffer index then
          out := out ++ [index]
      out

/-- Expand node `id` to a loop-IR expression. Matches `lower_value` at one
loop point: a node with a buffer is a load; otherwise the operator is expanded.

The `x < id` guards make the recursion well-founded on every graph. On a
well-formed graph they are always true, so they do not change the result. -/
def lowerValue (g : Graph) (m : BufMap) (id : Nat) : Expr :=
  match m.get id with
  | some buf => .load buf
  | none =>
    match g.get? id with
    | some (.input _) => .load 0
    | some (.const n) => .const n
    | some (.unary op x) =>
      if x < id then .unary op (lowerValue g m x) else .const 0
    | some (.binary op a b) =>
      if a < id ∧ b < id then
        .binary op (lowerValue g m a) (lowerValue g m b)
      else
        .const 0
    | none => .const 0
termination_by id

/-- Result of CSE + lowering of one elementwise graph. -/
inductive CseResult where
  | ok (p : Program)
  | tooLarge (nodes : Nat)
  | badGraph
  deriving Repr

def nestTooLarge (g : Graph) (m : BufMap) (root : Nat) : Option Nat :=
  let n := treeSize g m.hasBuffer root
  if n > maxExprNodes then some n else none

/-- Materialize each shared node in order, matching `materialize_shared`. -/
def materializeShared (g : Graph) :
    List Nat → BufMap → List (Nat × Expr) → Except Nat (BufMap × List (Nat × Expr))
  | [], m, binds => .ok (m, binds)
  | id :: rest, m, binds =>
    match nestTooLarge g m id with
    | some n => .error n
    | none =>
      let buf := m.nextBuf
      let e := lowerValue g m id
      materializeShared g rest (m.materialize id) (binds ++ [(buf, e)])

/-- True when some shared node index is outside the graph. The real
`shared_to_materialize` only returns indices `< output`, so this is a
model-side sanity check used by the preservation proof. -/
def sharedOutOfRange (g : Graph) (shared : List Nat) : Bool :=
  shared.any fun id => decide (id ≥ g.nodes.size)

/-- CSE + lowering of the elementwise graph ending at `output`.

Mirrors `lower` on an elementwise graph:
1. inputs get buffers;
2. if the output tree is past `MAX_EXPR_NODES`, shared nodes are materialized
   in node order, each as its own store;
3. the output is stored as the result expression;
4. any nest whose tree is still past the limit is `tooLarge`. -/
def cse (g : Graph) (output : Nat) : CseResult :=
  if !g.wf || output ≥ g.nodes.size then
    .badGraph
  else
    let m0 := initBufMap g
    let shared := sharedToMaterialize g output m0.hasBuffer
    if sharedOutOfRange g shared then
      .badGraph
    else
      match materializeShared g shared m0 [] with
      | .error n => .tooLarge n
      | .ok (m, binds) =>
        match nestTooLarge g m output with
        | some n => .tooLarge n
        | none => .ok { binds, result := lowerValue g m output }

/-- Expand the output to a single expression tree, with no CSE.
This is what `lower_elementwise` builds (and what `lower` builds when the
tree fits in `MAX_EXPR_NODES`). -/
def expand (g : Graph) (output : Nat) : Expr :=
  lowerValue g (initBufMap g) output

end CoffeeTen
