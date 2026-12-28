namespace CoffeeTen

/-!
Syntax of the coffee-ten expression language that CSE and lowering operate on.

Corresponds to:
- `coffee_ten_loop::Expr`, `UnaryOp`, `BinaryOp` in `crates/coffee-ten-loop/src/lib.rs`
- the elementwise fragment of `coffee_ten_ir::Op` in `crates/coffee-ten-ir/src/graph.rs`
  (`Input`, `Const`, `Unary`, `Binary`)

Loads carry a buffer index, matching `Access.buffer`. Affine indices, shapes, loops,
matmul and reduce are outside this model: CSE and expression lowering act on the
scalar expression at one loop point, and those constructs only choose which buffers
are read.
-/

/-- Unary operators of the loop IR / graph IR. -/
inductive UnaryOp where
  | neg
  | relu
  | exp
  deriving DecidableEq, Repr, Inhabited

/-- Binary operators of the loop IR / graph IR. -/
inductive BinaryOp where
  | add
  | sub
  | mul
  | div
  | max
  deriving DecidableEq, Repr, Inhabited

/-- Loop-IR expressions (`coffee_ten_loop::Expr`).

`load b` is a read of buffer `b` at the current loop point. Constants are integers
in the model; the real IR stores `f32`. Conformance uses integer-valued `f32`s. -/
inductive Expr where
  | load  (buf : Nat)
  | const (n : Int)
  | unary (op : UnaryOp) (e : Expr)
  | binary (op : BinaryOp) (a b : Expr)
  deriving DecidableEq, Repr, Inhabited

/-- Elementwise graph nodes (`coffee_ten_ir::Op` without matmul/reduce).

Operands are node indices. A well-formed graph is an SSA DAG: every operand index
is strictly smaller than the node that uses it (`Graph.wf`). -/
inductive Node where
  | input (name : String)
  | const (n : Int)
  | unary (op : UnaryOp) (x : Nat)
  | binary (op : BinaryOp) (a b : Nat)
  deriving DecidableEq, Repr, Inhabited

/-- Graph IR arena (`coffee_ten_ir::Graph`), elementwise fragment. -/
structure Graph where
  nodes : Array Node
  deriving Repr, Inhabited

/-- A lowered program: a sequence of buffer stores, then a result expression.

This is the scalar content of
- lowering CSE (`materialize_shared` in `crates/coffee-ten-loop/src/lower.rs`):
  each shared node becomes a nest that stores one temporary buffer;
- C codegen hoisting (`hoisted_c` in `crates/coffee-ten-codegen-c/src/lib.rs`):
  each hoisted subexpression becomes a `float` temporary. -/
structure Program where
  /-- `(buffer, value)` stores, in order. Later stores may load earlier buffers. -/
  binds  : List (Nat × Expr)
  result : Expr
  deriving DecidableEq, Repr, Inhabited

/-- Same node limit as `coffee_ten_loop::MAX_EXPR_NODES`. -/
def maxExprNodes : Nat := 1000

/-- Same parenthesis limit as `MAX_PAREN_DEPTH` in the C backend. -/
def maxParenDepth : Nat := 200

def Node.isLeafOp : Node → Bool
  | .input _ | .const _ => true
  | .unary _ _ | .binary _ _ _ => false

def Node.operands : Node → List Nat
  | .input _ | .const _ => []
  | .unary _ x => [x]
  | .binary _ a b => [a, b]

/-- SSA well-formedness: operands refer to earlier nodes. -/
def Graph.wf (g : Graph) : Bool :=
  g.nodes.zipIdx.all fun (node, i) =>
    node.operands.all (· < i)

def Graph.size (g : Graph) : Nat :=
  g.nodes.size

def Graph.get? (g : Graph) (i : Nat) : Option Node :=
  g.nodes[i]?

/-- Input node indices in node order, matching `input_buffers`. -/
def Graph.inputIds (g : Graph) : List Nat :=
  (g.nodes.zipIdx.filterMap fun (node, i) =>
    match node with
    | .input _ => some i
    | _ => none).toList

/-- Buffer index of each input, in the order `input_buffers` assigns them. -/
def Graph.inputBuffer (g : Graph) (nodeId : Nat) : Option Nat :=
  let rec find (ids : List Nat) (buf : Nat) : Option Nat :=
    match ids with
    | [] => none
    | i :: rest => if i == nodeId then some buf else find rest (buf + 1)
  find g.inputIds 0

def Graph.isInput (g : Graph) (i : Nat) : Bool :=
  match g.get? i with
  | some (.input _) => true
  | _ => false

/-- Infix operators are parenthesized as operands, matching `is_infix` / `operand_c`. -/
def Expr.isInfix : Expr → Bool
  | .binary .add _ _ | .binary .sub _ _ | .binary .mul _ _ | .binary .div _ _ => true
  | _ => false

def Expr.isAtom : Expr → Bool
  | .load _ | .const _ => true
  | _ => false

/-- Buffer assignment during lowering: inputs first, then materialized temps. -/
structure BufMap where
  /-- `bufferOf[i] = some b` when node `i` is read from buffer `b`. -/
  bufferOf : Array (Option Nat)
  nextBuf  : Nat
  deriving Repr, Inhabited

def BufMap.hasBuffer (m : BufMap) (i : Nat) : Bool :=
  (m.bufferOf[i]?.join).isSome

def BufMap.get (m : BufMap) (i : Nat) : Option Nat :=
  m.bufferOf[i]?.join

/-- Assign input buffers in node order, matching `input_buffers`. -/
def initBufMapAux (g : Graph) (i next : Nat) (bufferOf : Array (Option Nat)) : BufMap :=
  if h : i < g.nodes.size then
    if g.isInput i then
      initBufMapAux g (i + 1) (next + 1) (bufferOf.set! i (some next))
    else
      initBufMapAux g (i + 1) next bufferOf
  else
    { bufferOf, nextBuf := next }
termination_by g.nodes.size - i

/-- Initial map: inputs get buffers `0, 1, ...` in node order (`input_buffers`). -/
def initBufMap (g : Graph) : BufMap :=
  initBufMapAux g 0 0 (Array.replicate g.nodes.size none)

def BufMap.materialize (m : BufMap) (nodeId : Nat) : BufMap :=
  { bufferOf := m.bufferOf.set! nodeId (some m.nextBuf)
    nextBuf := m.nextBuf + 1 }

end CoffeeTen
