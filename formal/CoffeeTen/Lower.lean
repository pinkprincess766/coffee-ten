import CoffeeTen.Syntax
import CoffeeTen.Semantics

namespace CoffeeTen

/-!
Lowering of a loop-IR expression to a program with temporaries.

Two lowerings are modelled:

1. `lowerANF` — every non-atomic subexpression is stored in a fresh temporary,
   left to right. This is the sequential form whose evaluation order matches
   the expression tree. The preservation theorem is stated for this form.

2. `hoistDeep` — the C backend's `hoisted_c` / `hoisted_operand_c` /
   `fit_one_more` / `hoist` (`crates/coffee-ten-codegen-c/src/lib.rs`).
   Temporaries are introduced only when parenthesis nesting would exceed
   `MAX_PAREN_DEPTH` (200). `nest_c` runs this only when the printed value
   already nests deeper than 200; otherwise the original expression is kept.

Both lowerings only name already-computed subexpressions. They do not
reassociate or otherwise rewrite operators.

Affine indices can add parentheses in real C (`A[i+1]`). The model treats
each load as an atom of depth 0, which is exact for the scalar / rank-0
expressions used in conformance and is the expression-tree part of the
real printer (`expr_c`).
-/

/-- Fresh temporary buffers start at this index so they cannot clash with
CSE / input buffers in conformance dumps. Codegen uses names `ct_t0`, ... -/
def hoistTempBase : Nat := 10000

/-- Parenthesis depth of a scalar expression, matching `paren_depth (expr_c e)`
when every load prints with depth 0. -/
def parenDepth : Expr → Nat
  | .load _ | .const _ => 0
  | .unary _ x => parenDepth x + 1
  | .binary .max a b => max (parenDepth a) (parenDepth b) + 1
  | .binary _ a b =>
    let da := if a.isInfix then parenDepth a + 1 else parenDepth a
    let db := if b.isInfix then parenDepth b + 1 else parenDepth b
    max da db

/-! ### ANF lowering -/

structure LowerState where
  next : Nat
  binds : List (Nat × Expr)
  deriving Inhabited

def LowerState.fresh (s : LowerState) (e : Expr) : LowerState × Nat :=
  let b := s.next
  ({ next := b + 1, binds := s.binds ++ [(b, e)] }, b)

/-- Lower `e` so the returned expression is an atom, binding every operator. -/
def lowerANFAtom (e : Expr) (s : LowerState) : Expr × LowerState :=
  match e with
  | .load b => (.load b, s)
  | .const n => (.const n, s)
  | .unary op x =>
    let (x', s1) := lowerANFAtom x s
    let (s2, b) := s1.fresh (.unary op x')
    (.load b, s2)
  | .binary op a b =>
    let (a', s1) := lowerANFAtom a s
    let (b', s2) := lowerANFAtom b s1
    let (s3, t) := s2.fresh (.binary op a' b')
    (.load t, s3)

/-- Lower an expression to a program. The result is an atom (a load of the
last temporary, or the original atom). -/
def lowerANF (e : Expr) (tempBase : Nat := hoistTempBase) : Program :=
  let (result, s) := lowerANFAtom e { next := tempBase, binds := [] }
  { binds := s.binds, result }

/-- Lower a list of stores, threading the temporary counter. -/
def lowerBinds : List (Nat × Expr) → Nat → List (Nat × Expr) × Nat
  | [], next => ([], next)
  | (buf, e) :: rest, next =>
    let q := lowerANF e next
    let (binds, next') := lowerBinds rest (next + q.binds.length)
    (q.binds ++ [(buf, q.result)] ++ binds, next')

/-- Lower every store of a CSE program, then the result expression.
Temporaries of later expressions continue the same counter. -/
def lowerProgram (p : Program) (tempBase : Nat := hoistTempBase) : Program :=
  let (binds, next) := lowerBinds p.binds tempBase
  let q := lowerANF p.result next
  { binds := binds ++ q.binds, result := q.result }

/-! ### Depth-triggered hoisting, matching `hoisted_c` -/

structure HoistState where
  next  : Nat
  temps : List (Nat × Expr)
  deriving Inhabited

def HoistState.push (s : HoistState) (e : Expr) : HoistState × Expr :=
  let b := s.next
  ({ next := b + 1, temps := s.temps ++ [(b, e)] }, .load b)

/-- `fit_one_more`: hoist when one more parenthesis level would not fit. -/
def fitOneMore (text : Expr) (depth : Nat) (s : HoistState) : Expr × Nat × HoistState :=
  if depth < maxParenDepth then
    (text, depth, s)
  else
    let (s', name) := s.push text
    (name, 0, s')

mutual
/-- `hoisted_operand_c`: infix operands are parenthesized unless hoisted. -/
def hoistOperand (e : Expr) (s : HoistState) : Expr × Nat × HoistState :=
  let (text, depth, s1) := hoistDeep e s
  if !e.isInfix then
    (text, depth, s1)
  else if depth < maxParenDepth then
    (text, depth + 1, s1)
  else
    let (s2, name) := s1.push text
    (name, 0, s2)

/-- `hoisted_c` on a scalar expression. Returns the residual expression, its
parenthesis depth, and the updated temporary list. -/
def hoistDeep (e : Expr) (s : HoistState) : Expr × Nat × HoistState :=
  match e with
  | .load _ | .const _ => (e, 0, s)
  | .unary op x =>
    let (x1, d1, s1) := hoistDeep x s
    let (x2, d2, s2) := fitOneMore x1 d1 s1
    (.unary op x2, d2 + 1, s2)
  | .binary .max a b =>
    let (a1, da1, s1) := hoistDeep a s
    let (a2, da2, s2) := fitOneMore a1 da1 s1
    let (b1, db1, s3) := hoistDeep b s2
    let (b2, db2, s4) := fitOneMore b1 db1 s3
    (.binary .max a2 b2, max da2 db2 + 1, s4)
  | .binary op a b =>
    let (a1, da, s1) := hoistOperand a s
    let (b1, db, s2) := hoistOperand b s1
    (.binary op a1 b1, max da db, s2)
end

/-- Codegen lowering of one nest value: hoist only when the printed expression
nests deeper than `MAX_PAREN_DEPTH`, matching `nest_c`. -/
def lowerHoist (e : Expr) (tempBase : Nat := hoistTempBase) : Program :=
  if parenDepth e ≤ maxParenDepth then
    { binds := [], result := e }
  else
    let (result, _, s) := hoistDeep e { next := tempBase, temps := [] }
    { binds := s.temps, result }

end CoffeeTen
