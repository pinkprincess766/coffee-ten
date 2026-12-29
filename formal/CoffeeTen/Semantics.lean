import CoffeeTen.Syntax

namespace CoffeeTen

/-!
Evaluation semantics.

The real compiler and interpreter evaluate `f32` (and `expf` / `f32::exp`). This
model is parametric in an interpretation `Interp`: any type of values and any
implementation of the operators. CSE and lowering are sound for every such
interpretation, including IEEE-754 binary32, because they reuse identical
computations and only introduce stores of already-computed values. They do not
rewrite algebraically (`a + b` is never replaced by `b + a`, `x * 1` is kept).

`relu` and `max` in the real code are `x > 0 ? x : 0` and `a > b ? a : b`
(`coffee-ten-interp` and the C helpers `ct_relu` / `ct_max`). Those tests are
part of the interpretation, not of the IR.
-/

/-- An interpretation of constants and operators. Proofs quantify over every `Interp`. -/
structure Interp where
  Val    : Type
  const  : Int → Val
  unary  : UnaryOp → Val → Val
  binary : BinaryOp → Val → Val → Val

/-- Integer interpretation used by the executable conformance checker.

Safe cases use integer-valued `f32` inputs so `run_f32` agrees. Division is
integer division toward zero, matching neither IEEE nor the real interpreter;
conformance cases therefore avoid `div` and `exp`. -/
def intInterp : Interp where
  Val := Int
  const := id
  unary
    | .neg, x => -x
    | .relu, x => if x > 0 then x else 0
    | .exp, x => x
  binary
    | .add, a, b => a + b
    | .sub, a, b => a - b
    | .mul, a, b => a * b
    | .div, a, b => if b == 0 then 0 else a / b
    | .max, a, b => if a > b then a else b

/-- Pointwise update of a buffer environment. -/
def envSet {Val : Type} (env : Nat → Val) (b : Nat) (v : Val) : Nat → Val :=
  fun i => if i == b then v else env i

/-- Evaluate a loop-IR expression. -/
def evalExpr (I : Interp) (env : Nat → I.Val) : Expr → I.Val
  | .load b => env b
  | .const n => I.const n
  | .unary op e => I.unary op (evalExpr I env e)
  | .binary op a b => I.binary op (evalExpr I env a) (evalExpr I env b)

/-- Run a list of stores, extending the environment. -/
def runBinds (I : Interp) (env : Nat → I.Val) : List (Nat × Expr) → (Nat → I.Val)
  | [] => env
  | (b, e) :: rest => runBinds I (envSet env b (evalExpr I env e)) rest

/-- Evaluate a lowered program: stores extend the environment, then the result. -/
def evalProgram (I : Interp) (env : Nat → I.Val) (p : Program) : I.Val :=
  evalExpr I (runBinds I env p.binds) p.result

/-- Value of node `i`, given values of earlier nodes. -/
def evalNodeAt (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (vals : Array I.Val) (i : Nat) : I.Val :=
  match g.get? i with
  | some (.input _) => inputs i
  | some (.const n) => I.const n
  | some (.unary op x) => I.unary op (vals.getD x (I.const 0))
  | some (.binary op a b) =>
    I.binary op (vals.getD a (I.const 0)) (vals.getD b (I.const 0))
  | none => I.const 0

/-- Fill `vals` with node values for indices `i, i+1, ..., size-1`. -/
def fillVals (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (i : Nat) (vals : Array I.Val) : Array I.Val :=
  if h : i < g.nodes.size then
    fillVals I g inputs (i + 1) (vals.push (evalNodeAt I g inputs vals i))
  else
    vals
termination_by g.nodes.size - i

/-- All node values, in arena order, matching `coffee_ten_interp::evaluate`. -/
def graphVals (I : Interp) (g : Graph) (inputs : Nat → I.Val) : Array I.Val :=
  fillVals I g inputs 0 #[]

/-- Evaluate a well-formed graph at `out`. `inputs` maps *input node index* to a value. -/
def evalGraph (I : Interp) (g : Graph) (inputs : Nat → I.Val) (out : Nat) : I.Val :=
  (graphVals I g inputs).getD out (I.const 0)

/-- Environment that reads input buffers the way lowering assigns them.

`initBufMap` gives the `r`-th input buffer `r`. Looking up the unique input
node whose buffer is `buf` recovers that node's value. -/
def inputEnv (I : Interp) (g : Graph) (inputs : Nat → I.Val) : Nat → I.Val :=
  fun buf =>
    match (List.range g.nodes.size).find? (fun i =>
        g.isInput i && (initBufMap g).get i == some buf) with
    | some i => inputs i
    | none => I.const 0

/-- Every load of `e` names a buffer `< bound`. -/
def loadsBelow : Expr → Nat → Prop
  | .load b, bound => b < bound
  | .const _, _ => True
  | .unary _ e, bound => loadsBelow e bound
  | .binary _ a b, bound => loadsBelow a bound ∧ loadsBelow b bound

end CoffeeTen
