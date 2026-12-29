import CoffeeTen

open CoffeeTen

/-!
Executable reference evaluator / transformer for the conformance check.

Reads a simple line-oriented case file and prints a canonical dump:

```
CASE <name>
VALUE <int>
EXPAND <sexpr>
CSE ok|tooLarge|badGraph
SHARED <n>
BIND <buf> <sexpr>
RESULT <sexpr>
HOIST <n>
HOIST_BIND <buf> <sexpr>
HOIST_RESULT <sexpr>
```

S-expressions:
  (load N) (const N) (neg E) (relu E) (exp E)
  (add A B) (sub A B) (mul A B) (div A B) (max A B)
-/

def unaryName : UnaryOp → String
  | .neg => "neg"
  | .relu => "relu"
  | .exp => "exp"

def binaryName : BinaryOp → String
  | .add => "add"
  | .sub => "sub"
  | .mul => "mul"
  | .div => "div"
  | .max => "max"

def parseUnary : String → Option UnaryOp
  | "neg" => some .neg
  | "relu" => some .relu
  | "exp" => some .exp
  | _ => none

def parseBinary : String → Option BinaryOp
  | "add" => some .add
  | "sub" => some .sub
  | "mul" => some .mul
  | "div" => some .div
  | "max" => some .max
  | _ => none

partial def sexpr : Expr → String
  | .load b => s!"(load {b})"
  | .const n => s!"(const {n})"
  | .unary op e => s!"({unaryName op} {sexpr e})"
  | .binary op a b => s!"({binaryName op} {sexpr a} {sexpr b})"

structure Case where
  name : String
  nodes : Array Node
  output : Nat
  inputs : Array (Nat × Int)  -- node index → value
  deriving Inhabited

def inputLookup (c : Case) : Nat → Int :=
  fun i =>
    match c.inputs.find? (fun p => p.1 == i) with
    | some (_, v) => v
    | none => 0

def dumpCase (c : Case) : String :=
  let g : Graph := { nodes := c.nodes }
  let envIn := inputLookup c
  let value : Int := evalGraph intInterp g envIn c.output
  let expanded := expand g c.output
  let cseRes := cse g c.output
  let lines := Id.run do
    let mut out : Array String := #[]
    out := out.push s!"CASE {c.name}"
    out := out.push s!"VALUE {value}"
    out := out.push s!"EXPAND {sexpr expanded}"
    match cseRes with
    | .badGraph =>
      out := out.push "CSE badGraph"
    | .tooLarge n =>
      out := out.push "CSE tooLarge"
      out := out.push s!"NODES {n}"
    | .ok p =>
      out := out.push "CSE ok"
      out := out.push s!"SHARED {p.binds.length}"
      for (buf, e) in p.binds do
        out := out.push s!"BIND {buf} {sexpr e}"
      out := out.push s!"RESULT {sexpr p.result}"
      let hoisted := lowerHoist p.result
      out := out.push s!"HOIST {hoisted.binds.length}"
      for (buf, e) in hoisted.binds do
        out := out.push s!"HOIST_BIND {buf} {sexpr e}"
      out := out.push s!"HOIST_RESULT {sexpr hoisted.result}"
      let env0 := inputEnv intInterp g envIn
      let cseVal : Int := evalProgram intInterp env0 p
      out := out.push s!"CSE_VALUE {cseVal}"
      let pipe := lowerProgram p
      let pipeVal : Int := evalProgram intInterp env0 pipe
      out := out.push s!"PIPE_VALUE {pipeVal}"
      -- Normalized nests: one line per CSE store, then the result.
      out := out.push s!"NESTS {p.binds.length + 1}"
      for (_, e) in p.binds do
        out := out.push s!"NEST {sexpr e}"
      out := out.push s!"NEST {sexpr p.result}"
    return out
  String.intercalate "\n" lines.toList ++ "\n"

def parseNat (s : String) : Option Nat :=
  s.toNat?

def parseInt (s : String) : Option Int :=
  s.toInt?

/-- Parse one case block. Lines of a case:
```
case NAME
input NAME
const INT
unary OP X
binary OP A B
output N
env NODE VALUE
end
```
-/
def parseCases (text : String) : Except String (List Case) := do
  let lines := text.splitOn "\n" |>.map (·.trimAscii.toString) |>.filter (fun l => l != "" && !l.startsWith "#")
  let mut cases : List Case := []
  let mut cur : Option Case := none
  let mut inputCount := 0
  for line in lines do
    let parts := line.splitOn " " |>.filter (· != "")
    match parts with
    | ["case", name] =>
      if cur.isSome then
        throw s!"case {name}: previous case not ended"
      cur := some { name, nodes := #[], output := 0, inputs := #[] }
      inputCount := 0
    | ["end"] =>
      match cur with
      | none => throw "end without case"
      | some c =>
        cases := cases ++ [c]
        cur := none
    | ["input", name] =>
      match cur with
      | none => throw "input outside case"
      | some c =>
        cur := some { c with nodes := c.nodes.push (.input name) }
        inputCount := inputCount + 1
    | ["const", n] =>
      match cur, parseInt n with
      | some c, some v =>
        cur := some { c with nodes := c.nodes.push (.const v) }
      | _, _ => throw s!"bad const line: {line}"
    | ["unary", op, x] =>
      match cur, parseUnary op, parseNat x with
      | some c, some u, some i =>
        cur := some { c with nodes := c.nodes.push (.unary u i) }
      | _, _, _ => throw s!"bad unary line: {line}"
    | ["binary", op, a, b] =>
      match cur, parseBinary op, parseNat a, parseNat b with
      | some c, some o, some i, some j =>
        cur := some { c with nodes := c.nodes.push (.binary o i j) }
      | _, _, _, _ => throw s!"bad binary line: {line}"
    | ["output", n] =>
      match cur, parseNat n with
      | some c, some i =>
        cur := some { c with output := i }
      | _, _ => throw s!"bad output line: {line}"
    | ["env", node, v] =>
      match cur, parseNat node, parseInt v with
      | some c, some i, some val =>
        cur := some { c with inputs := c.inputs.push (i, val) }
      | _, _, _ => throw s!"bad env line: {line}"
    | _ =>
      throw s!"unrecognized line: {line}"
  if cur.isSome then
    throw "unterminated case"
  return cases

def main (args : List String) : IO UInt32 := do
  let path ←
    match args with
    | [p] => pure p
    | _ =>
      IO.eprintln "usage: coffee_eval CASES.txt"
      return 1
  let text ← IO.FS.readFile path
  match parseCases text with
  | .error e =>
    IO.eprintln e
    return 1
  | .ok cases =>
    for c in cases do
      IO.print (dumpCase c)
    return 0
