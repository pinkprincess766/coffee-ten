import CoffeeTen.Theorems

namespace CoffeeTen

/-! ### Well-formed graphs -/

theorem Graph.wf_operands (g : Graph) (hwf : g.wf = true) (i : Nat)
    (hi : i < g.nodes.size) :
    ∀ x, x ∈ (g.nodes[i]'hi).operands → x < i := by
  intro x hx
  have hall := Array.all_eq_true.mp hwf
  -- `wf` is `zipIdx.all`; extract the entry for `i`.
  have hi' : i < g.nodes.zipIdx.size := by
    simpa [Array.size_zipIdx] using hi
  have hentry := hall i hi'
  have hnode : g.nodes.zipIdx[i]'hi' = (g.nodes[i]'hi, i) := by
    simp [Array.getElem_zipIdx]
  simp [hnode] at hentry
  exact hentry x hx

/-- Recursive denotation of a graph node. On a well-formed graph this is the
value computed by `evaluate`. -/
def nodeVal (I : Interp) (g : Graph) (inputs : Nat → I.Val) (i : Nat) : I.Val :=
  match g.get? i with
  | some (.input _) => inputs i
  | some (.const n) => I.const n
  | some (.unary op x) =>
    if x < i then I.unary op (nodeVal I g inputs x) else I.const 0
  | some (.binary op a b) =>
    if a < i ∧ b < i then
      I.binary op (nodeVal I g inputs a) (nodeVal I g inputs b)
    else
      I.const 0
  | none => I.const 0
termination_by i

theorem fillVals_ge (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (i : Nat) (vals : Array I.Val) (h : ¬ i < g.nodes.size) :
    fillVals I g inputs i vals = vals := by
  unfold fillVals
  simp [h]

theorem fillVals_lt (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (i : Nat) (vals : Array I.Val) (h : i < g.nodes.size) :
    fillVals I g inputs i vals =
      fillVals I g inputs (i + 1)
        (vals.push (evalNodeAt I g inputs vals i)) := by
  conv => lhs; unfold fillVals
  simp [h]

theorem getD_push_lt {α : Type} (xs : Array α) (x d : α) (i : Nat) (h : i < xs.size) :
    (xs.push x).getD i d = xs.getD i d := by
  have hne : i ≠ xs.size := Nat.ne_of_lt h
  rw [Array.getD_eq_getD_getElem?, Array.getD_eq_getD_getElem?, Array.getElem?_push]
  simp [hne]

theorem getD_push_eq {α : Type} (xs : Array α) (x d : α) :
    (xs.push x).getD xs.size d = x := by
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_push]
  simp

/-- `vals` holds `nodeVal` for every index `< i`, and has length `i`. -/
def valsOk (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (i : Nat) (vals : Array I.Val) : Prop :=
  vals.size = i ∧ ∀ j, j < i → vals.getD j (I.const 0) = nodeVal I g inputs j

theorem evalNodeAt_eq_nodeVal (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (hwf : g.wf = true) (i : Nat) (hi : i < g.nodes.size)
    (vals : Array I.Val) (hv : valsOk I g inputs i vals) :
    evalNodeAt I g inputs vals i = nodeVal I g inputs i := by
  have hget : g.get? i = some (g.nodes[i]'hi) := Array.getElem?_eq_getElem hi
  cases hnode : g.nodes[i]'hi with
  | input name =>
    simp [evalNodeAt, hget, hnode]
    unfold nodeVal
    simp [hget, hnode]
  | const n =>
    simp [evalNodeAt, hget, hnode]
    unfold nodeVal
    simp [hget, hnode]
  | unary op x =>
    have hx : x < i :=
      Graph.wf_operands g hwf i hi x (by simp [Node.operands, hnode])
    have hxval : vals.getD x (I.const 0) = nodeVal I g inputs x := hv.2 x hx
    simp [evalNodeAt, hget, hnode, hxval]
    conv => rhs; rw [nodeVal]
    simp [hget, hnode, hx]
  | binary op a b =>
    have ha : a < i :=
      Graph.wf_operands g hwf i hi a (by simp [Node.operands, hnode])
    have hb : b < i :=
      Graph.wf_operands g hwf i hi b (by simp [Node.operands, hnode])
    have haval : vals.getD a (I.const 0) = nodeVal I g inputs a := hv.2 a ha
    have hbval : vals.getD b (I.const 0) = nodeVal I g inputs b := hv.2 b hb
    simp [evalNodeAt, hget, hnode, haval, hbval]
    conv => rhs; rw [nodeVal]
    simp [hget, hnode, ha, hb]

theorem fillVals_ok (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (hwf : g.wf = true) :
    ∀ k i vals, g.nodes.size - i = k → valsOk I g inputs i vals → i ≤ g.nodes.size →
      valsOk I g inputs g.nodes.size (fillVals I g inputs i vals) := by
  intro k
  induction k with
  | zero =>
    intro i vals hk hv hi
    have : i = g.nodes.size := by omega
    subst this
    rw [fillVals_ge I g inputs g.nodes.size vals (Nat.lt_irrefl _)]
    exact hv
  | succ n ih =>
    intro i vals hk hv hi
    have hlt : i < g.nodes.size := by omega
    have hnode := evalNodeAt_eq_nodeVal I g inputs hwf i hlt vals hv
    have hv' : valsOk I g inputs (i + 1)
        (vals.push (evalNodeAt I g inputs vals i)) := by
      refine ⟨by simp [Array.size_push, hv.1], ?_⟩
      intro j hj
      by_cases hji : j < i
      · have hjv : j < vals.size := by simp [hv.1, hji]
        rw [getD_push_lt _ _ _ _ hjv]
        exact hv.2 j hji
      · have hje : j = i := Nat.eq_of_lt_succ_of_not_lt hj hji
        subst hje
        have hgetD :
            (vals.push (evalNodeAt I g inputs vals j)).getD j (I.const 0) =
              evalNodeAt I g inputs vals j := by
          rw [show j = vals.size from hv.1.symm]
          exact getD_push_eq _ _ _
        rw [hgetD]
        exact hnode
    have hk' : g.nodes.size - (i + 1) = n := by omega
    have := ih (i + 1) (vals.push (evalNodeAt I g inputs vals i)) hk' hv'
      (Nat.succ_le_of_lt hlt)
    rwa [fillVals_lt I g inputs i vals hlt]

theorem graphVals_ok (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (hwf : g.wf = true) :
    valsOk I g inputs g.nodes.size (graphVals I g inputs) := by
  exact fillVals_ok I g inputs hwf (g.nodes.size - 0) 0 #[]
    (by simp) ⟨rfl, fun j hj => (Nat.not_lt_zero j hj).elim⟩ (Nat.zero_le _)

theorem evalGraph_eq_nodeVal (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (hwf : g.wf = true) (out : Nat) (hout : out < g.nodes.size) :
    evalGraph I g inputs out = nodeVal I g inputs out := by
  have hv := graphVals_ok I g inputs hwf
  simpa [evalGraph] using hv.2 out hout

/-! ### `lowerValue` computes `nodeVal` -/

theorem lowerValue_load (g : Graph) (m : BufMap) (id buf : Nat)
    (h : m.get id = some buf) :
    lowerValue g m id = .load buf := by
  conv => lhs; unfold lowerValue
  simp [h]

theorem lowerValue_none_const (g : Graph) (m : BufMap) (id : Nat) (n : Int)
    (hget : m.get id = none) (hnode : g.get? id = some (.const n)) :
    lowerValue g m id = .const n := by
  conv => lhs; unfold lowerValue
  simp [hget, hnode]

theorem lowerValue_none_unary (g : Graph) (m : BufMap) (id : Nat) (op : UnaryOp) (x : Nat)
    (hget : m.get id = none) (hnode : g.get? id = some (.unary op x)) (hx : x < id) :
    lowerValue g m id = .unary op (lowerValue g m x) := by
  conv => lhs; unfold lowerValue
  simp [hget, hnode, hx]

theorem lowerValue_none_binary (g : Graph) (m : BufMap) (id : Nat)
    (op : BinaryOp) (a b : Nat)
    (hget : m.get id = none) (hnode : g.get? id = some (.binary op a b))
    (ha : a < id) (hb : b < id) :
    lowerValue g m id = .binary op (lowerValue g m a) (lowerValue g m b) := by
  conv => lhs; unfold lowerValue
  simp [hget, hnode, ha, hb]

/-- Buffered nodes evaluate to `nodeVal`, and every input has a buffer. -/
structure MapOk (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (m : BufMap) (env : Nat → I.Val) : Prop where
  inputs_buf : ∀ i, i < g.nodes.size → g.isInput i = true → (m.get i).isSome
  buf_val : ∀ i b, m.get i = some b → env b = nodeVal I g inputs i

theorem lowerValue_correct (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (hwf : g.wf = true) (m : BufMap) (env : Nat → I.Val)
    (hm : MapOk I g inputs m env) :
    ∀ id, id < g.nodes.size →
      evalExpr I env (lowerValue g m id) = nodeVal I g inputs id := by
  intro id
  induction id using Nat.strongRecOn with
  | ind id ih =>
    intro hid
    cases hbuf : m.get id with
    | some buf =>
      rw [lowerValue_load g m id buf hbuf]
      simp [evalExpr]
      exact hm.buf_val id buf hbuf
    | none =>
      have hget : g.get? id = some (g.nodes[id]'hid) := Array.getElem?_eq_getElem hid
      cases hnode : g.nodes[id]'hid with
      | input name =>
        have : g.isInput id = true := by simp [Graph.isInput, hget, hnode]
        have := hm.inputs_buf id hid this
        simp [hbuf] at this
      | const n =>
        rw [lowerValue_none_const g m id n hbuf (by simp [hget, hnode])]
        simp [evalExpr]
        conv => rhs; rw [nodeVal]
        simp [hget, hnode]
      | unary op x =>
        have hx : x < id :=
          Graph.wf_operands g hwf id hid x (by simp [Node.operands, hnode])
        have hxsz : x < g.nodes.size := Nat.lt_trans hx hid
        rw [lowerValue_none_unary g m id op x hbuf (by simp [hget, hnode]) hx]
        simp [evalExpr, ih x hx hxsz]
        conv => rhs; rw [nodeVal]
        simp [hget, hnode, hx]
      | binary op a b =>
        have ha : a < id :=
          Graph.wf_operands g hwf id hid a (by simp [Node.operands, hnode])
        have hb : b < id :=
          Graph.wf_operands g hwf id hid b (by simp [Node.operands, hnode])
        have hasz : a < g.nodes.size := Nat.lt_trans ha hid
        have hbsz : b < g.nodes.size := Nat.lt_trans hb hid
        rw [lowerValue_none_binary g m id op a b hbuf (by simp [hget, hnode]) ha hb]
        simp [evalExpr, ih a ha hasz, ih b hb hbsz]
        conv => rhs; rw [nodeVal]
        simp [hget, hnode, ha, hb]

/-! ### Initial buffer map -/

theorem initBufMapAux_ge (g : Graph) (i next : Nat) (buf : Array (Option Nat))
    (h : ¬ i < g.nodes.size) :
    initBufMapAux g i next buf = { bufferOf := buf, nextBuf := next } := by
  unfold initBufMapAux
  simp [h]

theorem initBufMapAux_input (g : Graph) (i next : Nat) (buf : Array (Option Nat))
    (hi : i < g.nodes.size) (hin : g.isInput i = true) :
    initBufMapAux g i next buf =
      initBufMapAux g (i + 1) (next + 1) (buf.set! i (some next)) := by
  conv => lhs; unfold initBufMapAux
  simp [hi, hin]

theorem initBufMapAux_other (g : Graph) (i next : Nat) (buf : Array (Option Nat))
    (hi : i < g.nodes.size) (hin : g.isInput i = false) :
    initBufMapAux g i next buf = initBufMapAux g (i + 1) next buf := by
  conv => lhs; unfold initBufMapAux
  simp [hi, hin]

theorem isInput_eq_true_iff (g : Graph) (i : Nat) :
    g.isInput i = true ↔ ∃ name, g.get? i = some (.input name) := by
  cases h : g.get? i with
  | none => simp [Graph.isInput, h]
  | some n =>
    cases n <;> simp [Graph.isInput, h]

/-- After processing nodes `[0, i)`, every input among them has a buffer, and
`next` equals the number of those inputs. -/
theorem getElem?_set!_eq {α : Type} (xs : Array α) (i : Nat) (v : α) (hi : i < xs.size) :
    (xs.set! i v)[i]? = some v := by
  simp [Array.set!, Array.getElem?_setIfInBounds, hi]

theorem getElem?_set!_ne {α : Type} (xs : Array α) (i j : Nat) (v : α) (hne : i ≠ j) :
    (xs.set! i v)[j]? = xs[j]? := by
  simp [Array.set!, Array.getElem?_setIfInBounds, hne]

theorem initBufMapAux_ok (g : Graph) :
    ∀ k i next buf,
      i ≤ g.nodes.size →
      g.nodes.size - i = k →
      buf.size = g.nodes.size →
      (∀ j, j < i → g.isInput j = true → (buf[j]?.join).isSome) →
      (∀ j, i ≤ j → j < g.nodes.size → buf[j]? = some none) →
      let m := initBufMapAux g i next buf
      (∀ j, j < g.nodes.size → g.isInput j = true → (m.get j).isSome) ∧
        m.bufferOf.size = g.nodes.size := by
  intro k
  induction k with
  | zero =>
    intro i next buf hle hk hsz hin hnone
    have : i = g.nodes.size := by omega
    subst this
    rw [initBufMapAux_ge g g.nodes.size next buf (Nat.lt_irrefl _)]
    refine ⟨?_, hsz⟩
    intro j hj hinj
    have := hin j hj hinj
    simpa [BufMap.get] using this
  | succ n ih =>
    intro i next buf hle hk hsz hin hnone
    have hlt : i < g.nodes.size := by omega
    by_cases hin_i : g.isInput i = true
    · rw [initBufMapAux_input g i next buf hlt hin_i]
      refine ih (i + 1) (next + 1) (buf.set! i (some next)) (by omega) (by omega)
        (by simp [Array.size_set!, hsz]) ?_ ?_
      · intro j hj hinj
        by_cases hji : j < i
        · have hne : i ≠ j := Nat.ne_of_gt hji
          rw [getElem?_set!_ne _ _ _ _ hne]
          exact hin j hji hinj
        · have : j = i := Nat.eq_of_lt_succ_of_not_lt hj hji
          subst this
          have hi : j < buf.size := by omega
          rw [getElem?_set!_eq _ _ _ hi]
          simp
      · intro j hj1 hj2
        have hne : i ≠ j := Nat.ne_of_lt (Nat.lt_of_succ_le hj1)
        rw [getElem?_set!_ne _ _ _ _ hne]
        exact hnone j (Nat.le_of_succ_le hj1) hj2
    · have hin_f : g.isInput i = false := by
        cases h : g.isInput i <;> simp_all
      rw [initBufMapAux_other g i next buf hlt hin_f]
      refine ih (i + 1) next buf (by omega) (by omega) hsz ?_ ?_
      · intro j hj hinj
        by_cases hji : j < i
        · exact hin j hji hinj
        · have : j = i := Nat.eq_of_lt_succ_of_not_lt hj hji
          subst this
          simp [hin_f] at hinj
      · intro j hj1 hj2
        exact hnone j (Nat.le_of_succ_le hj1) hj2

theorem initBufMap_inputs (g : Graph) (i : Nat) (hi : i < g.nodes.size)
    (hin : g.isInput i = true) :
    ((initBufMap g).get i).isSome := by
  have h := initBufMapAux_ok g (g.nodes.size - 0) 0 0
    (Array.replicate g.nodes.size none) (Nat.zero_le _) (by simp) (by simp)
    (fun j hj => (Nat.not_lt_zero j hj).elim)
    (fun j _ hj => by simp [Array.getElem?_replicate, hj])
  exact h.1 i hi hin

/-- Number of input nodes with index `< i`. -/
def inputRank (g : Graph) (i : Nat) : Nat :=
  (List.range i).countP (fun j => g.isInput j)

theorem inputRank_zero (g : Graph) : inputRank g 0 = 0 := by
  simp [inputRank]

theorem inputRank_succ_input (g : Graph) (i : Nat) (h : g.isInput i = true) :
    inputRank g (i + 1) = inputRank g i + 1 := by
  simp [inputRank, List.range_succ, List.countP_append, h]

theorem inputRank_succ_other (g : Graph) (i : Nat) (h : g.isInput i = false) :
    inputRank g (i + 1) = inputRank g i := by
  simp [inputRank, List.range_succ, List.countP_append, h]

theorem initBufMapAux_rank (g : Graph) :
    ∀ k i next buf,
      i ≤ g.nodes.size →
      g.nodes.size - i = k →
      next = inputRank g i →
      buf.size = g.nodes.size →
      (∀ j, j < i → g.isInput j = true → buf[j]?.join = some (inputRank g j)) →
      (∀ j, i ≤ j → j < g.nodes.size → buf[j]? = some none) →
      ∀ j, j < g.nodes.size → g.isInput j = true →
        (initBufMapAux g i next buf).bufferOf[j]?.join = some (inputRank g j) := by
  intro k
  induction k with
  | zero =>
    intro i next buf hle hk hnext hsz hrank hnone j hj hinj
    have : i = g.nodes.size := by omega
    subst this
    rw [initBufMapAux_ge g g.nodes.size next buf (Nat.lt_irrefl _)]
    exact hrank j hj hinj
  | succ n ih =>
    intro i next buf hle hk hnext hsz hrank hnone j hj hinj
    have hlt : i < g.nodes.size := by omega
    by_cases hin_i : g.isInput i = true
    · rw [initBufMapAux_input g i next buf hlt hin_i]
      refine ih (i + 1) (next + 1) (buf.set! i (some next)) (by omega) (by omega) ?_
        (by simp [Array.size_set!, hsz]) ?_ ?_ j hj hinj
      · rw [hnext, inputRank_succ_input g i hin_i]
      · intro t ht hin_t
        by_cases hti : t < i
        · have hne : i ≠ t := Nat.ne_of_gt hti
          rw [getElem?_set!_ne _ _ _ _ hne]
          exact hrank t hti hin_t
        · have : t = i := Nat.eq_of_lt_succ_of_not_lt ht hti
          subst this
          have hi : t < buf.size := by omega
          rw [getElem?_set!_eq _ _ _ hi]
          simp [hnext]
      · intro t ht1 ht2
        have hne : i ≠ t := Nat.ne_of_lt (Nat.lt_of_succ_le ht1)
        rw [getElem?_set!_ne _ _ _ _ hne]
        exact hnone t (Nat.le_of_succ_le ht1) ht2
    · have hin_f : g.isInput i = false := by
        cases h : g.isInput i <;> simp_all
      rw [initBufMapAux_other g i next buf hlt hin_f]
      refine ih (i + 1) next buf (by omega) (by omega) ?_ hsz ?_ ?_ j hj hinj
      · rw [hnext, inputRank_succ_other g i hin_f]
      · intro t ht hin_t
        by_cases hti : t < i
        · exact hrank t hti hin_t
        · have : t = i := Nat.eq_of_lt_succ_of_not_lt ht hti
          subst this
          simp [hin_f] at hin_t
      · intro t ht1 ht2
        exact hnone t (Nat.le_of_succ_le ht1) ht2

theorem initBufMap_rank (g : Graph) (j : Nat) (hj : j < g.nodes.size)
    (hin : g.isInput j = true) :
    (initBufMap g).get j = some (inputRank g j) := by
  have h := initBufMapAux_rank g (g.nodes.size - 0) 0 0
    (Array.replicate g.nodes.size none) (Nat.zero_le _) (by simp)
    (by simp [inputRank_zero]) (by simp)
    (fun t ht => (Nat.not_lt_zero t ht).elim)
    (fun t _ ht => by simp [Array.getElem?_replicate, ht])
  simpa [BufMap.get, initBufMap] using h j hj hin

theorem inputRank_mono (g : Graph) (a b : Nat) (h : a ≤ b) :
    inputRank g a ≤ inputRank g b := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step b hle ih =>
    by_cases hin : g.isInput b = true
    · rw [inputRank_succ_input g b hin]
      exact Nat.le_trans ih (Nat.le_succ _)
    · have hf : g.isInput b = false := by cases h' : g.isInput b <;> simp_all
      rw [inputRank_succ_other g b hf]
      exact ih

theorem inputRank_lt_of_lt (g : Graph) (i j : Nat)
    (hi : g.isInput i = true) (_hj : g.isInput j = true) (hlt : i < j) :
    inputRank g i < inputRank g j := by
  have hsucc := inputRank_succ_input g i hi
  have hmono := inputRank_mono g (i + 1) j (Nat.succ_le_of_lt hlt)
  omega

theorem inputRank_inj (g : Graph) (i j : Nat)
    (hi : g.isInput i = true) (hj : g.isInput j = true)
    (heq : inputRank g i = inputRank g j) : i = j := by
  cases Nat.lt_trichotomy i j with
  | inl hlt =>
    have := inputRank_lt_of_lt g i j hi hj hlt
    omega
  | inr h =>
    cases h with
    | inl he => exact he
    | inr hgt =>
      have := inputRank_lt_of_lt g j i hj hi hgt
      omega

theorem inputEnv_rank (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (i : Nat) (hi : i < g.nodes.size) (hin : g.isInput i = true) :
    inputEnv I g inputs (inputRank g i) = inputs i := by
  have hget := initBufMap_rank g i hi hin
  have hfind :
      (List.range g.nodes.size).find? (fun t =>
        g.isInput t && (initBufMap g).get t == some (inputRank g i)) = some i := by
    rw [List.find?_range_eq_some]
    refine ⟨?_, List.mem_range.mpr hi, ?_⟩
    · simp [hin, hget]
    · intro t ht
      by_cases hin_t : g.isInput t = true
      · have hne : t ≠ i := Nat.ne_of_lt ht
        have hrank := initBufMap_rank g t (Nat.lt_trans ht hi) hin_t
        have hneq : inputRank g t ≠ inputRank g i := by
          intro heq
          exact hne (inputRank_inj g t i hin_t hin heq)
        simp [hin_t, hrank, hneq]
      · simp [hin_t]
  simp [inputEnv, hfind]

theorem initBufMap_noninput (g : Graph) (i : Nat) (hi : i < g.nodes.size)
    (hin : g.isInput i = false) :
    (initBufMap g).get i = none := by
  -- Unprocessed non-inputs stay `none`; the walk never writes them.
  -- Follows from the `hnone` invariant of `initBufMapAux_ok` at the start,
  -- plus the fact that only inputs are written.
  have hwalk : ∀ k i next buf,
      i ≤ g.nodes.size →
      g.nodes.size - i = k →
      buf.size = g.nodes.size →
      (∀ j, j < i → g.isInput j = false → buf[j]?.join = none) →
      (∀ j, i ≤ j → j < g.nodes.size → buf[j]? = some none) →
      ∀ j, j < g.nodes.size → g.isInput j = false →
        (initBufMapAux g i next buf).get j = none := by
    intro k
    induction k with
    | zero =>
      intro i next buf hle hk hsz hdone hnone j hj hnj
      have hieq : i = g.nodes.size := by omega
      subst hieq
      rw [initBufMapAux_ge g g.nodes.size next buf (Nat.lt_irrefl _)]
      have := hdone j hj hnj
      simp [BufMap.get, this]
    | succ n ih =>
      intro i next buf hle hk hsz hdone hnone j hj hnj
      have hlt : i < g.nodes.size := by omega
      by_cases hin_i : g.isInput i = true
      · rw [initBufMapAux_input g i next buf hlt hin_i]
        refine ih (i + 1) (next + 1) (buf.set! i (some next)) (by omega) (by omega)
          (by simp [Array.size_set!, hsz]) ?_ ?_ j hj hnj
        · intro t ht hnt
          by_cases hti : t < i
          · have hne : i ≠ t := Nat.ne_of_gt hti
            rw [getElem?_set!_ne _ _ _ _ hne]
            exact hdone t hti hnt
          · have : t = i := Nat.eq_of_lt_succ_of_not_lt ht hti
            subst this
            simp [hin_i] at hnt
        · intro t ht1 ht2
          have hne : i ≠ t := Nat.ne_of_lt (Nat.lt_of_succ_le ht1)
          rw [getElem?_set!_ne _ _ _ _ hne]
          exact hnone t (Nat.le_of_succ_le ht1) ht2
      · have hf : g.isInput i = false := by cases h : g.isInput i <;> simp_all
        rw [initBufMapAux_other g i next buf hlt hf]
        refine ih (i + 1) next buf (by omega) (by omega) hsz ?_ ?_ j hj hnj
        · intro t ht hnt
          by_cases hti : t < i
          · exact hdone t hti hnt
          · have : t = i := Nat.eq_of_lt_succ_of_not_lt ht hti
            subst this
            have := hnone t (Nat.le_refl _) hlt
            simp [this]
        · intro t ht1 ht2
          exact hnone t (Nat.le_of_succ_le ht1) ht2
  exact hwalk (g.nodes.size - 0) 0 0 (Array.replicate g.nodes.size none)
    (Nat.zero_le _) (by simp) (by simp)
    (fun t ht => (Nat.not_lt_zero t ht).elim)
    (fun t _ ht => by simp [ht])
    i hi hin

theorem initBufMap_mapOk (I : Interp) (g : Graph) (inputs : Nat → I.Val) :
    MapOk I g inputs (initBufMap g) (inputEnv I g inputs) := by
  refine ⟨?_, ?_⟩
  · intro i hi hin
    simp [initBufMap_inputs g i hi hin]
  · intro i b hget
    -- Only inputs receive buffers in the initial map.
    by_cases hin : g.isInput i = true
    · have hi : i < g.nodes.size := by
        by_cases hsz : i < g.nodes.size
        · exact hsz
        · have hnone : (initBufMap g).get i = none := by
            simp [BufMap.get]
            have hszbuf : (initBufMap g).bufferOf.size = g.nodes.size :=
              (initBufMapAux_ok g (g.nodes.size - 0) 0 0
                (Array.replicate g.nodes.size none) (Nat.zero_le _) (by simp) (by simp)
                (fun j hj => (Nat.not_lt_zero j hj).elim)
                (fun j _ hj => by simp [hj])).2
            have : (initBufMap g).bufferOf.size ≤ i := by omega
            simp [Array.getElem?_eq_none this]
          simp [hnone] at hget
      have hrank := initBufMap_rank g i hi hin
      have : b = inputRank g i := by
        rw [hrank] at hget
        exact (Option.some.inj hget).symm
      subst this
      have hnode : nodeVal I g inputs i = inputs i := by
        have hgetn : g.get? i = some (g.nodes[i]'hi) := Array.getElem?_eq_getElem hi
        cases hnode : g.nodes[i]'hi with
        | input name =>
          conv => lhs; rw [nodeVal]
          simp [hgetn, hnode]
        | const n =>
          have : g.isInput i = false := by
            simp [Graph.isInput, hgetn, hnode]
          simp [this] at hin
        | unary op x =>
          have : g.isInput i = false := by
            simp [Graph.isInput, hgetn, hnode]
          simp [this] at hin
        | binary op a c =>
          have : g.isInput i = false := by
            simp [Graph.isInput, hgetn, hnode]
          simp [this] at hin
      rw [hnode]
      exact inputEnv_rank I g inputs i hi hin
    · have hf : g.isInput i = false := by cases h : g.isInput i <;> simp_all
      -- out-of-range or non-input: get is none, contradiction
      by_cases hi : i < g.nodes.size
      · have := initBufMap_noninput g i hi hf
        simp [this] at hget
      · have hnone : (initBufMap g).get i = none := by
          simp [BufMap.get]
          have hszbuf : (initBufMap g).bufferOf.size = g.nodes.size :=
            (initBufMapAux_ok g (g.nodes.size - 0) 0 0
              (Array.replicate g.nodes.size none) (Nat.zero_le _) (by simp) (by simp)
              (fun j hj => (Nat.not_lt_zero j hj).elim)
              (fun j _ hj => by simp [hj])).2
          have : (initBufMap g).bufferOf.size ≤ i := by omega
          simp [Array.getElem?_eq_none this]
        simp [hnone] at hget

/-! ### CSE and expansion preserve graph semantics -/

theorem expand_preserves_semantics (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (hwf : g.wf = true) (output : Nat) (hout : output < g.nodes.size) :
    evalExpr I (inputEnv I g inputs) (expand g output) =
      evalGraph I g inputs output := by
  have hm := initBufMap_mapOk I g inputs
  have hl := lowerValue_correct I g inputs hwf (initBufMap g) (inputEnv I g inputs) hm
    output hout
  have hg := evalGraph_eq_nodeVal I g inputs hwf output hout
  simpa [expand] using hl.trans hg.symm

/-- Assigned buffers are strictly below `nextBuf`. -/
def BufMap.bounded (m : BufMap) : Prop :=
  ∀ i b, m.get i = some b → b < m.nextBuf

theorem initBufMap_bounded (g : Graph) : (initBufMap g).bounded := by
  intro i b hget
  -- Every assigned rank is `<` the number of inputs, which is `nextBuf`.
  by_cases hi : i < g.nodes.size
  · by_cases hin : g.isInput i = true
    · have hrank := initBufMap_rank g i hi hin
      have : b = inputRank g i := by
        rw [hrank] at hget
        exact (Option.some.inj hget).symm
      subst this
      have hlt : inputRank g i < inputRank g g.nodes.size := by
        have hsucc := inputRank_succ_input g i hin
        have hmono := inputRank_mono g (i + 1) g.nodes.size (Nat.succ_le_of_lt hi)
        omega
      -- `nextBuf` of the initial map equals the number of inputs = `inputRank size`.
      have hnext : (initBufMap g).nextBuf = inputRank g g.nodes.size := by
        -- proved by the same walk as rank assignment
        have hwalk : ∀ k i next buf,
            i ≤ g.nodes.size →
            g.nodes.size - i = k →
            next = inputRank g i →
            (initBufMapAux g i next buf).nextBuf = inputRank g g.nodes.size := by
          intro k
          induction k with
          | zero =>
            intro i next buf hle hk hnext
            have : i = g.nodes.size := by omega
            subst this
            rw [initBufMapAux_ge g g.nodes.size next buf (Nat.lt_irrefl _)]
            exact hnext
          | succ n ih =>
            intro i next buf hle hk hnext
            have hlt' : i < g.nodes.size := by omega
            by_cases hin_i : g.isInput i = true
            · rw [initBufMapAux_input g i next buf hlt' hin_i]
              refine ih (i + 1) (next + 1) (buf.set! i (some next)) (by omega) (by omega) ?_
              rw [hnext, inputRank_succ_input g i hin_i]
            · have hf : g.isInput i = false := by cases h : g.isInput i <;> simp_all
              rw [initBufMapAux_other g i next buf hlt' hf]
              refine ih (i + 1) next buf (by omega) (by omega) ?_
              rw [hnext, inputRank_succ_other g i hf]
        exact hwalk (g.nodes.size - 0) 0 0 (Array.replicate g.nodes.size none)
          (Nat.zero_le _) (by simp) (by simp [inputRank_zero])
      rw [hnext]
      exact hlt
    · have hf : g.isInput i = false := by cases h : g.isInput i <;> simp_all
      have := initBufMap_noninput g i hi hf
      simp [this] at hget
  · -- out of range
    have hnone : (initBufMap g).get i = none := by
      simp [BufMap.get]
      have hszbuf : (initBufMap g).bufferOf.size = g.nodes.size :=
        (initBufMapAux_ok g (g.nodes.size - 0) 0 0
          (Array.replicate g.nodes.size none) (Nat.zero_le _) (by simp) (by simp)
          (fun j hj => (Nat.not_lt_zero j hj).elim)
          (fun j _ hj => by simp [hj])).2
      have : (initBufMap g).bufferOf.size ≤ i := by omega
      simp [Array.getElem?_eq_none this]
    simp [hnone] at hget

theorem materialize_get_eq (m : BufMap) (id : Nat) (hid : id < m.bufferOf.size) :
    (m.materialize id).get id = some m.nextBuf := by
  simp [BufMap.materialize, BufMap.get, Array.getElem?_setIfInBounds, hid]

theorem materialize_get_ne (m : BufMap) (id i : Nat) (hne : id ≠ i) :
    (m.materialize id).get i = m.get i := by
  simp [BufMap.materialize, BufMap.get, Array.getElem?_setIfInBounds, hne]

theorem materialize_bounded (m : BufMap) (id : Nat) (hb : m.bounded)
    (hid : id < m.bufferOf.size) :
    (m.materialize id).bounded := by
  intro i b hget
  by_cases hie : id = i
  · subst hie
    have := materialize_get_eq m id hid
    rw [this] at hget
    have : b = m.nextBuf := (Option.some.inj hget).symm
    subst this
    simp [BufMap.materialize]
  · have hne : id ≠ i := hie
    rw [materialize_get_ne m id i hne] at hget
    have := hb i b hget
    simp [BufMap.materialize]
    exact Nat.lt_succ_of_lt this

/-- MapOk is preserved by storing a freshly computed node value. -/
theorem mapOk_materialize (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (m : BufMap) (env : Nat → I.Val) (id : Nat)
    (hm : MapOk I g inputs m env) (hb : m.bounded)
    (hid : id < m.bufferOf.size)
    (hval : evalExpr I env (lowerValue g m id) = nodeVal I g inputs id) :
    MapOk I g inputs (m.materialize id)
      (envSet env m.nextBuf (evalExpr I env (lowerValue g m id))) := by
  refine ⟨?_, ?_⟩
  · intro i hi hin
    have hold := hm.inputs_buf i hi hin
    by_cases hie : id = i
    · subst hie
      simp [materialize_get_eq m id hid]
    · rw [materialize_get_ne m id i hie]
      exact hold
  · intro i b hget
    by_cases hie : id = i
    · subst hie
      have := materialize_get_eq m id hid
      rw [this] at hget
      have : b = m.nextBuf := (Option.some.inj hget).symm
      subst this
      simp [envSet, hval]
    · rw [materialize_get_ne m id i hie] at hget
      have hbold := hm.buf_val i b hget
      have hblt : b < m.nextBuf := hb i b hget
      have hne : b ≠ m.nextBuf := Nat.ne_of_lt hblt
      simp [envSet, hne, hbold]

theorem materialize_size (m : BufMap) (id : Nat) :
    (m.materialize id).bufferOf.size = m.bufferOf.size := by
  simp [BufMap.materialize, Array.size_set!]

theorem initBufMap_size (g : Graph) :
    (initBufMap g).bufferOf.size = g.nodes.size :=
  (initBufMapAux_ok g (g.nodes.size - 0) 0 0
    (Array.replicate g.nodes.size none) (Nat.zero_le _) (by simp) (by simp)
    (fun j hj => (Nat.not_lt_zero j hj).elim)
    (fun j _ hj => by simp [hj])).2

theorem materializeShared_prefix (g : Graph) :
    ∀ shared m binds m' binds',
      materializeShared g shared m binds = .ok (m', binds') →
      ∃ extra, binds' = binds ++ extra := by
  intro shared
  induction shared with
  | nil =>
    intro m binds m' binds' h
    simp [materializeShared] at h
    exact ⟨[], by simp [h.2]⟩
  | cons id rest ih =>
    intro m binds m' binds' h
    simp [materializeShared] at h
    cases hlarge : nestTooLarge g m id with
    | some n =>
      simp [hlarge] at h
    | none =>
      simp [hlarge] at h
      obtain ⟨extra, hx⟩ := ih (m.materialize id)
        (binds ++ [(m.nextBuf, lowerValue g m id)]) m' binds' h
      exact ⟨(m.nextBuf, lowerValue g m id) :: extra, by simp [hx, List.append_assoc]⟩

/-- Materializing a list of in-range nodes preserves `MapOk` after running the new stores. -/
theorem materializeShared_correct (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (hwf : g.wf = true) :
    ∀ shared m binds env m' binds',
      MapOk I g inputs m env →
      m.bounded →
      m.bufferOf.size = g.nodes.size →
      (∀ id, id ∈ shared → id < g.nodes.size) →
      materializeShared g shared m binds = .ok (m', binds') →
      MapOk I g inputs m' (runBinds I env (binds'.drop binds.length)) ∧
        m'.bounded ∧
        m'.bufferOf.size = g.nodes.size := by
  intro shared
  induction shared with
  | nil =>
    intro m binds env m' binds' hm hb hsz _ hok
    simp [materializeShared] at hok
    rcases hok with ⟨rfl, rfl⟩
    exact ⟨by simpa [runBinds] using hm, hb, hsz⟩
  | cons id rest ih =>
    intro m binds env m' binds' hm hb hsz hin hok
    have hid : id < g.nodes.size := hin id (by simp)
    simp [materializeShared] at hok
    cases hlarge : nestTooLarge g m id with
    | some n =>
      simp [hlarge] at hok
    | none =>
      simp [hlarge] at hok
      have hval := lowerValue_correct I g inputs hwf m env hm id hid
      have hidbuf : id < m.bufferOf.size := by simp [hsz, hid]
      let store := (m.nextBuf, lowerValue g m id)
      let env1 := envSet env m.nextBuf (evalExpr I env (lowerValue g m id))
      have hm1 := mapOk_materialize I g inputs m env id hm hb hidbuf hval
      have hb1 := materialize_bounded m id hb hidbuf
      have hsz1 : (m.materialize id).bufferOf.size = g.nodes.size := by
        simp [materialize_size, hsz]
      have hin1 : ∀ id', id' ∈ rest → id' < g.nodes.size :=
        fun id' hmem => hin id' (List.mem_cons_of_mem _ hmem)
      have hih := ih (m.materialize id) (binds ++ [store]) env1 m' binds'
        hm1 hb1 hsz1 hin1 hok
      obtain ⟨extra, hx⟩ := materializeShared_prefix g rest (m.materialize id)
        (binds ++ [store]) m' binds' hok
      have hdrop : binds'.drop binds.length = store :: extra := by
        rw [hx]
        simp
      have hdrop1 : binds'.drop (binds ++ [store]).length = extra := by
        rw [hx]
        simp
      refine ⟨?_, hih.2⟩
      have := hih.1
      rw [hdrop1] at this
      rw [hdrop]
      -- runBinds env (store :: extra) = runBinds env1 extra
      simpa [runBinds, env1, store] using this

theorem shared_any_false_lt (g : Graph) (shared : List Nat)
    (h : sharedOutOfRange g shared = false) :
    ∀ id, id ∈ shared → id < g.nodes.size := by
  intro id hid
  have hfalse : decide (id ≥ g.nodes.size) = false := by
    cases hd : decide (id ≥ g.nodes.size) with
    | false => rfl
    | true =>
      have hany : sharedOutOfRange g shared = true :=
        List.any_eq_true.mpr ⟨id, hid, hd⟩
      rw [h] at hany
      cases hany
  exact Nat.lt_of_not_ge (of_decide_eq_false hfalse)

/-- CSE of a well-formed elementwise graph preserves the output value. -/
theorem cse_preserves_semantics (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (output : Nat) (p : Program)
    (hwf : g.wf = true) (hout : output < g.nodes.size)
    (hok : cse g output = .ok p) :
    evalProgram I (inputEnv I g inputs) p = evalGraph I g inputs output := by
  unfold cse at hok
  have hguard : (!g.wf || decide (output ≥ g.nodes.size)) = false := by
    simp [hwf, Nat.not_le.mpr hout]
  rw [hguard] at hok
  simp at hok
  let shared := sharedToMaterialize g output (initBufMap g).hasBuffer
  cases hany : sharedOutOfRange g shared with
  | true =>
    have hany' : shared.any (fun id => decide (id ≥ g.nodes.size)) = true := hany
    obtain ⟨id, hid, hd⟩ := List.any_eq_true.mp hany'
    have hex : ∃ x, x ∈ shared ∧ g.nodes.size ≤ x :=
      ⟨id, hid, of_decide_eq_true hd⟩
    rw [hany] at hok
    simp at hok
  | false =>
    have hshared := shared_any_false_lt g shared hany
    rw [hany] at hok
    simp at hok
    cases hms : materializeShared g shared (initBufMap g) [] with
    | error n =>
      rw [hms] at hok
      cases hok
    | ok pair =>
      cases pair with
      | mk m binds =>
        rw [hms] at hok
        dsimp at hok
        cases hlarge : nestTooLarge g m output with
        | some n =>
          rw [hlarge] at hok
          dsimp at hok
          cases hok
        | none =>
          rw [hlarge] at hok
          dsimp at hok
          cases hok
          subst_vars
          have hm0 := initBufMap_mapOk I g inputs
          have hb0 := initBufMap_bounded g
          have hsz0 := initBufMap_size g
          have hcorr := materializeShared_correct I g inputs hwf
            shared (initBufMap g) [] (inputEnv I g inputs) m binds
            hm0 hb0 hsz0 hshared hms
          have hdrop : binds.drop ([] : List (Nat × Expr)).length = binds := by simp
          have hm := hcorr.1
          rw [hdrop] at hm
          have hval := lowerValue_correct I g inputs hwf m
            (runBinds I (inputEnv I g inputs) binds) hm output hout
          have hg := evalGraph_eq_nodeVal I g inputs hwf output hout
          simp [evalProgram]
          exact hval.trans hg.symm

/-- Full pipeline: CSE, then ANF lowering of every store and the result. -/
theorem pipeline_preserves_semantics (I : Interp) (g : Graph) (inputs : Nat → I.Val)
    (output : Nat) (p : Program) (tempBase : Nat)
    (hwf : g.wf = true) (hout : output < g.nodes.size)
    (hok : cse g output = .ok p)
    (hloads : programLoadsBelow p tempBase)
    (hfresh : ∀ b e, (b, e) ∈ p.binds → b < tempBase) :
    evalProgram I (inputEnv I g inputs) (lowerProgram p tempBase) =
      evalGraph I g inputs output := by
  have hcse := cse_preserves_semantics I g inputs output p hwf hout hok
  have hlow := lowerProgram_preserves_semantics I p (inputEnv I g inputs)
    tempBase hloads hfresh
  exact hlow.trans hcse

end CoffeeTen






