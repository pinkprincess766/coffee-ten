import CoffeeTen.Syntax
import CoffeeTen.Semantics
import CoffeeTen.CSE
import CoffeeTen.Lower

namespace CoffeeTen

/-!
Preservation theorems.

All statements are parametric in `Interp`, so they apply to IEEE-754 binary32
as well as to any other implementation of the operators. The proofs use only
Lean's kernel and the definitions in this project.
-/

/-! ### Environments and expression evaluation -/

theorem envSet_eq {Val : Type} (env : Nat → Val) (b : Nat) (v : Val) :
    envSet env b v b = v := by
  simp [envSet]

theorem envSet_neq {Val : Type} (env : Nat → Val) (b i : Nat) (v : Val) (h : i ≠ b) :
    envSet env b v i = env i := by
  simp [envSet, h]

theorem evalExpr_env_agree (I : Interp) (e : Expr) (env env' : Nat → I.Val) (bound : Nat)
    (hloads : loadsBelow e bound)
    (hagree : ∀ b, b < bound → env b = env' b) :
    evalExpr I env e = evalExpr I env' e := by
  induction e with
  | load b =>
    simp [evalExpr] at *
    exact hagree b hloads
  | const n =>
    simp [evalExpr]
  | unary op x ih =>
    simp [evalExpr] at *
    exact congrArg (I.unary op) (ih hloads)
  | binary op a b iha ihb =>
    simp [evalExpr, loadsBelow] at *
    rw [iha hloads.1, ihb hloads.2]

theorem runBinds_append (I : Interp) (env : Nat → I.Val)
    (xs ys : List (Nat × Expr)) :
    runBinds I env (xs ++ ys) = runBinds I (runBinds I env xs) ys := by
  induction xs generalizing env with
  | nil =>
    simp [runBinds]
  | cons p rest ih =>
    cases p
    simp [runBinds, ih]

theorem runBinds_preserves_below (I : Interp) (env : Nat → I.Val)
    (binds : List (Nat × Expr)) (bound i : Nat)
    (hfresh : ∀ b e, (b, e) ∈ binds → bound ≤ b)
    (hi : i < bound) :
    runBinds I env binds i = env i := by
  induction binds generalizing env with
  | nil =>
    simp [runBinds]
  | cons p rest ih =>
    cases p with
    | mk b e =>
      have hb : bound ≤ b := hfresh b e (by simp)
      have hne : i ≠ b := Nat.ne_of_lt (Nat.lt_of_lt_of_le hi hb)
      have hfresh' : ∀ b' e', (b', e') ∈ rest → bound ≤ b' :=
        fun b' e' hm => hfresh b' e' (List.mem_cons_of_mem _ hm)
      have := ih (env := envSet env b (evalExpr I env e)) hfresh'
      simp [runBinds, this, envSet_neq (h := hne)]

theorem evalExpr_runBinds_fresh (I : Interp) (env : Nat → I.Val)
    (binds : List (Nat × Expr)) (e : Expr) (bound : Nat)
    (hloads : loadsBelow e bound)
    (hfresh : ∀ b e', (b, e') ∈ binds → bound ≤ b) :
    evalExpr I (runBinds I env binds) e = evalExpr I env e :=
  evalExpr_env_agree I e (runBinds I env binds) env bound hloads
    (fun b hb => runBinds_preserves_below I env binds bound b hfresh hb)

theorem loadsBelow_mono {e : Expr} {n m : Nat} (h : loadsBelow e n) (hle : n ≤ m) :
    loadsBelow e m := by
  induction e with
  | load b =>
    simp [loadsBelow] at *
    exact Nat.lt_of_lt_of_le h hle
  | const _ =>
    simp [loadsBelow]
  | unary _ x ih =>
    simp [loadsBelow] at *
    exact ih h
  | binary _ a b iha ihb =>
    simp [loadsBelow] at *
    exact ⟨iha h.1, ihb h.2⟩

theorem runBinds_snoc (I : Interp) (env : Nat → I.Val)
    (xs : List (Nat × Expr)) (b : Nat) (e : Expr) :
    runBinds I env (xs ++ [(b, e)]) b = evalExpr I (runBinds I env xs) e := by
  rw [runBinds_append]
  simp [runBinds, envSet]

/-! ### ANF lowering -/

/-- Invariant maintained by `lowerANFAtom`. -/
structure ANFOk (I : Interp) (e : Expr) (s : LowerState) (e' : Expr) (s' : LowerState) : Prop where
  next_mono : s.next ≤ s'.next
  binds_ok : ∃ extra, s'.binds = s.binds ++ extra ∧
    ∀ b e0, (b, e0) ∈ extra → s.next ≤ b ∧ b < s'.next ∧ loadsBelow e0 b
  result_loads : loadsBelow e' s'.next
  eval_eq : ∀ env,
    evalExpr I (runBinds I env s'.binds) e' = evalExpr I (runBinds I env s.binds) e

theorem lowerANFAtom_ok (I : Interp) (e : Expr) (s : LowerState)
    (hloads : loadsBelow e s.next) :
    ANFOk I e s (lowerANFAtom e s).1 (lowerANFAtom e s).2 := by
  induction e generalizing s with
  | load b =>
    simp [lowerANFAtom]
    refine ⟨Nat.le_refl _, ⟨[], by simp, ?_⟩, hloads, ?_⟩
    · intro b0 e0 hm; cases hm
    · intro env; simp [evalExpr]
  | const n =>
    simp [lowerANFAtom]
    refine ⟨Nat.le_refl _, ⟨[], by simp, ?_⟩, ?_, ?_⟩
    · intro b0 e0 hm; cases hm
    · simp [loadsBelow]
    · intro env; simp [evalExpr]
  | unary op x ih =>
    have hloadsx : loadsBelow x s.next := hloads
    cases hcall : lowerANFAtom x s with
    | mk x' s1 =>
      have ihx : ANFOk I x s x' s1 := by simpa [hcall] using ih s hloadsx
      obtain ⟨extra1, hx1, hr1⟩ := ihx.binds_ok
      simp [lowerANFAtom, hcall, LowerState.fresh]
      refine ⟨Nat.le_trans ihx.next_mono (Nat.le_succ _),
        ⟨extra1 ++ [(s1.next, Expr.unary op x')], ?_, ?_⟩, ?_, ?_⟩
      · simp [hx1, List.append_assoc]
      · intro b0 e0 hm
        cases List.mem_append.mp hm with
        | inl hmem =>
          have hr := hr1 b0 e0 hmem
          exact ⟨hr.1, Nat.lt_trans hr.2.1 (Nat.lt_succ_self _), hr.2.2⟩
        | inr hmem =>
          simp at hmem
          obtain ⟨rfl, rfl⟩ := hmem
          exact ⟨ihx.next_mono, Nat.lt_succ_self _, by
            simp [loadsBelow]; exact ihx.result_loads⟩
      · simp [loadsBelow]
      · intro env
        have hsnoc := runBinds_snoc I env s1.binds s1.next (Expr.unary op x')
        change evalExpr I (runBinds I env (s1.binds ++ [(s1.next, Expr.unary op x')]))
            (Expr.load s1.next) =
          evalExpr I (runBinds I env s.binds) (Expr.unary op x)
        simp [evalExpr, hsnoc]
        exact congrArg (I.unary op) (ihx.eval_eq env)
  | binary op a b iha ihb =>
    have hloadsa : loadsBelow a s.next := hloads.1
    have hloadsb : loadsBelow b s.next := hloads.2
    cases hcalla : lowerANFAtom a s with
    | mk a' s1 =>
      have iha' : ANFOk I a s a' s1 := by simpa [hcalla] using iha s hloadsa
      have hloadsb1 : loadsBelow b s1.next := loadsBelow_mono hloadsb iha'.next_mono
      cases hcallb : lowerANFAtom b s1 with
      | mk b' s2 =>
        have ihb' : ANFOk I b s1 b' s2 := by simpa [hcallb] using ihb s1 hloadsb1
        obtain ⟨extra1, hx1, hr1⟩ := iha'.binds_ok
        obtain ⟨extra2, hx2, hr2⟩ := ihb'.binds_ok
        simp [lowerANFAtom, hcalla, hcallb, LowerState.fresh]
        refine ⟨Nat.le_trans (Nat.le_trans iha'.next_mono ihb'.next_mono) (Nat.le_succ _),
          ⟨extra1 ++ extra2 ++ [(s2.next, Expr.binary op a' b')], ?_, ?_⟩, ?_, ?_⟩
        · simp [hx1, hx2, List.append_assoc]
        · intro b0 e0 hm
          have hm' : (b0, e0) ∈ extra1 ++ extra2 ∨
              (b0, e0) ∈ [(s2.next, Expr.binary op a' b')] :=
            List.mem_append.mp (by simpa [List.append_assoc] using hm)
          cases hm' with
          | inl h12 =>
            cases List.mem_append.mp h12 with
            | inl h1 =>
              have hr := hr1 b0 e0 h1
              have hlt : b0 < s2.next + 1 :=
                Nat.lt_trans (Nat.lt_of_lt_of_le hr.2.1 ihb'.next_mono) (Nat.lt_succ_self _)
              exact ⟨hr.1, hlt, hr.2.2⟩
            | inr h2 =>
              have hr := hr2 b0 e0 h2
              exact ⟨Nat.le_trans iha'.next_mono hr.1,
                Nat.lt_trans hr.2.1 (Nat.lt_succ_self _), hr.2.2⟩
          | inr hlast =>
            simp at hlast
            obtain ⟨rfl, rfl⟩ := hlast
            refine ⟨Nat.le_trans iha'.next_mono ihb'.next_mono, Nat.lt_succ_self _, ?_⟩
            simp [loadsBelow]
            exact ⟨loadsBelow_mono iha'.result_loads ihb'.next_mono, ihb'.result_loads⟩
        · simp [loadsBelow]
        · intro env
          have hsnoc := runBinds_snoc I env s2.binds s2.next (Expr.binary op a' b')
          change evalExpr I
              (runBinds I env (s2.binds ++ [(s2.next, Expr.binary op a' b')]))
              (Expr.load s2.next) =
            evalExpr I (runBinds I env s.binds) (Expr.binary op a b)
          simp [evalExpr, hsnoc]
          have hfresh2 : ∀ b e0, (b, e0) ∈ extra2 → s1.next ≤ b :=
            fun b e0 hm => (hr2 b e0 hm).1
          have ha_eval :
              evalExpr I (runBinds I env s2.binds) a' =
                evalExpr I (runBinds I env s.binds) a := by
            rw [hx2, runBinds_append]
            rw [evalExpr_runBinds_fresh I (runBinds I env s1.binds) extra2 a' s1.next
              iha'.result_loads hfresh2]
            exact iha'.eval_eq env
          have hb_eval :
              evalExpr I (runBinds I env s2.binds) b' =
                evalExpr I (runBinds I env s.binds) b := by
            have h1 := ihb'.eval_eq env
            have hfresh1 : ∀ b e0, (b, e0) ∈ extra1 → s.next ≤ b :=
              fun b e0 hm => (hr1 b e0 hm).1
            have h2 : evalExpr I (runBinds I env s1.binds) b =
                evalExpr I (runBinds I env s.binds) b := by
              rw [hx1, runBinds_append]
              exact evalExpr_runBinds_fresh I (runBinds I env s.binds) extra1 b s.next
                hloadsb hfresh1
            exact h1.trans h2
          rw [ha_eval, hb_eval]

/-- Lowering an expression to ANF preserves its value. -/
theorem lower_preserves_semantics (I : Interp) (e : Expr) (env : Nat → I.Val)
    (tempBase : Nat) (hloads : loadsBelow e tempBase) :
    evalProgram I env (lowerANF e tempBase) = evalExpr I env e := by
  let s0 : LowerState := { next := tempBase, binds := [] }
  have ok := lowerANFAtom_ok I e s0 hloads
  have heval := ok.eval_eq env
  simp [evalProgram, lowerANF]
  simpa [s0, runBinds] using heval

/-- Every load of every stored expression, and of the result, is below `bound`. -/
def programLoadsBelow (p : Program) (bound : Nat) : Prop :=
  (∀ b e, (b, e) ∈ p.binds → loadsBelow e bound) ∧ loadsBelow p.result bound

def envAgreesBelow {Val : Type} (env env' : Nat → Val) (bound : Nat) : Prop :=
  ∀ i, i < bound → env i = env' i

theorem envAgreesBelow_refl {Val : Type} (env : Nat → Val) (bound : Nat) :
    envAgreesBelow env env bound :=
  fun _ _ => rfl

theorem envAgreesBelow_symm {Val : Type} {env env' : Nat → Val} {bound : Nat}
    (h : envAgreesBelow env env' bound) : envAgreesBelow env' env bound :=
  fun i hi => (h i hi).symm

theorem envAgreesBelow_trans {Val : Type} {a b c : Nat → Val} {bound : Nat}
    (h1 : envAgreesBelow a b bound) (h2 : envAgreesBelow b c bound) :
    envAgreesBelow a c bound :=
  fun i hi => (h1 i hi).trans (h2 i hi)

theorem envAgreesBelow_mono {Val : Type} {env env' : Nat → Val} {n m : Nat}
    (h : envAgreesBelow env env' m) (hle : n ≤ m) : envAgreesBelow env env' n :=
  fun i hi => h i (Nat.lt_of_lt_of_le hi hle)

theorem evalExpr_agrees (I : Interp) (e : Expr) (env env' : Nat → I.Val) (bound : Nat)
    (hloads : loadsBelow e bound) (hagree : envAgreesBelow env env' bound) :
    evalExpr I env e = evalExpr I env' e :=
  evalExpr_env_agree I e env env' bound hloads hagree

theorem lowerANF_binds_fresh (I : Interp) (e : Expr) (tempBase : Nat)
    (hloads : loadsBelow e tempBase) :
    ∀ b e0, (b, e0) ∈ (lowerANF e tempBase).binds → tempBase ≤ b := by
  have ok := lowerANFAtom_ok I e { next := tempBase, binds := [] } hloads
  obtain ⟨extra, hx, hr⟩ := ok.binds_ok
  intro b e0 hm
  have : (lowerANF e tempBase).binds = extra := by
    simp [lowerANF, hx]
  rw [this] at hm
  exact (hr b e0 hm).1

theorem runBinds_lowerANF_agrees (I : Interp) (e : Expr) (env : Nat → I.Val)
    (tempBase : Nat) (hloads : loadsBelow e tempBase) :
    envAgreesBelow (runBinds I env (lowerANF e tempBase).binds) env tempBase := by
  intro i hi
  exact runBinds_preserves_below I env (lowerANF e tempBase).binds tempBase i
    (lowerANF_binds_fresh I e tempBase hloads) hi

theorem lowerBinds_next_mono (binds : List (Nat × Expr)) (next : Nat) :
    next ≤ (lowerBinds binds next).2 := by
  induction binds generalizing next with
  | nil =>
    simp [lowerBinds]
  | cons hd rest ih =>
    cases hd with
    | mk buf e =>
      simp [lowerBinds]
      exact Nat.le_trans (Nat.le_add_right next (lowerANF e next).binds.length)
        (ih (next + (lowerANF e next).binds.length))

/-- Running a lowered store list preserves agreement on the original buffers. -/
theorem lowerBinds_preserves_orig (I : Interp) (binds : List (Nat × Expr))
    (next0 next : Nat) (hle : next0 ≤ next)
    (envL envR : Nat → I.Val)
    (hagree : envAgreesBelow envL envR next0)
    (h : ∀ b e, (b, e) ∈ binds → loadsBelow e next0 ∧ b < next0) :
    envAgreesBelow
      (runBinds I envL (lowerBinds binds next).1)
      (runBinds I envR binds)
      next0 := by
  induction binds generalizing next envL envR with
  | nil =>
    simpa [lowerBinds, runBinds] using hagree
  | cons hd rest ih =>
    cases hd with
    | mk buf e =>
      have he0 : loadsBelow e next0 := (h buf e (by simp)).1
      have he : loadsBelow e next := loadsBelow_mono he0 hle
      have hbuf : buf < next0 := (h buf e (by simp)).2
      have hrest : ∀ b e', (b, e') ∈ rest → loadsBelow e' next0 ∧ b < next0 :=
        fun b e' hm => h b e' (List.mem_cons_of_mem _ hm)
      let q := lowerANF e next
      let next1 := next + q.binds.length
      have hnext1 : next0 ≤ next1 := Nat.le_trans hle (Nat.le_add_right _ _)
      -- Original expression evaluates the same in both environments.
      have heval : evalExpr I envL e = evalExpr I envR e :=
        evalExpr_agrees I e envL envR next0 he0 hagree
      -- ANF of `e` in `envL` equals the original value.
      have hq : evalExpr I (runBinds I envL q.binds) q.result = evalExpr I envL e := by
        simpa [evalProgram, q] using lower_preserves_semantics I e envL next he
      have hfreshQ : envAgreesBelow (runBinds I envL q.binds) envL next :=
        runBinds_lowerANF_agrees I e envL next he
      have hfreshQ0 : envAgreesBelow (runBinds I envL q.binds) envL next0 :=
        envAgreesBelow_mono hfreshQ hle
      -- After the store, original buffers still agree.
      have hstore :
          envAgreesBelow
            (envSet (runBinds I envL q.binds) buf
              (evalExpr I (runBinds I envL q.binds) q.result))
            (envSet envR buf (evalExpr I envR e))
            next0 := by
        intro i hi
        by_cases hib : i = buf
        · subst hib
          simp [envSet, hq, heval]
        · simp [envSet, hib]
          exact (hfreshQ0 i hi).trans (hagree i hi)
      -- Continue with the tail at the advanced counter.
      have := ih next1 hnext1
        (envSet (runBinds I envL q.binds) buf
          (evalExpr I (runBinds I envL q.binds) q.result))
        (envSet envR buf (evalExpr I envR e))
        hstore hrest
      -- Unfold both sides.
      simpa [lowerBinds, runBinds, runBinds_append, q] using this

/-- Lowering every store of a program, then the result, preserves the value. -/
theorem lowerProgram_preserves_semantics (I : Interp) (p : Program) (env : Nat → I.Val)
    (tempBase : Nat) (hloads : programLoadsBelow p tempBase)
    (hfresh : ∀ b e, (b, e) ∈ p.binds → b < tempBase) :
    evalProgram I env (lowerProgram p tempBase) = evalProgram I env p := by
  have hbinds : ∀ b e, (b, e) ∈ p.binds → loadsBelow e tempBase ∧ b < tempBase :=
    fun b e hm => ⟨hloads.1 b e hm, hfresh b e hm⟩
  have hagree :=
    lowerBinds_preserves_orig I p.binds tempBase tempBase (Nat.le_refl _)
      env env (envAgreesBelow_refl env tempBase) hbinds
  let next' := (lowerBinds p.binds tempBase).2
  have hnext' : tempBase ≤ next' := lowerBinds_next_mono p.binds tempBase
  have hres : loadsBelow p.result next' := loadsBelow_mono hloads.2 hnext'
  have hfinal :
      evalExpr I (runBinds I env (lowerBinds p.binds tempBase).1) p.result =
        evalExpr I (runBinds I env p.binds) p.result :=
    evalExpr_agrees I p.result _ _ tempBase hloads.2 hagree
  -- The lowered result is the ANF of `p.result` in the lowered final environment.
  have hanf :=
    lower_preserves_semantics I p.result
      (runBinds I env (lowerBinds p.binds tempBase).1) next' hres
  simp [evalProgram, lowerProgram]
  -- `hanf` is evalProgram of the ANF of the result.
  have : evalExpr I
      (runBinds I (runBinds I env (lowerBinds p.binds tempBase).1)
        (lowerANF p.result next').binds)
      (lowerANF p.result next').result =
      evalExpr I (runBinds I env (lowerBinds p.binds tempBase).1) p.result := by
    simpa [evalProgram] using hanf
  rw [runBinds_append, this, hfinal]

end CoffeeTen





