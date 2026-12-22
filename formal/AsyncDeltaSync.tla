--------------------------- MODULE AsyncDeltaSync ---------------------------
(* Copyright 2026 ZipSR-AdamW Authors (Apache-2.0).

   Hardened concurrency safety model of v0.2.8 Asynchronous Sparse Delta
   Weight Sync (EPILOGUE_DIRTY_XOR_DELTA = 4 zero-W_old in-register emitter
   + bounded VersionedDeltaRing + non-idempotent XOR delta semantics
   + vLLM SparsePlan check_sparse_plannable layout guard):
     - Weights are modeled as 2-bit integers (0..3) with true BitXor(a, b),
       so XOR deltas are genuinely non-idempotent (double-applying reverts!).
     - Worker 1 uses "checkpoint_layout"; Worker 2 uses "repacked_moe"
       (models Hopper FLASHINFER_CUTEDSL repacked MoE layout, cf. NVIDIA-NeMo/RL#5846).
     - Independent negative-control specs ensure NO mutant shadows another:
         * AsyncDeltaSync_safe.cfg           : MUST PASS (0 violations, 0 deadlock).
         * AsyncDeltaSync_bug_gap.cfg        : MUST VIOLATE ExactWeightParity.
         * AsyncDeltaSync_bug_layout.cfg     : MUST VIOLATE NoLayoutCorruption.
         * AsyncDeltaSync_bug_xor_double.cfg : MUST VIOLATE ExactWeightParity.
*)
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS MaxVer, RingCap, Params, Workers

VARIABLES
    train_ver,
    history,
    ring,
    worker_ver,
    worker_w,
    worker_layout,
    corrupted

vars == <<train_ver, history, ring, worker_ver, worker_w, worker_layout, corrupted>>

(* Exact 2-bit XOR over 0..3 *)
BitXor(a, b) ==
    LET b0 == ((a % 2) + (b % 2)) % 2
        b1 == (((a \div 2) % 2) + ((b \div 2) % 2)) % 2
    IN b0 + 2 * b1

Layouts == {"checkpoint_layout", "repacked_moe"}
DeltaRecs == [from : 0..MaxVer, to : 0..MaxVer, dirty : SUBSET Params, xor_val : [Params -> 0..3]]

TypeOK ==
    /\ train_ver \in 0..MaxVer
    /\ history \in [0..MaxVer -> [Params -> 0..3]]
    /\ ring \subseteq DeltaRecs
    /\ worker_ver \in [Workers -> 0..MaxVer]
    /\ worker_w \in [Workers -> [Params -> 0..3]]
    /\ worker_layout \in [Workers -> Layouts]
    /\ corrupted \in [Workers -> BOOLEAN]

Init ==
    /\ train_ver = 0
    /\ history = [v \in 0..MaxVer |-> [p \in Params |-> 0]]
    /\ ring = {}
    /\ worker_ver = [w \in Workers |-> 0]
    /\ worker_w = [w \in Workers |-> [p \in Params |-> 0]]
    /\ worker_layout = [w \in Workers |-> IF w = 1 THEN "checkpoint_layout" ELSE "repacked_moe"]
    /\ corrupted = [w \in Workers |-> FALSE]

(* Zero-W_old in-register XOR delta emitter: produces exact xor_val = old ^ new. *)
TrainerStep(S) ==
    /\ train_ver < MaxVer
    /\ S \in (SUBSET Params) \ {{}}
    /\ LET vnext == train_ver + 1
           w_old == history[train_ver]
           w_next == [p \in Params |-> IF p \in S THEN ((w_old[p] + 1) % 4) ELSE w_old[p]]
           x_map == [p \in Params |-> BitXor(w_old[p], w_next[p])]
           d == [from |-> train_ver, to |-> vnext, dirty |-> S, xor_val |-> x_map]
       IN /\ train_ver' = vnext
          /\ history' = [history EXCEPT ![vnext] = w_next]
          /\ ring' = {x \in ring \cup {d} : x.from + RingCap >= vnext}
          /\ UNCHANGED <<worker_ver, worker_w, worker_layout, corrupted>>

(* Safe contiguous XOR apply on checkpoint_layout only. *)
ApplyContiguousDeltaSafe(w, d) ==
    /\ d \in ring
    /\ d.from = worker_ver[w]
    /\ worker_layout[w] = "checkpoint_layout"
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [p \in Params |-> IF p \in d.dirty THEN BitXor(worker_w[w][p], d.xor_val[p]) ELSE worker_w[w][p]]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = d.to]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout, corrupted>>

(* Full checkpoint anchor fallback: safe for all layouts and evicted ring versions. *)
AnchorFullSync(w) ==
    /\ worker_ver[w] < train_ver
    /\ worker_w' = [worker_w EXCEPT ![w] = history[train_ver]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = train_ver]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout, corrupted>>

(* Negative control #1: gapped XOR delta on checkpoint_layout only (unshadowed). *)
ApplyDeltaBugGap(w, d) ==
    /\ d \in ring
    /\ worker_layout[w] = "checkpoint_layout"
    /\ d.from > worker_ver[w]
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [p \in Params |-> IF p \in d.dirty THEN BitXor(worker_w[w][p], d.xor_val[p]) ELSE worker_w[w][p]]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = d.to]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout, corrupted>>

(* Negative control #2: unguarded sparse scatter on repacked_moe layout only. *)
ApplyDeltaBugLayout(w, d) ==
    /\ d \in ring
    /\ worker_layout[w] = "repacked_moe"
    /\ d.from = worker_ver[w]
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [p \in Params |-> IF p \in d.dirty THEN BitXor(worker_w[w][p], d.xor_val[p]) ELSE worker_w[w][p]]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = d.to]
    /\ corrupted' = [corrupted EXCEPT ![w] = TRUE]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout>>

(* Negative control #3: double-applying an already-applied XOR delta reverts weights! *)
ApplyDeltaBugXorDouble(w, d) ==
    /\ d \in ring
    /\ worker_layout[w] = "checkpoint_layout"
    /\ d.to = worker_ver[w]
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [p \in Params |-> IF p \in d.dirty THEN BitXor(worker_w[w][p], d.xor_val[p]) ELSE worker_w[w][p]]]
    /\ UNCHANGED <<train_ver, history, ring, worker_ver, worker_layout, corrupted>>

DoneStutter ==
    /\ train_ver = MaxVer
    /\ \A w \in Workers : worker_ver[w] = MaxVer
    /\ UNCHANGED vars

NextSafe ==
    \/ \E S \in (SUBSET Params) \ {{}} : TrainerStep(S)
    \/ \E w \in Workers : \E d \in ring : ApplyContiguousDeltaSafe(w, d)
    \/ \E w \in Workers : AnchorFullSync(w)
    \/ DoneStutter

NextBugGap == NextSafe \/ (\E w \in Workers : \E d \in ring : ApplyDeltaBugGap(w, d))
NextBugLayout == NextSafe \/ (\E w \in Workers : \E d \in ring : ApplyDeltaBugLayout(w, d))
NextBugXorDouble == NextSafe \/ (\E w \in Workers : \E d \in ring : ApplyDeltaBugXorDouble(w, d))

SpecSafe == Init /\ [][NextSafe]_vars
SpecBugGap == Init /\ [][NextBugGap]_vars
SpecBugLayout == Init /\ [][NextBugLayout]_vars
SpecBugXorDouble == Init /\ [][NextBugXorDouble]_vars

ExactWeightParity ==
    \A w \in Workers : \A p \in Params : worker_w[w][p] = history[worker_ver[w]][p]

NoLayoutCorruption ==
    \A w \in Workers : ~corrupted[w]

MonotonicBoundedVersion ==
    \A w \in Workers : worker_ver[w] <= train_ver

=============================================================================
