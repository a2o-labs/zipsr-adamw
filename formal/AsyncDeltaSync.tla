--------------------------- MODULE AsyncDeltaSync ---------------------------
(* Copyright 2026 ZipSR-AdamW Authors (Apache-2.0).

   Lightweight concurrency safety model of v0.2.8 Asynchronous Sparse Delta
   Weight Sync (EPILOGUE_DIRTY_XOR_DELTA = 4 zero-W_old in-register emitter
   + bounded VersionedDeltaRing + vLLM SparsePlan layout guard):
     - Each trainer step atomically updates a non-empty subset S of parameters
       and emits a delta [from |-> v, to |-> v+1, dirty |-> S] into a bounded
       ring retaining deltas with d.from >= train_ver - RingCap.
     - Worker 1 uses "checkpoint_layout" (eligible for contiguous sparse delta
       apply); Worker 2 uses "repacked_moe" (models Hopper FLASHINFER_CUTEDSL
       repacked MoE layout, where check_sparse_plannable() fails closed and
       requires AnchorFullSync).
     - Any worker that falls behind the retained ring falls back to AnchorFullSync.

   Paired negative control:
     - AsyncDeltaSync_safe.cfg (SpecSafe): MUST pass with zero invariant violations & zero deadlock.
     - AsyncDeltaSync_bug_gap.cfg (SpecBugGap): MUST violate ExactWeightParity or
       NoLayoutCorruption, reproducing gapped delta application or unguarded sparse
       writes into repacked MoE weights (cf. NVIDIA-NeMo/RL#5846).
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

Layouts == {"checkpoint_layout", "repacked_moe"}
DeltaRecs == [from : 0..MaxVer, to : 0..MaxVer, dirty : SUBSET Params]

TypeOK ==
    /\ train_ver \in 0..MaxVer
    /\ history \in [0..MaxVer -> [Params -> 0..MaxVer]]
    /\ ring \subseteq DeltaRecs
    /\ worker_ver \in [Workers -> 0..MaxVer]
    /\ worker_w \in [Workers -> [Params -> 0..MaxVer]]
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

(* Zero-W_old in-register emitter: produces sparse delta for v -> v+1 and trims ring. *)
TrainerStep(S) ==
    /\ train_ver < MaxVer
    /\ S \in (SUBSET Params) \ {{}}
    /\ LET vnext == train_ver + 1
           w_next == [p \in Params |-> IF p \in S THEN vnext ELSE history[train_ver][p]]
           d == [from |-> train_ver, to |-> vnext, dirty |-> S]
       IN /\ train_ver' = vnext
          /\ history' = [history EXCEPT ![vnext] = w_next]
          /\ ring' = {x \in ring \cup {d} : x.from + RingCap >= vnext}
          /\ UNCHANGED <<worker_ver, worker_w, worker_layout, corrupted>>

(* Safe sparse apply: contiguous version step AND checkpoint_layout guard. *)
ApplyContiguousDeltaSafe(w, d) ==
    /\ d \in ring
    /\ d.from = worker_ver[w]
    /\ worker_layout[w] = "checkpoint_layout"
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [p \in Params |-> IF p \in d.dirty THEN history[d.to][p] ELSE worker_w[w][p]]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = d.to]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout, corrupted>>

(* Full checkpoint anchor fallback: valid for any layout and evicted ring versions. *)
AnchorFullSync(w) ==
    /\ worker_ver[w] < train_ver
    /\ worker_w' = [worker_w EXCEPT ![w] = history[train_ver]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = train_ver]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout, corrupted>>

(* Negative-control mutant: skips contiguity check or ignores repacked_moe layout guard. *)
ApplyDeltaBuggy(w, d) ==
    /\ d \in ring
    /\ d.to > worker_ver[w]
    /\ (d.from > worker_ver[w] \/ worker_layout[w] = "repacked_moe")
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [p \in Params |-> IF p \in d.dirty THEN history[d.to][p] ELSE worker_w[w][p]]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = d.to]
    /\ corrupted' = [corrupted EXCEPT ![w] = corrupted[w] \/ (worker_layout[w] = "repacked_moe")]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout>>

DoneStutter ==
    /\ train_ver = MaxVer
    /\ \A w \in Workers : worker_ver[w] = MaxVer
    /\ UNCHANGED vars

NextSafe ==
    \/ \E S \in (SUBSET Params) \ {{}} : TrainerStep(S)
    \/ \E w \in Workers : \E d \in ring : ApplyContiguousDeltaSafe(w, d)
    \/ \E w \in Workers : AnchorFullSync(w)
    \/ DoneStutter

NextBugGap ==
    \/ NextSafe
    \/ \E w \in Workers : \E d \in ring : ApplyDeltaBuggy(w, d)

SpecSafe == Init /\ [][NextSafe]_vars
SpecBugGap == Init /\ [][NextBugGap]_vars

ExactWeightParity ==
    \A w \in Workers : \A p \in Params : worker_w[w][p] = history[worker_ver[w]][p]

NoLayoutCorruption ==
    \A w \in Workers : ~corrupted[w]

MonotonicBoundedVersion ==
    \A w \in Workers : worker_ver[w] <= train_ver

=============================================================================
