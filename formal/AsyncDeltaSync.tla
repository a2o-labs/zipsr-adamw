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
         * AsyncDeltaSync_safe.cfg                 : MUST PASS (0 violations, 0 deadlock).
         * AsyncDeltaSync_bug_gap.cfg              : MUST VIOLATE ExactWeightParity.
         * AsyncDeltaSync_bug_layout.cfg           : MUST VIOLATE NoLayoutCorruption.
         * AsyncDeltaSync_bug_xor_double.cfg       : MUST VIOLATE ExactWeightParity.
         * AsyncDeltaSync_eplb_safe.cfg            : MUST PASS (LSI, SetGuard EPLB).
         * AsyncDeltaSync_bug_eplb_nofence.cfg     : MUST VIOLATE LinearizableSliceInvariant.
         * AsyncDeltaSync_bug_eplb_stale_epoch.cfg : MUST VIOLATE LinearizableSliceInvariant.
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
    corrupted,
    slot_map,
    slice_epoch,
    guard_state,
    slice_ver,
    net_inflight

eplb_vars == <<slot_map, slice_epoch, guard_state, slice_ver, net_inflight>>
legacy_vars == <<train_ver, history, ring, worker_ver, worker_w, worker_layout, corrupted>>
vars == <<train_ver, history, ring, worker_ver, worker_w, worker_layout, corrupted,
          slot_map, slice_epoch, guard_state, slice_ver, net_inflight>>

(* Exact 2-bit XOR over 0..3 *)
BitXor(a, b) ==
    LET b0 == ((a % 2) + (b % 2)) % 2
        b1 == (((a \div 2) % 2) + ((b \div 2) % 2)) % 2
    IN b0 + 2 * b1

(* Bounded CTRL-EPLB parameters keeping existing AsyncDeltaSync_*.cfg unchanged. *)
MaxEpoch == 2
Slices == Params
Slots == 1..(Cardinality(Params) + 1)
GuardStates == {"open", "fenced"}

Layouts == {"checkpoint_layout", "repacked_moe"}
DeltaRecs == [from : 0..MaxVer, to : 0..MaxVer, dirty : SUBSET Params, xor_val : [Params -> 0..3]]
NetPkts == [w : Workers, s : Slices, from : 0..MaxVer, to : 0..MaxVer,
            epoch : 0..MaxEpoch, slot : Slots, xor_val : 0..3]

TypeOK ==
    /\ train_ver \in 0..MaxVer
    /\ history \in [0..MaxVer -> [Params -> 0..3]]
    /\ ring \subseteq DeltaRecs
    /\ worker_ver \in [Workers -> 0..MaxVer]
    /\ worker_w \in [Workers -> [Params -> 0..3]]
    /\ worker_layout \in [Workers -> Layouts]
    /\ corrupted \in [Workers -> BOOLEAN]

TypeOKEplb ==
    /\ train_ver \in 0..MaxVer
    /\ history \in [0..MaxVer -> [Slices -> 0..3]]
    /\ ring \subseteq DeltaRecs
    /\ worker_ver \in [Workers -> 0..MaxVer]
    /\ worker_w \in [Workers -> [Slots -> 0..3]]
    /\ worker_layout \in [Workers -> Layouts]
    /\ corrupted \in [Workers -> BOOLEAN]
    /\ slot_map \in [Workers -> [Slices -> Slots]]
    /\ slice_epoch \in [Workers -> [Slices -> 0..MaxEpoch]]
    /\ guard_state \in [Workers -> [Slices -> GuardStates]]
    /\ slice_ver \in [Workers -> [Slices -> 0..MaxVer]]
    /\ net_inflight \subseteq NetPkts

Init ==
    /\ train_ver = 0
    /\ history = [v \in 0..MaxVer |-> [p \in Params |-> 0]]
    /\ ring = {}
    /\ worker_ver = [w \in Workers |-> 0]
    /\ worker_w = [w \in Workers |-> [p \in Params |-> 0]]
    /\ worker_layout = [w \in Workers |-> IF w = 1 THEN "checkpoint_layout" ELSE "repacked_moe"]
    /\ corrupted = [w \in Workers |-> FALSE]
    /\ slot_map = [w \in Workers |-> [s \in Slices |-> s]]
    /\ slice_epoch = [w \in Workers |-> [s \in Slices |-> 0]]
    /\ guard_state = [w \in Workers |-> [s \in Slices |-> "open"]]
    /\ slice_ver = [w \in Workers |-> [s \in Slices |-> 0]]
    /\ net_inflight = {}

InitEplb ==
    /\ train_ver = 0
    /\ history = [v \in 0..MaxVer |-> [s \in Slices |-> 0]]
    /\ ring = {}
    /\ worker_ver = [w \in Workers |-> 0]
    /\ worker_w = [w \in Workers |-> [sl \in Slots |-> 0]]
    /\ worker_layout = [w \in Workers |-> "checkpoint_layout"]
    /\ corrupted = [w \in Workers |-> FALSE]
    /\ slot_map = [w \in Workers |-> [s \in Slices |-> s]]
    /\ slice_epoch = [w \in Workers |-> [s \in Slices |-> 0]]
    /\ guard_state = [w \in Workers |-> [s \in Slices |-> "open"]]
    /\ slice_ver = [w \in Workers |-> [s \in Slices |-> 0]]
    /\ net_inflight = {}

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
          /\ UNCHANGED <<worker_ver, worker_w, worker_layout, corrupted, eplb_vars>>

(* Safe contiguous XOR apply on checkpoint_layout only. *)
ApplyContiguousDeltaSafe(w, d) ==
    /\ d \in ring
    /\ d.from = worker_ver[w]
    /\ worker_layout[w] = "checkpoint_layout"
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [p \in Params |-> IF p \in d.dirty THEN BitXor(worker_w[w][p], d.xor_val[p]) ELSE worker_w[w][p]]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = d.to]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout, corrupted, eplb_vars>>

(* Full checkpoint anchor fallback: safe for all layouts and evicted ring versions. *)
AnchorFullSync(w) ==
    /\ worker_ver[w] < train_ver
    /\ worker_w' = [worker_w EXCEPT ![w] = history[train_ver]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = train_ver]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout, corrupted, eplb_vars>>

(* Negative control #1: gapped XOR delta on checkpoint_layout only (unshadowed). *)
ApplyDeltaBugGap(w, d) ==
    /\ d \in ring
    /\ worker_layout[w] = "checkpoint_layout"
    /\ d.from > worker_ver[w]
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [p \in Params |-> IF p \in d.dirty THEN BitXor(worker_w[w][p], d.xor_val[p]) ELSE worker_w[w][p]]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = d.to]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout, corrupted, eplb_vars>>

(* Negative control #2: unguarded sparse scatter on repacked_moe layout only. *)
ApplyDeltaBugLayout(w, d) ==
    /\ d \in ring
    /\ worker_layout[w] = "repacked_moe"
    /\ d.from = worker_ver[w]
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [p \in Params |-> IF p \in d.dirty THEN BitXor(worker_w[w][p], d.xor_val[p]) ELSE worker_w[w][p]]]
    /\ worker_ver' = [worker_ver EXCEPT ![w] = d.to]
    /\ corrupted' = [corrupted EXCEPT ![w] = TRUE]
    /\ UNCHANGED <<train_ver, history, ring, worker_layout, eplb_vars>>

(* Negative control #3: double-applying an already-applied XOR delta reverts weights! *)
ApplyDeltaBugXorDouble(w, d) ==
    /\ d \in ring
    /\ worker_layout[w] = "checkpoint_layout"
    /\ d.to = worker_ver[w]
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [p \in Params |-> IF p \in d.dirty THEN BitXor(worker_w[w][p], d.xor_val[p]) ELSE worker_w[w][p]]]
    /\ UNCHANGED <<train_ver, history, ring, worker_ver, worker_layout, corrupted, eplb_vars>>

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

(* ------------------------------------------------------------------------- *)
(* CTRL-EPLB per-slice SetGuard(w, s, epoch_token) & LinearizableSliceInv.   *)
(* ------------------------------------------------------------------------- *)

EplbTrainerStep(S) ==
    /\ train_ver < MaxVer
    /\ S \in (SUBSET Slices) \ {{}}
    /\ LET vnext == train_ver + 1
           w_old == history[train_ver]
           w_next == [s \in Slices |-> IF s \in S THEN ((w_old[s] + 1) % 4) ELSE w_old[s]]
           x_map == [s \in Slices |-> BitXor(w_old[s], w_next[s])]
           new_pkts == {[w |-> w, s |-> s, from |-> train_ver, to |-> vnext,
                         epoch |-> slice_epoch[w][s], slot |-> slot_map[w][s],
                         xor_val |-> x_map[s]] : w \in Workers, s \in S}
       IN /\ train_ver' = vnext
          /\ history' = [history EXCEPT ![vnext] = w_next]
          /\ net_inflight' = net_inflight \cup new_pkts
          /\ UNCHANGED <<ring, worker_ver, worker_w, worker_layout, corrupted,
                         slot_map, slice_epoch, guard_state, slice_ver>>

(* SetGuard(w, s, epoch_token): fence slice s, bump epoch, remap to a free physical slot.
   All other slices remain "open" on disjoint slots and continue accepting sparse deltas. *)
EPLBRebalanceStart(w, s, new_slot) ==
    /\ guard_state[w][s] = "open"
    /\ slice_epoch[w][s] < MaxEpoch
    /\ new_slot \in Slots
    /\ new_slot \notin {slot_map[w][x] : x \in Slices}
    /\ guard_state' = [guard_state EXCEPT ![w][s] = "fenced"]
    /\ slice_epoch' = [slice_epoch EXCEPT ![w][s] = @ + 1]
    /\ slot_map' = [slot_map EXCEPT ![w][s] = new_slot]
    /\ UNCHANGED <<train_ver, history, ring, worker_ver, worker_w, worker_layout,
                   corrupted, slice_ver, net_inflight>>

(* Resync migrated slice from authoritative checkpoint history and re-open its guard. *)
EPLBRebalanceFinish(w, s) ==
    /\ guard_state[w][s] = "fenced"
    /\ worker_w' = [worker_w EXCEPT ![w][slot_map[w][s]] = history[train_ver][s]]
    /\ slice_ver' = [slice_ver EXCEPT ![w][s] = train_ver]
    /\ guard_state' = [guard_state EXCEPT ![w][s] = "open"]
    /\ UNCHANGED <<train_ver, history, ring, worker_ver, worker_layout, corrupted,
                   slot_map, slice_epoch, net_inflight>>

(* Safe per-slice sparse XOR delta apply: guard open + exact epoch + exact slot + contiguous ver. *)
ApplySliceDeltaSafe(w, pkt) ==
    /\ pkt \in net_inflight
    /\ pkt.w = w
    /\ guard_state[w][pkt.s] = "open"
    /\ pkt.epoch = slice_epoch[w][pkt.s]
    /\ pkt.slot = slot_map[w][pkt.s]
    /\ pkt.from = slice_ver[w][pkt.s]
    /\ worker_w' = [worker_w EXCEPT ![w][pkt.slot] = BitXor(@, pkt.xor_val)]
    /\ slice_ver' = [slice_ver EXCEPT ![w][pkt.s] = pkt.to]
    /\ net_inflight' = net_inflight \ {pkt}
    /\ UNCHANGED <<train_ver, history, ring, worker_ver, worker_layout, corrupted,
                   slot_map, slice_epoch, guard_state>>

(* Fail-closed discard of fenced, stale-epoch, stale-version, or slot-mismatched delayed packets. *)
DropRejectedSlicePkt(pkt) ==
    /\ pkt \in net_inflight
    /\ ( \/ guard_state[pkt.w][pkt.s] = "fenced"
         \/ pkt.epoch < slice_epoch[pkt.w][pkt.s]
         \/ pkt.slot /= slot_map[pkt.w][pkt.s]
         \/ pkt.from /= slice_ver[pkt.w][pkt.s] )
    /\ net_inflight' = net_inflight \ {pkt}
    /\ UNCHANGED <<legacy_vars, slot_map, slice_epoch, guard_state, slice_ver>>

AnchorSliceSync(w, s) ==
    /\ guard_state[w][s] = "open"
    /\ slice_ver[w][s] < train_ver
    /\ worker_w' = [worker_w EXCEPT ![w][slot_map[w][s]] = history[train_ver][s]]
    /\ slice_ver' = [slice_ver EXCEPT ![w][s] = train_ver]
    /\ UNCHANGED <<train_ver, history, ring, worker_ver, worker_layout, corrupted,
                   slot_map, slice_epoch, guard_state, net_inflight>>

WorkerRestart(w) ==
    /\ (\E s \in Slices : guard_state[w][s] = "fenced" \/ slice_ver[w][s] < train_ver
        \/ \E pkt \in net_inflight : pkt.w = w)
    /\ worker_w' = [worker_w EXCEPT ![w] =
         [sl \in Slots |->
            IF \E s \in Slices : slot_map[w][s] = sl
            THEN history[train_ver][CHOOSE s \in Slices : slot_map[w][s] = sl]
            ELSE @[sl]]]
    /\ slice_ver' = [slice_ver EXCEPT ![w] = [s \in Slices |-> train_ver]]
    /\ guard_state' = [guard_state EXCEPT ![w] = [s \in Slices |-> "open"]]
    /\ net_inflight' = {pkt \in net_inflight : pkt.w /= w}
    /\ UNCHANGED <<train_ver, history, ring, worker_ver, worker_layout, corrupted,
                   slot_map, slice_epoch>>

(* Negative control #4 (unshadowed): delta writes into a fenced slice mid-rebalance. *)
ApplySliceDeltaBugNoFence(w, pkt) ==
    /\ pkt \in net_inflight
    /\ pkt.w = w
    /\ guard_state[w][pkt.s] = "fenced"
    /\ worker_w' = [worker_w EXCEPT ![w][pkt.slot] = BitXor(@, pkt.xor_val)]
    /\ corrupted' = [corrupted EXCEPT ![w] = TRUE]
    /\ net_inflight' = net_inflight \ {pkt}
    /\ UNCHANGED <<train_ver, history, ring, worker_ver, worker_layout,
                   slot_map, slice_epoch, guard_state, slice_ver>>

(* Negative control #5 (unshadowed): stale epoch packet bypasses epoch fence on open slice. *)
ApplySliceDeltaBugStaleEpoch(w, pkt) ==
    /\ pkt \in net_inflight
    /\ pkt.w = w
    /\ guard_state[w][pkt.s] = "open"
    /\ pkt.epoch < slice_epoch[w][pkt.s]
    /\ worker_w' = [worker_w EXCEPT ![w][slot_map[w][pkt.s]] = BitXor(@, pkt.xor_val)]
    /\ net_inflight' = net_inflight \ {pkt}
    /\ UNCHANGED <<train_ver, history, ring, worker_ver, worker_layout, corrupted,
                   slot_map, slice_epoch, guard_state, slice_ver>>

DoneStutterEplb ==
    /\ train_ver = MaxVer
    /\ net_inflight = {}
    /\ \A w \in Workers : \A s \in Slices :
         guard_state[w][s] = "open" /\ slice_ver[w][s] = MaxVer
    /\ UNCHANGED vars

NextEplbSafe ==
    \/ \E S \in (SUBSET Slices) \ {{}} : EplbTrainerStep(S)
    \/ \E w \in Workers : \E s \in Slices : \E sl \in Slots : EPLBRebalanceStart(w, s, sl)
    \/ \E w \in Workers : \E s \in Slices : EPLBRebalanceFinish(w, s)
    \/ \E w \in Workers : \E pkt \in net_inflight : ApplySliceDeltaSafe(w, pkt)
    \/ \E pkt \in net_inflight : DropRejectedSlicePkt(pkt)
    \/ \E w \in Workers : \E s \in Slices : AnchorSliceSync(w, s)
    \/ \E w \in Workers : WorkerRestart(w)
    \/ DoneStutterEplb

NextBugEplbNoFence ==
    NextEplbSafe \/ (\E w \in Workers : \E pkt \in net_inflight : ApplySliceDeltaBugNoFence(w, pkt))

NextBugEplbStaleEpoch ==
    NextEplbSafe \/ (\E w \in Workers : \E pkt \in net_inflight : ApplySliceDeltaBugStaleEpoch(w, pkt))

SpecEplbSafe == InitEplb /\ [][NextEplbSafe]_vars
SpecBugEplbNoFence == InitEplb /\ [][NextBugEplbNoFence]_vars
SpecBugEplbStaleEpoch == InitEplb /\ [][NextBugEplbStaleEpoch]_vars

LinearizableSliceInvariant ==
    \A w \in Workers :
        /\ ~corrupted[w]
        /\ \A s1, s2 \in Slices : s1 /= s2 => slot_map[w][s1] /= slot_map[w][s2]
        /\ \A s \in Slices :
            guard_state[w][s] = "open" =>
                /\ slice_ver[w][s] <= train_ver
                /\ worker_w[w][slot_map[w][s]] = history[slice_ver[w][s]][s]

=============================================================================
