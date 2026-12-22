------------------------------- MODULE AsyncDCP -------------------------------
(* Copyright 2026 ZipSR-AdamW Authors (Apache-2.0).

   Lightweight concurrency safety model of AsyncZipSRCheckpointAdapter
   (src/zipsr_adamw/distributed/async_dcp.py):
     - Double-buffered pinned slab slots: "free" -> "d2h_inflight" -> "staged_writing" -> "free".
     - One-shot GPU pre-step event fence (_install_one_shot_step_fence) blocks
       opt.step() mutations while any fenced slot still has an in-flight D2H copy.
     - HostPolyakEMA deep copy into slab isolates committed checkpoints from async
       background EMA updates.
     - CloseAdapter prevents new async_save() calls after close().

   Paired negative control:
     - AsyncDCP_safe.cfg (SpecSafe): MUST pass with zero invariant violations & zero deadlock.
     - AsyncDCP_bug_nofence.cfg (SpecNoFence): MUST violate NoTornSnapshot, reproducing
       the un-fenced DefaultStager tearing race when opt.step() mutates live GPU tensors
       while non_blocking D2H is still in flight.
*)
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS MaxStep, Slots

VARIABLES
    gpu_ver,
    ema_ver,
    slot_state,
    slot_start_ver,
    slot_ema_ver,
    slot_torn,
    fence_slots,
    committed,
    closed

vars == <<gpu_ver, ema_ver, slot_state, slot_start_ver, slot_ema_ver,
          slot_torn, fence_slots, committed, closed>>

SlotStates == {"free", "d2h_inflight", "staged_writing"}
CommitRecs == [gpu : 0..MaxStep, ema : 0..MaxStep, torn : BOOLEAN]

TypeOK ==
    /\ gpu_ver \in 0..MaxStep
    /\ ema_ver \in 0..MaxStep
    /\ slot_state \in [Slots -> SlotStates]
    /\ slot_start_ver \in [Slots -> 0..MaxStep]
    /\ slot_ema_ver \in [Slots -> 0..MaxStep]
    /\ slot_torn \in [Slots -> BOOLEAN]
    /\ fence_slots \subseteq Slots
    /\ committed \subseteq CommitRecs
    /\ closed \in BOOLEAN

Init ==
    /\ gpu_ver = 0
    /\ ema_ver = 0
    /\ slot_state = [s \in Slots |-> "free"]
    /\ slot_start_ver = [s \in Slots |-> 0]
    /\ slot_ema_ver = [s \in Slots |-> 0]
    /\ slot_torn = [s \in Slots |-> FALSE]
    /\ fence_slots = {}
    /\ committed = {}
    /\ closed = FALSE

(* One-shot GPU pre-step fence waits for all fenced in-flight D2H events. *)
OptStepSafe ==
    /\ gpu_ver < MaxStep
    /\ \A s \in fence_slots : slot_state[s] /= "d2h_inflight"
    /\ gpu_ver' = gpu_ver + 1
    /\ slot_torn' = [s \in Slots |-> slot_torn[s] \/ (slot_state[s] = "d2h_inflight")]
    /\ fence_slots' = {}
    /\ UNCHANGED <<ema_ver, slot_state, slot_start_ver, slot_ema_ver, committed, closed>>

(* Negative-control mutant: omits the one-shot pre-step event fence. *)
OptStepNoFence ==
    /\ gpu_ver < MaxStep
    /\ gpu_ver' = gpu_ver + 1
    /\ slot_torn' = [s \in Slots |-> slot_torn[s] \/ (slot_state[s] = "d2h_inflight")]
    /\ UNCHANGED <<ema_ver, slot_state, slot_start_ver, slot_ema_ver,
                   fence_slots, committed, closed>>

(* Background HostPolyakEMA advances independently up to gpu_ver;
   deep-copied slot_ema_ver is unaffected. *)
EmaBackgroundTick ==
    /\ ema_ver < gpu_ver
    /\ ema_ver' = ema_ver + 1
    /\ UNCHANGED <<gpu_ver, slot_state, slot_start_ver, slot_ema_ver,
                   slot_torn, fence_slots, committed, closed>>

(* snapshot_to_slot() claims a free slab slot, launches non_blocking D2H,
   deep-copies EMA, and registers a one-shot pre-step event fence. *)
StartAsyncSave(s) ==
    /\ ~closed
    /\ slot_state[s] = "free"
    /\ slot_state' = [slot_state EXCEPT ![s] = "d2h_inflight"]
    /\ slot_start_ver' = [slot_start_ver EXCEPT ![s] = gpu_ver]
    /\ slot_ema_ver' = [slot_ema_ver EXCEPT ![s] = ema_ver]
    /\ slot_torn' = [slot_torn EXCEPT ![s] = FALSE]
    /\ fence_slots' = fence_slots \cup {s}
    /\ UNCHANGED <<gpu_ver, ema_ver, committed, closed>>

(* d2h_stream records ev_stage completion. *)
D2HComplete(s) ==
    /\ slot_state[s] = "d2h_inflight"
    /\ slot_state' = [slot_state EXCEPT ![s] = "staged_writing"]
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_start_ver, slot_ema_ver,
                   slot_torn, fence_slots, committed, closed>>

(* Background writer synchronizes ev_stage, commits snapshot, and frees slab slot. *)
WriterCommit(s) ==
    /\ slot_state[s] = "staged_writing"
    /\ committed' = committed \cup
         {[gpu |-> slot_start_ver[s], ema |-> slot_ema_ver[s], torn |-> slot_torn[s]]}
    /\ slot_state' = [slot_state EXCEPT ![s] = "free"]
    /\ fence_slots' = fence_slots \ {s}
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_start_ver, slot_ema_ver, slot_torn, closed>>

CloseAdapter ==
    /\ ~closed
    /\ closed' = TRUE
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_state, slot_start_ver, slot_ema_ver,
                   slot_torn, fence_slots, committed>>

DoneStutter ==
    /\ closed
    /\ \A s \in Slots : slot_state[s] = "free"
    /\ UNCHANGED vars

NextSafe ==
    \/ OptStepSafe
    \/ EmaBackgroundTick
    \/ \E s \in Slots : StartAsyncSave(s) \/ D2HComplete(s) \/ WriterCommit(s)
    \/ CloseAdapter
    \/ DoneStutter

NextNoFence ==
    \/ OptStepNoFence
    \/ EmaBackgroundTick
    \/ \E s \in Slots : StartAsyncSave(s) \/ D2HComplete(s) \/ WriterCommit(s)
    \/ CloseAdapter
    \/ DoneStutter

SpecSafe == Init /\ [][NextSafe]_vars
SpecNoFence == Init /\ [][NextNoFence]_vars

NoTornSnapshot ==
    /\ \A s \in Slots : ~slot_torn[s]
    /\ \A c \in committed : ~c.torn

NoSlotOverwriteInFlight ==
    \A s \in Slots : slot_state[s] = "staged_writing" => slot_start_ver[s] <= gpu_ver

CommittedEmaConsistent ==
    \A c \in committed : c.ema <= c.gpu

=============================================================================
