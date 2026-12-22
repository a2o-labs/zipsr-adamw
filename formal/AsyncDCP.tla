------------------------------- MODULE AsyncDCP -------------------------------
(* Copyright 2026 ZipSR-AdamW Authors (Apache-2.0).

   Hardened concurrency safety model of AsyncZipSRCheckpointAdapter
   (src/zipsr_adamw/distributed/async_dcp.py):
     - Multi-device D2H completion per slot (slot_d2h_done \subseteq Devices);
       WriterCommit requires ALL devices' events to have signaled.
     - Double-buffered pinned slab slots: "free" -> "d2h_inflight" -> "staged_writing" -> "free".
     - One-shot GPU pre-step event fence blocks opt.step() while any fenced slot
       still has an in-flight D2H copy on any device.
     - Real slot-overwrite tracking (slot_overwritten[s]) prevents vacuous invariants.

   Paired negative controls (all 3 MUST violate their exact named invariant):
     - AsyncDCP_safe.cfg          (SpecSafe)         : MUST PASS (0 violations, 0 deadlock).
     - AsyncDCP_bug_nofence.cfg   (SpecNoFence)      : MUST VIOLATE NoTornSnapshot.
     - AsyncDCP_bug_overwrite.cfg (SpecOverwriteBug) : MUST VIOLATE NoSlotOverwriteInFlight.
*)
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS MaxStep, Slots, Devices

VARIABLES
    gpu_ver,
    ema_ver,
    slot_state,
    slot_d2h_done,
    slot_start_ver,
    slot_ema_ver,
    slot_torn,
    slot_overwritten,
    fence_slots,
    committed,
    closed

vars == <<gpu_ver, ema_ver, slot_state, slot_d2h_done, slot_start_ver,
          slot_ema_ver, slot_torn, slot_overwritten, fence_slots, committed, closed>>

SlotStates == {"free", "d2h_inflight", "staged_writing"}
CommitRecs == [gpu : 0..MaxStep, ema : 0..MaxStep, torn : BOOLEAN, overwritten : BOOLEAN]

TypeOK ==
    /\ gpu_ver \in 0..MaxStep
    /\ ema_ver \in 0..MaxStep
    /\ slot_state \in [Slots -> SlotStates]
    /\ slot_d2h_done \in [Slots -> SUBSET Devices]
    /\ slot_start_ver \in [Slots -> 0..MaxStep]
    /\ slot_ema_ver \in [Slots -> 0..MaxStep]
    /\ slot_torn \in [Slots -> BOOLEAN]
    /\ slot_overwritten \in [Slots -> BOOLEAN]
    /\ fence_slots \subseteq Slots
    /\ committed \subseteq CommitRecs
    /\ closed \in BOOLEAN

Init ==
    /\ gpu_ver = 0
    /\ ema_ver = 0
    /\ slot_state = [s \in Slots |-> "free"]
    /\ slot_d2h_done = [s \in Slots |-> {}]
    /\ slot_start_ver = [s \in Slots |-> 0]
    /\ slot_ema_ver = [s \in Slots |-> 0]
    /\ slot_torn = [s \in Slots |-> FALSE]
    /\ slot_overwritten = [s \in Slots |-> FALSE]
    /\ fence_slots = {}
    /\ committed = {}
    /\ closed = FALSE

OptStepSafe ==
    /\ gpu_ver < MaxStep
    /\ \A s \in fence_slots : slot_state[s] /= "d2h_inflight"
    /\ gpu_ver' = gpu_ver + 1
    /\ slot_torn' = [s \in Slots |-> slot_torn[s] \/ (slot_state[s] = "d2h_inflight")]
    /\ fence_slots' = {}
    /\ UNCHANGED <<ema_ver, slot_state, slot_d2h_done, slot_start_ver,
                   slot_ema_ver, slot_overwritten, committed, closed>>

OptStepNoFence ==
    /\ gpu_ver < MaxStep
    /\ gpu_ver' = gpu_ver + 1
    /\ slot_torn' = [s \in Slots |-> slot_torn[s] \/ (slot_state[s] = "d2h_inflight")]
    /\ UNCHANGED <<ema_ver, slot_state, slot_d2h_done, slot_start_ver,
                   slot_ema_ver, slot_overwritten, fence_slots, committed, closed>>

EmaBackgroundTick ==
    /\ ema_ver < gpu_ver
    /\ ema_ver' = ema_ver + 1
    /\ UNCHANGED <<gpu_ver, slot_state, slot_d2h_done, slot_start_ver, slot_ema_ver,
                   slot_torn, slot_overwritten, fence_slots, committed, closed>>

StartAsyncSave(s) ==
    /\ ~closed
    /\ slot_state[s] = "free"
    /\ slot_state' = [slot_state EXCEPT ![s] = "d2h_inflight"]
    /\ slot_d2h_done' = [slot_d2h_done EXCEPT ![s] = {}]
    /\ slot_start_ver' = [slot_start_ver EXCEPT ![s] = gpu_ver]
    /\ slot_ema_ver' = [slot_ema_ver EXCEPT ![s] = ema_ver]
    /\ slot_torn' = [slot_torn EXCEPT ![s] = FALSE]
    /\ fence_slots' = fence_slots \cup {s}
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_overwritten, committed, closed>>

(* Negative-control mutant modeling RT2-P0-1: stale AsyncSaveHandle.result() nulls
   slot.future, letting a new async_save() reuse/overwrite an active staged_writing slot. *)
StartAsyncSaveOverwriteBug(s) ==
    /\ ~closed
    /\ slot_state[s] = "staged_writing"
    /\ slot_overwritten' = [slot_overwritten EXCEPT ![s] = TRUE]
    /\ slot_state' = [slot_state EXCEPT ![s] = "d2h_inflight"]
    /\ slot_d2h_done' = [slot_d2h_done EXCEPT ![s] = {}]
    /\ slot_start_ver' = [slot_start_ver EXCEPT ![s] = gpu_ver]
    /\ slot_ema_ver' = [slot_ema_ver EXCEPT ![s] = ema_ver]
    /\ fence_slots' = fence_slots \cup {s}
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_torn, committed, closed>>

D2HDeviceComplete(s, dev) ==
    /\ slot_state[s] = "d2h_inflight"
    /\ dev \notin slot_d2h_done[s]
    /\ LET done_next == slot_d2h_done[s] \cup {dev}
       IN /\ slot_d2h_done' = [slot_d2h_done EXCEPT ![s] = done_next]
          /\ slot_state' = [slot_state EXCEPT
               ![s] = IF done_next = Devices THEN "staged_writing" ELSE "d2h_inflight"]
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_start_ver, slot_ema_ver,
                   slot_torn, slot_overwritten, fence_slots, committed, closed>>

WriterCommit(s) ==
    /\ slot_state[s] = "staged_writing"
    /\ slot_d2h_done[s] = Devices
    /\ committed' = committed \cup
         {[gpu |-> slot_start_ver[s], ema |-> slot_ema_ver[s],
           torn |-> slot_torn[s], overwritten |-> slot_overwritten[s]]}
    /\ slot_state' = [slot_state EXCEPT ![s] = "free"]
    /\ slot_d2h_done' = [slot_d2h_done EXCEPT ![s] = {}]
    /\ fence_slots' = fence_slots \ {s}
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_start_ver, slot_ema_ver,
                   slot_torn, slot_overwritten, closed>>

CloseAdapter ==
    /\ ~closed
    /\ closed' = TRUE
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_state, slot_d2h_done, slot_start_ver,
                   slot_ema_ver, slot_torn, slot_overwritten, fence_slots, committed>>

DoneStutter ==
    /\ closed
    /\ \A s \in Slots : slot_state[s] = "free"
    /\ UNCHANGED vars

NextSafe ==
    \/ OptStepSafe
    \/ EmaBackgroundTick
    \/ \E s \in Slots :
         \/ StartAsyncSave(s)
         \/ \E dev \in Devices : D2HDeviceComplete(s, dev)
         \/ WriterCommit(s)
    \/ CloseAdapter
    \/ DoneStutter

NextNoFence ==
    \/ OptStepNoFence
    \/ EmaBackgroundTick
    \/ \E s \in Slots :
         \/ StartAsyncSave(s)
         \/ \E dev \in Devices : D2HDeviceComplete(s, dev)
         \/ WriterCommit(s)
    \/ CloseAdapter
    \/ DoneStutter

NextOverwriteBug ==
    \/ NextSafe
    \/ \E s \in Slots : StartAsyncSaveOverwriteBug(s)

SpecSafe == Init /\ [][NextSafe]_vars
SpecNoFence == Init /\ [][NextNoFence]_vars
SpecOverwriteBug == Init /\ [][NextOverwriteBug]_vars

NoTornSnapshot ==
    /\ \A s \in Slots : ~slot_torn[s]
    /\ \A c \in committed : ~c.torn

NoSlotOverwriteInFlight ==
    /\ \A s \in Slots : ~slot_overwritten[s]
    /\ \A c \in committed : ~c.overwritten

CommittedEmaConsistent ==
    \A c \in committed : c.ema <= c.gpu

=============================================================================
