------------------------------- MODULE AsyncDCP -------------------------------
(* Copyright 2026 ZipSR-AdamW Authors (Apache-2.0).

   Hardened concurrency & crash-consistency model of AsyncZipSRCheckpointAdapter
   (src/zipsr_adamw/distributed/async_dcp.py) + ZipSRIOUringFDPStorageWriter
   (src/zipsr_adamw/distributed/dcp_fdp_writer.py):
     - Multi-device D2H completion per slot (slot_d2h_done \subseteq Devices).
     - Refined io_uring FDP write pipeline:
         "free" -> "d2h_inflight" -> "sq_submitted" -> "cq_reaped" -> "data_fsynced" -> "free".
     - One-shot GPU pre-step event fence blocks opt.step() while any fenced slot
       still has an in-flight D2H copy on any device.
     - Nondeterministic Crash/Recover models loss of un-fsynced .zslab extents vs
       atomic .metadata rename + parent-dir fsync commit.

   Paired negative controls (all 4 MUST violate their exact named invariant):
     - AsyncDCP_safe.cfg                     (SpecSafe)                 : MUST PASS (0 violations, 0 deadlock).
     - AsyncDCP_bug_nofence.cfg              (SpecNoFence)              : MUST VIOLATE NoTornSnapshot.
     - AsyncDCP_bug_overwrite.cfg            (SpecOverwriteBug)         : MUST VIOLATE NoSlotOverwriteInFlight.
     - AsyncDCP_bug_reuse_before_cqe.cfg     (SpecReuseBeforeCQEBug)    : MUST VIOLATE NoSlotReuseBeforeCQE.
     - AsyncDCP_bug_rename_before_fsync.cfg  (SpecRenameBeforeFsyncBug) : MUST VIOLATE NoTornRecoveryOnCrash.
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
    slot_cqe_reaped,
    slot_data_fsynced,
    slot_reused_before_cqe,
    meta_points_undurable,
    crashed,
    fence_slots,
    committed,
    closed

vars == <<gpu_ver, ema_ver, slot_state, slot_d2h_done, slot_start_ver,
          slot_ema_ver, slot_torn, slot_overwritten, slot_cqe_reaped,
          slot_data_fsynced, slot_reused_before_cqe, meta_points_undurable,
          crashed, fence_slots, committed, closed>>

SlotStates == {"free", "d2h_inflight", "sq_submitted", "cq_reaped", "data_fsynced"}
ActiveWriteStates == {"sq_submitted", "cq_reaped", "data_fsynced"}
CommitRecs == [gpu : 0..MaxStep, ema : 0..MaxStep, torn : BOOLEAN,
               overwritten : BOOLEAN, durable : BOOLEAN]

TypeOK ==
    /\ gpu_ver \in 0..MaxStep
    /\ ema_ver \in 0..MaxStep
    /\ slot_state \in [Slots -> SlotStates]
    /\ slot_d2h_done \in [Slots -> SUBSET Devices]
    /\ slot_start_ver \in [Slots -> 0..MaxStep]
    /\ slot_ema_ver \in [Slots -> 0..MaxStep]
    /\ slot_torn \in [Slots -> BOOLEAN]
    /\ slot_overwritten \in [Slots -> BOOLEAN]
    /\ slot_cqe_reaped \in [Slots -> BOOLEAN]
    /\ slot_data_fsynced \in [Slots -> BOOLEAN]
    /\ slot_reused_before_cqe \in [Slots -> BOOLEAN]
    /\ meta_points_undurable \in BOOLEAN
    /\ crashed \in BOOLEAN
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
    /\ slot_cqe_reaped = [s \in Slots |-> FALSE]
    /\ slot_data_fsynced = [s \in Slots |-> FALSE]
    /\ slot_reused_before_cqe = [s \in Slots |-> FALSE]
    /\ meta_points_undurable = FALSE
    /\ crashed = FALSE
    /\ fence_slots = {}
    /\ committed = {}
    /\ closed = FALSE

OptStepSafe ==
    /\ ~crashed
    /\ gpu_ver < MaxStep
    /\ \A s \in fence_slots : slot_state[s] /= "d2h_inflight"
    /\ gpu_ver' = gpu_ver + 1
    /\ slot_torn' = [s \in Slots |-> slot_torn[s] \/ (slot_state[s] = "d2h_inflight")]
    /\ fence_slots' = {}
    /\ UNCHANGED <<ema_ver, slot_state, slot_d2h_done, slot_start_ver, slot_ema_ver,
                   slot_overwritten, slot_cqe_reaped, slot_data_fsynced,
                   slot_reused_before_cqe, meta_points_undurable, crashed, committed, closed>>

OptStepNoFence ==
    /\ ~crashed
    /\ gpu_ver < MaxStep
    /\ gpu_ver' = gpu_ver + 1
    /\ slot_torn' = [s \in Slots |-> slot_torn[s] \/ (slot_state[s] = "d2h_inflight")]
    /\ UNCHANGED <<ema_ver, slot_state, slot_d2h_done, slot_start_ver, slot_ema_ver,
                   slot_overwritten, slot_cqe_reaped, slot_data_fsynced,
                   slot_reused_before_cqe, meta_points_undurable, crashed, fence_slots, committed, closed>>

EmaBackgroundTick ==
    /\ ~crashed
    /\ ema_ver < gpu_ver
    /\ ema_ver' = ema_ver + 1
    /\ UNCHANGED <<gpu_ver, slot_state, slot_d2h_done, slot_start_ver, slot_ema_ver,
                   slot_torn, slot_overwritten, slot_cqe_reaped, slot_data_fsynced,
                   slot_reused_before_cqe, meta_points_undurable, crashed, fence_slots, committed, closed>>

StartAsyncSave(s) ==
    /\ ~crashed
    /\ ~closed
    /\ slot_state[s] = "free"
    /\ slot_state' = [slot_state EXCEPT ![s] = "d2h_inflight"]
    /\ slot_d2h_done' = [slot_d2h_done EXCEPT ![s] = {}]
    /\ slot_start_ver' = [slot_start_ver EXCEPT ![s] = gpu_ver]
    /\ slot_ema_ver' = [slot_ema_ver EXCEPT ![s] = ema_ver]
    /\ slot_torn' = [slot_torn EXCEPT ![s] = FALSE]
    /\ slot_cqe_reaped' = [slot_cqe_reaped EXCEPT ![s] = FALSE]
    /\ slot_data_fsynced' = [slot_data_fsynced EXCEPT ![s] = FALSE]
    /\ fence_slots' = fence_slots \cup {s}
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_overwritten, slot_reused_before_cqe,
                   meta_points_undurable, crashed, committed, closed>>

(* Negative-control mutant modeling RT2-P0-1: stale AsyncSaveHandle.result() nulls
   slot.future, letting a new async_save() reuse/overwrite an active write slot. *)
StartAsyncSaveOverwriteBug(s) ==
    /\ ~crashed
    /\ ~closed
    /\ slot_state[s] \in ActiveWriteStates
    /\ slot_overwritten' = [slot_overwritten EXCEPT ![s] = TRUE]
    /\ slot_state' = [slot_state EXCEPT ![s] = "d2h_inflight"]
    /\ slot_d2h_done' = [slot_d2h_done EXCEPT ![s] = {}]
    /\ slot_start_ver' = [slot_start_ver EXCEPT ![s] = gpu_ver]
    /\ slot_ema_ver' = [slot_ema_ver EXCEPT ![s] = ema_ver]
    /\ slot_cqe_reaped' = [slot_cqe_reaped EXCEPT ![s] = FALSE]
    /\ slot_data_fsynced' = [slot_data_fsynced EXCEPT ![s] = FALSE]
    /\ fence_slots' = fence_slots \cup {s}
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_torn, slot_reused_before_cqe,
                   meta_points_undurable, crashed, committed, closed>>

D2HDeviceComplete(s, dev) ==
    /\ ~crashed
    /\ slot_state[s] = "d2h_inflight"
    /\ dev \notin slot_d2h_done[s]
    /\ LET done_next == slot_d2h_done[s] \cup {dev}
       IN /\ slot_d2h_done' = [slot_d2h_done EXCEPT ![s] = done_next]
          /\ slot_state' = [slot_state EXCEPT
               ![s] = IF done_next = Devices THEN "sq_submitted" ELSE "d2h_inflight"]
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_start_ver, slot_ema_ver, slot_torn,
                   slot_overwritten, slot_cqe_reaped, slot_data_fsynced,
                   slot_reused_before_cqe, meta_points_undurable, crashed, fence_slots, committed, closed>>

CQEComplete(s) ==
    /\ ~crashed
    /\ slot_state[s] = "sq_submitted"
    /\ slot_state' = [slot_state EXCEPT ![s] = "cq_reaped"]
    /\ slot_cqe_reaped' = [slot_cqe_reaped EXCEPT ![s] = TRUE]
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_d2h_done, slot_start_ver, slot_ema_ver,
                   slot_torn, slot_overwritten, slot_data_fsynced,
                   slot_reused_before_cqe, meta_points_undurable, crashed, fence_slots, committed, closed>>

DataFsync(s) ==
    /\ ~crashed
    /\ slot_state[s] = "cq_reaped"
    /\ slot_cqe_reaped[s]
    /\ slot_state' = [slot_state EXCEPT ![s] = "data_fsynced"]
    /\ slot_data_fsynced' = [slot_data_fsynced EXCEPT ![s] = TRUE]
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_d2h_done, slot_start_ver, slot_ema_ver,
                   slot_torn, slot_overwritten, slot_cqe_reaped,
                   slot_reused_before_cqe, meta_points_undurable, crashed, fence_slots, committed, closed>>

WriterCommit(s) ==
    /\ ~crashed
    /\ slot_state[s] = "data_fsynced"
    /\ slot_d2h_done[s] = Devices
    /\ slot_cqe_reaped[s]
    /\ slot_data_fsynced[s]
    /\ committed' = committed \cup
         {[gpu |-> slot_start_ver[s], ema |-> slot_ema_ver[s],
           torn |-> slot_torn[s], overwritten |-> slot_overwritten[s],
           durable |-> TRUE]}
    /\ slot_state' = [slot_state EXCEPT ![s] = "free"]
    /\ slot_d2h_done' = [slot_d2h_done EXCEPT ![s] = {}]
    /\ slot_cqe_reaped' = [slot_cqe_reaped EXCEPT ![s] = FALSE]
    /\ slot_data_fsynced' = [slot_data_fsynced EXCEPT ![s] = FALSE]
    /\ fence_slots' = fence_slots \ {s}
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_start_ver, slot_ema_ver, slot_torn,
                   slot_overwritten, slot_reused_before_cqe, meta_points_undurable, crashed, closed>>

(* Negative-control mutant: releases/reuses slot while io_uring SQE is still inflight. *)
WriterCommitBeforeCQEBug(s) ==
    /\ ~crashed
    /\ slot_state[s] = "sq_submitted"
    /\ ~slot_cqe_reaped[s]
    /\ slot_reused_before_cqe' = [slot_reused_before_cqe EXCEPT ![s] = TRUE]
    /\ slot_state' = [slot_state EXCEPT ![s] = "free"]
    /\ slot_d2h_done' = [slot_d2h_done EXCEPT ![s] = {}]
    /\ slot_data_fsynced' = [slot_data_fsynced EXCEPT ![s] = FALSE]
    /\ fence_slots' = fence_slots \ {s}
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_start_ver, slot_ema_ver, slot_torn,
                   slot_overwritten, slot_cqe_reaped, meta_points_undurable, crashed, committed, closed>>

(* Negative-control mutant: renames .metadata before .zslab data fsync completes. *)
WriterCommitBeforeFsyncBug(s) ==
    /\ ~crashed
    /\ slot_state[s] = "cq_reaped"
    /\ ~slot_data_fsynced[s]
    /\ meta_points_undurable' = TRUE
    /\ committed' = committed \cup
         {[gpu |-> slot_start_ver[s], ema |-> slot_ema_ver[s],
           torn |-> slot_torn[s], overwritten |-> slot_overwritten[s],
           durable |-> FALSE]}
    /\ slot_state' = [slot_state EXCEPT ![s] = "free"]
    /\ slot_d2h_done' = [slot_d2h_done EXCEPT ![s] = {}]
    /\ slot_cqe_reaped' = [slot_cqe_reaped EXCEPT ![s] = FALSE]
    /\ fence_slots' = fence_slots \ {s}
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_start_ver, slot_ema_ver, slot_torn,
                   slot_overwritten, slot_data_fsynced, slot_reused_before_cqe, crashed, closed>>

Crash ==
    /\ ~crashed
    /\ crashed' = TRUE
    /\ slot_state' = [s \in Slots |-> "free"]
    /\ slot_d2h_done' = [s \in Slots |-> {}]
    /\ slot_cqe_reaped' = [s \in Slots |-> FALSE]
    /\ slot_data_fsynced' = [s \in Slots |-> FALSE]
    /\ fence_slots' = {}
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_start_ver, slot_ema_ver, slot_torn,
                   slot_overwritten, slot_reused_before_cqe, meta_points_undurable, committed, closed>>

Recover ==
    /\ crashed
    /\ crashed' = FALSE
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_state, slot_d2h_done, slot_start_ver,
                   slot_ema_ver, slot_torn, slot_overwritten, slot_cqe_reaped,
                   slot_data_fsynced, slot_reused_before_cqe, meta_points_undurable,
                   fence_slots, committed, closed>>

CloseAdapter ==
    /\ ~crashed
    /\ ~closed
    /\ closed' = TRUE
    /\ UNCHANGED <<gpu_ver, ema_ver, slot_state, slot_d2h_done, slot_start_ver,
                   slot_ema_ver, slot_torn, slot_overwritten, slot_cqe_reaped,
                   slot_data_fsynced, slot_reused_before_cqe, meta_points_undurable,
                   crashed, fence_slots, committed>>

DoneStutter ==
    /\ closed
    /\ ~crashed
    /\ \A s \in Slots : slot_state[s] = "free"
    /\ UNCHANGED vars

NextSafe ==
    \/ OptStepSafe
    \/ EmaBackgroundTick
    \/ \E s \in Slots :
         \/ StartAsyncSave(s)
         \/ \E dev \in Devices : D2HDeviceComplete(s, dev)
         \/ CQEComplete(s)
         \/ DataFsync(s)
         \/ WriterCommit(s)
    \/ Crash
    \/ Recover
    \/ CloseAdapter
    \/ DoneStutter

NextNoFence ==
    \/ OptStepNoFence
    \/ EmaBackgroundTick
    \/ \E s \in Slots :
         \/ StartAsyncSave(s)
         \/ \E dev \in Devices : D2HDeviceComplete(s, dev)
         \/ CQEComplete(s)
         \/ DataFsync(s)
         \/ WriterCommit(s)
    \/ Crash
    \/ Recover
    \/ CloseAdapter
    \/ DoneStutter

NextOverwriteBug ==
    \/ NextSafe
    \/ \E s \in Slots : StartAsyncSaveOverwriteBug(s)

NextReuseBeforeCQEBug ==
    \/ NextSafe
    \/ \E s \in Slots : WriterCommitBeforeCQEBug(s)

NextRenameBeforeFsyncBug ==
    \/ NextSafe
    \/ \E s \in Slots : WriterCommitBeforeFsyncBug(s)

SpecSafe == Init /\ [][NextSafe]_vars
SpecNoFence == Init /\ [][NextNoFence]_vars
SpecOverwriteBug == Init /\ [][NextOverwriteBug]_vars
SpecReuseBeforeCQEBug == Init /\ [][NextReuseBeforeCQEBug]_vars
SpecRenameBeforeFsyncBug == Init /\ [][NextRenameBeforeFsyncBug]_vars

NoTornSnapshot ==
    /\ \A s \in Slots : ~slot_torn[s]
    /\ \A c \in committed : ~c.torn

NoSlotOverwriteInFlight ==
    /\ \A s \in Slots : ~slot_overwritten[s]
    /\ \A c \in committed : ~c.overwritten

NoSlotReuseBeforeCQE ==
    \A s \in Slots : ~slot_reused_before_cqe[s]

NoTornRecoveryOnCrash ==
    /\ ~meta_points_undurable
    /\ \A c \in committed : c.durable

CommittedEmaConsistent ==
    \A c \in committed : c.ema <= c.gpu

=============================================================================
