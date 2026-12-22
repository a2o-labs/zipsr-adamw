---- MODULE AsyncDCP_TTrace_1797979733 ----
EXTENDS Sequences, TLCExt, Toolbox, Naturals, TLC, AsyncDCP

_expression ==
    LET AsyncDCP_TEExpression == INSTANCE AsyncDCP_TEExpression
    IN AsyncDCP_TEExpression!expression
----

_trace ==
    LET AsyncDCP_TETrace == INSTANCE AsyncDCP_TETrace
    IN AsyncDCP_TETrace!trace
----

_inv ==
    ~(
        TLCGet("level") = Len(_TETrace)
        /\
        slot_ema_ver = ((0 :> 0 @@ 1 :> 0))
        /\
        committed = ({})
        /\
        ema_ver = (0)
        /\
        closed = (FALSE)
        /\
        fence_slots = ({0})
        /\
        slot_state = ((0 :> "d2h_inflight" @@ 1 :> "free"))
        /\
        slot_torn = ((0 :> TRUE @@ 1 :> FALSE))
        /\
        gpu_ver = (1)
        /\
        slot_start_ver = ((0 :> 0 @@ 1 :> 0))
    )
----

_init ==
    /\ slot_ema_ver = _TETrace[1].slot_ema_ver
    /\ gpu_ver = _TETrace[1].gpu_ver
    /\ ema_ver = _TETrace[1].ema_ver
    /\ closed = _TETrace[1].closed
    /\ fence_slots = _TETrace[1].fence_slots
    /\ committed = _TETrace[1].committed
    /\ slot_state = _TETrace[1].slot_state
    /\ slot_start_ver = _TETrace[1].slot_start_ver
    /\ slot_torn = _TETrace[1].slot_torn
----

_next ==
    /\ \E i,j \in DOMAIN _TETrace:
        /\ \/ /\ j = i + 1
              /\ i = TLCGet("level")
        /\ slot_ema_ver  = _TETrace[i].slot_ema_ver
        /\ slot_ema_ver' = _TETrace[j].slot_ema_ver
        /\ gpu_ver  = _TETrace[i].gpu_ver
        /\ gpu_ver' = _TETrace[j].gpu_ver
        /\ ema_ver  = _TETrace[i].ema_ver
        /\ ema_ver' = _TETrace[j].ema_ver
        /\ closed  = _TETrace[i].closed
        /\ closed' = _TETrace[j].closed
        /\ fence_slots  = _TETrace[i].fence_slots
        /\ fence_slots' = _TETrace[j].fence_slots
        /\ committed  = _TETrace[i].committed
        /\ committed' = _TETrace[j].committed
        /\ slot_state  = _TETrace[i].slot_state
        /\ slot_state' = _TETrace[j].slot_state
        /\ slot_start_ver  = _TETrace[i].slot_start_ver
        /\ slot_start_ver' = _TETrace[j].slot_start_ver
        /\ slot_torn  = _TETrace[i].slot_torn
        /\ slot_torn' = _TETrace[j].slot_torn

\* Uncomment the ASSUME below to write the states of the error trace
\* to the given file in Json format. Note that you can pass any tuple
\* to `JsonSerialize`. For example, a sub-sequence of _TETrace.
    \* ASSUME
    \*     LET J == INSTANCE Json
    \*         IN J!JsonSerialize("AsyncDCP_TTrace_1797979733.json", _TETrace)

=============================================================================

 Note that you can extract this module `AsyncDCP_TEExpression`
  to a dedicated file to reuse `expression` (the module in the 
  dedicated `AsyncDCP_TEExpression.tla` file takes precedence 
  over the module `AsyncDCP_TEExpression` below).

---- MODULE AsyncDCP_TEExpression ----
EXTENDS Sequences, TLCExt, Toolbox, Naturals, TLC, AsyncDCP

expression == 
    [
        \* To hide variables of the `AsyncDCP` spec from the error trace,
        \* remove the variables below.  The trace will be written in the order
        \* of the fields of this record.
        slot_ema_ver |-> slot_ema_ver
        ,gpu_ver |-> gpu_ver
        ,ema_ver |-> ema_ver
        ,closed |-> closed
        ,fence_slots |-> fence_slots
        ,committed |-> committed
        ,slot_state |-> slot_state
        ,slot_start_ver |-> slot_start_ver
        ,slot_torn |-> slot_torn
        
        \* Put additional constant-, state-, and action-level expressions here:
        \* ,_stateNumber |-> _TEPosition
        \* ,_slot_ema_verUnchanged |-> slot_ema_ver = slot_ema_ver'
        
        \* Format the `slot_ema_ver` variable as Json value.
        \* ,_slot_ema_verJson |->
        \*     LET J == INSTANCE Json
        \*     IN J!ToJson(slot_ema_ver)
        
        \* Lastly, you may build expressions over arbitrary sets of states by
        \* leveraging the _TETrace operator.  For example, this is how to
        \* count the number of times a spec variable changed up to the current
        \* state in the trace.
        \* ,_slot_ema_verModCount |->
        \*     LET F[s \in DOMAIN _TETrace] ==
        \*         IF s = 1 THEN 0
        \*         ELSE IF _TETrace[s].slot_ema_ver # _TETrace[s-1].slot_ema_ver
        \*             THEN 1 + F[s-1] ELSE F[s-1]
        \*     IN F[_TEPosition - 1]
    ]

=============================================================================



Parsing and semantic processing can take forever if the trace below is long.
 In this case, it is advised to uncomment the module below to deserialize the
 trace from a generated binary file.

\*
\*---- MODULE AsyncDCP_TETrace ----
\*EXTENDS IOUtils, TLC, AsyncDCP
\*
\*trace == IODeserialize("AsyncDCP_TTrace_1797979733.bin", TRUE)
\*
\*=============================================================================
\*

---- MODULE AsyncDCP_TETrace ----
EXTENDS TLC, AsyncDCP

trace == 
    <<
    ([slot_ema_ver |-> (0 :> 0 @@ 1 :> 0),committed |-> {},ema_ver |-> 0,closed |-> FALSE,fence_slots |-> {},slot_state |-> (0 :> "free" @@ 1 :> "free"),slot_torn |-> (0 :> FALSE @@ 1 :> FALSE),gpu_ver |-> 0,slot_start_ver |-> (0 :> 0 @@ 1 :> 0)]),
    ([slot_ema_ver |-> (0 :> 0 @@ 1 :> 0),committed |-> {},ema_ver |-> 0,closed |-> FALSE,fence_slots |-> {0},slot_state |-> (0 :> "d2h_inflight" @@ 1 :> "free"),slot_torn |-> (0 :> FALSE @@ 1 :> FALSE),gpu_ver |-> 0,slot_start_ver |-> (0 :> 0 @@ 1 :> 0)]),
    ([slot_ema_ver |-> (0 :> 0 @@ 1 :> 0),committed |-> {},ema_ver |-> 0,closed |-> FALSE,fence_slots |-> {0},slot_state |-> (0 :> "d2h_inflight" @@ 1 :> "free"),slot_torn |-> (0 :> TRUE @@ 1 :> FALSE),gpu_ver |-> 1,slot_start_ver |-> (0 :> 0 @@ 1 :> 0)])
    >>
----


=============================================================================

---- CONFIG AsyncDCP_TTrace_1797979733 ----
CONSTANTS
    MaxStep = 3
    Slots = { 0 , 1 }

INVARIANT
    _inv

CHECK_DEADLOCK
    \* CHECK_DEADLOCK off because of PROPERTY or INVARIANT above.
    FALSE

INIT
    _init

NEXT
    _next

CONSTANT
    _TETrace <- _trace

ALIAS
    _expression
=============================================================================
\* Generated on Wed Dec 23 07:48:53 JST 2026