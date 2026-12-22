---- MODULE AsyncDeltaSync_TTrace_1797979733 ----
EXTENDS Sequences, TLCExt, AsyncDeltaSync, Toolbox, Naturals, TLC

_expression ==
    LET AsyncDeltaSync_TEExpression == INSTANCE AsyncDeltaSync_TEExpression
    IN AsyncDeltaSync_TEExpression!expression
----

_trace ==
    LET AsyncDeltaSync_TETrace == INSTANCE AsyncDeltaSync_TETrace
    IN AsyncDeltaSync_TETrace!trace
----

_inv ==
    ~(
        TLCGet("level") = Len(_TETrace)
        /\
        train_ver = (1)
        /\
        corrupted = (<<FALSE, TRUE>>)
        /\
        worker_layout = (<<"checkpoint_layout", "repacked_moe">>)
        /\
        ring = ({[from |-> 0, to |-> 1, dirty |-> {1}]})
        /\
        history = ((0 :> <<0, 0>> @@ 1 :> <<1, 0>> @@ 2 :> <<0, 0>> @@ 3 :> <<0, 0>>))
        /\
        worker_w = (<<<<0, 0>>, <<1, 0>>>>)
        /\
        worker_ver = (<<0, 1>>)
    )
----

_init ==
    /\ corrupted = _TETrace[1].corrupted
    /\ train_ver = _TETrace[1].train_ver
    /\ worker_layout = _TETrace[1].worker_layout
    /\ history = _TETrace[1].history
    /\ worker_w = _TETrace[1].worker_w
    /\ ring = _TETrace[1].ring
    /\ worker_ver = _TETrace[1].worker_ver
----

_next ==
    /\ \E i,j \in DOMAIN _TETrace:
        /\ \/ /\ j = i + 1
              /\ i = TLCGet("level")
        /\ corrupted  = _TETrace[i].corrupted
        /\ corrupted' = _TETrace[j].corrupted
        /\ train_ver  = _TETrace[i].train_ver
        /\ train_ver' = _TETrace[j].train_ver
        /\ worker_layout  = _TETrace[i].worker_layout
        /\ worker_layout' = _TETrace[j].worker_layout
        /\ history  = _TETrace[i].history
        /\ history' = _TETrace[j].history
        /\ worker_w  = _TETrace[i].worker_w
        /\ worker_w' = _TETrace[j].worker_w
        /\ ring  = _TETrace[i].ring
        /\ ring' = _TETrace[j].ring
        /\ worker_ver  = _TETrace[i].worker_ver
        /\ worker_ver' = _TETrace[j].worker_ver

\* Uncomment the ASSUME below to write the states of the error trace
\* to the given file in Json format. Note that you can pass any tuple
\* to `JsonSerialize`. For example, a sub-sequence of _TETrace.
    \* ASSUME
    \*     LET J == INSTANCE Json
    \*         IN J!JsonSerialize("AsyncDeltaSync_TTrace_1797979733.json", _TETrace)

=============================================================================

 Note that you can extract this module `AsyncDeltaSync_TEExpression`
  to a dedicated file to reuse `expression` (the module in the 
  dedicated `AsyncDeltaSync_TEExpression.tla` file takes precedence 
  over the module `AsyncDeltaSync_TEExpression` below).

---- MODULE AsyncDeltaSync_TEExpression ----
EXTENDS Sequences, TLCExt, AsyncDeltaSync, Toolbox, Naturals, TLC

expression == 
    [
        \* To hide variables of the `AsyncDeltaSync` spec from the error trace,
        \* remove the variables below.  The trace will be written in the order
        \* of the fields of this record.
        corrupted |-> corrupted
        ,train_ver |-> train_ver
        ,worker_layout |-> worker_layout
        ,history |-> history
        ,worker_w |-> worker_w
        ,ring |-> ring
        ,worker_ver |-> worker_ver
        
        \* Put additional constant-, state-, and action-level expressions here:
        \* ,_stateNumber |-> _TEPosition
        \* ,_corruptedUnchanged |-> corrupted = corrupted'
        
        \* Format the `corrupted` variable as Json value.
        \* ,_corruptedJson |->
        \*     LET J == INSTANCE Json
        \*     IN J!ToJson(corrupted)
        
        \* Lastly, you may build expressions over arbitrary sets of states by
        \* leveraging the _TETrace operator.  For example, this is how to
        \* count the number of times a spec variable changed up to the current
        \* state in the trace.
        \* ,_corruptedModCount |->
        \*     LET F[s \in DOMAIN _TETrace] ==
        \*         IF s = 1 THEN 0
        \*         ELSE IF _TETrace[s].corrupted # _TETrace[s-1].corrupted
        \*             THEN 1 + F[s-1] ELSE F[s-1]
        \*     IN F[_TEPosition - 1]
    ]

=============================================================================



Parsing and semantic processing can take forever if the trace below is long.
 In this case, it is advised to uncomment the module below to deserialize the
 trace from a generated binary file.

\*
\*---- MODULE AsyncDeltaSync_TETrace ----
\*EXTENDS IOUtils, AsyncDeltaSync, TLC
\*
\*trace == IODeserialize("AsyncDeltaSync_TTrace_1797979733.bin", TRUE)
\*
\*=============================================================================
\*

---- MODULE AsyncDeltaSync_TETrace ----
EXTENDS AsyncDeltaSync, TLC

trace == 
    <<
    ([train_ver |-> 0,corrupted |-> <<FALSE, FALSE>>,worker_layout |-> <<"checkpoint_layout", "repacked_moe">>,ring |-> {},history |-> (0 :> <<0, 0>> @@ 1 :> <<0, 0>> @@ 2 :> <<0, 0>> @@ 3 :> <<0, 0>>),worker_w |-> <<<<0, 0>>, <<0, 0>>>>,worker_ver |-> <<0, 0>>]),
    ([train_ver |-> 1,corrupted |-> <<FALSE, FALSE>>,worker_layout |-> <<"checkpoint_layout", "repacked_moe">>,ring |-> {[from |-> 0, to |-> 1, dirty |-> {1}]},history |-> (0 :> <<0, 0>> @@ 1 :> <<1, 0>> @@ 2 :> <<0, 0>> @@ 3 :> <<0, 0>>),worker_w |-> <<<<0, 0>>, <<0, 0>>>>,worker_ver |-> <<0, 0>>]),
    ([train_ver |-> 1,corrupted |-> <<FALSE, TRUE>>,worker_layout |-> <<"checkpoint_layout", "repacked_moe">>,ring |-> {[from |-> 0, to |-> 1, dirty |-> {1}]},history |-> (0 :> <<0, 0>> @@ 1 :> <<1, 0>> @@ 2 :> <<0, 0>> @@ 3 :> <<0, 0>>),worker_w |-> <<<<0, 0>>, <<1, 0>>>>,worker_ver |-> <<0, 1>>])
    >>
----


=============================================================================

---- CONFIG AsyncDeltaSync_TTrace_1797979733 ----
CONSTANTS
    MaxVer = 3
    RingCap = 2
    Params = { 1 , 2 }
    Workers = { 1 , 2 }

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
\* Generated on Wed Dec 23 07:48:54 JST 2026