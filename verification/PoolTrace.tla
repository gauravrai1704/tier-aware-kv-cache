------------------------------ MODULE PoolTrace ------------------------------
(***************************************************************************)
(* Trace validation of the slot pool (tierkv/pool.py) and the engine's    *)
(* reads and writes. TLC replays a log the running engine recorded         *)
(* (tierkv/trace.py writes it as PoolTraceData.Trace).                     *)
(*                                                                         *)
(* Each logged step must be one of the protocol's actions below, with its  *)
(* guard true in the state the earlier steps built:                        *)
(* - a step that isn't allowed leaves no successor: TLC reports a          *)
(*   deadlock, i.e. the trace is rejected at that event;                   *)
(* - a read of a slot that doesn't hold the page, or isn't pinned,         *)
(*   violates NoStaleRead;                                                 *)
(* - a write into a slot that isn't the page's tail violates NoClobber.    *)
(*                                                                         *)
(* The actions refine TieredKV.tla's rules:                                *)
(*   rule 1  Reserve publishes "filling"; only Complete makes the data     *)
(*           visible                                                       *)
(*   rule 2  LookupPin finds and pins in one step; a bare Lookup has no    *)
(*           action                                                        *)
(*   rule 3  a Read is safe only after Complete (data = page)              *)
(*   rule 4  Release requires the grace period (x = 1: last reader done)   *)
(*   rule 5  stream order is the copy engine's, below this level (see      *)
(*           TieredKV.tla)                                                 *)
(***************************************************************************)
EXTENDS Naturals, Integers, Sequences, PoolTraceData

VARIABLES i, st, own, pins, data, locked, doomed, table, stale, clobber

vars == <<i, st, own, pins, data, locked, doomed, table, stale, clobber>>
Slots == 0..NSlots-1
Pages == 0..NPages-1

Init ==
    /\ i = 0
    /\ st = [s \in Slots |-> "free"]
    /\ own = [s \in Slots |-> -1]
    /\ pins = [s \in Slots |-> 0]
    /\ data = [s \in Slots |-> -1]
    /\ locked = [s \in Slots |-> FALSE]
    /\ doomed = [s \in Slots |-> FALSE]
    /\ table = [p \in Pages |-> -1]
    /\ stale = FALSE /\ clobber = FALSE

Reserve(u, s, x) ==
    /\ table[u] = -1 /\ st[s] = "free"
    /\ st' = [st EXCEPT ![s] = "filling"]
    /\ own' = [own EXCEPT ![s] = u]
    /\ pins' = [pins EXCEPT ![s] = x]
    /\ table' = [table EXCEPT ![u] = s]
    /\ locked' = [locked EXCEPT ![s] = FALSE]
    /\ doomed' = [doomed EXCEPT ![s] = FALSE]
    /\ UNCHANGED <<data, stale, clobber>>

ReserveHit(u, s, x) ==
    /\ table[u] = s /\ st[s] \in {"filling", "ready"}
    /\ pins' = [pins EXCEPT ![s] = @ + x]
    /\ UNCHANGED <<st, own, data, locked, doomed, table, stale, clobber>>

LookupPin(u, s) ==
    /\ table[u] = s /\ st[s] \in {"filling", "ready"}
    /\ pins' = [pins EXCEPT ![s] = @ + 1]
    /\ UNCHANGED <<st, own, data, locked, doomed, table, stale, clobber>>

Complete(u, s, x) ==
    /\ own[s] = u /\ st[s] = "filling"
    /\ st' = [st EXCEPT ![s] = "ready"]
    /\ data' = IF x = 1 THEN [data EXCEPT ![s] = u] ELSE data
    /\ UNCHANGED <<own, pins, locked, doomed, table, stale, clobber>>

Evict(u, s) ==
    /\ table[u] = s /\ st[s] = "ready" /\ pins[s] = 0 /\ ~locked[s]
    /\ table' = [table EXCEPT ![u] = -1]
    /\ UNCHANGED <<st, own, pins, data, locked, doomed, stale, clobber>>

Retire(s) ==
    /\ st[s] = "ready" /\ pins[s] = 0 /\ ~locked[s]
    /\ (own[s] = -1 \/ table[own[s]] # s)
    /\ st' = [st EXCEPT ![s] = "retiring"]
    /\ UNCHANGED <<own, pins, data, locked, doomed, table, stale, clobber>>

Release(s, x) ==
    /\ st[s] = "retiring" /\ pins[s] = 0 /\ x = 1
    /\ st' = [st EXCEPT ![s] = "free"]
    /\ own' = [own EXCEPT ![s] = -1]
    /\ locked' = [locked EXCEPT ![s] = FALSE]
    /\ doomed' = [doomed EXCEPT ![s] = FALSE]
    /\ UNCHANGED <<pins, data, table, stale, clobber>>

Cancel(u, s) ==
    /\ own[s] = u /\ st[s] = "filling" /\ pins[s] = 0
    /\ st' = [st EXCEPT ![s] = "free"]
    /\ own' = [own EXCEPT ![s] = -1]
    /\ table' = IF table[u] = s THEN [table EXCEPT ![u] = -1] ELSE table
    /\ UNCHANGED <<pins, data, locked, doomed, stale, clobber>>

Unpin(s) ==
    /\ pins[s] > 0
    /\ pins' = [pins EXCEPT ![s] = @ - 1]
    /\ UNCHANGED <<st, own, data, locked, doomed, table, stale, clobber>>

AllocTail(u, s) ==
    /\ table[u] = -1 /\ st[s] = "free"
    /\ st' = [st EXCEPT ![s] = "ready"]
    /\ own' = [own EXCEPT ![s] = u]
    /\ locked' = [locked EXCEPT ![s] = TRUE]
    /\ doomed' = [doomed EXCEPT ![s] = FALSE]
    /\ table' = [table EXCEPT ![u] = s]
    /\ data' = [data EXCEPT ![s] = u]
    /\ UNCHANGED <<pins, stale, clobber>>

Unlock(u, s) ==
    /\ table[u] = s
    /\ locked' = [locked EXCEPT ![s] = FALSE]
    /\ UNCHANGED <<st, own, pins, data, doomed, table, stale, clobber>>

Drop(u, s) ==
    /\ table[u] = s
    /\ table' = [table EXCEPT ![u] = -1]
    /\ locked' = [locked EXCEPT ![s] = FALSE]
    /\ doomed' = [doomed EXCEPT ![s] = (st[s] = "filling" \/ pins[s] > 0)]
    /\ UNCHANGED <<st, own, pins, data, stale, clobber>>

\* Observations by the compute thread.
Read(u, s) ==
    /\ stale' = (stale \/ data[s] # u \/ own[s] # u \/ pins[s] = 0)
    /\ UNCHANGED <<st, own, pins, data, locked, doomed, table, clobber>>

Write(u, s) ==
    /\ clobber' = (clobber \/ own[s] # u \/ st[s] # "ready" \/ ~locked[s])
    /\ data' = [data EXCEPT ![s] = u]
    /\ UNCHANGED <<st, own, pins, locked, doomed, table, stale>>

Step(e) ==
    CASE e.op = "Reserve"    -> Reserve(e.u, e.s, e.x)
      [] e.op = "ReserveHit" -> ReserveHit(e.u, e.s, e.x)
      [] e.op = "LookupPin"  -> LookupPin(e.u, e.s)
      [] e.op = "Complete"   -> Complete(e.u, e.s, e.x)
      [] e.op = "Evict"      -> Evict(e.u, e.s)
      [] e.op = "Retire"     -> Retire(e.s)
      [] e.op = "Release"    -> Release(e.s, e.x)
      [] e.op = "Cancel"     -> Cancel(e.u, e.s)
      [] e.op = "Unpin"      -> Unpin(e.s)
      [] e.op = "AllocTail"  -> AllocTail(e.u, e.s)
      [] e.op = "Unlock"     -> Unlock(e.u, e.s)
      [] e.op = "Drop"       -> Drop(e.u, e.s)
      [] e.op = "Read"       -> Read(e.u, e.s)
      [] e.op = "Write"      -> Write(e.u, e.s)
      [] OTHER               -> FALSE          \* e.g. a bare Lookup or a late Pin: not a protocol step

Next ==
    \/ /\ i < Len(Trace)
       /\ Step(Trace[i + 1])
       /\ i' = i + 1
    \/ /\ i = Len(Trace)
       /\ UNCHANGED vars

Spec == Init /\ [][Next]_vars

NoStaleRead == ~stale
NoClobber == ~clobber
TableConsistent == \A p \in Pages : table[p] # -1 =>
                       (own[table[p]] = p /\ st[table[p]] \in {"filling", "ready"})
=============================================================================
