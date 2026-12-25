------------------------------ MODULE LinkQueue ------------------------------
(***************************************************************************)
(* The link scheduler's queue (tierkv/link.py), checked for liveness.      *)
(*                                                                         *)
(* Copy jobs are queued as PREFETCH. A reader that needs a queued page     *)
(* escalates its job to DEMAND. Under the priority policy escalation       *)
(* pushes a new queue entry and the old one becomes stale; the worker      *)
(* pops the best entry and skips stale ones.                               *)
(*                                                                         *)
(* BugStamp reproduces a deadlock found by testing the engine: entries     *)
(* were recognized as stale by comparing the priority they were pushed     *)
(* with against the job's current priority. Under FIFO, escalation changes *)
(* the priority but pushes nothing, so the only entry looks stale, is      *)
(* skipped, and the reader waits forever. The fix stamps entries with a    *)
(* version that changes only when a new entry is pushed.                   *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS Jobs, Policy, BugStamp, MaxSeq

DEMAND == 0
PREFETCH == 1

VARIABLES entries,   \* set of [j, stamp, key1, seq]
          prio, ver, submitted, issued, waiting, seq

vars == <<entries, prio, ver, submitted, issued, waiting, seq>>

Init ==
    /\ entries = {}
    /\ prio = [j \in Jobs |-> PREFETCH]
    /\ ver = [j \in Jobs |-> 0]
    /\ submitted = [j \in Jobs |-> FALSE]
    /\ issued = [j \in Jobs |-> FALSE]
    /\ waiting = [j \in Jobs |-> FALSE]
    /\ seq = 0

Stamp(j, p, v) == IF BugStamp THEN p ELSE v
Key1(p) == IF Policy = "fifo" THEN 0 ELSE p

Submit(j) ==
    /\ ~submitted[j] /\ seq < MaxSeq
    /\ submitted' = [submitted EXCEPT ![j] = TRUE]
    /\ entries' = entries \cup {[j |-> j, stamp |-> Stamp(j, PREFETCH, 0), key1 |-> Key1(PREFETCH), seq |-> seq]}
    /\ seq' = seq + 1
    /\ UNCHANGED <<prio, ver, issued, waiting>>

\* A reader needs job j's page now.
Escalate(j) ==
    /\ submitted[j] /\ ~issued[j] /\ ~waiting[j] /\ seq < MaxSeq
    /\ waiting' = [waiting EXCEPT ![j] = TRUE]
    /\ prio' = [prio EXCEPT ![j] = DEMAND]
    /\ IF Policy = "priority"
          THEN /\ ver' = [ver EXCEPT ![j] = @ + 1]
               /\ entries' = entries \cup {[j |-> j, stamp |-> Stamp(j, DEMAND, ver[j] + 1),
                                            key1 |-> Key1(DEMAND), seq |-> seq]}
               /\ seq' = seq + 1
          ELSE UNCHANGED <<ver, entries, seq>>
    /\ UNCHANGED <<submitted, issued>>

Best == CHOOSE e \in entries : \A f \in entries :
            (e.key1 < f.key1) \/ (e.key1 = f.key1 /\ e.seq <= f.seq)

Current(e) == e.stamp = (IF BugStamp THEN prio[e.j] ELSE ver[e.j])

Pop ==
    /\ entries # {}
    /\ LET e == Best IN
        /\ entries' = entries \ {e}
        /\ IF ~issued[e.j] /\ Current(e)
              THEN issued' = [issued EXCEPT ![e.j] = TRUE]
              ELSE UNCHANGED issued
    /\ UNCHANGED <<prio, ver, submitted, waiting, seq>>

Next == \/ \E j \in Jobs : Submit(j) \/ Escalate(j)
        \/ Pop

Spec == Init /\ [][Next]_vars /\ WF_vars(Pop)

\* Every job a reader waits for is eventually issued.
WaitersServed == \A j \in Jobs : waiting[j] ~> issued[j]

\* Safety: a job is issued at most once is structural; also, no reader waits on a job
\* that is neither issued nor queued (which is what the deadlock looks like).
NoOrphanWait == \A j \in Jobs : (waiting[j] /\ ~issued[j]) =>
                    \E e \in entries : e.j = j /\ Current(e)
=============================================================================
