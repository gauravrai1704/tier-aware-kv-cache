------------------------------- MODULE TieredKV -------------------------------
(***************************************************************************)
(* The PACT-KV tiered KV-cache protocol, with the GPU's two CUDA streams.  *)
(*                                                                         *)
(* T1 = a pool of GPU slots, T2 = host memory (the backing store).         *)
(* Pages are shared by all requests (shared prompt prefixes).              *)
(*                                                                         *)
(* The host (CPU) issues work; the GPU executes it later, in FIFO order    *)
(* per stream:                                                             *)
(*   copyQ : the copy stream (T2 -> T1 page loads)                         *)
(*   compQ : the compute stream (attention reads, appends to the tail      *)
(*           page, write-through to T2, and grace markers for eviction)   *)
(* A copy can be made to wait for the compute work enqueued before it      *)
(* (cudaStreamWaitEvent / Stream.wait_stream); a compute entry can wait    *)
(* for a copy's completion event.                                         *)
(*                                                                         *)
(* Five switches each remove one rule of the protocol and reproduce a      *)
(* known class of real bugs:                                               *)
(*   BugPublishEarly  publish a page as ready before its data arrives      *)
(*                    (vLLM "ghost blocks", PR #42359)                     *)
(*   BugToctou        look a page up and pin it in two separate steps      *)
(*                    (vLLM prefix-block theft, PR #37164)                 *)
(*   BugNoWait        read a slot without waiting for its copy event       *)
(*   BugEagerReuse    free an evicted slot at once, with no grace period   *)
(*   BugNoStreamOrder load from T2 without ordering after earlier compute  *)
(*                    work (the write-through may not have landed yet)     *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Pages, Slots, Reqs, MaxQ, MaxVer,
          BugPublishEarly, BugToctou, BugNoWait, BugEagerReuse, BugNoStreamOrder

None == "none"
NoPend == [p |-> None, s |-> None]

VARIABLES
    table,     \* page -> slot | None     : the published page table
    st,        \* slot -> "free" | "filling" | "ready" | "retiring"
    owner,     \* slot -> page | None     : the page a slot is assigned to
    data,      \* slot -> [pg, ver]       : the bytes the slot actually holds
    filled,    \* slot -> BOOLEAN         : its last load's completion event fired
    pins,      \* slot -> Nat             : host-side pins (lookup in progress)
    pend,      \* req  -> [p, s] | NoPend  : a lookup awaiting its issue step
    copyQ,     \* copy stream FIFO
    compQ,     \* compute stream FIFO
    ver,       \* page -> Nat             : latest version (the truth)
    t2,        \* page -> Nat             : version held in host memory
    staleRead, lostWrite, clobber           \* history flags (safety violations)

vars == <<table, st, owner, data, filled, pins, pend, copyQ, compQ, ver, t2,
          staleRead, lostWrite, clobber>>

NoData == [pg |-> None, ver |-> 0]

TypeOK ==
    /\ table \in [Pages -> Slots \cup {None}]
    /\ st \in [Slots -> {"free", "filling", "ready", "retiring"}]
    /\ owner \in [Slots -> Pages \cup {None}]
    /\ filled \in [Slots -> BOOLEAN]
    /\ pins \in [Slots -> Nat]
    /\ ver \in [Pages -> 0..MaxVer] /\ t2 \in [Pages -> 0..MaxVer]
    /\ Len(copyQ) <= MaxQ /\ Len(compQ) <= MaxQ

Init ==
    /\ table = [p \in Pages |-> None]
    /\ st = [s \in Slots |-> "free"]
    /\ owner = [s \in Slots |-> None]
    /\ data = [s \in Slots |-> NoData]
    /\ filled = [s \in Slots |-> FALSE]
    /\ pins = [s \in Slots |-> 0]
    /\ pend = [r \in Reqs |-> NoPend]
    /\ copyQ = <<>> /\ compQ = <<>>
    /\ ver = [p \in Pages |-> 0] /\ t2 = [p \in Pages |-> 0]
    /\ staleRead = FALSE /\ lostWrite = FALSE /\ clobber = FALSE

(*************************** host actions ***********************************)

\* Load page p from T2 into a free slot (prefetch or demand miss).
Fetch(p) ==
    /\ table[p] = None
    /\ \A s \in Slots : owner[s] # p
    /\ Len(copyQ) < MaxQ
    /\ \E s \in Slots :
        /\ st[s] = "free"
        /\ owner' = [owner EXCEPT ![s] = p]
        /\ st' = [st EXCEPT ![s] = IF BugPublishEarly THEN "ready" ELSE "filling"]
        /\ filled' = [filled EXCEPT ![s] = FALSE]
        /\ table' = [table EXCEPT ![p] = s]
        /\ copyQ' = Append(copyQ, [k |-> "h2d", p |-> p, s |-> s,
                                   dep |-> IF BugNoStreamOrder THEN 0 ELSE Len(compQ)])
    /\ UNCHANGED <<data, pins, pend, compQ, ver, t2, staleRead, lostWrite, clobber>>

\* Step 1 of an attention read: find the page and (correctly) pin its slot.
Lookup(r, p) ==
    /\ pend[r] = NoPend
    /\ table[p] # None
    /\ LET s == table[p] IN
        /\ st[s] \in {"filling", "ready"}
        /\ pend' = [pend EXCEPT ![r] = [p |-> p, s |-> s]]
        /\ pins' = IF BugToctou THEN pins ELSE [pins EXCEPT ![s] = @ + 1]
    /\ UNCHANGED <<table, st, owner, data, filled, copyQ, compQ, ver, t2,
                   staleRead, lostWrite, clobber>>

\* Step 2: enqueue the read (after a wait on the load event if still filling).
Issue(r) ==
    /\ pend[r] # NoPend
    /\ Len(compQ) + 2 <= MaxQ
    /\ LET e == pend[r]
           needWait == ~BugNoWait /\ st[e.s] = "filling"
           rd == [k |-> "read", p |-> e.p, s |-> e.s, v |-> ver[e.p]]
       IN /\ compQ' = compQ \o (IF needWait THEN <<[k |-> "wait", s |-> e.s], rd>> ELSE <<rd>>)
          /\ pins' = IF BugToctou THEN pins ELSE [pins EXCEPT ![e.s] = @ - 1]
    /\ pend' = [pend EXCEPT ![r] = NoPend]
    /\ UNCHANGED <<table, st, owner, data, filled, copyQ, ver, t2, staleRead, lostWrite, clobber>>

\* Decode appends a token to resident page p, with write-through to T2.
Write(p) ==
    /\ table[p] # None
    /\ st[table[p]] = "ready"
    /\ ver[p] < MaxVer
    /\ Len(compQ) + 2 <= MaxQ
    /\ LET s == table[p] IN
        compQ' = compQ \o <<[k |-> "write", p |-> p, s |-> s, v |-> ver[p] + 1],
                            [k |-> "wb", p |-> p, s |-> s]>>
    /\ ver' = [ver EXCEPT ![p] = @ + 1]
    /\ UNCHANGED <<table, st, owner, data, filled, pins, pend, copyQ, t2,
                   staleRead, lostWrite, clobber>>

\* Evict an unpinned ready slot: unpublish now, free after a grace period
\* (a marker on the compute stream: everything enqueued before it has run).
Evict(s) ==
    /\ st[s] = "ready" /\ owner[s] # None /\ pins[s] = 0
    /\ Len(compQ) < MaxQ
    /\ table' = [table EXCEPT ![owner[s]] = None]
    /\ IF BugEagerReuse
          THEN /\ st' = [st EXCEPT ![s] = "free"]
               /\ owner' = [owner EXCEPT ![s] = None]
               /\ compQ' = compQ
          ELSE /\ st' = [st EXCEPT ![s] = "retiring"]
               /\ owner' = owner
               /\ compQ' = Append(compQ, [k |-> "retire", s |-> s])
    /\ UNCHANGED <<data, filled, pins, pend, copyQ, ver, t2, staleRead, lostWrite, clobber>>

(*************************** GPU actions ************************************)

CopyExec ==
    /\ copyQ # <<>>
    /\ LET e == Head(copyQ) IN
        /\ e.dep = 0
        /\ data' = [data EXCEPT ![e.s] = [pg |-> e.p, ver |-> t2[e.p]]]
        /\ lostWrite' = (lostWrite \/ t2[e.p] # ver[e.p])        \* loaded a stale T2 copy
        /\ filled' = [filled EXCEPT ![e.s] = TRUE]
        /\ st' = IF st[e.s] = "filling" THEN [st EXCEPT ![e.s] = "ready"] ELSE st
    /\ copyQ' = Tail(copyQ)
    /\ UNCHANGED <<table, owner, pins, pend, compQ, ver, t2, staleRead, clobber>>

\* Every compute entry that completes releases one dependency of each queued copy.
Released(q) == [i \in 1..Len(q) |-> [q[i] EXCEPT !.dep = IF @ > 0 THEN @ - 1 ELSE 0]]

CompExec ==
    /\ compQ # <<>>
    /\ LET e == Head(compQ) IN
        /\ (e.k = "wait") => filled[e.s]
        /\ staleRead' = (staleRead \/ (e.k = "read" /\ data[e.s] # [pg |-> e.p, ver |-> e.v]))
        /\ clobber' = (clobber \/ (e.k = "write" /\ data[e.s].pg # e.p))
        /\ data' = IF e.k = "write" THEN [data EXCEPT ![e.s] = [pg |-> e.p, ver |-> e.v]] ELSE data
        /\ t2' = IF e.k = "wb" /\ data[e.s].pg = e.p
                    THEN [t2 EXCEPT ![e.p] = IF data[e.s].ver > @ THEN data[e.s].ver ELSE @]
                    ELSE t2
        /\ lostWrite' = (lostWrite \/ (e.k = "wb" /\ data[e.s].pg # e.p))
        /\ st' = IF e.k = "retire" THEN [st EXCEPT ![e.s] = "free"] ELSE st
        /\ owner' = IF e.k = "retire" THEN [owner EXCEPT ![e.s] = None] ELSE owner
    /\ compQ' = Tail(compQ)
    /\ copyQ' = Released(copyQ)
    /\ UNCHANGED <<table, filled, pins, pend, ver>>

Next ==
    \/ \E p \in Pages : Fetch(p) \/ Write(p)
    \/ \E r \in Reqs, p \in Pages : Lookup(r, p)
    \/ \E r \in Reqs : Issue(r)
    \/ \E s \in Slots : Evict(s)
    \/ CopyExec \/ CompExec

Spec == Init /\ [][Next]_vars /\ WF_vars(CopyExec) /\ WF_vars(CompExec)

(*************************** properties *************************************)

NoStaleRead == ~staleRead       \* every attention read sees the page and version it expected
NoLostWrite == ~lostWrite       \* no appended token is lost on its way to or from T2
NoClobber   == ~clobber         \* no write lands in a slot holding another page

\* The published table only points at slots assigned to that page.
TableConsistent == \A p \in Pages : table[p] # None => owner[table[p]] = p

Safety == NoStaleRead /\ NoLostWrite /\ NoClobber /\ TableConsistent

\* Liveness: an evicted slot is eventually free again (no slot is lost).
RetiredSlotsReturn == \A s \in Slots : (st[s] = "retiring") ~> (st[s] = "free")
=============================================================================
