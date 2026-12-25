#!/usr/bin/env bash
# Model-check TieredKV.tla: the correct protocol, then each planted bug.
#   bash verification/run_tlc.sh            (needs Java 11+; downloads tla2tools.jar once)
set -euo pipefail
cd "$(dirname "$0")"
JAR=${TLA2TOOLS:-tla2tools.jar}
[ -f "$JAR" ] || curl -sL -o "$JAR" https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar
MODEL=${MODEL:-"Pages = {p1, p2}
    Slots = {s1, s2}
    Reqs = {r1, r2}
    MaxQ = 3
    MaxVer = 1"}
mkdir -p out
# A "+" joins bugs: the last case removes two rules that each cover the other's hazard.
for BUG in ${BUGS:-none BugPublishEarly BugToctou BugNoWait BugEagerReuse BugNoStreamOrder BugEagerReuse+BugNoStreamOrder}; do
  {
    echo "CONSTANTS"
    echo "    $MODEL" | sed 's/^/ /'
    echo "    p1 = p1  p2 = p2  p3 = p3  s1 = s1  s2 = s2  s3 = s3  r1 = r1  r2 = r2"
    for B in BugPublishEarly BugToctou BugNoWait BugEagerReuse BugNoStreamOrder; do
      [[ "+$BUG+" == *"+$B+"* ]] && echo "    $B = TRUE" || echo "    $B = FALSE"
    done
    echo "SPECIFICATION Spec"
    echo "INVARIANTS TypeOK NoStaleRead NoLostWrite NoClobber TableConsistent"
    echo "PROPERTIES RetiredSlotsReturn"
  } > "out/$BUG.cfg"
  printf '%-18s ' "$BUG"
  java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers auto -deadlock -noGenerateSpecTE -config "out/$BUG.cfg" \
       -metadir "out/states_$BUG" TieredKV.tla > "out/$BUG.log" 2>&1 || true
  if grep -q "Model checking completed. No error has been found" "out/$BUG.log"; then
    echo "OK    $(grep -o '[0-9,]* distinct states found' "out/$BUG.log" | tail -1)"
  else
    echo "FAIL  $(grep -m1 -o 'Invariant [A-Za-z]* is violated\|Temporal properties were violated\|Deadlock reached' "out/$BUG.log")   (trace: out/$BUG.log)"
  fi
done

# The link scheduler's queue (LinkQueue.tla): liveness of escalation, per policy.
for POL in fifo priority; do
  for STAMP in FALSE TRUE; do
    printf 'CONSTANTS\n  Jobs = {j1, j2}\n  Policy = "%s"\n  BugStamp = %s\n  MaxSeq = 4\nSPECIFICATION Spec\nINVARIANT NoOrphanWait\nPROPERTY WaitersServed\n' \
      "$POL" "$STAMP" > "out/lq_${POL}_${STAMP}.cfg"
    printf 'LinkQueue %-8s BugStamp=%-5s ' "$POL" "$STAMP"
    java -cp "$JAR" tlc2.TLC -deadlock -noGenerateSpecTE -config "out/lq_${POL}_${STAMP}.cfg" \
         -metadir "out/states_lq_${POL}_${STAMP}" LinkQueue.tla > "out/lq_${POL}_${STAMP}.log" 2>&1 || true
    if grep -q "No error has been found" "out/lq_${POL}_${STAMP}.log"; then echo OK
    else echo "FAIL  $(grep -m1 -o 'Invariant [A-Za-z]* is violated\|Temporal properties were violated' "out/lq_${POL}_${STAMP}.log")"; fi
  done
done
