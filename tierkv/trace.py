"""Trace checking: replay the engine's protocol steps through TLC against PoolTrace.tla.

The slot pool logs every step it takes (reserve, lookup-and-pin, complete, evict, retire,
release, cancel, drop, tail allocation), and the engine logs every slot it reads and every
tail write. Each step is logged while holding the lock that orders it, so the log is a
linearization of what actually happened.

``check`` writes one layer's log as a TLA+ sequence and has TLC replay it with
``verification/PoolTrace.tla``, where each step must be an action the protocol allows:
- a step whose guard fails (for example a lookup without a pin, or reusing a slot before
  its grace period) leaves TLC no successor and is reported as **rejected** at that event;
- a read of a slot that doesn't hold the page, or a write into a slot that isn't the
  page's tail, violates **NoStaleRead** or **NoClobber**.

This follows the trace-validation method of Cirstea, Kuppe, Merz et al.
("Validating Traces of Distributed Programs Against TLA+ Specifications").
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Dict, Iterable, List, Optional, Tuple

VERIFICATION = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "verification")
JAR = os.environ.get("TLA2TOOLS", os.path.join(VERIFICATION, "tla2tools.jar"))


class Tracer:
    def __init__(self, layers: Optional[Iterable[int]] = None):
        self.layers = None if layers is None else set(layers)
        self.events: Dict[int, List[Tuple[str, int, int, int]]] = {}
        self.lock = threading.Lock()

    def wants(self, layer: int) -> bool:
        return self.layers is None or layer in self.layers

    def __call__(self, layer: int, op: str, u: int = -1, s: int = -1, x: int = 0):
        if self.wants(layer):
            with self.lock:
                self.events.setdefault(layer, []).append((op, u, s, x))

    def write_tla(self, layer: int, n_slots: int, path: str) -> int:
        """Write ``PoolTraceData.tla`` for one layer (pages renumbered 0..P-1). Returns the length."""
        ev = self.events.get(layer, [])
        ids: Dict[int, int] = {}
        for _, u, _, _ in ev:
            if u >= 0 and u not in ids:
                ids[u] = len(ids)
        recs = ",\n  ".join(f'[op |-> "{op}", u |-> {ids.get(u, -1)}, s |-> {s}, x |-> {x}]' for op, u, s, x in ev)
        with open(path, "w") as f:
            f.write("---- MODULE PoolTraceData ----\nEXTENDS Integers, Sequences\n")
            f.write(f"NSlots == {n_slots}\nNPages == {max(len(ids), 1)}\n")
            f.write(f"Trace == <<\n  {recs}\n>>\n====\n")
        return len(ev)


def check(tracer: Tracer, layer: int, n_slots: int, jar: str = JAR, keep: Optional[str] = None) -> dict:
    """Replay one layer's trace with TLC. Returns {ok, events, verdict, at, op}."""
    if not os.path.exists(jar):
        raise FileNotFoundError(f"{jar}: run verification/run_tlc.sh once to fetch tla2tools.jar")
    d = keep or tempfile.mkdtemp(prefix="pooltrace_")
    try:
        n = tracer.write_tla(layer, n_slots, os.path.join(d, "PoolTraceData.tla"))
        shutil.copy(os.path.join(VERIFICATION, "PoolTrace.tla"), d)
        with open(os.path.join(d, "PoolTrace.cfg"), "w") as f:
            f.write("SPECIFICATION Spec\nINVARIANTS NoStaleRead NoClobber TableConsistent\n")
        out = subprocess.run(["java", "-XX:+UseParallelGC", "-Xss16m", "-cp", jar, "tlc2.TLC", "-workers", "1",
                              "-noGenerateSpecTE", "-config", "PoolTrace.cfg", "-metadir", "states", "PoolTrace.tla"],
                             cwd=d, capture_output=True, text=True).stdout
        res = {"events": n, "ok": False, "verdict": "error", "at": None, "op": None}
        if "No error has been found" in out:
            res.update(ok=True, verdict="accepted")
            return res
        m = re.search(r"Invariant (\w+) is violated", out)
        if m:
            res["verdict"] = f"{m.group(1)} violated"
        elif "Deadlock reached" in out:
            res["verdict"] = "rejected"
        else:
            res["verdict"] = "error: " + out[-400:]
        steps = re.findall(r"/\\ i = (\d+)", out)
        if steps:
            k = int(steps[-1])                     # last state reached: event k+1 could not be taken
            res["at"] = k + 1 if res["verdict"] == "rejected" else k
            ev = tracer.events.get(layer, [])
            idx = res["at"] - 1
            if 0 <= idx < len(ev):
                res["op"] = ev[idx]
        return res
    finally:
        if keep is None:
            shutil.rmtree(d, ignore_errors=True)
