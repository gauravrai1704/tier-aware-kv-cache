"""Long-context prompts with checkable answers.

The haystack is real English text (WikiText-103 test split). Needle tasks follow
the RULER recipe (Hsieh et al., COLM 2024) but are generated here, so no
benchmark data is redistributed.

Every builder returns a ``Prompt`` whose ``answers`` can be checked against the
model's generation. That way a trace can be filtered to cases where the model
actually solved the task, i.e. where it really attended to the right blocks.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Dict, List, Optional


@dataclass
class Prompt:
    workload: str
    text: str                      # user message (context + question)
    answers: List[str] = field(default_factory=list)
    needle_char_spans: List[tuple] = field(default_factory=list)
    meta: Dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def _wikitext_sentences() -> List[str]:
    from datasets import load_dataset

    sents: List[str] = []
    lines = []
    for split in ("validation", "test"):
        lines += load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)["text"]
    for line in lines:
        line = line.strip()
        if not line or line.startswith("="):
            continue
        line = line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        for s in re.split(r"(?<=[.!?])\s+", line):
            if len(s) > 20:
                sents.append(s)
    return sents


def _haystack(tokenizer, n_tokens: int, rng: random.Random) -> List[str]:
    sents = _wikitext_sentences()
    start = rng.randrange(len(sents))
    out, used = [], 0
    for i in range(len(sents)):
        s = sents[(start + i) % len(sents)]
        used += len(tokenizer.encode(" " + s, add_special_tokens=False))
        if used > n_tokens:
            break
        out.append(s)
    return out


def _insert(sentences: List[str], items: List[str], rng: random.Random,
            depths: Optional[List[float]] = None) -> str:
    sents = list(sentences)
    depths = depths or [rng.uniform(0.05, 0.95) for _ in items]
    # insert from the back so earlier indices stay valid
    for item, d in sorted(zip(items, depths), key=lambda x: -x[1]):
        sents.insert(int(d * len(sents)), item)
    return " ".join(sents)


_WORDS = ("amber", "basalt", "cobalt", "delta", "ember", "fjord", "garnet", "harbor",
          "indigo", "juniper", "kestrel", "lumen", "marble", "nectar", "onyx", "pylon",
          "quartz", "raven", "saffron", "tundra", "umber", "vertex", "willow", "zephyr")


def _key(rng: random.Random) -> str:
    return f"{rng.choice(_WORDS)}-{rng.choice(_WORDS)}"


def niah_single(tokenizer, ctx_tokens: int, rng: random.Random) -> Prompt:
    key, val = _key(rng), str(rng.randrange(1_000_000, 9_999_999))
    needle = f"The special magic number for {key} is: {val}."
    hay = _haystack(tokenizer, ctx_tokens, rng)
    body = _insert(hay, [needle], rng)
    q = f"What is the special magic number for {key} mentioned in the text above? Give the number, then quote the sentence that contains it."
    return Prompt("niah_single", f"{body}\n\n{q}", [val], meta={"key": key})


def niah_multikey(tokenizer, ctx_tokens: int, rng: random.Random, n_keys: int = 4) -> Prompt:
    keys = set()
    while len(keys) < n_keys:
        keys.add(_key(rng))
    keys = list(keys)
    vals = [str(rng.randrange(1_000_000, 9_999_999)) for _ in keys]
    needles = [f"The special magic number for {k} is: {v}." for k, v in zip(keys, vals)]
    hay = _haystack(tokenizer, ctx_tokens, rng)
    body = _insert(hay, needles, rng)
    i = rng.randrange(n_keys)
    q = f"What is the special magic number for {keys[i]} mentioned in the text above? Give the number, then quote the sentence that contains it."
    return Prompt("niah_multikey", f"{body}\n\n{q}", [vals[i]], meta={"key": keys[i], "n_keys": n_keys})


def variable_tracking(tokenizer, ctx_tokens: int, rng: random.Random, hops: int = 4) -> Prompt:
    names = ["".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5)) for _ in range(hops)]
    val = str(rng.randrange(10_000, 99_999))
    stmts = [f"VAR {names[0]} = {val}."] + [f"VAR {names[i]} = VAR {names[i-1]}." for i in range(1, hops)]
    hay = _haystack(tokenizer, ctx_tokens, rng)
    depths = sorted(rng.uniform(0.05, 0.95) for _ in stmts)   # chain appears in order
    body = _insert(hay, stmts, rng, depths)
    q = (f"Find all variables that are assigned the value {val} in the text above, directly or through "
         f"other variables. Answer with the variable names only.")
    return Prompt("variable_tracking", f"{body}\n\n{q}", names, meta={"value": val})


def summarize(tokenizer, ctx_tokens: int, rng: random.Random) -> Prompt:
    """Open-ended task: no single answer, but realistic, diffuse attention."""
    body = " ".join(_haystack(tokenizer, ctx_tokens, rng))
    return Prompt("summarize", f"{body}\n\nSummarize the text above in a few sentences.", [])


WORKLOADS: Dict[str, Callable[..., Prompt]] = {
    "niah_single": niah_single,
    "niah_multikey": niah_multikey,
    "variable_tracking": variable_tracking,
    "summarize": summarize,
}
