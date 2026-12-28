"""Capture-recapture recall for LLM extraction pipelines.

Run the SAME extraction prompt twice, independently, over the same documents
(pass 2 must never see pass 1's output). Treat each pass as a capture event.
Items found by both passes are recaptures. Chapman's bias-corrected
Lincoln-Petersen estimator gives the size of the population either pass could
have found:

    N_hat = (n1 + 1)(n2 + 1) / (m + 1) - 1

Per-pass recall is n1 / N_hat and n2 / N_hat. Union recall is (n1 + n2 - m) / N_hat.

Caveats that travel with every number this prints:
  * Lincoln-Petersen assumes equal catchability. When some items are easier to
    find than others, m is inflated and N_hat is biased LOW, so recall looks
    better than it is. Other biases push the opposite way, so treat recall as
    an estimate.
  * Two LLM passes are correlated observers (same training data, same failure
    on damaged text). Same direction of bias as above.
  * Fuzzy matching on paraphrase undercounts m, which pushes the other way.
    The two biases do not cancel in any known amount.

Usage:
    python capture_recapture.py pass1.txt pass2.txt [--match exact|normalized|fuzzy] [--threshold 0.80]

Input files: one item per line, or a JSON array of strings.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from difflib import SequenceMatcher


def load(path: str) -> list[str]:
    text = open(path, encoding="utf-8", errors="replace").read()
    try:
        arr = json.loads(text)
        if isinstance(arr, list):
            return [str(x).strip() for x in arr if str(x).strip()]
    except Exception:
        pass
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _lev(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def similarity(a: str, b: str) -> float:
    """max of sequence ratio and a token-set ratio, so reordered or partially
    overlapping items still score high (the rapidfuzz token_set_ratio idea)."""
    A, B = set(a.split()), set(b.split())
    inter = " ".join(sorted(A & B))
    s2 = (inter + " " + " ".join(sorted(A - B))).strip()
    s3 = (inter + " " + " ".join(sorted(B - A))).strip()
    ts = _lev(s2, s3) if not inter else max(_lev(inter, s2), _lev(inter, s3), _lev(s2, s3))
    return max(_lev(a, b), ts)


def matched(p1: list[str], p2: list[str], rule: str, threshold: float) -> int:
    """Greedy one-to-one matching. Returns the number of recaptures."""
    if rule == "exact":
        key = lambda s: s
        thr = 1.0
    elif rule == "normalized":
        key = normalize
        thr = 1.0
    else:
        key = normalize
        thr = threshold
    b_keys = [key(b) for b in p2]
    used: set[int] = set()
    m = 0
    for a in p1:
        ka = key(a)
        best, bj = 0.0, None
        for j, kb in enumerate(b_keys):
            if j in used:
                continue
            s = 1.0 if ka == kb else (similarity(ka, kb) if thr < 1.0 else 0.0)
            if s > best:
                best, bj = s, j
        if bj is not None and best >= thr:
            used.add(bj)
            m += 1
    return m


def chapman(n1: int, n2: int, m: int) -> dict:
    n_hat = (n1 + 1) * (n2 + 1) / (m + 1) - 1
    var = (n1 + 1) * (n2 + 1) * (n1 - m) * (n2 - m) / (((m + 1) ** 2) * (m + 2))
    se = math.sqrt(max(var, 0.0))
    lo, hi = max(n1 + n2 - m, n_hat - 1.96 * se), n_hat + 1.96 * se
    return {
        "n1": n1, "n2": n2, "matched": m,
        "N_hat": round(n_hat, 1), "ci95": [round(lo, 1), round(hi, 1)],
        "recall_pass1": round(n1 / n_hat, 3) if n_hat else None,
        "recall_pass2": round(n2 / n_hat, 3) if n_hat else None,
        "recall_union": round((n1 + n2 - m) / n_hat, 3) if n_hat else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pass1")
    ap.add_argument("pass2")
    ap.add_argument("--match", choices=["exact", "normalized", "fuzzy"], default="fuzzy")
    ap.add_argument("--threshold", type=float, default=0.80)
    a = ap.parse_args()
    p1, p2 = load(a.pass1), load(a.pass2)
    m = matched(p1, p2, a.match, a.threshold)
    res = chapman(len(p1), len(p2), m)
    res["match_rule"] = a.match if a.match != "fuzzy" else f"fuzzy>={a.threshold}"
    print(json.dumps(res, indent=1))
    if res["recall_union"] is not None:
        print(f"\nYour two passes together saw about {round(100 * res['recall_union'])}% "
              f"of what this setup could find (an estimate, biases push both ways).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
