#!/usr/bin/env python3
"""Capture-recapture recall when the two passes are not independent.

Lincoln-Petersen assumes every item is equally catchable and the two passes are
independent. Two runs of the same prompt on the same model break both: the item
that is easy for pass A is easy for pass B. Easy items are over-represented among
the recaptures, m is inflated, N_hat is biased low, and recall is biased high.

This script takes the raw per-document items from the two passes and reports
N_hat and recall under models that relax the assumption, alongside the pooled
estimate the page publishes:

  pooled LP        n1 * n2 / m, one population per field (as published)
  pooled Chapman   (n1+1)(n2+1)/(m+1) - 1, the small-sample form
  stratified       Chapman inside each document, summed (Sekar-Deming). Removes
                   heterogeneity BETWEEN documents: a dense thesis and a sparse
                   one no longer share one capture probability.
  Huggins-Alho     conditional-likelihood logistic model, capture probability a
                   function of item length, document length and pass. Removes
                   heterogeneity that the covariates explain, within documents too.
                   N_hat = sum over observed items of 1 / P(seen at least once).
  dependence band  the log-linear two-list model with an interaction term. With two
                   lists the interaction (odds ratio psi) is not identifiable, so it
                   is swept: N_hat(psi) = n1 + n2 - m + psi (n1-m)(n2-m) / m.
                   psi = 1 is independence, psi > 1 is positive dependence.

Also reported: a chi-square test of homogeneity across documents (are per-document
recapture rates consistent with one shared rate), and a cluster bootstrap over
documents for every estimator.

Inputs:
  --pass-a  JSON  {doc_key: {"full": {field: [items]}, "rawlen": chars}}
  --pass-b  JSONL Vertex batch predictions (request echoes "RECORD-ID: <key>")
            or JSON {doc_key: {field: [items]}}
Matching mirrors the published run: rapidfuzz partial_ratio >= --match-floor on
whitespace-normalised lowercase text, greedy one-to-one, items over 15 chars.

    python heterogeneity.py --pass-a passA.json --pass-b predictions.jsonl [--out result.json]

Depends on numpy and scipy. rapidfuzz is used if present (it was for the published
run), else a slower stdlib fallback with the same contract.
MIT License. Steps Ventures, 2026.  https://github.com/steps-re/extraction-recall
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys

import numpy as np

FIELDS = ("unfinished", "negative_results", "rejected_designs",
          "lost_to_baseline", "released_artifacts", "quantitative_results")
ID_LINE = re.compile(r"^RECORD-ID:\s*(\S+)", re.M)

try:
    from rapidfuzz.fuzz import partial_ratio as _pr
except ImportError:  # pragma: no cover
    _pr = None


# ----------------------------------------------------------------------------- matching

def _norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def _fallback_pr(needle, hay):
    import difflib
    n = len(needle)
    if not n:
        return 0.0
    step = max(1, n // 2)
    best = 0.0
    for i in range(0, max(1, len(hay) - n + 1), step):
        r = difflib.SequenceMatcher(None, needle, hay[i:i + n]).ratio() * 100
        if r > best:
            best = r
            if best >= 99:
                break
    return best


MATCHER = {"fn": _pr}   # set by --matcher; None means the stdlib fallback


def quote_score(quote, text):
    q, t = _norm(quote), _norm(text)
    if not q or not t:
        return 0.0
    if q in t:
        return 100.0
    fn = MATCHER["fn"]
    return fn(q, t) if fn else _fallback_pr(q, t)


def match_items(a_items, b_items, floor):
    """Greedy one-to-one. Returns list of (i, j) pairs."""
    used, pairs = set(), []
    for i, a in enumerate(a_items):
        best, bj = 0.0, None
        for j, b in enumerate(b_items):
            if j in used:
                continue
            s = quote_score(a, b) if len(a) <= len(b) else quote_score(b, a)
            if s > best:
                best, bj = s, j
        if bj is not None and best >= floor:
            used.add(bj)
            pairs.append((i, bj))
    return pairs


# ----------------------------------------------------------------------------- loading

def parsed(full):
    if isinstance(full, str):
        s = full.strip()
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
        try:
            full = json.loads(s)
        except Exception:
            return None
    return full if isinstance(full, dict) else None


def items_of(full, f):
    return [x for x in (full.get(f) or []) if isinstance(x, str) and len(x) > 15]


def load_pass_a(path):
    d = json.load(open(path))
    out = {}
    for k, v in d.items():
        full = parsed(v.get("full") if isinstance(v, dict) and "full" in v else v)
        if full is None:
            continue
        rawlen = v.get("rawlen") if isinstance(v, dict) else None
        out[k] = {"full": full, "rawlen": rawlen}
    return out


def load_pass_b(path):
    if path.endswith(".json"):
        return {k: parsed(v) for k, v in json.load(open(path)).items()}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh.read().split("\n"):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                sent = row["request"]["contents"][0]["parts"][0]["text"]
                txt = row["response"]["candidates"][0]["content"]["parts"][0]["text"]
            except Exception:
                continue
            m = ID_LINE.search(sent[:200])
            if not m:
                continue
            out[m.group(1)] = parsed(txt)
    return out


# ----------------------------------------------------------------------------- estimators

def lp(n1, n2, m):
    return n1 * n2 / m if m else float("nan")


def chapman(n1, n2, m):
    n = (n1 + 1) * (n2 + 1) / (m + 1) - 1
    var = (n1 + 1) * (n2 + 1) * (n1 - m) * (n2 - m) / (((m + 1) ** 2) * (m + 2))
    return n, max(var, 0.0)


def recall_of(n1, n2, N):
    return ((n1 / N) + (n2 / N)) / 2 if N and N == N else float("nan")


def stratified(docs):
    """docs: list of (n1, n2, m). Sum of per-document Chapman estimates."""
    N, V = 0.0, 0.0
    for n1, n2, m in docs:
        if n1 + n2 == 0:
            continue
        n, v = chapman(n1, n2, m)
        N += n
        V += v
    return N, V


def homogeneity_chi2(docs):
    """Do per-document recapture rates share one value? Pearson chi-square on the
    per-document 2x2 (m vs n1-m), pooled rate as the null, documents with n1 > 0."""
    from scipy.stats import chi2
    rows = [(n1, m) for n1, n2, m in docs if n1 > 0]
    tot_n1 = sum(r[0] for r in rows)
    tot_m = sum(r[1] for r in rows)
    if tot_n1 == 0 or tot_m == 0 or tot_m == tot_n1:
        return None
    p = tot_m / tot_n1
    stat = sum((m - n1 * p) ** 2 / (n1 * p * (1 - p)) for n1, m in rows)
    df = len(rows) - 1
    return {"chi2": round(stat, 1), "df": df, "p": float(chi2.sf(stat, df)),
            "pooled_recapture_rate_A": round(p, 4)}


def huggins_alho(hist, X):
    """Conditional likelihood for a two-occasion model with covariates.
    hist: (n, 2) 0/1 capture history, each row seen at least once.
    X: (n, k) covariates shared across occasions. Pass effect enters as an intercept
    shift for occasion 2. Returns (N_hat, beta, se_N_naive)."""
    from scipy.optimize import minimize
    hist = np.asarray(hist, float)
    X = np.asarray(X, float)
    n, k = X.shape

    def probs(w):
        base = X @ w[:k]
        p1 = 1 / (1 + np.exp(-base))
        p2 = 1 / (1 + np.exp(-(base + w[k])))
        return np.clip(p1, 1e-9, 1 - 1e-9), np.clip(p2, 1e-9, 1 - 1e-9)

    def nll(w):
        p1, p2 = probs(w)
        h1, h2 = hist[:, 0], hist[:, 1]
        ll = (h1 * np.log(p1) + (1 - h1) * np.log(1 - p1)
              + h2 * np.log(p2) + (1 - h2) * np.log(1 - p2)
              - np.log(1 - (1 - p1) * (1 - p2)))
        return -ll.sum()

    w0 = np.zeros(k + 1)
    res = minimize(nll, w0, method="BFGS")
    if not res.success:
        res2 = minimize(nll, res.x, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10})
        if res2.fun <= res.fun + 1e-9:
            res = res2
    p1, p2 = probs(res.x)
    pi = 1 - (1 - p1) * (1 - p2)
    N = float(np.sum(1 / pi))
    # Horvitz-Thompson style variance ignoring parameter uncertainty (bootstrap covers it)
    var_naive = float(np.sum((1 - pi) / pi ** 2))
    return N, res.x, math.sqrt(var_naive), bool(res.success)


def dependence_band(n1, n2, m, psis=(1.0, 1.5, 2.0, 3.0)):
    out = []
    for psi in psis:
        N = n1 + n2 - m + psi * (n1 - m) * (n2 - m) / m if m else float("nan")
        out.append({"psi": psi, "N_hat": round(N, 1), "recall": round(recall_of(n1, n2, N), 3)})
    return out


# ----------------------------------------------------------------------------- per field

def build_field(A, B, field, floor):
    """Returns per-document tuples, the aligned document keys and lengths, and the
    item-level design for the covariate model."""
    docs, hist, X, doc_ids, keys, lens = [], [], [], [], [], []
    for k in sorted(set(A) & set(B)):
        fa, fb = A[k]["full"], B[k]
        if fa is None or fb is None:
            continue
        ai, bi = items_of(fa, field), items_of(fb, field)
        pairs = match_items(ai, bi, floor)
        m = len(pairs)
        docs.append((len(ai), len(bi), m)); keys.append(k); lens.append(A[k].get("rawlen") or 0)
        rawlen = A[k].get("rawlen") or 0
        lr = math.log(rawlen) if rawlen else 0.0
        matched_a = {i for i, _ in pairs}
        matched_b = {j for _, j in pairs}
        for i, j in pairs:
            L = (len(ai[i]) + len(bi[j])) / 2
            hist.append((1, 1)); X.append((1.0, math.log(L), lr)); doc_ids.append(k)
        for i, a in enumerate(ai):
            if i not in matched_a:
                hist.append((1, 0)); X.append((1.0, math.log(len(a)), lr)); doc_ids.append(k)
        for j, b in enumerate(bi):
            if j not in matched_b:
                hist.append((0, 1)); X.append((1.0, math.log(len(b)), lr)); doc_ids.append(k)
    return docs, np.array(hist), np.array(X), np.array(doc_ids), keys, np.array(lens, float)


def stratified_by_quantile(docs, lens, q=5):
    """Sekar-Deming with strata = document-length quantiles. Between-document heterogeneity
    is absorbed by the strata while every stratum keeps enough recaptures for Chapman to
    behave (per-document strata do not, when m_i is 0 for most documents)."""
    edges = np.quantile(lens, np.linspace(0, 1, q + 1))
    N, V, per = 0.0, 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = [i for i, L in enumerate(lens) if (lo <= L < hi) or (hi == edges[-1] and L == hi)]
        n1 = sum(docs[i][0] for i in idx); n2 = sum(docs[i][1] for i in idx); m = sum(docs[i][2] for i in idx)
        n, v = chapman(n1, n2, m)
        N += n; V += v
        per.append({"docs": len(idx), "n1": n1, "n2": n2, "m": m, "N_hat": round(n, 1)})
    return N, V, per


def field_estimates(docs, hist, X, doc_ids, lens=None):
    n1 = sum(d[0] for d in docs); n2 = sum(d[1] for d in docs); m = sum(d[2] for d in docs)
    out = {"n1": n1, "n2": n2, "m": m, "documents": len(docs),
           "documents_with_items": sum(1 for d in docs if d[0] + d[1] > 0)}
    N_lp = lp(n1, n2, m)
    N_ch, v_ch = chapman(n1, n2, m)
    N_st, v_st = stratified(docs)
    out["pooled_LP"] = {"N_hat": round(N_lp, 1), "recall": round(recall_of(n1, n2, N_lp), 3)}
    out["pooled_Chapman"] = {"N_hat": round(N_ch, 1), "se": round(math.sqrt(v_ch), 1),
                             "recall": round(recall_of(n1, n2, N_ch), 3)}
    out["stratified_Chapman"] = {"N_hat": round(N_st, 1), "se": round(math.sqrt(v_st), 1),
                                 "recall": round(recall_of(n1, n2, N_st), 3),
                                 "note": "per-document strata; unreliable when most documents have m_i = 0"}
    if lens is not None and len(lens) == len(docs) and m > 0:
        N_q, v_q, per = stratified_by_quantile(docs, lens)
        out["stratified_doc_length_quintiles"] = {"N_hat": round(N_q, 1), "se": round(math.sqrt(v_q), 1),
                                                  "recall": round(recall_of(n1, n2, N_q), 3), "strata": per}
    if len(hist) and m > 0:
        # centre covariates for a stable fit
        Xc = X.copy()
        Xc[:, 1:] = Xc[:, 1:] - Xc[:, 1:].mean(axis=0)
        N_ha, beta, se_ha, ok = huggins_alho(hist, Xc)
        out["huggins_alho"] = {"N_hat": round(N_ha, 1), "se_naive": round(se_ha, 1),
                               "recall": round(recall_of(n1, n2, N_ha), 3),
                               "beta": {"intercept": round(float(beta[0]), 3),
                                        "log_item_len": round(float(beta[1]), 3),
                                        "log_doc_len": round(float(beta[2]), 3),
                                        "pass_B_shift": round(float(beta[3]), 3)},
                               "converged": ok}
    out["dependence_band"] = dependence_band(n1, n2, m)
    out["homogeneity_across_documents"] = homogeneity_chi2(docs)
    return out


def cluster_bootstrap(docs, hist, X, doc_ids, keys, lens, reps, seed):
    """Resample documents with replacement. Returns percentile CIs for recall under
    pooled Chapman, the two stratified forms and Huggins-Alho."""
    rng = np.random.default_rng(seed)
    ndoc = len(docs)
    rows_by_doc = {}
    for r, k in enumerate(doc_ids):
        rows_by_doc.setdefault(k, []).append(r)
    res = {"pooled_Chapman": [], "stratified_Chapman": [], "stratified_doc_length_quintiles": [],
           "huggins_alho": []}
    for _ in range(reps):
        draw = rng.integers(0, ndoc, ndoc)
        d = [docs[i] for i in draw]
        n1 = sum(x[0] for x in d); n2 = sum(x[1] for x in d); m = sum(x[2] for x in d)
        if m == 0:
            continue
        res["pooled_Chapman"].append(recall_of(n1, n2, chapman(n1, n2, m)[0]))
        res["stratified_Chapman"].append(recall_of(n1, n2, stratified(d)[0]))
        res["stratified_doc_length_quintiles"].append(recall_of(n1, n2, stratified_by_quantile(d, lens[draw])[0]))
        rows = [r for i in draw for r in rows_by_doc.get(keys[i], [])]
        if rows:
            Xc = X[rows].copy(); Xc[:, 1:] -= Xc[:, 1:].mean(axis=0)
            try:
                N_ha = huggins_alho(hist[rows], Xc)[0]
                res["huggins_alho"].append(recall_of(n1, n2, N_ha))
            except Exception:
                pass
    out = {}
    for k, v in res.items():
        if v:
            v = np.array(v)
            out[k] = {"reps": int(len(v)), "ci95": [round(float(np.percentile(v, 2.5)), 3),
                                                     round(float(np.percentile(v, 97.5)), 3)]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pass-a", required=True)
    ap.add_argument("--pass-b", required=True)
    ap.add_argument("--match-floor", type=float, default=80)
    ap.add_argument("--fields", default=",".join(FIELDS))
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20260907)
    ap.add_argument("--out", default=None)
    ap.add_argument("--matcher", choices=["auto", "rapidfuzz", "difflib"], default="auto",
                    help="auto = rapidfuzz if installed. difflib forces the stdlib fallback.")
    ap.add_argument("--page-json", default=None,
                    help="also write the per-field summary in the shape the site's data file uses")
    a = ap.parse_args()
    if a.matcher == "difflib":
        MATCHER["fn"] = None
    elif a.matcher == "rapidfuzz" and _pr is None:
        sys.exit("rapidfuzz requested but not installed")

    A, B = load_pass_a(a.pass_a), load_pass_b(a.pass_b)
    common = sorted(set(A) & set(B))
    print(f"pass A {len(A)} docs, pass B {len(B)} docs, {len(common)} in both, "
          f"matcher {'rapidfuzz' if MATCHER['fn'] else 'stdlib fallback'} floor {a.match_floor}", file=sys.stderr)
    result = {"documents": len(common), "match_floor": a.match_floor,
              "matcher": "rapidfuzz.partial_ratio" if MATCHER["fn"] else "difflib fallback", "fields": {}}
    for f in a.fields.split(","):
        docs, hist, X, doc_ids, keys, lens = build_field(A, B, f, a.match_floor)
        est = field_estimates(docs, hist, X, doc_ids, lens)
        if a.bootstrap and est["m"] > 0:
            est["bootstrap_recall_ci95"] = cluster_bootstrap(docs, hist, X, doc_ids, keys, lens, a.bootstrap, a.seed)
        result["fields"][f] = est
        print(f"  {f}: n1={est['n1']} n2={est['n2']} m={est['m']}", file=sys.stderr)
    if a.out:
        json.dump(result, open(a.out, "w"), indent=1)
    if a.page_json:
        page = {"_provenance": f"{len(common)} theses, two independent single passes of one prompt, "
                               f"{result['matcher']} >= {a.match_floor:g}. Generated by heterogeneity.py."}
        for f, e in result["fields"].items():
            ha = e.get("huggins_alho", {})
            b = e.get("bootstrap_recall_ci95", {})
            page[f] = {"n_A": e["n1"], "n_B": e["n2"], "recaptured": e["m"],
                       "N_hat": e["pooled_Chapman"]["N_hat"],
                       "recall_A": round(e["n1"] / e["pooled_Chapman"]["N_hat"], 3),
                       "recall_B": round(e["n2"] / e["pooled_Chapman"]["N_hat"], 3),
                       "recall_ci95": b.get("pooled_Chapman", {}).get("ci95"),
                       "N_hat_covariate": ha.get("N_hat"), "recall_covariate": ha.get("recall"),
                       "recall_covariate_ci95": b.get("huggins_alho", {}).get("ci95"),
                       "N_hat_length_strata": e.get("stratified_doc_length_quintiles", {}).get("N_hat"),
                       "recall_length_strata": e.get("stratified_doc_length_quintiles", {}).get("recall"),
                       "recall_if_odds_ratio_2": next(x["recall"] for x in e["dependence_band"] if x["psi"] == 2.0),
                       "homogeneity_p": (e["homogeneity_across_documents"] or {}).get("p")}
        page["_meta"] = {"theses": len(common), "returned": len(common), "match_floor": a.match_floor,
                         "estimator": "Chapman", "matcher": result["matcher"],
                         "note": "recall is the mean of n_A/N_hat and n_B/N_hat. The covariate and strata "
                                 "columns relax equal catchability. Positive dependence between passes "
                                 "is not identifiable from two passes, so recall_if_odds_ratio_2 shows "
                                 "the estimate under a two-fold odds ratio."}
        json.dump(page, open(a.page_json, "w"), indent=1)
    print_report(result)


def print_report(R):
    print(f"\n{R['documents']} documents, match floor {R['match_floor']} ({R['matcher']})")
    hdr = f"{'field':<22}{'n1':>6}{'n2':>6}{'m':>5} | {'LP':>7}{'Chap':>7}{'lenQ5':>7}{'HA':>7} | {'r_LP':>6}{'r_Ch':>6}{'r_Q5':>6}{'r_HA':>6} | psi2 psi3 | homog p"
    print(hdr)
    for f, e in R["fields"].items():
        ha = e.get("huggins_alho", {})
        q = e.get("stratified_doc_length_quintiles", {})
        band = {b["psi"]: b for b in e["dependence_band"]}
        hp = e["homogeneity_across_documents"] or {"p": float("nan")}
        print(f"{f:<22}{e['n1']:>6}{e['n2']:>6}{e['m']:>5} | "
              f"{e['pooled_LP']['N_hat']:>7.0f}{e['pooled_Chapman']['N_hat']:>7.0f}{q.get('N_hat', float('nan')):>7.0f}{ha.get('N_hat', float('nan')):>7.0f} | "
              f"{e['pooled_LP']['recall']:>6.3f}{e['pooled_Chapman']['recall']:>6.3f}{q.get('recall', float('nan')):>6.3f}{ha.get('recall', float('nan')):>6.3f} | "
              f"{band[2.0]['recall']:.3f} {band[3.0]['recall']:.3f} | {hp['p']:.2g}")
    print("\nbootstrap 95% CI on recall (documents resampled):")
    for f, e in R["fields"].items():
        b = e.get("bootstrap_recall_ci95", {})
        print(f"  {f:<22}" + "  ".join(f"{k} {v['ci95']}" for k, v in b.items()))
    print("\nHuggins-Alho coefficients (logit capture probability):")
    for f, e in R["fields"].items():
        ha = e.get("huggins_alho")
        if ha:
            print(f"  {f:<22}{ha['beta']}  converged={ha['converged']}")


if __name__ == "__main__":
    main()
