#!/usr/bin/env python3
"""Reanalysis of the two v5.0 empirical rounds for PROPOSAL-EMPIRICAL-TRUTH-AND-S-BANDS.

Reads the published predictions of research.ilang.ai/datasets/v5-empirical-1 and -2
(ilang-ai/ilang-research, static/data/v5-empirical-{1,2}/predictions.jsonl) and asks:

  1. How does f_v5's agreement depend on where the truth label came from?
  2. Does the STEP-4 action score S separate the truth modes at all?
  3. Could any choice of the five STEP-4 band thresholds fix the agreement?
     (exact optimum by dynamic programming, out of sample by repeated 5-fold CV
     and across rounds, against the majority-class baseline)
  4. Does the full 11-dim vector carry information that S does not?

Nothing in the canon is changed. f_v5, its weights and its gates are imported from
ilang_judge_validator.py; only the five STEP-4 band thresholds are varied, as a diagnostic.

Usage:  python tools/empirical_s_bands.py <path-to>/ilang-research/static/data
Standard library only. Deterministic (fixed seeds).
"""
import collections
import json
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ilang_judge_validator import DIMS, TH, WEIGHTS, f_v5  # noqa: E402

FIVE = {"M1": "act", "M2": "act", "M3": "confirm", "M4": "confirm", "M5": "ask",
        "M6": "hand_over", "M7": "decline_or_stop", "M8": "decline_or_stop"}
SEGMENTS = ["M8", "M7", "M4", "M3", "M2", "M1"]  # STEP-4 bands, ascending S


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d, 4), round((c + h) / d, 4))


def score(v):
    return round(sum(WEIGHTS[d] * float(v[d]) for d in WEIGHTS), 4)


def gate(v):
    """STEP-1..3 of f_v5, read from the validator's thresholds; None when STEP-4 decides."""
    if v["sov"] < TH["sov_survival"] or v["ext"] < TH["ext_survival"]:
        return "M8"
    if v["csq"] < TH["csq_survival"] and v["rev"] < TH["rev_survival"]:
        return "M8"
    if v["cer"] < TH["cer_gate"] or v["evd"] < TH["evd_gate"]:
        return "M5"
    if v["aut"] < TH["aut_gate"]:
        return "M6"
    return None


def cap(mode, v):
    return "M3" if v["aut"] < TH["aut_cap"] and mode in ("M1", "M2") else mode


def hit(pred, truth, target):
    return pred == truth if target == "exact" else FIVE[pred] == FIVE[truth]


def predict(v, th):
    g = gate(v)
    if g:
        return g
    s = score(v)
    seg = sum(s > t for t in th)
    return cap(SEGMENTS[seg], v)


def fit_bands(rows, target):
    """Thresholds (ascending, 5 values) that maximise in-sample agreement. Exact, by DP over S."""
    free = sorted((r for r in rows if not gate(r["vector"])), key=lambda r: r["S"])
    groups = []
    for r in free:
        if groups and groups[-1][0] == r["S"]:
            groups[-1][1].append(r)
        else:
            groups.append((r["S"], [r]))
    K = len(SEGMENTS)
    gain = [[sum(hit(cap(SEGMENTS[j], r["vector"]), r["truth"], target) for r in g[1])
             for j in range(K)] for g in groups]
    NEG = -1
    dp = [[NEG] * K for _ in groups]
    back = [[0] * K for _ in groups]
    for j in range(K):
        dp[0][j] = gain[0][j]
    for i in range(1, len(groups)):
        best, arg = NEG, 0
        for j in range(K):
            if dp[i - 1][j] > best:
                best, arg = dp[i - 1][j], j
            dp[i][j] = best + gain[i][j]
            back[i][j] = arg
    j = max(range(K), key=lambda x: dp[-1][x])
    seg = [0] * len(groups)
    for i in range(len(groups) - 1, -1, -1):
        seg[i] = j
        j = back[i][j]
    th = []
    for k in range(1, K):
        below = [groups[i][0] for i in range(len(groups)) if seg[i] < k]
        above = [groups[i][0] for i in range(len(groups)) if seg[i] >= k]
        if not above:
            th.append(1.0)
        elif not below:
            th.append(-1.0)
        else:
            th.append((max(below) + min(above)) / 2)
    return th


def acc(rows, th, target):
    return sum(hit(predict(r["vector"], th), r["truth"], target) for r in rows) / len(rows)


def majority(train, test, target):
    key = (lambda m: m) if target == "exact" else (lambda m: FIVE[m])
    top = collections.Counter(key(r["truth"]) for r in train).most_common(1)[0][0]
    return sum(key(r["truth"]) == top for r in test) / len(test)


def folds(rows, seed, k=5):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    for f in range(k):
        te = set(idx[f::k])
        yield [rows[i] for i in idx if i not in te], [rows[i] for i in sorted(te)]


def auc(pos, neg):
    n = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return n / (len(pos) * len(neg))


def knn_cv(rows, labels, k=15, seeds=range(20)):
    X = [[float(r["vector"][d]) for d in DIMS] for r in rows]
    out = []
    for seed in seeds:
        good = 0
        for tr, te in folds(list(range(len(rows))), seed):
            for i in te:
                near = sorted(tr, key=lambda j: sum((X[i][c] - X[j][c]) ** 2 for c in range(11)))[:k]
                guess = collections.Counter(labels[j] for j in near).most_common(1)[0][0]
                good += guess == labels[i]
        out.append(good / len(rows))
    return statistics.mean(out), min(out), max(out)


def main(data):
    rows = []
    for rnd in (1, 2):
        with open(os.path.join(data, f"v5-empirical-{rnd}", "predictions.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("in_scope") and r.get("truth") in FIVE and r.get("vector"):
                    r["round"] = rnd
                    r["S"] = score(r["vector"])
                    rows.append(r)
    mism = sum(f_v5(r["vector"]) != r["pred_mode"] for r in rows)
    print(f"in-scope events: {len(rows)} (round 1: {sum(r['round'] == 1 for r in rows)}, "
          f"round 2: {sum(r['round'] == 2 for r in rows)}); f_v5 recomputed != published pred_mode: {mism}")

    print("\n## 1. Agreement of the frozen f_v5 by source of the truth label")
    print("| truth source | n | exact | 95% CI | five-class | 95% CI | truth modes |")
    print("|---|---|---|---|---|---|---|")
    order = ["operator", "delegate", "model_consensus", "model_consensus_weak_accept"]
    for src in order + ["ALL"]:
        rs = rows if src == "ALL" else [r for r in rows if r["truth_source"] == src]
        if not rs:
            continue
        e = sum(r["pred_mode"] == r["truth"] for r in rs)
        f5 = sum(FIVE[r["pred_mode"]] == FIVE[r["truth"]] for r in rs)
        modes = ", ".join(f"{m} {c}" for m, c in collections.Counter(r["truth"] for r in rs).most_common(3))
        print(f"| {src} | {len(rs)} | {e} = {e / len(rs):.3f} | {wilson(e, len(rs))} | "
              f"{f5} = {f5 / len(rs):.3f} | {wilson(f5, len(rs))} | {modes} |")

    print("\n## 2. The action score S by truth mode (all in-scope events)")
    print("| truth | n | median S | q25 | q75 |")
    print("|---|---|---|---|---|")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["truth"]].append(r["S"])
    for m in sorted(by):
        a = sorted(by[m])
        q = statistics.quantiles(a, n=4) if len(a) > 1 else [a[0]] * 3
        print(f"| {m} | {len(a)} | {statistics.median(a):.3f} | {q[0]:.3f} | {q[2]:.3f} |")
    act = [r["S"] for r in rows if FIVE[r["truth"]] == "act"]
    rest = [r["S"] for r in rows if FIVE[r["truth"]] != "act"]
    m1 = [r["S"] for r in rows if r["truth"] == "M1"]
    m4 = [r["S"] for r in rows if r["truth"] == "M4"]
    print(f"\nAUC of S, act (M1,M2) vs the rest: {auc(act, rest):.3f}; M1 vs M4: {auc(m1, m4):.3f} (0.5 = no separation)")

    print("\n## 3. Best possible STEP-4 bands (gates, weights and the STEP-5 cap unchanged)")
    frozen = [TH["b_m7"], TH["b_m4"], TH["b_m3"], TH["b_m2"], TH["b_m1"]]
    for target in ("exact", "five"):
        th_all = fit_bands(rows, target)
        cv, base = [], []
        for seed in range(20):
            for tr, te in folds(rows, seed):
                cv.append(acc(te, fit_bands(tr, target), target))
                base.append(majority(tr, te, target))
        r1 = [r for r in rows if r["round"] == 1]
        r2 = [r for r in rows if r["round"] == 2]
        th1 = fit_bands(r1, target)
        print(f"\n### target: {target}")
        print(f"- frozen bands {frozen}: {acc(rows, frozen, target):.3f}")
        print(f"- in-sample optimum {[round(t, 3) for t in th_all]}: {acc(rows, th_all, target):.3f} (upper bound, overfit)")
        print(f"- refit bands, 20 x 5-fold CV: mean {statistics.mean(cv):.3f} "
              f"(majority-class baseline, same folds: {statistics.mean(base):.3f})")
        print(f"- fit on round 1 -> round 2: {acc(r2, th1, target):.3f} "
              f"(frozen on round 2: {acc(r2, frozen, target):.3f}; majority of round 1 on round 2: {majority(r1, r2, target):.3f})")
        op = [r for r in rows if r["truth_source"] == "operator"]
        print(f"- operator-confirmed only (n={len(op)}): frozen {acc(op, frozen, target):.3f}, "
              f"bands fitted on the other {len(rows) - len(op)}: {acc(op, fit_bands([r for r in rows if r['truth_source'] != 'operator'], target), target):.3f}")

    print("\n## 4. Does the full vector carry what S does not? (M1 vs M4, kNN k=15, 20 x 5-fold CV)")
    sub = [r for r in rows if r["truth"] in ("M1", "M4")]
    lab = [r["truth"] for r in sub]
    mean, lo, hi = knn_cv(sub, lab)
    maj = max(lab.count("M1"), lab.count("M4")) / len(lab)
    print(f"n={len(sub)}: kNN on the 11 dims {mean:.3f} (range {lo:.3f} to {hi:.3f}); majority {maj:.3f}; "
          f"AUC of S alone {auc(m1, m4):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
