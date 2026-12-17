"""P2 review item (Pre-Submission Review, Table XI): SA alone on the under-shift benchmark. No new runs.

scripts/94 (X13) already ran SA (30 runs x 20,000 evaluations, anytime checkpoint at 1,000) on every one of the 52
under-shift instances of the ablation (scripts/106), at the same controller count k. This repeats the analysis of
scripts/106 exactly (same F_ref = best feasible value of any run of X13 or the ablation, infeasible final = 2,
Wilcoxon of the full method vs each variant, Holm over the family), with SA added as a sixth comparison, so the Holm
family now has 6 members. Output: outputs_v5/p2/ablation_shift_stats_with_sa.json (ablation_shift_stats.json unchanged)."""
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

OUT = Path("D:/shield_run/outputs_v5/p2")
_l = lambda f: (lambda s: (s.loader.exec_module(m := importlib.util.module_from_spec(s)), m)[1])(
    importlib.util.spec_from_file_location(f[:-3], Path(__file__).with_name(f)))


def main():
    m105 = _l("105_p2v4_ehoaco_ablation.py")
    VARIANTS = list(m105.VARIANTS) + ["sa"]
    R = [json.loads(l) for l in open(OUT / "ablation_shift_runs.jsonl")]
    X13 = [json.loads(l) for l in open(OUT / "shift_search_runs.jsonl")]
    key = lambda r: (r["topology"], r["rho"], r["seed"], r["scen"])
    kk = {key(r): r["k"] for r in R}
    SA = [r for r in X13 if r["alg"] == "sa" and key(r) in kk and r["k"] == kk[key(r)]]
    fref = defaultdict(lambda: np.inf)
    for r in R + X13:
        if r["feasible"]:
            fref[key(r)] = min(fref[key(r)], r["F"])
    out = {}
    for b in (None, 1000):
        acc = defaultdict(list)
        for r in R + SA:
            i = key(r)
            if not np.isfinite(fref[i]):
                continue
            if b is None:
                acc[(i, r["alg"])].append(r["F"] / fref[i] if r["feasible"] else 2.0)
            elif (r["anytime"] or {}).get(str(b)) is not None:
                acc[(i, r["alg"])].append(r["anytime"][str(b)] / fref[i])
        inst = [i for i in sorted({i for i, a in acc}) if all(acc[(i, a)] for a in VARIANTS)]
        M = np.array([[np.mean(acc[(i, a)]) for a in VARIANTS] for i in inst])
        res = {"n_instances": len(inst), "sa_runs_per_instance": sorted({len(acc[(i, 'sa')]) for i in inst}),
               "mean_ratio": {a: float(M[:, j].mean()) for j, a in enumerate(VARIANTS)},
               "friedman_p": float(friedmanchisquare(*M.T).pvalue)}
        pw = []
        for j, a in enumerate(VARIANTS[1:], start=1):
            x, y = M[:, 0], M[:, j]; d = x - y
            p = float(wilcoxon(x, y).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
            pw.append([a, int((d < -1e-12).sum()), int((d > 1e-12).sum()), p, float(np.median(d))])
        order = np.argsort([x[3] for x in pw]); adj = [0.0] * len(pw); run_ = 0.0
        for n_, idx in enumerate(order):
            run_ = max(run_, min(1.0, (len(pw) - n_) * pw[idx][3])); adj[idx] = run_
        res["full_vs"] = {x[0]: {"full_better": x[1], "full_worse": x[2], "median_diff": x[4], "p": x[3], "p_holm": adj[n]}
                          for n, x in enumerate(pw)}
        out["full" if b is None else str(b)] = res
        print("budget", "full" if b is None else b, "n", len(inst), res["sa_runs_per_instance"])
        for a, t in res["full_vs"].items():
            print(f"   full vs {a:15s} better {t['full_better']:2d} worse {t['full_worse']:2d} p_holm {t['p_holm']:.2g}")
    json.dump(out, open(OUT / "ablation_shift_stats_with_sa.json", "w"), indent=1)


if __name__ == "__main__":
    main()
