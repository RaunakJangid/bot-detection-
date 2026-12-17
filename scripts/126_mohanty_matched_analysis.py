"""Analysis of scripts/125 (Mohanty-Sahoo instances). Output: outputs_v5/p2/mohanty_matched/analysis.json.

uncap (their objective, their k): published "Optimal" and published method values against our exact optimum; our
methods' gap to the exact optimum. cap (their Eq. 10 enforced, k = LB .. LB + 4): gap of each method to the ILP
optimum (proven instances) or to the best known value (time-limited ones), hit rate, runtime."""
import importlib.util
import json
from pathlib import Path

import os

import numpy as np

D = Path("D:/shield_run/outputs_v5/p2/mohanty_matched")
s = importlib.util.spec_from_file_location("m125", Path(__file__).with_name("125_mohanty_matched_search.py"))
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
E = {(r["net"], r["K"], r["k"], r["mode"]): r for r in map(json.loads, open(D / "exact.jsonl"))}
SUF = os.environ.get("MOHANTY_SUFFIX", "")          # "_b2000" = their budget
R = [json.loads(l) for l in open(D / f"search_runs{SUF}.jsonl")]
TOL = 1e-6
out = {"uncap": {}, "cap": {}}

# ---- uncap: published vs exact
rows, below = [], []
for K in (2, 3):
    for net in m.NETS:
        for i, k in enumerate(m.KS[K][net]):
            ex = E[(net, K, k, "uncap")]["z"]
            pub = {meth: v[i] for meth, v in m.PUB[K][net].items()}
            rows.append({"net": net, "K": K, "k": k, "exact": ex, **{f"pub_{a}": b for a, b in pub.items()}})
            if pub["Optimal"] < ex - 1e-3:
                below.append((net, K, k, pub["Optimal"], round(ex, 3)))
out["uncap"]["rows"] = rows
out["uncap"]["published_optimal_below_exact"] = below
out["uncap"]["published_optimal_equal_exact"] = [(r["net"], r["K"], r["k"]) for r in rows
                                                 if abs(r["pub_Optimal"] - r["exact"]) < 1e-3]
out["uncap"]["n"] = len(rows)
# their methods: gap to their own Optimal (as they report it)
pg = {}
for meth in ("SA", "EGA", "PSO", "HPSOSA/GWO"):
    g = [100 * (r[f"pub_{meth}"] - r["pub_Optimal"]) / r["pub_Optimal"] for r in rows]
    pg[meth] = {"mean_gap_pct": float(np.mean(g)), "max_gap_pct": float(np.max(g)),
                "hit_pct": float(100 * np.mean([abs(x) < 1e-6 for x in g]))}
out["uncap"]["published_gap_to_their_optimal"] = pg


def method_stats(mode, ref_key):
    st = {}
    for a in m.ALGS:
        rr = [r for r in R if r["mode"] == mode and r["alg"] == a]
        gaps, hits, secs, feas = [], [], [], []
        for r in rr:
            ref = ref_key(r)
            if ref is None:
                continue
            ok = r["z"] < 1e3                                   # penalty values (>= 1e3) mean over capacity
            feas.append(ok); hits.append(r["z"] <= ref + TOL); secs.append(r["seconds"])
            if ok:
                gaps.append(100 * (r["z"] - ref) / ref)
        st[a] = {"runs": len(feas), "feasible_pct": float(100 * np.mean(feas)),
                 "mean_gap_feasible_pct": float(np.mean(gaps)), "max_gap_feasible_pct": float(np.max(gaps)),
                 "hit_pct": float(100 * np.mean(hits)), "median_s": float(np.median(secs))}
    return st


out["uncap"]["ours_gap_to_exact"] = method_stats("uncap", lambda r: E[(r["net"], r["K"], r["k"], "uncap")]["z"])

# ---- cap
best_known = {}
for r in R:
    if r["mode"] == "cap" and r["z"] < 1e3:
        key = (r["net"], r["K"], r["k"])
        best_known[key] = min(best_known.get(key, np.inf), r["z"])
cap_rows, ref = [], {}
for (net, K, k, mode), e in E.items():
    if mode != "cap":
        continue
    key = (net, K, k)
    bk = best_known.get(key)
    z = e.get("z")
    proven = z is not None and e.get("status") == 0
    r_ = z if proven else (min(z, bk) if (z is not None and bk is not None) else (z if z is not None else bk))
    ref[key] = r_
    cap_rows.append({"net": net, "K": K, "k": k, "lb_k": e["min_k_lower_bound"], "ilp_z": z, "ilp_status": e.get("status"),
                     "ilp_bound": e.get("bound"), "ilp_s": e["seconds"], "proven": proven, "best_search": bk,
                     "feasible_found": r_ is not None})
out["cap"]["rows"] = sorted(cap_rows, key=lambda x: (x["K"], x["net"], x["k"]))
out["cap"]["n"], out["cap"]["n_proven"] = len(cap_rows), sum(x["proven"] for x in cap_rows)
out["cap"]["ilp_median_s_proven"] = float(np.median([x["ilp_s"] for x in cap_rows if x["proven"]]))
out["cap"]["ours_gap_proven"] = method_stats("cap", lambda r: ref[(r["net"], r["K"], r["k"])]
                                             if E[(r["net"], r["K"], r["k"], "cap")].get("status") == 0 else None)
out["cap"]["ours_gap_best_known_all"] = method_stats("cap", lambda r: ref.get((r["net"], r["K"], r["k"])))
# do their published k values admit any capacity-feasible plan?
infeas = []
for K in (2, 3):
    for net in m.NETS:
        lb = max(x["lb_k"] for x in cap_rows if x["net"] == net and x["K"] == K)
        bad = [k for k in m.KS[K][net] if k < lb]
        infeas.append({"net": net, "K": K, "lb_k": lb, "published_k": list(m.KS[K][net]), "published_k_below_lb": bad})
out["cap"]["published_k_vs_capacity_lb"] = infeas
json.dump(out, open(D / f"analysis{SUF}.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out["uncap"].items() if k != "rows"}, indent=1, default=float))
print(json.dumps({k: v for k, v in out["cap"].items() if k != "rows"}, indent=1, default=float))
