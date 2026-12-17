"""SHIELD student (SHAP-selected features + distillation) vs plain small MLP (all features, no distillation).

Same student architecture family; 'scratch_all' = the plain small MLP trained on all features with hard labels.
Paired by seed (5 seeds on main tasks, 3 on cross-dataset tasks). Output: outputs_v5/shield_vs_mlp.json + printout.
Sources: outputs_v2/kd/<task>/<variant>_s<seed>/metrics.json, outputs_v2/latency/latency.json,
outputs_v4/exp12_v4.json + outputs_v4/regime/<setting>.npz (false alarms under shift, per model)."""
import json
import os

import numpy as np
from scipy.stats import ttest_rel

KD = "D:/shield_run/outputs_v2/kd"
OUT = "D:/shield_run/outputs_v5/shield_vs_mlp.json"
TASKS = ["ciciomt_binary", "ciciomt_category", "ciciomt_attack", "ciciot_binary", "ciciot_family", "ciciot_class34",
         "botiot_binary", "botiot_category", "xciciomt_binary", "xciciomt_shared5", "xciciot_binary", "xciciot_shared5"]


def load(t, v):
    out = {}
    for s in range(5):
        f = f"{KD}/{t}/{v}_s{s}/metrics.json"
        if os.path.exists(f):
            out[s] = json.load(open(f))
    return out


def benign_recall(m):
    pc = m["per_class"]
    k = next(c for c in pc if c.lower() in ("benign", "normal", "benigntraffic"))
    return pc[k]["recall"]


METRICS = {
    "accuracy": lambda m: m["test"]["accuracy"],
    "macro_f1": lambda m: m["test"]["macro_f1"],
    "weighted_f1": lambda m: m["test"]["weighted_f1"],
    "mcc": lambda m: m["test"]["mcc"],
    "roc_auc": lambda m: m["test"].get("roc_auc"),
    "benign_fpr_in_distribution": lambda m: 1 - benign_recall(m["test"]),
    "int8_macro_f1": lambda m: m["test_int8"]["macro_f1"],
    "int8_drop_macro_f1": lambda m: m["test"]["macro_f1"] - m["test_int8"]["macro_f1"],
    "train_seconds": lambda m: m.get("train_seconds"),
}
res = {"tasks": {}}
for t in TASKS:
    a, b = load(t, "shield"), load(t, "scratch_all")
    seeds = sorted(set(a) & set(b))
    row = {"seeds": len(seeds), "features": [a[seeds[0]]["k"], b[seeds[0]]["k"]],
           "params": [a[seeds[0]]["params"], b[seeds[0]]["params"]], "metrics": {}}
    for name, f in METRICS.items():
        xa = [f(a[s]) for s in seeds]; xb = [f(b[s]) for s in seeds]
        if any(v is None for v in xa + xb):
            continue
        xa, xb = np.array(xa, float), np.array(xb, float)
        p = float(ttest_rel(xa, xb).pvalue) if np.any(xa != xb) else 1.0
        row["metrics"][name] = {"shield_mean": float(xa.mean()), "shield_sd": float(xa.std(ddof=1)),
                                "mlp_mean": float(xb.mean()), "mlp_sd": float(xb.std(ddof=1)),
                                "diff_mean": float((xa - xb).mean()), "shield_higher": int((xa > xb).sum()),
                                "p_paired_t": p}
    res["tasks"][t] = row

# PC speed and size (one measurement per task, seed 0)
L = json.load(open("D:/shield_run/outputs_v2/latency/latency.json"))
res["pc_speed"] = {t: {m: {k: L[t][m][k] for k in ("n_features", "size_kb", "flops", "latency_b1_ms", "throughput_b256")}
                       for m in ("shield", "scratch_all", "teacher")} for t in L if "shield" in L[t]}

# false alarms under shift (lab 1% threshold) and after Step 1, per model family
E = json.load(open("D:/shield_run/outputs_v4/exp12_v4.json"))
shift = {}
for st in E:
    f = f"D:/shield_run/outputs_v4/regime/{st}.npz"
    if not os.path.exists(f) or st == "real_home":
        continue
    names = [str(x) for x in np.load(f, allow_pickle=True)["models"]]
    pm = E[st]["per_model"]
    fam = lambda n: n.rsplit("_s", 1)[0]
    d = {}
    for want in ("shield", "scratch_all"):
        idx = [i for i, n in enumerate(names) if fam(n) == want]
        if idx:
            d[want] = {k: [pm[k][i] for i in idx] for k in ("fpr_lab", "fpr_com", "rec_lab", "rec_com")}
    if len(d) == 2:
        shift[st] = d
res["shift"] = shift
json.dump(res, open(OUT, "w"), indent=1)

pr = lambda v, sc=100, d=2: f"{sc * v:.{d}f}"
print("task | feat | params | metric: SHIELD vs MLP (mean, SHIELD higher in n/seeds, p)")
for t, r in res["tasks"].items():
    print(f"\n{t}  features {r['features'][0]} vs {r['features'][1]}  params {r['params'][0]:,} vs {r['params'][1]:,}  "
          f"seeds {r['seeds']}")
    for n, m in r["metrics"].items():
        sc = 1 if n == "train_seconds" else 100
        print(f"   {n:28s} {pr(m['shield_mean'], sc)} vs {pr(m['mlp_mean'], sc)}  diff {pr(m['diff_mean'], sc)}  "
              f"higher {m['shield_higher']}/{r['seeds']}  p {m['p_paired_t']:.3f}")
print("\nPC speed (batch 1 latency ms, size KB, throughput b256/s):")
for t, v in res["pc_speed"].items():
    s, b = v["shield"], v["scratch_all"]
    print(f"   {t:18s} {s['latency_b1_ms']:.4f} vs {b['latency_b1_ms']:.4f} ms | {s['size_kb']:.1f} vs {b['size_kb']:.1f} KB"
          f" | {s['throughput_b256']:,.0f} vs {b['throughput_b256']:,.0f} /s | flops {s['flops']:,} vs {b['flops']:,}")
print("\nUnder shift, lab 1% threshold -> FPR median (SHIELD vs MLP), after Step 1, recall:")
for st, d in shift.items():
    a, b = d["shield"], d["scratch_all"]
    md = lambda x: float(np.median(x))
    print(f"   {st[-40:]:40s} lab FPR {pr(md(a['fpr_lab']))} vs {pr(md(b['fpr_lab']))} | Step1 FPR {pr(md(a['fpr_com']))} vs "
          f"{pr(md(b['fpr_com']))} | lab recall {pr(md(a['rec_lab']), 100, 1)} vs {pr(md(b['rec_lab']), 100, 1)} "
          f"| Step1 recall {pr(md(a['rec_com']), 100, 1)} vs {pr(md(b['rec_com']), 100, 1)}")
