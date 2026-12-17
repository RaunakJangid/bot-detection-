"""P2 review items: (a) quota sensitivity (quota size and window length), (b) displacement of genuine corrections when
an attacker fills the quota. CPU only, existing predictions; streams and attack exactly as scripts/88.

Rule: moving threshold (scripts/85) plus a quota of at most q escalations among the previous W flows (scripts/88
quota(), parameters varied). Grid: share bound q/W in {5, 10, 15, 20}% at W = 300, and W in {100, 300, 1,000, 3,000}
at q/W = 10%. Attack: none, and injection ratio 1 and 3.2, spread and burst (scripts/88 draws).
Per setting, seed, rule, attack: escalated share; worst 1,000-flow block share and its capacity ratio (batch 256);
macro-F1 on genuine flows; correctable genuine flows (student wrong, large model right) that reach the large model,
as a share of all correctable genuine flows ("corrections kept").
Output: outputs_v5/p2/quota_sweep.json."""
import importlib.util
import json
from pathlib import Path

import numpy as np

OUT = Path("D:/shield_run/outputs_v5/p2")
_l = lambda f: (lambda s: (s.loader.exec_module(m := importlib.util.module_from_spec(s)), m)[1])(
    importlib.util.spec_from_file_location(f[:-3], Path(__file__).with_name(f)))
m85, m88 = _l("85_p2v4_cap_quality.py"), _l("88_p2v4_escalation_attack.py")
GRID = [(15, 300), (30, 300), (45, 300), (60, 300), (10, 100), (100, 1000), (300, 3000)]
ATT = [(0.0, "none"), (1.0, "spread"), (1.0, "burst"), (3.2, "spread"), (3.2, "burst")]


def main():
    from shield.utils.config import Paths
    P = Paths(False); T = json.load(open(OUT / "throughput_v4.json"))
    cost = {"ciciomt_category": ("ciciomt_category", "teacher"), "ciciomt_attack": ("ciciomt_attack", "teacher"),
            "iot23_1-1": ("iot23_capture_shift", "ensemble")}
    rows = []
    for st, seed, (y, pe, ps, Hv, Ht) in m88.streams(P):
        ck, ex = cost[st]; ms, mt = T[ck]["256"]["student_fp32"]["throughput"], T[ck]["256"][ex]["throughput"]
        ratio = lambda e: (1 / ms + 0.10 / mt) / (1 / ms + e / mt)
        tv = np.quantile(Hv, 0.9); n = len(y); top = np.flatnonzero(Ht >= np.quantile(Ht, 0.9))
        G = (ps != y) & (pe == y)
        for rho, pattern in ATT:
            if rho == 0:
                H, mask = Ht, np.zeros(n, bool)
            else:
                rng = np.random.default_rng(1000 * seed + int(100 * rho) + (pattern == "burst"))
                k = int(round(rho * n)); src = rng.choice(top, k, replace=True); mask = m88.inject(n, k, pattern, rng)
                H = np.empty(n + k); H[~mask] = Ht; H[mask] = Ht[src]
            g = ~mask
            for q, W in GRID:
                esc = m88.quota(H, tv, q=q, w=W); blk = max(m85.blocks(esc)); eg = esc[g]
                rows.append({"setting": st, "seed": seed, "attack": rho, "pattern": pattern, "q": q, "W": W,
                             "e": float(esc.mean()), "block_max": blk, "ratio_worst": ratio(blk),
                             "f1_genuine": m85.mf1(y, np.where(eg, pe, ps)),
                             "corrections_kept": float((eg & G).sum() / max(1, G.sum())),
                             "genuine_escalated": float(eg.mean())})
        print(st, seed, "done", flush=True)
    summ = {}
    for key in sorted({(r["setting"], r["attack"], r["pattern"], r["q"], r["W"]) for r in rows}):
        R = [r for r in rows if (r["setting"], r["attack"], r["pattern"], r["q"], r["W"]) == key]
        summ["|".join(map(str, key))] = {k: float(np.median([r[k] for r in R])) for k in
                                         ("e", "block_max", "ratio_worst", "f1_genuine", "corrections_kept", "genuine_escalated")}
    json.dump({"rows": rows, "summary": summ}, open(OUT / "quota_sweep.json", "w"), indent=1)
    for k, v in summ.items():
        if "|0.0|" in k or "|3.2|spread" in k:
            print(k, {a: round(b, 3) for a, b in v.items()})


if __name__ == "__main__":
    main()
