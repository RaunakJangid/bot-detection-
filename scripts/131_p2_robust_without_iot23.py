"""P2 review item: robust controller counts WITHOUT the IoT-23 stress share (Pre-Submission Review 2.1).

Robust plan of scripts/84/87 (beta = 0): the placement must hold for every (planning load draw, capacity scenario).
With closest assignment the controller loads depend only on the controller set and the load draw, so a plan holds
for every capacity scenario iff it holds for the smallest one: the robust count equals the Killi-Rao capacity ILP
with U = U0 x min ratio over the scenarios and the 10 planning load draws. Computed for
  all       every no-bound scenario of robust_placement.json (sanity check: must equal robust_final.json),
  no_iot23  only the CICIoMT2024 6-class and 19-class shifted shares (IoT-23 1-1 stress share removed),
and the same two variants for the moving-threshold blocks (cap_robust). Held-out check as scripts/87: load draws
10-109 x every scenario of the variant.
Feasibility version of the ILP as scripts/87 (zero objective, solver status recorded): p = LB, LB+1, ... until a
feasible plan; status 2 proves a p infeasible, a time limit leaves it open (then the count is a [LB, UB] range).
v1 (2026-12-17) ran all networks in one process and died with MemoryError on GEANT; v2 runs one network per
process (--one NET) and saves outputs_v5/p2/robust_no_iot23_parts/<NET>.json; without --one it merges the parts.
Output: outputs_v5/p2/robust_no_iot23.json."""
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import milp as _milp

from shield.utils.config import Paths

OUT = Path("D:/shield_run/outputs_v5/p2")
PARTS = OUT / "robust_no_iot23_parts"; PARTS.mkdir(exist_ok=True)
TL = 3600
LAST = {}


def _load(name):
    s = importlib.util.spec_from_file_location(name[:-3].replace("-", "_"), Path(__file__).with_name(name))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


m84, m86, kr = _load("84_p2v4_robust_placement.py"), _load("86_p2v4_robust_bounds.py"), _load("57_killi_rao.py")


def _feas(c, **kw):                                   # zero objective: stop at the first feasible point (as scripts/87)
    kw["options"] = {**kw.get("options", {}), "time_limit": TL}
    res = _milp(np.zeros_like(c), **kw); LAST["status"] = int(res.status)
    return res


m84.milp = _feas


def robust_count(D, Ls, Umin):
    lb0 = max(m84.K, math.ceil(max(m84.K * L.sum() / Umin for L in Ls) - 1e-9))
    lb, steps = lb0, []
    for p in range(lb0, len(D)):
        t = time.time(); LAST.clear(); res = m84.milp_cc(D, Ls, [Umin] * len(Ls), p, 0.0)
        st = LAST.get("status"); ok = res is not None and st == 0
        steps.append({"p": p, "status": st, "feasible": ok, "seconds": round(time.time() - t, 1)})
        print("   ", steps[-1], flush=True)
        if ok:
            return {"lb": lb, "ub": p, "exact": lb == p, "C": res["C"], "steps": steps}
        if st == 2 and lb == p:
            lb = p + 1                               # proven infeasible: the lower bound moves up
    return {"lb": lb, "ub": None, "exact": False, "steps": steps}


def one(nm):
    R = json.load(open(OUT / "robust_placement.json"))["scenarios"]
    F = json.load(open(OUT / "robust_final.json"))
    U0 = m86.U0
    variants = {}
    for kind, key in (("robust", "nocap"), ("cap_robust", "cap")):
        variants[(kind, "all")] = [r for _, _, r in R[key]]
        variants[(kind, "no_iot23")] = [r for st, _, r in R[key] if not st.startswith("iot23")]
    D, _ = kr.instance(nm, Paths(False)); n = len(D)
    Lp, Lt = m84.loads(n, range(10)), m84.loads(n, range(10, 110)); out = {}
    for (kind, var), ratios in variants.items():
        print(nm, kind, var, flush=True)
        res = robust_count(D, Lp, U0 * min(ratios))
        Us = [U0 * r for r in ratios]
        if res.get("C"):
            C = np.asarray(res["C"])
            res["heldout_overload"] = m86.violated(D, C, Lt, Us) / (len(Lt) * len(Us))
            res["heldout_overload_U0"] = m86.violated(D, C, Lt, [U0]) / len(Lt)
        pub = F[nm].get(kind, {})
        res.update(min_ratio=min(ratios), n_scenarios=len(ratios), published_lb=pub.get("lb"), published_ub=pub.get("ub"))
        out[f"{kind}|{var}"] = res
        print(nm, kind, var, "count", res["lb"], "to", res["ub"], "exact", res["exact"], "| published",
              res["published_lb"], "to", res["published_ub"], flush=True)
    json.dump(out, open(PARTS / f"{nm}.json", "w"), indent=1)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        return one(sys.argv[2])
    out = {nm: json.load(open(PARTS / f"{nm}.json")) for nm in ("AttMpls", "Geant2012", "Surfnet")}
    json.dump(out, open(OUT / "robust_no_iot23.json", "w"), indent=1)
    for nm, v in out.items():
        for k, r in v.items():
            print(nm, k, r["lb"], r["ub"], r["exact"], "published", r["published_lb"], r["published_ub"],
                  "held-out", round(r.get("heldout_overload", float("nan")), 3))


if __name__ == "__main__":
    main()
