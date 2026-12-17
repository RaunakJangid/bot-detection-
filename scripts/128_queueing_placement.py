"""P2 strengthening E1: load-dependent queueing delay (Noda et al., IEEE TNSM 2023) with the detector-derived controller
rate. CPU only. Output: outputs_v5/p2/queueing/runs.jsonl (+ summary.json from --analyse).

Noda et al. bound the flow-setup time of every switch: 2 x propagation + 1 / (zeta_j - alpha_j) <= delta_t (M/M/1
sojourn, their Eqs. 1-3), linearised as alpha_j <= zeta_j - 1 / (delta_t - 2 x prop_ij) (their Eqs. 13-16), with a
FIXED controller processing rate zeta_j. Here zeta = zeta0 x r(e): r(e) = mu_c(e) / mu_c(0.10), the measured capacity
ratio of the cascade at escalation share e (outputs_v5/p2/capacity_v4.json, batch 1 and batch 256).

Placement model (ILP, HiGHS): minimise the number of controllers; every switch gets K = 2 distinct controllers
(primary, backup; free assignment as in Noda, not closest); the load of a controller counts every switch that uses it
at any level (the conservative single-failure capacity of Killi and Rao, Eq. 8; Noda instead enumerate failure
patterns, which needs n^3 products); for every switch assigned to controller j the delay rule above must hold.
Instances: AT&T (AttMpls), GEANT (Geant2012), SURFNET (Surfnet) as in scripts/57 (great-circle, 2e5 km/s), 5 load
draws. Two load scales: 'kr' = Killi-Rao loads U(100k, 400k) pps; 'noda' = Noda case-2 loads U(100, 300) pps (the sojourn
term matters at this scale). zeta0 = total load / (rho x 4), rho in {0.5, 0.7, 0.9} (P2 Model A convention, 4
reference controllers; Killi-Rao's own U makes capacity non-binding, delay alone sets k).
delta_t = delta_min + m x median round trip, m in {0.5, 1, 2}, delta_min = smallest delay at which every switch
reaches 2 nodes (the scales differ: median round trip 17.6 ms AT&T, 14.6 GEANT, 1.05 SURFNET). 3 load draws, 300 s
HiGHS limit per ILP (status and dual bound recorded).
Per instance: k(r) for r = 1 (plan, e = 10%) and every measured ratio; the r = 1 plan is then evaluated at every r
(normal operation and worst single controller failure): share of switches whose flow-setup time exceeds delta_t
(infinite when alpha >= zeta). Quota: the worst 1,000-flow block under the quota and the strongest flooding attack
keeps r >= 1.016 (outputs_v5/p2/escalation_attack.json), so the r = 1 plan holds; recorded in the summary.
Usage: 128_queueing_placement.py [workers] | --analyse"""
import importlib.util
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

OUT = Path("D:/shield_run/outputs_v5/p2/queueing"); OUT.mkdir(parents=True, exist_ok=True)
RUNS = OUT / "runs.jsonl"
TOPOS = ("AttMpls", "Geant2012", "Surfnet")
SCALES = {"kr": (100e3, 400e3), "noda": (100.0, 300.0)}
RHOS = (0.5, 0.7, 0.9)                              # total load = rho x K_REF x zeta0 (P2 Model A convention)
K_REF = 4
MULTS = (0.5, 1.0, 2.0)
SEEDS = range(3)
K = 2
TIME_LIMIT = 300


def ratios():
    cap = json.load(open("D:/shield_run/outputs_v5/p2/capacity_v4.json"))["modelb_ratio"]
    return {"plan": 1.0, **{k: float(v) for k, v in cap.items()}}


def topo(name):
    s = importlib.util.spec_from_file_location("m57", Path(__file__).with_name("57_killi_rao.py"))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    from shield.utils.config import Paths
    D, _ = m.instance(name, Paths(False))
    return D                                         # one-way ms


def loads(n, scale, seed, rho):
    lo, hi = SCALES[scale]
    L = np.random.default_rng(1000 * seed + n).uniform(lo, hi, n)
    return L, L.sum() / (rho * K_REF)


def delta_min(D):
    return float(np.max(2 * np.sort(D, 1)[:, K - 1]))


def delta_t(D, m):
    """delta_min (every switch reaches 2 nodes) + m x median round trip: scale-free across AT&T / GEANT / SURFNET."""
    return delta_min(D) + m * float(np.median(2 * D[np.triu_indices(len(D), 1)]))


def solve(D, L, zeta, dt):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    n = len(D); a = (dt - 2 * D) / 1e3                                   # seconds left for the sojourn
    with np.errstate(divide="ignore"):
        cap = np.where(a > 0, zeta - 1.0 / np.where(a > 0, a, 1), -1.0)  # alpha_j limit if i uses j
    allowed = cap > 0
    if (allowed.sum(1) < K).any():
        return {"status": "infeasible_delay"}
    ir = lambda l, i, j: n + (l * n + i) * n + j
    nv = n + K * n * n; ub = np.ones(nv)
    for l in range(K):
        for i in range(n):
            ub[[ir(l, i, j) for j in np.flatnonzero(~allowed[i])]] = 0
    rows, cols, vals, lo, hi = [], [], [], [], []; r = 0

    def add(cs, vs, a_, b_):
        nonlocal r
        rows.extend([r] * len(cs)); cols.extend(cs); vals.extend(vs); lo.append(a_); hi.append(b_); r += 1

    for i in range(n):
        for l in range(K):
            add([ir(l, i, j) for j in range(n)], [1] * n, 1, 1)
        for j in range(n):
            add([ir(l, i, j) for l in range(K)] + [j], [1] * K + [-1], -np.inf, 0)
    # loads in units of zeta (alpha_j / zeta <= y_j). Delay rule with the smallest valid big-M: alpha_j <= zeta always
    # holds through the capacity row, so alpha_j <= cap_ij + (zeta - cap_ij)(1 - x_ij), x_ij = sum_l r^l_ij; in units
    # of zeta, M_ij = 1 / (a_ij zeta) <= 1. (v1 used M = K sum L, ~2.5e7, and HiGHS returned false optima, see log.)
    Ln = L / zeta; capn = cap / zeta
    for j in range(n):
        cs = [ir(l, i, j) for l in range(K) for i in range(n)]
        add(cs + [j], [Ln[i] for l in range(K) for i in range(n)] + [-1.0], -np.inf, 0)
        for i in np.flatnonzero(allowed[:, j]):
            M = 1.0 - capn[i, j]
            vs = [Ln[i2] for l in range(K) for i2 in range(n)]
            for l in range(K):
                vs[l * n + i] += M
            add(cs, vs, -np.inf, 1.0)                                   # capn + M = 1
    add(list(range(n)), [1] * n, max(K, math.ceil(K * L.sum() / zeta)), np.inf)
    c = np.zeros(nv); c[:n] = 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv))
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(nv), bounds=Bounds(np.zeros(nv), ub),
               options={"time_limit": TIME_LIMIT, "disp": False})
    if res.x is None:
        return {"status": "infeasible" if res.status == 2 else f"none_{res.status}"}
    x = res.x; C = np.flatnonzero(x[:n] > .5).tolist()
    asg = [[int(np.argmax([x[ir(l, i, j)] for j in range(n)])) for i in range(n)] for l in range(K)]
    return {"status": "optimal" if res.status == 0 else f"limit_{res.status}", "k": len(C), "C": C, "assign": asg,
            "bound": float(getattr(res, "mip_dual_bound", float("nan")) or float("nan")),
            "verified": verify(D, L, zeta, dt, C, asg)}


def verify(D, L, zeta, dt, C, asg):
    """hand check in original units: distinct open controllers, conservative load <= zeta, delay rule per switch."""
    n = len(D); a = (dt - 2 * D) / 1e3; A = np.array(asg)
    alpha = sum(np.bincount(A[l], weights=L, minlength=n) for l in range(K))
    for i in range(n):
        if len(set(A[:, i])) < K or any(j not in C for j in A[:, i]):
            return False
        for j in A[:, i]:
            if a[i, j] <= 0 or alpha[j] > zeta - 1 / a[i, j] + 1e-6 * zeta:
                return False
    return bool(alpha[C].max() <= zeta * (1 + 1e-9))


def evaluate(D, L, zeta, dt, C, asg):
    """share of switches over delta_t: normal operation, and the worst single controller failure."""
    n = len(D); prim, back = np.array(asg[0]), np.array(asg[1])

    def viol(use):
        alpha = np.bincount(use, weights=L, minlength=n)
        rem = zeta - alpha[use]
        phi = np.where(rem > 0, 2 * D[np.arange(n), use] + 1e3 / np.where(rem > 0, rem, 1), np.inf)
        return float((phi > dt + 1e-9).mean())

    worst = max(viol(np.where(prim == f, back, prim)) for f in C)
    return viol(prim), worst


def _task(t):
    name, scale, rho, mult, seed, rk, r = t
    D = topo(name); L, z0 = loads(len(D), scale, seed, rho); dt = delta_t(D, mult)
    t0 = time.time(); s = solve(D, L, z0 * r, dt)
    return {"topology": name, "n": len(D), "scale": scale, "rho": rho, "mult": mult, "delta_t_ms": dt, "seed": seed,
            "ratio_key": rk, "ratio": r, "seconds": time.time() - t0, **s}


def analyse():
    R = [json.loads(l) for l in open(RUNS)]
    rat = ratios(); out = {"rows": []}
    idx = {(x["topology"], x["scale"], x["rho"], x["mult"], x["seed"], x["ratio_key"]): x for x in R}
    plans = {(x["topology"], x["scale"], x["rho"], x["mult"], x["seed"]): x for x in R if x["ratio_key"] == "plan" and "k" in x}
    for (name, scale, rho, mult, seed), p in sorted(plans.items()):
        D = topo(name); L, z0 = loads(len(D), scale, seed, rho)
        for rk, r in rat.items():
            q = idx.get((name, scale, rho, mult, seed, rk))
            vn, vf = evaluate(D, L, z0 * r, p["delta_t_ms"], p["C"], p["assign"])
            out["rows"].append({"topology": name, "scale": scale, "rho": rho, "mult": mult, "seed": seed, "ratio_key": rk, "ratio": r,
                                "k_plan": p["k"], "k_needed": q.get("k") if q else None,
                                "status_needed": q["status"] if q else None,
                                "viol_normal": vn, "viol_failure": vf})
    att = json.load(open("D:/shield_run/outputs_v5/p2/escalation_attack.json"))["summary"]
    out["quota_min_ratio_under_attack"] = min(v["ratio_worst_quota"] for v in att.values())
    out["n_runs"] = len(R); out["status_counts"] = {s: sum(x["status"] == s for x in R) for s in {x["status"] for x in R}}
    json.dump(out, open(OUT / "summary.json", "w"), indent=1)
    rows = out["rows"]
    for scale in SCALES:
        for rk in rat:
            S = [x for x in rows if x["scale"] == scale and x["ratio_key"] == rk]
            if not S:
                continue
            kn = [x["k_needed"] - x["k_plan"] for x in S if x["k_needed"] is not None]
            print(f"{scale:5s} {rk:30s} r {rat[rk]:.3f} | extra controllers median {np.median(kn) if kn else 'na'} "
                  f"max {max(kn) if kn else 'na'} | plan infeasible-at-r {sum(x['k_needed'] is None for x in S)}/{len(S)} | "
                  f"violating plans normal {sum(x['viol_normal'] > 0 for x in S)}/{len(S)} failure "
                  f"{sum(x['viol_failure'] > 0 for x in S)}/{len(S)} | median share over delta_t normal "
                  f"{100 * np.median([x['viol_normal'] for x in S]):.1f}% failure {100 * np.median([x['viol_failure'] for x in S]):.1f}%")
    print("quota min ratio under attack", out["quota_min_ratio_under_attack"], out["status_counts"])


def main():
    if "--analyse" in sys.argv:
        return analyse()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    done = set()
    if RUNS.exists():
        done = {(x["topology"], x["scale"], x["rho"], x["mult"], x["seed"], x["ratio_key"]) for x in map(json.loads, open(RUNS))}
    tasks = [(t, s, rh, m, sd, rk, r) for t in TOPOS for s in SCALES for rh in RHOS for m in MULTS for sd in SEEDS
             for rk, r in ratios().items() if (t, s, rh, m, sd, rk) not in done]
    tasks.sort(key=lambda x: (x[0] != "AttMpls", x[0] == "Surfnet"))     # small topologies first
    print(len(tasks), "ILPs to run", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool, open(RUNS, "a") as f:
        for i, res in enumerate(pool.imap_unordered(_task, tasks)):
            res.pop("assign", None) if res["ratio_key"] != "plan" else None
            f.write(json.dumps(res) + "\n"); f.flush()
            print(i + 1, res["topology"], res["scale"], res["rho"], res["mult"], res["seed"], res["ratio_key"], res["status"],
                  res.get("k"), f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
