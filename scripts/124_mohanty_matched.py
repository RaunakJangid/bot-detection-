"""P2 results-comparison table: our exact solver and search on the instances of Mohanty and Sahoo (CCPE 2024, e8254).

Their setting (Sec. 3, Table 7): Topology Zoo Abilene, ATT North America (AttMpls), GEANT (Geant2012), IRIS (Iris);
haversine distance, 200 km/ms; M reference controllers per switch (M = 2: one failure, M = 3: two failures);
objective = worst over switches of the latency to the M-th nearest controller (Eq. 3, 14); switch load 400-500 kreq/s,
controller capacity 7,800 kreq/s (Eq. 10: the load of every switch that lists j at any reference level counts).

Step 1 (mode=uncap): exact optimum of their objective with nearest-controller assignment and no capacity, which is
what their fitness function (Algorithm 1) evaluates. Solved exactly by binary search on z with a covering ILP
(each switch needs M open sites within z, its own site counting as the first). Reproducing their CCPCFR-Optimal values
validates the instance data.
Step 2 (mode=cap): the same objective with their capacity rule (Eq. 10) enforced exactly by a MILP; loads drawn
U(400, 500) with fixed seeds (their draws are not published). Also checks whether the nearest-controller assignment
of the step-1 optimum fits within 7,800.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shield.placement.runner import topology_and_latency  # noqa: E402

CACHE = Path(__file__).resolve().parents[1] / "data" / "topologies"
OUT = Path("D:/shield_run/outputs_v5/p2/mohanty_matched")
NETS = {"Abilene": "Abilene", "AT&T": "AttMpls", "GEANT": "Geant2012", "IRIS": "Iris"}
KS = {2: {"Abilene": range(2, 8), "AT&T": range(2, 8), "GEANT": range(3, 8), "IRIS": range(3, 8)},
      3: {"Abilene": range(3, 8), "AT&T": range(3, 8), "GEANT": range(4, 9), "IRIS": range(4, 9)}}
CAP, LOAD = 7800.0, (400.0, 500.0)


def cover_feasible(D, k, M, z):
    n = len(D)
    A = (D <= z + 1e-9).astype(float)
    cons = [LinearConstraint(A, M, np.inf), LinearConstraint(np.ones((1, n)), k, k)]
    r = milp(np.zeros(n), constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1),
             options={"time_limit": 600})
    return (np.flatnonzero(r.x > 0.5) if r.x is not None else None)


def exact_uncap(D, k, M):
    vals = np.unique(D[np.isfinite(D)])
    lo, hi, best = 0, len(vals) - 1, None
    while lo < hi:
        mid = (lo + hi) // 2
        C = cover_feasible(D, k, M, vals[mid])
        if C is not None:
            hi, best = mid, C
        else:
            lo = mid + 1
    if best is None:
        best = cover_feasible(D, k, M, vals[lo])
    return float(vals[lo]), best


def mth(D, C, M):
    return float(np.sort(D[:, C], axis=1)[:, M - 1].max())


def nearest_loads(D, C, M, L):
    """Load per controller when each switch lists its M nearest controllers (their Algorithm 1 assignment)."""
    order = np.argsort(D[:, C], axis=1)[:, :M]
    load = np.zeros(len(C))
    for i in range(len(D)):
        load[order[i]] += L[i]
    return load


def exact_cap(D, L, k, M, U, time_limit=900):
    """min z: y (n), x[r][i][j] for r < M, z. Each switch one controller per level, distinct across levels,
    x <= y, D x <= z at every level, sum over levels and switches of L x <= U y (Eq. 10), sum y = k."""
    n = len(D)
    ny, nx = n, n * n
    iz = ny + M * nx
    X = lambda r, i, j: ny + r * nx + i * n + j
    rows, cols, vals, lo, hi = [], [], [], [], []
    R = 0

    def add(cs, vs, a, b):
        nonlocal R
        rows.extend([R] * len(cs)); cols.extend(cs); vals.extend(vs); lo.append(a); hi.append(b); R += 1

    for i in range(n):
        for r in range(M):
            add([X(r, i, j) for j in range(n)], [1.0] * n, 1, 1)
            add([X(r, i, j) for j in range(n)] + [iz], [D[i, j] for j in range(n)] + [-1.0], -np.inf, 0)
        for j in range(n):
            add([X(r, i, j) for r in range(M)] + [j], [1.0] * M + [-1.0], -np.inf, 0)
    for j in range(n):
        add([X(r, i, j) for r in range(M) for i in range(n)] + [j], [L[i] for r in range(M) for i in range(n)] + [-U],
            -np.inf, 0)
    add(list(range(n)), [1.0] * n, k, k)
    A = coo_matrix((vals, (rows, cols)), shape=(R, iz + 1))
    c = np.zeros(iz + 1); c[iz] = 1
    integ = np.ones(iz + 1); integ[iz] = 0
    t = time.time()
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ,
               bounds=Bounds(np.zeros(iz + 1), np.r_[np.ones(iz), np.inf]),
               options={"time_limit": time_limit, "mip_rel_gap": 1e-6})
    out = {"seconds": time.time() - t, "status": int(res.status)}
    if res.x is None:
        out["z"] = None
        return out
    out.update(z=float(res.fun), bound=float(getattr(res, "mip_dual_bound", np.nan)),
               C=np.flatnonzero(res.x[:n] > 0.5).tolist())
    return out


def main():
    mode = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for M in (2, 3):
        for lab, name in NETS.items():
            topo, D = topology_and_latency(name, str(CACHE))
            L = np.random.default_rng(7800 + topo.n).uniform(*LOAD, topo.n)
            for k in KS[M][lab]:
                key = f"{lab}|M{M}|k{k}"
                t = time.time()
                z, C = exact_uncap(D, k, M)
                row = {"n": int(topo.n), "edges": int(topo.G.number_of_edges()), "z_uncap": z, "C_uncap": C.tolist(),
                       "uncap_seconds": time.time() - t}
                ld = nearest_loads(D, C, M, L)
                row["uncap_max_load"] = float(ld.max()); row["uncap_fits_7800"] = bool(ld.max() <= CAP)
                if mode == "cap":
                    row["cap"] = exact_cap(D, L, k, M, CAP)
                res[key] = row
                print(key, json.dumps({a: b for a, b in row.items() if a not in ("C_uncap",)}), flush=True)
                (OUT / f"{mode}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
